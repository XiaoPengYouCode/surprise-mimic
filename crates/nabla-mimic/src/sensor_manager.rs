//! Unified physics-only sensor manager (`SensorManager`) driven by
//! [`nabla_env::SensorManagerCfg`].
//!
//! Implements:
//! - **ContactSensor**: per-foot/body normal force magnitudes, binary contact masks,
//!   continuous `air_time`, and `contact_time` (consuming real engine contact forces when
//!   available, with a differentiable kinematic clearance fallback for CPU tests).
//! - **ImuSensor**: virtual body-frame linear acceleration, angular velocity, and
//!   projected gravity with per-episode bias, noise, and step delay.
//! - **HeightScanSensor**: body-heading-aligned terrain elevation grid via [`TerrainSampler`].

use crate::geometry::{
    ChainStep, Kinematics, cat, conjugate, cross, gravity, multiply, part, rotate, unit_root, yaw,
};
use crate::obs_manager::TerrainSampler;
use crate::{Error, Mode, Model, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation::relu};
use nabla_env::{ContactBodyFilter, SensorKind, SensorManagerCfg};
use nabla_random::{Key, Keys};
use std::sync::Arc;

const GRAVITY_MPS2: f64 = 9.81;
const INITIAL_CONTACT_CLEARANCE_M: f64 = 0.015;
const FALLBACK_CLEARANCE_OFFSET_M: f64 = 0.012;
const FALLBACK_CONTACT_STIFFNESS: f64 = 5000.0;

/// Per-step contact sensor readings (`[N, B]` for `B` tracked bodies).
#[derive(Clone)]
pub struct ContactReading {
    /// Normal contact force magnitude `[N, B]` (N).
    pub forces: Tensor<2>,
    /// Binary contact indicator `{0.0, 1.0}` `[N, B]`.
    pub in_contact: Tensor<2>,
    /// Continuous airborne duration in seconds `[N, B]`.
    pub air_time: Tensor<2>,
    /// Continuous ground contact duration in seconds `[N, B]`.
    pub contact_time: Tensor<2>,
}

/// Per-step virtual IMU sensor readings (`[N, 3]` each, body frame).
#[derive(Clone)]
pub struct ImuReading {
    pub lin_acc: Tensor<2>,
    pub ang_vel: Tensor<2>,
    pub projected_gravity: Tensor<2>,
}

/// Snapshot of all compiled sensor readouts for the current control step.
#[derive(Clone, Default)]
pub struct SensorReadings {
    pub contact: Option<ContactReading>,
    pub imu: Option<ImuReading>,
    pub height_scan: Option<Tensor<2>>,
}

/// Stateful per-world sensor buffers (contact timers, IMU previous velocity, biases, delay queues).
#[derive(Clone)]
pub struct SensorState {
    pub readings: SensorReadings,
    pub prev_root_vel_world: Tensor<2>,
    pub imu_lin_bias: Tensor<2>,
    pub imu_ang_bias: Tensor<2>,
    pub imu_delay_queue: Vec<ImuReading>,
}

struct ContactTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
    engine_body_idx: usize,
    max_qpos_idx: usize,
}

struct CompiledContact {
    targets: Vec<ContactTarget>,
    body_indices: Tensor<1, Int>,
    max_body_idx: usize,
    max_qpos_idx: usize,
    force_threshold: f64,
    track_air_time: bool,
}

#[derive(Clone)]
struct ImuStep {
    qpos_index: usize,
    qvel_index: usize,
    offset: Tensor<2>,
    rotation: Tensor<2>,
    axis: Tensor<2>,
}

#[derive(Clone)]
struct CompiledImu {
    chain: Vec<ImuStep>,
    max_qpos_idx: usize,
    max_qvel_idx: usize,
    lin_acc_noise: f32,
    ang_vel_noise: f32,
    lin_acc_bias: f32,
    ang_vel_bias: f32,
    delay_steps: usize,
}

#[derive(Clone)]
struct CompiledHeightScan {
    dx: Tensor<2>,
    dy: Tensor<2>,
    offset: f64,
    dim: usize,
}

/// Compiled physics sensor suite for arbitrary robots.
#[derive(Clone)]
pub struct SensorManager {
    cfg: SensorManagerCfg,
    contact: Option<Arc<CompiledContact>>,
    imu: Option<CompiledImu>,
    height_scan: Option<CompiledHeightScan>,
    terrain: Option<TerrainSampler>,
    contact_bodies: usize,
    height_scan_dim: usize,
    control_dt: f64,
    device: Device,
}

impl SensorManager {
    /// Compiles a [`SensorManagerCfg`] against a robot [`Model`] and optional [`TerrainSampler`].
    pub fn compile(
        cfg: &SensorManagerCfg,
        model: &Model,
        terrain: Option<TerrainSampler>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate().map_err(|e| Error::Invalid(e.to_string()))?;
        if !control_dt.is_finite() || control_dt <= 0.0 {
            return Err(Error::Invalid(format!(
                "control_dt must be finite and > 0, got {control_dt}"
            )));
        }

        let mut contact: Option<Arc<CompiledContact>> = None;
        let mut imu: Option<CompiledImu> = None;
        let mut height_scan: Option<CompiledHeightScan> = None;
        let mut contact_bodies = 0usize;
        let mut height_scan_dim = 0usize;

        for entry in &cfg.sensors {
            match &entry.kind {
                SensorKind::Contact {
                    bodies,
                    force_threshold,
                    track_air_time,
                } => {
                    let targets = resolve_contact_targets(&entry.name, bodies, model, device)?;
                    contact_bodies = targets.len();
                    contact = if targets.is_empty() {
                        None
                    } else {
                        let indices: Vec<i32> = targets
                            .iter()
                            .map(|t| i32::try_from(t.engine_body_idx).map_err(Error::from))
                            .collect::<Result<_>>()?;
                        let max_body_idx =
                            targets.iter().map(|t| t.engine_body_idx).max().unwrap_or(0);
                        let max_qpos_idx =
                            targets.iter().map(|t| t.max_qpos_idx).max().unwrap_or(6);
                        let body_indices =
                            Tensor::from_data(TensorData::new(indices, [targets.len()]), device);
                        Some(Arc::new(CompiledContact {
                            targets,
                            body_indices,
                            max_body_idx,
                            max_qpos_idx,
                            force_threshold: f64::from(*force_threshold),
                            track_air_time: *track_air_time,
                        }))
                    };
                }
                SensorKind::Imu {
                    body_name,
                    lin_acc_noise,
                    ang_vel_noise,
                    lin_acc_bias,
                    ang_vel_bias,
                    delay_steps,
                } => {
                    let body_idx = match body_name {
                        None => 0,
                        Some(name) => model
                            .links
                            .iter()
                            .position(|l| l.name.eq_ignore_ascii_case(name))
                            .ok_or_else(|| {
                                Error::Invalid(format!(
                                    "IMU sensor `{}` body `{name}` not found in `{}`",
                                    entry.name, model.id
                                ))
                            })?,
                    };
                    let (chain, max_qpos_idx, max_qvel_idx) =
                        build_imu_chain(model, body_idx, device);
                    imu = Some(CompiledImu {
                        chain,
                        max_qpos_idx,
                        max_qvel_idx,
                        lin_acc_noise: *lin_acc_noise,
                        ang_vel_noise: *ang_vel_noise,
                        lin_acc_bias: *lin_acc_bias,
                        ang_vel_bias: *ang_vel_bias,
                        delay_steps: *delay_steps as usize,
                    });
                }
                SensorKind::HeightScan {
                    size,
                    resolution,
                    offset,
                } => {
                    let compiled = compile_height_scan(*size, *resolution, *offset, device);
                    height_scan_dim = compiled.dim;
                    height_scan = Some(compiled);
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported SensorKind `{}`: {other:?}",
                        entry.name
                    )));
                }
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            contact,
            imu,
            height_scan,
            terrain,
            contact_bodies,
            height_scan_dim,
            control_dt,
            device: device.clone(),
        })
    }

    #[must_use]
    pub fn contact_dim(&self) -> usize {
        self.contact_bodies
    }

    #[must_use]
    pub fn height_scan_dim(&self) -> usize {
        self.height_scan_dim
    }

    #[must_use]
    pub fn has_contact(&self) -> bool {
        self.cfg
            .sensors
            .iter()
            .any(|s| matches!(s.kind, SensorKind::Contact { .. }))
    }

    #[must_use]
    pub fn has_imu(&self) -> bool {
        self.cfg
            .sensors
            .iter()
            .any(|s| matches!(s.kind, SensorKind::Imu { .. }))
    }

    #[must_use]
    pub fn has_height_scan(&self) -> bool {
        self.height_scan.is_some()
    }

    /// Initializes clean sensor state for `count` worlds at initial `(qpos, qvel)`.
    pub fn reset(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        mode: Mode,
        key: Key,
    ) -> Result<SensorState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;

        let contact_reading = if let Some(contact) = &self.contact {
            let b = contact.targets.len();
            let clear = self.compute_clearances(contact, qpos);
            let in_contact = clear.lower_equal_elem(INITIAL_CONTACT_CLEARANCE_M).float();
            Some(ContactReading {
                forces: Tensor::zeros([n, b], &self.device),
                in_contact,
                air_time: Tensor::zeros([n, b], &self.device),
                contact_time: Tensor::zeros([n, b], &self.device),
            })
        } else {
            None
        };

        let (prev_root_vel_world, imu_lin_bias, imu_ang_bias, imu_reading, imu_delay_queue) =
            if let Some(imu) = &self.imu {
                let (q_imu, vel_world, ang_vel_body) = eval_imu_kinematics(imu, qpos, qvel);
                let (lin_bias, ang_bias) = if mode == Mode::Train {
                    (
                        sample_uniform_sym(n, 3, imu.lin_acc_bias, key.child(0), &self.device)?,
                        sample_uniform_sym(n, 3, imu.ang_vel_bias, key.child(1), &self.device)?,
                    )
                } else {
                    (
                        Tensor::zeros([n, 3], &self.device),
                        Tensor::zeros([n, 3], &self.device),
                    )
                };
                let projected_gravity = gravity(&q_imu);
                let lin_acc = -projected_gravity.clone() * GRAVITY_MPS2 + lin_bias.clone();
                let ang_vel = ang_vel_body + ang_bias.clone();
                let reading = ImuReading {
                    lin_acc,
                    ang_vel,
                    projected_gravity,
                };
                let queue_len = imu.delay_steps.max(1);
                let queue = vec![reading.clone(); queue_len];
                (vel_world, lin_bias, ang_bias, Some(reading), queue)
            } else {
                (
                    part(qvel, 0, 3),
                    Tensor::zeros([n, 3], &self.device),
                    Tensor::zeros([n, 3], &self.device),
                    None,
                    Vec::new(),
                )
            };

        let height_scan = self
            .height_scan
            .as_ref()
            .map(|hs| self.eval_height_scan(hs, qpos));

        Ok(SensorState {
            readings: SensorReadings {
                contact: contact_reading,
                imu: imu_reading,
                height_scan,
            },
            prev_root_vel_world,
            imu_lin_bias,
            imu_ang_bias,
            imu_delay_queue,
        })
    }

    /// Splices reset worlds into `next` according to `done` mask.
    pub fn splice(
        &self,
        done: &Tensor<1, Bool>,
        reset: &SensorState,
        next: SensorState,
    ) -> Result<SensorState> {
        let [dn] = done.dims();
        let [sn, _] = next.prev_root_vel_world.dims();
        if dn != sn {
            return Err(Error::Invalid(format!(
                "splice done mask len {dn} != sensor state batch size {sn}"
            )));
        }
        let mask_2d = done.clone().unsqueeze_dim::<2>(1);

        let contact = match (&reset.readings.contact, next.readings.contact) {
            (Some(r), Some(c)) => Some(ContactReading {
                forces: splice_tensor(&mask_2d, &r.forces, c.forces),
                in_contact: splice_tensor(&mask_2d, &r.in_contact, c.in_contact),
                air_time: splice_tensor(&mask_2d, &r.air_time, c.air_time),
                contact_time: splice_tensor(&mask_2d, &r.contact_time, c.contact_time),
            }),
            (_, other) => other,
        };

        let imu = match (&reset.readings.imu, next.readings.imu) {
            (Some(r), Some(c)) => Some(splice_imu(&mask_2d, r, c)),
            (_, other) => other,
        };

        let height_scan = match (&reset.readings.height_scan, next.readings.height_scan) {
            (Some(r), Some(c)) => Some(splice_tensor(&mask_2d, r, c)),
            (_, other) => other,
        };

        let imu_delay_queue = if reset.imu_delay_queue.len() == next.imu_delay_queue.len() {
            reset
                .imu_delay_queue
                .iter()
                .zip(next.imu_delay_queue)
                .map(|(r, c)| splice_imu(&mask_2d, r, c))
                .collect()
        } else {
            next.imu_delay_queue
        };

        Ok(SensorState {
            readings: SensorReadings {
                contact,
                imu,
                height_scan,
            },
            prev_root_vel_world: splice_tensor(
                &mask_2d,
                &reset.prev_root_vel_world,
                next.prev_root_vel_world,
            ),
            imu_lin_bias: splice_tensor(&mask_2d, &reset.imu_lin_bias, next.imu_lin_bias),
            imu_ang_bias: splice_tensor(&mask_2d, &reset.imu_ang_bias, next.imu_ang_bias),
            imu_delay_queue,
        })
    }

    /// Updates all sensors after a physics step `(qpos, qvel)` and optional per-body
    /// engine normal contact forces `[N, nb]`.
    pub fn update(
        &self,
        prev: &SensorState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        engine_contact_forces: Option<&Tensor<2>>,
        mode: Mode,
        key: Key,
    ) -> Result<SensorState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        let [pn, _] = prev.prev_root_vel_world.dims();
        if pn != n {
            return Err(Error::Invalid(format!(
                "prev sensor state batch size {pn} != qpos batch size {n}"
            )));
        }

        let contact_reading = if let Some(contact) = &self.contact {
            let b = contact.targets.len();
            let forces = match engine_contact_forces {
                Some(f) => {
                    let [fn_rows, f_cols] = f.dims();
                    if fn_rows != n {
                        return Err(Error::Invalid(format!(
                            "engine_contact_forces batch size {fn_rows} != qpos batch size {n}"
                        )));
                    }
                    if f_cols > contact.max_body_idx {
                        f.clone().select(1, contact.body_indices.clone())
                    } else {
                        self.fallback_contact_forces(contact, qpos)
                    }
                }
                None => self.fallback_contact_forces(contact, qpos),
            };
            let in_contact = forces.clone().greater_elem(contact.force_threshold).float();
            let (air_time, contact_time) = if contact.track_air_time {
                let (prev_air, prev_contact) = match &prev.readings.contact {
                    Some(prev_c) if prev_c.air_time.dims() == [n, b] => {
                        (prev_c.air_time.clone(), prev_c.contact_time.clone())
                    }
                    _ => (
                        Tensor::zeros([n, b], &self.device),
                        Tensor::zeros([n, b], &self.device),
                    ),
                };
                let not_in_contact = in_contact.clone().mul_scalar(-1.0).add_scalar(1.0);
                let air_time = (prev_air + self.control_dt) * not_in_contact;
                let contact_time = (prev_contact + self.control_dt) * in_contact.clone();
                (air_time, contact_time)
            } else {
                (
                    Tensor::zeros([n, b], &self.device),
                    Tensor::zeros([n, b], &self.device),
                )
            };
            Some(ContactReading {
                forces,
                in_contact,
                air_time,
                contact_time,
            })
        } else {
            None
        };

        let (prev_root_vel_world, imu_reading, imu_delay_queue) = if let Some(imu) = &self.imu {
            let (q_imu, vel_world, ang_vel_body) = eval_imu_kinematics(imu, qpos, qvel);
            let a_world = (vel_world.clone() - prev.prev_root_vel_world.clone()) / self.control_dt;
            let gravity_up = Tensor::from_data(
                TensorData::new(vec![0.0_f32, 0.0, GRAVITY_MPS2 as f32], [1, 3]),
                &self.device,
            );
            let f_world = a_world + gravity_up;
            let mut lin_acc = rotate(&conjugate(&q_imu), &f_world) + prev.imu_lin_bias.clone();
            let mut ang_vel = ang_vel_body + prev.imu_ang_bias.clone();
            let projected_gravity = gravity(&q_imu);
            if mode == Mode::Train {
                if imu.lin_acc_noise > 0.0 {
                    lin_acc = lin_acc
                        + sample_uniform_sym(n, 3, imu.lin_acc_noise, key.child(0), &self.device)?;
                }
                if imu.ang_vel_noise > 0.0 {
                    ang_vel = ang_vel
                        + sample_uniform_sym(n, 3, imu.ang_vel_noise, key.child(1), &self.device)?;
                }
            }
            let current = ImuReading {
                lin_acc,
                ang_vel,
                projected_gravity,
            };
            let (output_reading, next_queue) = if imu.delay_steps > 0 {
                let delayed = prev
                    .imu_delay_queue
                    .first()
                    .cloned()
                    .unwrap_or_else(|| current.clone());
                let mut queue: Vec<ImuReading> =
                    prev.imu_delay_queue.iter().skip(1).cloned().collect();
                queue.push(current);
                while queue.len() < imu.delay_steps {
                    queue.push(queue.last().cloned().unwrap_or_else(|| delayed.clone()));
                }
                (delayed, queue)
            } else {
                (current.clone(), vec![current])
            };
            (vel_world, Some(output_reading), next_queue)
        } else {
            (part(qvel, 0, 3), None, Vec::new())
        };

        let height_scan = self
            .height_scan
            .as_ref()
            .map(|hs| self.eval_height_scan(hs, qpos));

        Ok(SensorState {
            readings: SensorReadings {
                contact: contact_reading,
                imu: imu_reading,
                height_scan,
            },
            prev_root_vel_world,
            imu_lin_bias: prev.imu_lin_bias.clone(),
            imu_ang_bias: prev.imu_ang_bias.clone(),
            imu_delay_queue,
        })
    }

    fn validate_kinematics_inputs(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Result<usize> {
        let [n, nq] = qpos.dims();
        let [nv_n, nv] = qvel.dims();
        if n != nv_n {
            return Err(Error::Invalid(format!(
                "qpos batch size {n} != qvel batch size {nv_n}"
            )));
        }
        if nq < 7 || nv < 6 {
            return Err(Error::Invalid(format!(
                "expected qpos width >= 7 and qvel width >= 6, got ({nq}, {nv})"
            )));
        }
        if let Some(contact) = &self.contact
            && nq <= contact.max_qpos_idx
        {
            return Err(Error::Invalid(format!(
                "qpos width {nq} too small for contact chain index {}",
                contact.max_qpos_idx
            )));
        }
        if let Some(imu) = &self.imu
            && (nq <= imu.max_qpos_idx || nv <= imu.max_qvel_idx)
        {
            return Err(Error::Invalid(format!(
                "qpos/qvel widths ({nq}, {nv}) too small for IMU chain indices ({}, {})",
                imu.max_qpos_idx, imu.max_qvel_idx
            )));
        }
        Ok(n)
    }

    fn compute_clearances(&self, contact: &CompiledContact, qpos: &Tensor<2>) -> Tensor<2> {
        let mut cols = Vec::with_capacity(contact.targets.len());
        for target in &contact.targets {
            let (pos, q) = Kinematics::eval_chain(qpos, &target.chain);
            let world_pt = pos + rotate(&q, &target.mid);
            let wz = part(&world_pt, 2, 1);
            let clear = match &self.terrain {
                Some(t) => {
                    let wx = part(&world_pt, 0, 1);
                    let wy = part(&world_pt, 1, 1);
                    wz - t.sample_xy(wx, wy) - target.radius
                }
                None => wz - target.radius,
            };
            cols.push(clear);
        }
        cat(cols)
    }

    fn fallback_contact_forces(&self, contact: &CompiledContact, qpos: &Tensor<2>) -> Tensor<2> {
        let clear = self.compute_clearances(contact, qpos);
        relu(
            clear
                .mul_scalar(-1.0)
                .add_scalar(FALLBACK_CLEARANCE_OFFSET_M),
        ) * FALLBACK_CONTACT_STIFFNESS
    }

    fn eval_height_scan(&self, hs: &CompiledHeightScan, qpos: &Tensor<2>) -> Tensor<2> {
        let root_z = part(qpos, 2, 1);
        match &self.terrain {
            Some(t) => {
                let q_root = unit_root(qpos);
                let qy = yaw(&q_root);
                let w = part(&qy, 0, 1);
                let qz = part(&qy, 3, 1);
                let cos_yaw = w.clone().square() - qz.clone().square();
                let sin_yaw = w * qz * 2.0;
                let px = part(qpos, 0, 1);
                let py = part(qpos, 1, 1);
                let wx = px + cos_yaw.clone() * hs.dx.clone() - sin_yaw.clone() * hs.dy.clone();
                let wy = py + sin_yaw * hs.dx.clone() + cos_yaw * hs.dy.clone();
                let z_surf = t.sample_xy(wx, wy);
                root_z.repeat_dim(1, hs.dim) - z_surf - hs.offset
            }
            None => root_z.repeat_dim(1, hs.dim) - hs.offset,
        }
    }
}

fn vec3_tensor(v: [f64; 3], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(v.map(|x| x as f32).to_vec(), [1, 3]),
        device,
    )
}

fn max_chain_qpos_idx(model: &Model, body_idx: usize) -> usize {
    let mut max_idx = 6usize;
    let mut cur = body_idx;
    while cur != 0 {
        max_idx = max_idx.max(cur + 6);
        cur = model.links[cur].parent;
    }
    max_idx
}

fn resolve_contact_targets(
    sensor_name: &str,
    filter: &ContactBodyFilter,
    model: &Model,
    device: &Device,
) -> Result<Vec<ContactTarget>> {
    match filter {
        ContactBodyFilter::Feet => model
            .feet()
            .iter()
            .map(|foot| {
                if foot.body >= model.links.len() {
                    return Err(Error::Invalid(format!(
                        "contact sensor `{sensor_name}` foot body {} out of range for `{}`",
                        foot.body, model.id
                    )));
                }
                let mid = [
                    0.5 * (foot.points[0][0] + foot.points[1][0]),
                    0.5 * (foot.points[0][1] + foot.points[1][1]),
                    0.5 * (foot.points[0][2] + foot.points[1][2]),
                ];
                Ok(ContactTarget {
                    chain: Kinematics::chain(model, foot.body, device),
                    mid: vec3_tensor(mid, device),
                    radius: foot.radius,
                    engine_body_idx: foot.body + 1,
                    max_qpos_idx: max_chain_qpos_idx(model, foot.body),
                })
            })
            .collect(),
        ContactBodyFilter::AllBodies => Ok((0..model.links.len())
            .map(|link_idx| ContactTarget {
                chain: Kinematics::chain(model, link_idx, device),
                mid: Tensor::zeros([1, 3], device),
                radius: 0.0,
                engine_body_idx: link_idx + 1,
                max_qpos_idx: max_chain_qpos_idx(model, link_idx),
            })
            .collect()),
        ContactBodyFilter::BodyNames(patterns) => {
            let lowered: Vec<String> = patterns.iter().map(|p| p.to_ascii_lowercase()).collect();
            let targets: Vec<ContactTarget> = model
                .links
                .iter()
                .enumerate()
                .filter(|(_, link)| {
                    let name = link.name.to_ascii_lowercase();
                    lowered.iter().any(|p| name.contains(p.as_str()))
                })
                .map(|(link_idx, _)| ContactTarget {
                    chain: Kinematics::chain(model, link_idx, device),
                    mid: Tensor::zeros([1, 3], device),
                    radius: 0.0,
                    engine_body_idx: link_idx + 1,
                    max_qpos_idx: max_chain_qpos_idx(model, link_idx),
                })
                .collect();
            if targets.is_empty() {
                return Err(Error::Invalid(format!(
                    "contact sensor `{sensor_name}` matched no bodies in `{}`",
                    model.id
                )));
            }
            Ok(targets)
        }
        other => Err(Error::Invalid(format!(
            "unsupported ContactBodyFilter for `{sensor_name}`: {other:?}"
        ))),
    }
}

fn build_imu_chain(
    model: &Model,
    body_idx: usize,
    device: &Device,
) -> (Vec<ImuStep>, usize, usize) {
    let mut ids = Vec::new();
    let mut cur = body_idx;
    while cur != 0 {
        ids.push(cur);
        cur = model.links[cur].parent;
    }
    ids.reverse();
    let max_qpos_idx = ids.iter().map(|&id| id + 6).max().unwrap_or(6);
    let max_qvel_idx = ids.iter().map(|&id| id + 5).max().unwrap_or(5);
    let steps = ids
        .into_iter()
        .map(|id| {
            let link = &model.links[id];
            let anorm = link
                .axis
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let rnorm = link
                .rotation
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            ImuStep {
                qpos_index: id + 6,
                qvel_index: id + 5,
                offset: vec3_tensor(link.offset, device),
                rotation: Tensor::from_data(
                    TensorData::new(link.rotation.map(|v| (v / rnorm) as f32).to_vec(), [1, 4]),
                    device,
                ),
                axis: Tensor::from_data(
                    TensorData::new(link.axis.map(|v| (v / anorm) as f32).to_vec(), [1, 3]),
                    device,
                ),
            }
        })
        .collect();
    (steps, max_qpos_idx, max_qvel_idx)
}

fn eval_imu_kinematics(
    imu: &CompiledImu,
    qpos: &Tensor<2>,
    qvel: &Tensor<2>,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    if imu.chain.is_empty() {
        return (unit_root(qpos), part(qvel, 0, 3), part(qvel, 3, 3));
    }
    let mut q = unit_root(qpos);
    let mut v = part(qvel, 0, 3);
    let mut w = rotate(&q, &part(qvel, 3, 3));
    for step in &imu.chain {
        let delta = rotate(&q, &step.offset);
        v = v + cross(&w, &delta);
        let start = multiply(&q, &step.rotation);
        let half = part(qpos, step.qpos_index, 1) * 0.5;
        let local = cat(vec![half.clone().cos(), half.sin() * step.axis.clone()]);
        let q_next = multiply(&start, &local);
        let qd = part(qvel, step.qvel_index, 1);
        w = w + rotate(&start, &step.axis) * qd;
        q = q_next;
    }
    let ang_vel_body = rotate(&conjugate(&q), &w);
    (q, v, ang_vel_body)
}

fn compile_height_scan(
    size: [f32; 2],
    resolution: f32,
    offset: f32,
    device: &Device,
) -> CompiledHeightScan {
    let nx = ((size[0] / resolution).round() as usize).max(1) + 1;
    let ny = ((size[1] / resolution).round() as usize).max(1) + 1;
    let dim = nx * ny;
    let mut dxs = Vec::with_capacity(dim);
    let mut dys = Vec::with_capacity(dim);
    for ix in 0..nx {
        let x = -0.5 * size[0] + (ix as f32) * size[0] / ((nx - 1).max(1) as f32);
        for iy in 0..ny {
            let y = -0.5 * size[1] + (iy as f32) * size[1] / ((ny - 1).max(1) as f32);
            dxs.push(x);
            dys.push(y);
        }
    }
    CompiledHeightScan {
        dx: Tensor::from_data(TensorData::new(dxs, [1, dim]), device),
        dy: Tensor::from_data(TensorData::new(dys, [1, dim]), device),
        offset: f64::from(offset),
        dim,
    }
}

fn sample_uniform_sym(
    n: usize,
    width: usize,
    amplitude: f32,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 || amplitude == 0.0 {
        return Ok(Tensor::zeros([n, width], device));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(width)?;
    Ok((u * 2.0 - 1.0) * f64::from(amplitude))
}

fn splice_tensor(mask_2d: &Tensor<2, Bool>, reset: &Tensor<2>, next: Tensor<2>) -> Tensor<2> {
    let dims = next.dims();
    next.mask_where(mask_2d.clone().expand(dims), reset.clone())
}

fn splice_imu(mask_2d: &Tensor<2, Bool>, reset: &ImuReading, next: ImuReading) -> ImuReading {
    ImuReading {
        lin_acc: splice_tensor(mask_2d, &reset.lin_acc, next.lin_acc),
        ang_vel: splice_tensor(mask_2d, &reset.ang_vel, next.ang_vel),
        projected_gravity: splice_tensor(mask_2d, &reset.projected_gravity, next.projected_gravity),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nabla_env::{GeneratedTerrain, SensorTermCfg};

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn floats<const D: usize>(
        t: Tensor<D>,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
        Ok(t.try_into_data()?.try_into_vec::<f32>()?)
    }

    fn standing_qpos(model: &Model, n: usize, z_offset: f64, device: &Device) -> Tensor<2> {
        let nq = model.qpos();
        let nominal_z = model.nominal_standing_z();
        let mut data = Vec::with_capacity(n * nq);
        for _ in 0..n {
            let mut row = vec![0.0_f32; nq];
            row[2] = (nominal_z + z_offset) as f32;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            data.extend(row);
        }
        Tensor::from_data(TensorData::new(data, [n, nq]), device)
    }

    fn zero_qvel(model: &Model, n: usize, device: &Device) -> Tensor<2> {
        Tensor::zeros([n, model.qvel()], device)
    }

    #[test]
    fn contact_body_filters_and_empty_contact_dim() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;

        let empty_mgr =
            SensorManager::compile(&SensorManagerCfg::default(), &model, None, 0.02, &device)?;
        assert!(!empty_mgr.has_contact());
        assert!(!empty_mgr.has_imu());
        assert!(!empty_mgr.has_height_scan());
        assert_eq!(empty_mgr.contact_dim(), 0);
        assert_eq!(empty_mgr.height_scan_dim(), 0);

        let all_cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "all".into(),
                kind: SensorKind::Contact {
                    bodies: ContactBodyFilter::AllBodies,
                    force_threshold: 1.0,
                    track_air_time: false,
                },
            }],
        };
        let all_mgr = SensorManager::compile(&all_cfg, &model, None, 0.02, &device)?;
        assert_eq!(all_mgr.contact_dim(), model.links.len());

        let ankle_cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "ankles".into(),
                kind: SensorKind::Contact {
                    bodies: ContactBodyFilter::BodyNames(vec!["ANKLE_ROLL".into()]),
                    force_threshold: 1.0,
                    track_air_time: true,
                },
            }],
        };
        let ankle_mgr = SensorManager::compile(&ankle_cfg, &model, None, 0.02, &device)?;
        assert_eq!(ankle_mgr.contact_dim(), 2);

        let missing_cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "missing".into(),
                kind: SensorKind::Contact {
                    bodies: ContactBodyFilter::BodyNames(vec!["no_such_link".into()]),
                    force_threshold: 1.0,
                    track_air_time: true,
                },
            }],
        };
        assert!(SensorManager::compile(&missing_cfg, &model, None, 0.02, &device).is_err());

        let feet_cfg = SensorManagerCfg::standard_locomotion();
        let feet_mgr = SensorManager::compile(&feet_cfg, &model, None, 0.02, &device)?;
        assert_eq!(feet_mgr.contact_dim(), model.feet().len());

        Ok(())
    }

    #[test]
    fn contact_sensor_ground_air_timers_and_engine_forces() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        let cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "contact_feet".into(),
                kind: SensorKind::Contact {
                    bodies: ContactBodyFilter::Feet,
                    force_threshold: 1.0,
                    track_air_time: true,
                },
            }],
        };
        let mgr = SensorManager::compile(&cfg, &model, None, dt, &device)?;
        let n = 2usize;
        let b = mgr.contact_dim();
        assert_eq!(b, 6);

        // World 0: standing on ground (z_offset = 0.0); World 1: lifted 0.30m in air.
        let mut q_data = floats(standing_qpos(&model, n, 0.0, &device))?;
        let nq = model.qpos();
        q_data[nq + 2] += 0.30;
        let q_mixed = Tensor::from_data(TensorData::new(q_data, [n, nq]), &device);
        let v_zero = zero_qvel(&model, n, &device);

        let key = Key::seed(7);
        let state0 = mgr.reset(&q_mixed, &v_zero, Mode::Eval, key)?;
        let c0 = state0.readings.contact.as_ref().ok_or("missing contact")?;
        let in_c0 = floats(c0.in_contact.clone())?;
        // World 0 feet grounded, World 1 feet airborne.
        assert!(
            in_c0[..b].iter().all(|&x| x == 1.0),
            "world 0 should be grounded: {in_c0:?}"
        );
        assert!(
            in_c0[b..].iter().all(|&x| x == 0.0),
            "world 1 should be airborne: {in_c0:?}"
        );

        // Step 1 & 2 with kinematic fallback (engine_contact_forces = None).
        let state1 = mgr.update(&state0, &q_mixed, &v_zero, None, Mode::Eval, key.child(1))?;
        let state2 = mgr.update(&state1, &q_mixed, &v_zero, None, Mode::Eval, key.child(2))?;
        let c2 = state2.readings.contact.as_ref().ok_or("missing contact")?;
        let forces2 = floats(c2.forces.clone())?;
        let air2 = floats(c2.air_time.clone())?;
        let cont2 = floats(c2.contact_time.clone())?;

        // Grounded feet report > 35 N (nominal clear ~ 0 => ~60 N); airborne report 0 N.
        assert!(
            forces2[..b].iter().all(|&f| f > 35.0),
            "grounded forces: {forces2:?}"
        );
        assert!(
            forces2[b..].iter().all(|&f| f == 0.0),
            "airborne forces: {forces2:?}"
        );
        // Grounded contact_time = 2 * dt, air_time = 0; airborne air_time = 2 * dt, contact_time = 0.
        for &t in &air2[..b] {
            assert!(t.abs() < 1e-6);
        }
        for &t in &cont2[..b] {
            assert!((t - 2.0 * dt as f32).abs() < 1e-5);
        }
        for &t in &air2[b..] {
            assert!((t - 2.0 * dt as f32).abs() < 1e-5);
        }
        for &t in &cont2[b..] {
            assert!(t.abs() < 1e-6);
        }

        // Touchdown in World 1 -> air_time resets to 0, contact_time becomes dt.
        let q_grounded = standing_qpos(&model, n, 0.0, &device);
        let state3 = mgr.update(
            &state2,
            &q_grounded,
            &v_zero,
            None,
            Mode::Eval,
            key.child(3),
        )?;
        let c3 = state3.readings.contact.as_ref().ok_or("missing contact")?;
        let air3 = floats(c3.air_time.clone())?;
        let cont3 = floats(c3.contact_time.clone())?;
        assert!(
            air3[b..].iter().all(|&t| t == 0.0),
            "touchdown resets air_time: {air3:?}"
        );
        assert!(
            cont3[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5),
            "touchdown sets contact_time=dt: {cont3:?}"
        );

        // Explicit engine_contact_forces [N, nb] overrides kinematic fallback.
        // G1 feet are on links 6 and 12 -> engine body indices 7 and 13.
        let nb = model.links.len() + 1;
        let mut eng = vec![0.0_f32; n * nb];
        eng[7] = 123.0; // world 0, left foot (first 3 capsules)
        eng[nb + 13] = 88.0; // world 1, right foot (last 3 capsules)
        let eng_tensor = Tensor::from_data(TensorData::new(eng, [n, nb]), &device);
        let state4 = mgr.update(
            &state3,
            &q_mixed,
            &v_zero,
            Some(&eng_tensor),
            Mode::Eval,
            key.child(4),
        )?;
        let c4 = state4.readings.contact.as_ref().ok_or("missing contact")?;
        let forces4 = floats(c4.forces.clone())?;
        let in_c4 = floats(c4.in_contact.clone())?;
        assert_eq!(&forces4[..6], &[123.0, 123.0, 123.0, 0.0, 0.0, 0.0]);
        assert_eq!(&forces4[6..], &[0.0, 0.0, 0.0, 88.0, 88.0, 88.0]);
        assert_eq!(&in_c4[..6], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(&in_c4[6..], &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn imu_sensor_rest_accel_upward_accel_delay_and_splice() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        let cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "imu".into(),
                kind: SensorKind::Imu {
                    body_name: None,
                    lin_acc_noise: 0.0,
                    ang_vel_noise: 0.0,
                    lin_acc_bias: 0.0,
                    ang_vel_bias: 0.0,
                    delay_steps: 2,
                },
            }],
        };
        let mgr = SensorManager::compile(&cfg, &model, None, dt, &device)?;
        let n = 2usize;
        let q = standing_qpos(&model, n, 0.0, &device);
        let v_rest = zero_qvel(&model, n, &device);

        let key = Key::seed(11);
        let state0 = mgr.reset(&q, &v_rest, Mode::Eval, key)?;
        let imu0 = state0.readings.imu.as_ref().ok_or("missing imu")?;
        let acc0 = floats(imu0.lin_acc.clone())?;
        let grav0 = floats(imu0.projected_gravity.clone())?;
        for w in 0..n {
            assert!((acc0[w * 3] - 0.0).abs() < 1e-5);
            assert!((acc0[w * 3 + 1] - 0.0).abs() < 1e-5);
            assert!((acc0[w * 3 + 2] - 9.81).abs() < 1e-4);
            assert!((grav0[w * 3 + 2] - (-1.0)).abs() < 1e-5);
        }

        // Step 1: upward acceleration in world 0 only (dvz = +0.4 m/s over dt=0.02 -> +20 m/s^2).
        let nv = model.qvel();
        let mut v_up_data = vec![0.0_f32; n * nv];
        v_up_data[2] = 0.4; // world 0 vz = 0.4
        v_up_data[nv + 5] = 1.5; // world 1 yaw rate wz = 1.5
        let v_up = Tensor::from_data(TensorData::new(v_up_data, [n, nv]), &device);

        // With delay_steps = 2, queue starts with [r0, r0]:
        // update 1 pushes r1, outputs r0 (rest);
        // update 2 pushes r2, outputs r0 (rest);
        // update 3 pushes r3, outputs r1 (upward accel!).
        let s1 = mgr.update(&state0, &q, &v_up, None, Mode::Eval, key.child(1))?;
        let acc1 = floats(s1.readings.imu.as_ref().ok_or("imu1")?.lin_acc.clone())?;
        assert!(
            (acc1[2] - 9.81).abs() < 1e-4,
            "step 1 should still output delayed r0: {acc1:?}"
        );

        let s2 = mgr.update(&s1, &q, &v_up, None, Mode::Eval, key.child(2))?;
        let acc2 = floats(s2.readings.imu.as_ref().ok_or("imu2")?.lin_acc.clone())?;
        assert!(
            (acc2[2] - 9.81).abs() < 1e-4,
            "step 2 should still output delayed r0: {acc2:?}"
        );

        let s3 = mgr.update(&s2, &q, &v_up, None, Mode::Eval, key.child(3))?;
        let imu3 = s3.readings.imu.as_ref().ok_or("imu3")?;
        let acc3 = floats(imu3.lin_acc.clone())?;
        let ang3 = floats(imu3.ang_vel.clone())?;
        assert!(
            (acc3[2] - 29.81).abs() < 1e-3,
            "step 3 should output r1 upward accel (20 + 9.81 = 29.81): {acc3:?}"
        );
        assert!(
            (acc3[5] - 9.81).abs() < 1e-4,
            "world 1 at rest vertically: {acc3:?}"
        );
        assert!(
            (ang3[5] - 1.5).abs() < 1e-4,
            "world 1 delayed ang_vel wz=1.5: {ang3:?}"
        );

        // Splice with done = [true, false]: world 0 resets to state0, world 1 keeps s3.
        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), &device);
        let spliced = mgr.splice(&done, &state0, s3)?;
        let sp_imu = spliced.readings.imu.as_ref().ok_or("spliced imu")?;
        let sp_acc = floats(sp_imu.lin_acc.clone())?;
        let sp_ang = floats(sp_imu.ang_vel.clone())?;
        let sp_prev_v = floats(spliced.prev_root_vel_world.clone())?;
        assert!((sp_acc[2] - 9.81).abs() < 1e-4);
        assert!((sp_ang[5] - 1.5).abs() < 1e-4);
        assert!((sp_prev_v[2] - 0.0).abs() < 1e-6);

        // Verify queue entries were spliced too: updating once with v_rest keeps world 0 at rest.
        let s4 = mgr.update(&spliced, &q, &v_rest, None, Mode::Eval, key.child(4))?;
        let acc4 = floats(s4.readings.imu.as_ref().ok_or("imu4")?.lin_acc.clone())?;
        assert!((acc4[2] - 9.81).abs() < 1e-4);
        assert!((acc4[5] - 9.81).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn height_scan_sensor_evaluates_exact_terrain_differences() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        // 3x3 heightfield over x in [-2, 2], y in [-2, 2], z(x, y) = 0.5 + 0.25 * x
        let terrain_cfg = GeneratedTerrain {
            nrow: 3,
            ncol: 3,
            size: [2.0, 2.0, 1.0, 0.1],
            pos: [0.0, 0.0, 0.0],
            data: vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            spawns: vec![[0.0, 0.0, 0.5]],
        };
        let sampler = TerrainSampler::from_generated(&terrain_cfg, &device);
        let cfg = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "scan".into(),
                kind: SensorKind::HeightScan {
                    size: [2.0, 2.0],
                    resolution: 1.0,
                    offset: 0.25,
                },
            }],
        };
        let mgr = SensorManager::compile(&cfg, &model, Some(sampler), 0.02, &device)?;
        assert_eq!(mgr.height_scan_dim(), 9);

        // World 0: at (0, 0, 1.5), yaw = 0 -> dx in [-1, 0, 1] -> z_surf in [0.25, 0.50, 0.75]
        //   expected = 1.5 - z_surf - 0.25 = [1.00, 0.75, 0.50] repeated across iy in [-1, 0, 1].
        // World 1: at (0, 0, 1.5), yaw = +pi/2 (q = [cos(pi/4), 0, 0, sin(pi/4)])
        //   wx = -dy, wy = dx -> z_surf depends on iy (-1, 0, 1 => wx = +1, 0, -1 => z = 0.75, 0.50, 0.25)
        //   expected = [0.50, 0.75, 1.00] for each ix.
        let nq = model.qpos();
        let mut q_data = vec![0.0_f32; 2 * nq];
        q_data[2] = 1.5;
        q_data[3] = 1.0;
        let s45 = std::f32::consts::FRAC_1_SQRT_2;
        q_data[nq + 2] = 1.5;
        q_data[nq + 3] = s45;
        q_data[nq + 6] = s45;
        let qpos = Tensor::from_data(TensorData::new(q_data, [2, nq]), &device);
        let qvel = zero_qvel(&model, 2, &device);

        let state = mgr.reset(&qpos, &qvel, Mode::Eval, Key::seed(3))?;
        let scan = floats(state.readings.height_scan.ok_or("missing height_scan")?)?;
        let expected_w0 = [1.0_f32, 1.0, 1.0, 0.75, 0.75, 0.75, 0.50, 0.50, 0.50];
        let expected_w1 = [0.50_f32, 0.75, 1.0, 0.50, 0.75, 1.0, 0.50, 0.75, 1.0];
        for (got, exp) in scan[..9].iter().zip(expected_w0) {
            assert!((got - exp).abs() < 1e-4, "world 0 scan mismatch: {scan:?}");
        }
        for (got, exp) in scan[9..].iter().zip(expected_w1) {
            assert!((got - exp).abs() < 1e-4, "world 1 scan mismatch: {scan:?}");
        }

        // Without terrain, returns root_z - offset everywhere.
        let mgr_flat = SensorManager::compile(&cfg, &model, None, 0.02, &device)?;
        let flat_state = mgr_flat.reset(&qpos, &qvel, Mode::Eval, Key::seed(4))?;
        let flat_scan = floats(flat_state.readings.height_scan.ok_or("missing flat scan")?)?;
        assert!(flat_scan.iter().all(|&v| (v - 1.25).abs() < 1e-5));
        Ok(())
    }

    #[test]
    fn contact_splice_and_torso_imu_train_bias() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;
        let cfg = SensorManagerCfg {
            sensors: vec![
                SensorTermCfg {
                    name: "contact_feet".into(),
                    kind: SensorKind::Contact {
                        bodies: ContactBodyFilter::Feet,
                        force_threshold: 1.0,
                        track_air_time: true,
                    },
                },
                SensorTermCfg {
                    name: "torso_imu".into(),
                    kind: SensorKind::Imu {
                        body_name: Some("torso_link".into()),
                        lin_acc_noise: 0.2,
                        ang_vel_noise: 0.05,
                        lin_acc_bias: 0.1,
                        ang_vel_bias: 0.02,
                        delay_steps: 0,
                    },
                },
            ],
        };
        let mgr = SensorManager::compile(&cfg, &model, None, dt, &device)?;
        let n = 2usize;
        let b = mgr.contact_dim();
        let q_air = standing_qpos(&model, n, 0.30, &device);
        let v_zero = zero_qvel(&model, n, &device);

        let key = Key::seed(99);
        let reset_state = mgr.reset(&q_air, &v_zero, Mode::Train, key)?;
        let lin_bias = floats(reset_state.imu_lin_bias.clone())?;
        let ang_bias = floats(reset_state.imu_ang_bias.clone())?;
        assert!(lin_bias.iter().all(|&x| x.abs() <= 0.1 + 1e-6));
        assert!(ang_bias.iter().all(|&x| x.abs() <= 0.02 + 1e-6));
        assert_ne!(lin_bias[..3], lin_bias[3..]);

        let stepped = mgr.update(
            &reset_state,
            &q_air,
            &v_zero,
            None,
            Mode::Train,
            key.child(1),
        )?;
        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), &device);
        let spliced = mgr.splice(&done, &reset_state, stepped)?;
        let sp_c = spliced.readings.contact.as_ref().ok_or("missing contact")?;
        let sp_air = floats(sp_c.air_time.clone())?;
        // World 0 reset -> air_time == 0; World 1 kept -> air_time == dt.
        assert!(sp_air[..b].iter().all(|&t| t == 0.0));
        assert!(sp_air[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5));

        let sp_imu = spliced.readings.imu.as_ref().ok_or("missing imu")?;
        let sp_acc = floats(sp_imu.lin_acc.clone())?;
        let sp_ang = floats(sp_imu.ang_vel.clone())?;
        // Bounded around [0, 0, 9.81] and [0, 0, 0] within bias + noise.
        assert!((sp_acc[2] - 9.81).abs() <= 0.1 + 1e-5);
        assert!((sp_acc[5] - 9.81).abs() <= 0.3 + 1e-5);
        assert!(sp_ang.iter().all(|&w| w.abs() <= 0.07 + 1e-5));
        Ok(())
    }
}
