//! Unified physics-only sensor manager (`SensorManager`) driven by
//! [`crate::sensors::SensorManagerCfg`].
//!
//! Implements:
//! - **ContactSensor**: per-foot/body normal force magnitudes, binary contact masks,
//!   continuous `air_time`, and `contact_time` (consuming real engine contact forces when
//!   available, with a differentiable kinematic clearance fallback for CPU tests).
//! - **ImuSensor**: virtual body-frame linear acceleration, angular velocity, and
//!   projected gravity with per-episode bias, noise, and step delay.
//! - **HeightScanSensor**: body-heading-aligned terrain elevation grid via [`TerrainSampler`].

use crate::assets::Model;
use crate::envs::Mode;
use crate::managers::observation_manager::TerrainSampler;
use crate::scene::RigidObjectCfg;
use crate::sensors::ray_caster::{detach_keep_device, match_device, quat_mul_arr};
use crate::sensors::{
    CameraConvention, CameraDataType, CameraOffsetCfg, ContactBodyFilter, OffsetCfg,
    PinholeCameraPatternCfg, RayCaster, RayCasterCamera, RayCasterCameraData, RayCasterData,
    RayPatternCfg, SensorKind, SensorManagerCfg, build_scene_render_context,
};
use crate::terrains::GeneratedTerrain;
use crate::utils::geometry::{
    ChainStep, Kinematics, cat, conjugate, cross, gravity, multiply, part, rotate, unit_root, yaw,
};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation::relu};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};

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
    pub contacts: BTreeMap<String, ContactReading>,
    pub imus: BTreeMap<String, ImuReading>,
    pub height_scans: BTreeMap<String, Tensor<2>>,
    pub ray_casters: BTreeMap<String, RayCasterData>,
    pub ray_caster_cameras: BTreeMap<String, RayCasterCameraData>,
}

impl SensorReadings {
    /// Returns a copy with all tensors detached from any active autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            contacts: self
                .contacts
                .iter()
                .map(|(name, c)| {
                    (
                        name.clone(),
                        ContactReading {
                            forces: detach_tensor(&c.forces),
                            in_contact: detach_tensor(&c.in_contact),
                            air_time: detach_tensor(&c.air_time),
                            contact_time: detach_tensor(&c.contact_time),
                        },
                    )
                })
                .collect(),
            imus: self
                .imus
                .iter()
                .map(|(name, imu)| {
                    (
                        name.clone(),
                        ImuReading {
                            lin_acc: detach_tensor(&imu.lin_acc),
                            ang_vel: detach_tensor(&imu.ang_vel),
                            projected_gravity: detach_tensor(&imu.projected_gravity),
                        },
                    )
                })
                .collect(),
            height_scans: self
                .height_scans
                .iter()
                .map(|(name, hs)| (name.clone(), detach_tensor(hs)))
                .collect(),
            ray_casters: self
                .ray_casters
                .iter()
                .map(|(name, rc)| (name.clone(), rc.detached()))
                .collect(),
            ray_caster_cameras: self
                .ray_caster_cameras
                .iter()
                .map(|(name, cam)| (name.clone(), cam.detached()))
                .collect(),
        }
    }

    /// Splices `reset` readings into `self` where `mask` is `true`.
    #[must_use]
    pub fn splice(self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let mask_2d = mask.clone().unsqueeze_dim::<2>(1);
        let contacts = self
            .contacts
            .into_iter()
            .map(|(name, c)| {
                let spliced = match reset.contacts.get(&name) {
                    Some(r) => ContactReading {
                        forces: splice_tensor(&mask_2d, &r.forces, c.forces),
                        in_contact: splice_tensor(&mask_2d, &r.in_contact, c.in_contact),
                        air_time: splice_tensor(&mask_2d, &r.air_time, c.air_time),
                        contact_time: splice_tensor(&mask_2d, &r.contact_time, c.contact_time),
                    },
                    None => c,
                };
                (name, spliced)
            })
            .collect();
        let imus = self
            .imus
            .into_iter()
            .map(|(name, c)| {
                let spliced = match reset.imus.get(&name) {
                    Some(r) => splice_imu(&mask_2d, r, c),
                    None => c,
                };
                (name, spliced)
            })
            .collect();
        let height_scans = self
            .height_scans
            .into_iter()
            .map(|(name, c)| {
                let spliced = match reset.height_scans.get(&name) {
                    Some(r) => splice_tensor(&mask_2d, r, c),
                    None => c,
                };
                (name, spliced)
            })
            .collect();
        let ray_casters = self
            .ray_casters
            .into_iter()
            .map(|(name, c)| {
                let spliced = match reset.ray_casters.get(&name) {
                    Some(r) => c.splice(mask, r),
                    None => c,
                };
                (name, spliced)
            })
            .collect();
        let ray_caster_cameras = self
            .ray_caster_cameras
            .into_iter()
            .map(|(name, c)| {
                let spliced = match reset.ray_caster_cameras.get(&name) {
                    Some(r) => c.splice(mask, r),
                    None => c,
                };
                (name, spliced)
            })
            .collect();
        Self {
            contacts,
            imus,
            height_scans,
            ray_casters,
            ray_caster_cameras,
        }
    }

    #[must_use]
    pub fn merge_subset(self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        let contacts = self
            .contacts
            .into_iter()
            .map(|(name, c)| {
                let merged = match sub.contacts.get(&name) {
                    Some(r) => ContactReading {
                        forces: merge_subset_2d(c.forces, &r.forces, gather_idx),
                        in_contact: merge_subset_2d(c.in_contact, &r.in_contact, gather_idx),
                        air_time: merge_subset_2d(c.air_time, &r.air_time, gather_idx),
                        contact_time: merge_subset_2d(c.contact_time, &r.contact_time, gather_idx),
                    },
                    None => c,
                };
                (name, merged)
            })
            .collect();
        let imus = self
            .imus
            .into_iter()
            .map(|(name, c)| {
                let merged = match sub.imus.get(&name) {
                    Some(r) => merge_subset_imu(c, r, gather_idx),
                    None => c,
                };
                (name, merged)
            })
            .collect();
        let height_scans = self
            .height_scans
            .into_iter()
            .map(|(name, c)| {
                let merged = match sub.height_scans.get(&name) {
                    Some(r) => merge_subset_2d(c, r, gather_idx),
                    None => c,
                };
                (name, merged)
            })
            .collect();
        let ray_casters = self
            .ray_casters
            .into_iter()
            .map(|(name, c)| {
                let merged = match sub.ray_casters.get(&name) {
                    Some(r) => c.merge_subset(r, gather_idx),
                    None => c,
                };
                (name, merged)
            })
            .collect();
        let ray_caster_cameras = self
            .ray_caster_cameras
            .into_iter()
            .map(|(name, c)| {
                let merged = match sub.ray_caster_cameras.get(&name) {
                    Some(r) => c.merge_subset(r, gather_idx),
                    None => c,
                };
                (name, merged)
            })
            .collect();
        Self {
            contacts,
            imus,
            height_scans,
            ray_casters,
            ray_caster_cameras,
        }
    }

    /// Looks up a named contact reading, or falls back to `"contact_feet"` / the first entry.
    #[must_use]
    pub fn contact(&self, name: Option<&str>) -> Option<&ContactReading> {
        lookup_or_default(&self.contacts, name, "contact_feet")
    }

    /// Looks up a named IMU reading, or falls back to `"imu"` / the first entry.
    #[must_use]
    pub fn imu(&self, name: Option<&str>) -> Option<&ImuReading> {
        lookup_or_default(&self.imus, name, "imu")
    }

    /// Looks up a named height-scan reading, or falls back to `"height_scan"` / the first entry.
    #[must_use]
    pub fn height_scan(&self, name: Option<&str>) -> Option<&Tensor<2>> {
        lookup_or_default(&self.height_scans, name, "height_scan")
    }

    #[must_use]
    pub fn ray_caster(&self, name: Option<&str>) -> Option<&RayCasterData> {
        lookup_or_default(&self.ray_casters, name, "ray_caster")
    }

    #[must_use]
    pub fn ray_caster_camera(&self, name: Option<&str>) -> Option<&RayCasterCameraData> {
        lookup_or_default(&self.ray_caster_cameras, name, "ray_caster_camera")
    }
}

/// Stateful per-world sensor buffers (contact timers, IMU previous velocity, biases, delay queues).
#[derive(Clone)]
pub struct SensorState {
    pub readings: SensorReadings,
    pub prev_root_vel_world: Tensor<2>,
    pub imu_lin_biases: BTreeMap<String, Tensor<2>>,
    pub imu_ang_biases: BTreeMap<String, Tensor<2>>,
    pub imu_delay_queues: BTreeMap<String, Vec<ImuReading>>,
    imu_prev_vels: BTreeMap<String, Tensor<2>>,
    pub ray_caster_drifts: BTreeMap<String, Tensor<2>>,
    pub ray_caster_camera_drifts: BTreeMap<String, Tensor<2>>,
    pub ray_caster_camera_rot_offsets: BTreeMap<String, Tensor<2>>,
    pub ray_caster_camera_delay_queues: BTreeMap<String, Vec<RayCasterCameraData>>,
    pub ray_caster_steps: BTreeMap<String, u64>,
    pub ray_caster_camera_steps: BTreeMap<String, u64>,
}

impl SensorState {
    /// Per-IMU world-frame linear velocities `[N, 3]` from the previous step.
    #[must_use]
    pub fn imu_prev_vels(&self) -> &BTreeMap<String, Tensor<2>> {
        &self.imu_prev_vels
    }

    /// Returns a copy with all tensors detached from any active autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            readings: self.readings.detached(),
            prev_root_vel_world: detach_tensor(&self.prev_root_vel_world),
            imu_lin_biases: self
                .imu_lin_biases
                .iter()
                .map(|(k, v)| (k.clone(), detach_tensor(v)))
                .collect(),
            imu_ang_biases: self
                .imu_ang_biases
                .iter()
                .map(|(k, v)| (k.clone(), detach_tensor(v)))
                .collect(),
            imu_delay_queues: self
                .imu_delay_queues
                .iter()
                .map(|(k, q)| {
                    (
                        k.clone(),
                        q.iter()
                            .map(|imu| ImuReading {
                                lin_acc: detach_tensor(&imu.lin_acc),
                                ang_vel: detach_tensor(&imu.ang_vel),
                                projected_gravity: detach_tensor(&imu.projected_gravity),
                            })
                            .collect(),
                    )
                })
                .collect(),
            imu_prev_vels: self
                .imu_prev_vels
                .iter()
                .map(|(k, v)| (k.clone(), detach_tensor(v)))
                .collect(),
            ray_caster_drifts: self
                .ray_caster_drifts
                .iter()
                .map(|(k, v)| (k.clone(), detach_keep_device(v)))
                .collect(),
            ray_caster_camera_drifts: self
                .ray_caster_camera_drifts
                .iter()
                .map(|(k, v)| (k.clone(), detach_keep_device(v)))
                .collect(),
            ray_caster_camera_rot_offsets: self
                .ray_caster_camera_rot_offsets
                .iter()
                .map(|(k, v)| (k.clone(), detach_keep_device(v)))
                .collect(),
            ray_caster_camera_delay_queues: self
                .ray_caster_camera_delay_queues
                .iter()
                .map(|(k, q)| {
                    (
                        k.clone(),
                        q.iter().map(RayCasterCameraData::detached).collect(),
                    )
                })
                .collect(),
            ray_caster_steps: self.ray_caster_steps.clone(),
            ray_caster_camera_steps: self.ray_caster_camera_steps.clone(),
        }
    }
}

struct ContactTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
    engine_body_idx: usize,
    max_qpos_idx: usize,
}

impl ContactTarget {
    fn for_link(model: &Model, link_idx: usize, device: &Device) -> Self {
        Self {
            chain: Kinematics::chain(model, link_idx, device),
            mid: Tensor::zeros([1, 3], device),
            radius: 0.0,
            engine_body_idx: link_idx + 1,
            max_qpos_idx: max_chain_qpos_idx(model, link_idx),
        }
    }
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

/// Precompiled body-heading-aligned terrain height-scan grid shared by
/// [`SensorManager`] and [`crate::managers::ObsManager`].
#[derive(Clone)]
pub(crate) struct HeightScanGrid {
    dx: Tensor<2>,
    dy: Tensor<2>,
    offset: f64,
    dim: usize,
}

impl HeightScanGrid {
    pub(crate) fn compile(size: [f32; 2], resolution: f32, offset: f32, device: &Device) -> Self {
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
        Self {
            dx: Tensor::from_data(TensorData::new(dxs, [1, dim]), device),
            dy: Tensor::from_data(TensorData::new(dys, [1, dim]), device),
            offset: f64::from(offset),
            dim,
        }
    }

    #[must_use]
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn eval(&self, qpos: &Tensor<2>, terrain: Option<&TerrainSampler>) -> Tensor<2> {
        let root_z = part(qpos, 2, 1);
        match terrain {
            Some(t) => {
                let q_root = unit_root(qpos);
                let qy = yaw(&q_root);
                let w = part(&qy, 0, 1);
                let qz = part(&qy, 3, 1);
                let cos_yaw = w.clone().square() - qz.clone().square();
                let sin_yaw = w * qz * 2.0;
                let px = part(qpos, 0, 1);
                let py = part(qpos, 1, 1);
                let wx = px + cos_yaw.clone() * self.dx.clone() - sin_yaw.clone() * self.dy.clone();
                let wy = py + sin_yaw * self.dx.clone() + cos_yaw * self.dy.clone();
                let z_surf = t.sample_xy(wx, wy);
                root_z.repeat_dim(1, self.dim) - z_surf - self.offset
            }
            None => root_z.repeat_dim(1, self.dim) - self.offset,
        }
    }
}

#[derive(Clone)]
enum RayMount {
    World,
    Link {
        chain: Arc<Vec<ChainStep>>,
        max_qpos_idx: usize,
    },
}

#[derive(Clone)]
struct CompiledRayCaster {
    sensor: RayCaster,
    mount: RayMount,
    bodyexclude: Option<Tensor<1, Int>>,
    drift_range: [f32; 2],
    update_period_steps: u64,
}

#[derive(Clone)]
struct CompiledRayCasterCamera {
    sensor: RayCasterCamera,
    mount: RayMount,
    bodyexclude: Option<Tensor<1, Int>>,
    drift_range: [f32; 2],
    rot_noise_deg: [f32; 3],
    has_rot_noise: bool,
    delay_steps: usize,
    update_period_steps: u64,
}

/// Compiled physics sensor suite for arbitrary robots.
#[derive(Clone)]
pub struct SensorManager {
    cfg: SensorManagerCfg,
    contacts: BTreeMap<String, Arc<CompiledContact>>,
    imus: BTreeMap<String, CompiledImu>,
    height_scans: BTreeMap<String, HeightScanGrid>,
    ray_casters: BTreeMap<String, CompiledRayCaster>,
    ray_caster_cameras: BTreeMap<String, CompiledRayCasterCamera>,
    terrain: Option<TerrainSampler>,
    control_dt: f64,
    device: Device,
}

impl SensorManager {
    /// Compiles a [`SensorManagerCfg`] against a robot [`Model`] and optional [`TerrainSampler`]
    /// assuming the default `"robot"` articulation.
    pub fn compile(
        cfg: &SensorManagerCfg,
        model: &Model,
        terrain: Option<TerrainSampler>,
        control_dt: f64,
        device: &Device,
    ) -> Result<Self> {
        Self::compile_for_entity(cfg, model, terrain, control_dt, "robot", device)
    }

    /// Compiles a [`SensorManagerCfg`] against a robot [`Model`] for `active_entity_name`
    /// and an optional [`TerrainSampler`].
    pub fn compile_for_entity(
        cfg: &SensorManagerCfg,
        model: &Model,
        terrain: Option<TerrainSampler>,
        control_dt: f64,
        active_entity_name: &str,
        device: &Device,
    ) -> Result<Self> {
        Self::compile_for_entity_with_scene(
            cfg,
            model,
            terrain,
            None,
            &[],
            control_dt,
            active_entity_name,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile_for_entity_with_scene(
        cfg: &SensorManagerCfg,
        model: &Model,
        terrain: Option<TerrainSampler>,
        generated_terrain: Option<&GeneratedTerrain>,
        rigid_objects: &[RigidObjectCfg],
        control_dt: f64,
        active_entity_name: &str,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        if !control_dt.is_finite() || control_dt <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "sensors.control_dt",
                reason: format!("control_dt must be finite and > 0, got {control_dt}"),
            });
        }

        let mut contacts: BTreeMap<String, Arc<CompiledContact>> = BTreeMap::new();
        let mut imus: BTreeMap<String, CompiledImu> = BTreeMap::new();
        let mut height_scans: BTreeMap<String, HeightScanGrid> = BTreeMap::new();
        let mut ray_casters: BTreeMap<String, CompiledRayCaster> = BTreeMap::new();
        let mut ray_caster_cameras: BTreeMap<String, CompiledRayCasterCamera> = BTreeMap::new();

        let needs_rc = cfg.sensors.iter().any(|s| {
            matches!(
                s.kind,
                SensorKind::RayCaster(_) | SensorKind::RayCasterCamera(_)
            )
        });
        let shared_rc = if needs_rc {
            Some(Arc::new(build_scene_render_context(
                generated_terrain,
                rigid_objects,
                &[],
                device,
            )?))
        } else {
            None
        };

        for entry in &cfg.sensors {
            match &entry.kind {
                SensorKind::Contact {
                    bodies,
                    force_threshold,
                    track_air_time,
                } => {
                    let targets = resolve_contact_targets(
                        &entry.name,
                        bodies,
                        model,
                        active_entity_name,
                        device,
                    )?;
                    if targets.is_empty() {
                        return Err(Error::InvalidConfig {
                            field: "sensors.contact.bodies",
                            reason: format!(
                                "contact sensor `{}` matched no bodies in `{}`",
                                entry.name, model.id
                            ),
                        });
                    }
                    let indices: Vec<i32> = targets
                        .iter()
                        .map(|t| i32::try_from(t.engine_body_idx).map_err(Error::from))
                        .collect::<Result<_>>()?;
                    let max_body_idx = targets.iter().map(|t| t.engine_body_idx).max().unwrap_or(0);
                    let max_qpos_idx = targets.iter().map(|t| t.max_qpos_idx).max().unwrap_or(6);
                    let body_indices =
                        Tensor::from_data(TensorData::new(indices, [targets.len()]), device);
                    contacts.insert(
                        entry.name.clone(),
                        Arc::new(CompiledContact {
                            targets,
                            body_indices,
                            max_body_idx,
                            max_qpos_idx,
                            force_threshold: f64::from(*force_threshold),
                            track_air_time: *track_air_time,
                        }),
                    );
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
                            .ok_or_else(|| Error::InvalidConfig {
                                field: "sensors.imu.body_name",
                                reason: format!(
                                    "IMU sensor `{}` body `{name}` not found in `{}`",
                                    entry.name, model.id
                                ),
                            })?,
                    };
                    let (chain, max_qpos_idx, max_qvel_idx) =
                        build_imu_chain(model, body_idx, device);
                    imus.insert(
                        entry.name.clone(),
                        CompiledImu {
                            chain,
                            max_qpos_idx,
                            max_qvel_idx,
                            lin_acc_noise: *lin_acc_noise,
                            ang_vel_noise: *ang_vel_noise,
                            lin_acc_bias: *lin_acc_bias,
                            ang_vel_bias: *ang_vel_bias,
                            delay_steps: *delay_steps as usize,
                        },
                    );
                }
                SensorKind::HeightScan {
                    size,
                    resolution,
                    offset,
                } => {
                    let compiled = HeightScanGrid::compile(*size, *resolution, *offset, device);
                    height_scans.insert(entry.name.clone(), compiled);
                }
                SensorKind::RayCaster(rc_cfg) => {
                    let rc = shared_rc.as_ref().ok_or_else(|| {
                        Error::Invalid("missing scene render context for ray_caster".into())
                    })?;
                    let mut resolved = rc_cfg.clone();
                    let mount_link = if let Some(cam_name) = &rc_cfg.camera_name {
                        let mc = model.camera(cam_name).ok_or_else(|| Error::InvalidConfig {
                            field: "sensors.ray_caster.camera_name",
                            reason: format!(
                                "ray_caster `{}` camera `{cam_name}` not found in `{}`",
                                entry.name, model.id
                            ),
                        })?;
                        if resolved.offset == OffsetCfg::default() {
                            let raw_rot = [
                                mc.camera.quat[0] as f32,
                                mc.camera.quat[1] as f32,
                                mc.camera.quat[2] as f32,
                                mc.camera.quat[3] as f32,
                            ];
                            let rot = if matches!(resolved.pattern, RayPatternCfg::PinholeCamera(_))
                            {
                                raw_rot
                            } else {
                                quat_mul_arr(raw_rot, [0.5, -0.5, 0.5, 0.5])
                            };
                            resolved.offset = OffsetCfg {
                                pos: [
                                    mc.camera.pos[0] as f32,
                                    mc.camera.pos[1] as f32,
                                    mc.camera.pos[2] as f32,
                                ],
                                rot,
                            };
                        }
                        if let Some(bname) = &rc_cfg.body_name {
                            Some(resolve_sensor_body(
                                model,
                                bname,
                                &entry.name,
                                "sensors.ray_caster.body_name",
                            )?)
                        } else {
                            mc.link
                        }
                    } else if let Some(bname) = &rc_cfg.body_name {
                        Some(resolve_sensor_body(
                            model,
                            bname,
                            &entry.name,
                            "sensors.ray_caster.body_name",
                        )?)
                    } else {
                        Some(0)
                    };
                    let mount = build_ray_mount(model, mount_link, device)?;
                    let update_period_steps = period_steps(resolved.update_period, control_dt);
                    let drift_range = resolved.drift_range;
                    let sensor = RayCaster::new(resolved, Arc::clone(rc), device)?;
                    ray_casters.insert(
                        entry.name.clone(),
                        CompiledRayCaster {
                            sensor,
                            mount,
                            bodyexclude: None,
                            drift_range,
                            update_period_steps,
                        },
                    );
                }
                SensorKind::RayCasterCamera(cam_cfg) => {
                    let rc = shared_rc.as_ref().ok_or_else(|| {
                        Error::Invalid("missing scene render context for ray_caster_camera".into())
                    })?;
                    let mut resolved = cam_cfg.clone();
                    let mount_link = if let Some(cam_name) = &cam_cfg.camera_name {
                        let mc = model.camera(cam_name).ok_or_else(|| Error::InvalidConfig {
                            field: "sensors.ray_caster_camera.camera_name",
                            reason: format!(
                                "ray_caster_camera `{}` camera `{cam_name}` not found in `{}`",
                                entry.name, model.id
                            ),
                        })?;
                        resolved.offset = CameraOffsetCfg {
                            pos: [
                                mc.camera.pos[0] as f32,
                                mc.camera.pos[1] as f32,
                                mc.camera.pos[2] as f32,
                            ],
                            rot: [
                                mc.camera.quat[0] as f32,
                                mc.camera.quat[1] as f32,
                                mc.camera.quat[2] as f32,
                                mc.camera.quat[3] as f32,
                            ],
                            convention: CameraConvention::OpenGl,
                        };
                        resolved.pattern = PinholeCameraPatternCfg::from_model_camera(
                            &mc.camera,
                            cam_cfg.pattern.width,
                            cam_cfg.pattern.height,
                        )?;
                        if let Some(bname) = &cam_cfg.body_name {
                            Some(resolve_sensor_body(
                                model,
                                bname,
                                &entry.name,
                                "sensors.ray_caster_camera.body_name",
                            )?)
                        } else {
                            mc.link
                        }
                    } else if let Some(bname) = &cam_cfg.body_name {
                        Some(resolve_sensor_body(
                            model,
                            bname,
                            &entry.name,
                            "sensors.ray_caster_camera.body_name",
                        )?)
                    } else {
                        Some(0)
                    };
                    let mount = build_ray_mount(model, mount_link, device)?;
                    let update_period_steps = period_steps(resolved.update_period, control_dt);
                    let drift_range = resolved.drift_range;
                    let rot_noise_deg = resolved.rot_noise_deg;
                    let has_rot_noise = rot_noise_deg.iter().any(|&v| v > 0.0);
                    let delay_steps = resolved.delay_steps as usize;
                    let sensor = RayCasterCamera::new(resolved, Arc::clone(rc), device)?;
                    ray_caster_cameras.insert(
                        entry.name.clone(),
                        CompiledRayCasterCamera {
                            sensor,
                            mount,
                            bodyexclude: None,
                            drift_range,
                            rot_noise_deg,
                            has_rot_noise,
                            delay_steps,
                            update_period_steps,
                        },
                    );
                }
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            contacts,
            imus,
            height_scans,
            ray_casters,
            ray_caster_cameras,
            terrain,
            control_dt,
            device: device.clone(),
        })
    }

    fn contact_entry(&self, name: Option<&str>) -> Option<&Arc<CompiledContact>> {
        lookup_or_default(&self.contacts, name, "contact_feet")
    }

    fn imu_entry(&self, name: Option<&str>) -> Option<&CompiledImu> {
        lookup_or_default(&self.imus, name, "imu")
    }

    fn height_scan_entry(&self, name: Option<&str>) -> Option<&HeightScanGrid> {
        lookup_or_default(&self.height_scans, name, "height_scan")
    }

    fn ray_caster_entry(&self, name: Option<&str>) -> Option<&CompiledRayCaster> {
        lookup_or_default(&self.ray_casters, name, "ray_caster")
    }

    fn ray_caster_camera_entry(&self, name: Option<&str>) -> Option<&CompiledRayCasterCamera> {
        lookup_or_default(&self.ray_caster_cameras, name, "ray_caster_camera")
    }

    #[must_use]
    pub fn cfg(&self) -> &SensorManagerCfg {
        &self.cfg
    }

    #[must_use]
    pub fn contact_dim(&self, name: Option<&str>) -> usize {
        self.contact_entry(name).map_or(0, |c| c.targets.len())
    }

    #[must_use]
    pub fn height_scan_dim(&self, name: Option<&str>) -> usize {
        self.height_scan_entry(name).map_or(0, HeightScanGrid::dim)
    }

    #[must_use]
    pub fn has_contact(&self, name: Option<&str>) -> bool {
        self.contact_entry(name).is_some()
    }

    /// True if the resolved contact sensor exists and tracks `air_time` / `contact_time`.
    #[must_use]
    pub fn has_contact_air_time(&self, name: Option<&str>) -> bool {
        self.contact_entry(name).is_some_and(|c| c.track_air_time)
    }

    pub fn contact_names(&self) -> impl Iterator<Item = &str> {
        self.contacts.keys().map(String::as_str)
    }

    #[must_use]
    pub fn has_imu(&self, name: Option<&str>) -> bool {
        self.imu_entry(name).is_some()
    }

    /// True if any compiled IMU sensor uses `delay_steps > 0`.
    #[must_use]
    pub fn has_delayed_imu(&self) -> bool {
        self.imus.values().any(|imu| imu.delay_steps > 0)
    }

    /// Names of all compiled zero-delay IMU sensors.
    pub fn zero_delay_imu_names(&self) -> impl Iterator<Item = &str> {
        self.imus
            .iter()
            .filter(|(_, imu)| imu.delay_steps == 0)
            .map(|(name, _)| name.as_str())
    }

    #[must_use]
    pub fn has_height_scan(&self, name: Option<&str>) -> bool {
        self.height_scan_entry(name).is_some()
    }

    #[must_use]
    pub fn has_ray_caster(&self, name: Option<&str>) -> bool {
        self.ray_caster_entry(name).is_some()
    }

    #[must_use]
    pub fn ray_caster_dim(&self, name: Option<&str>) -> usize {
        self.ray_caster_entry(name)
            .map_or(0, |rc| rc.sensor.num_rays())
    }

    #[must_use]
    pub fn has_ray_caster_camera(&self, name: Option<&str>) -> bool {
        self.ray_caster_camera_entry(name).is_some()
    }

    #[must_use]
    pub fn ray_caster_camera_shape(&self, name: Option<&str>) -> Option<[usize; 2]> {
        self.ray_caster_camera_entry(name)
            .map(|c| c.sensor.image_shape())
    }

    #[must_use]
    pub fn ray_caster_camera_dim(&self, name: Option<&str>) -> usize {
        self.ray_caster_camera_shape(name).map_or(0, |[h, w]| h * w)
    }

    #[must_use]
    pub fn ray_caster_camera_has_depth(
        &self,
        name: Option<&str>,
        use_distance_to_camera: bool,
    ) -> bool {
        self.ray_caster_camera_entry(name).is_some_and(|c| {
            let dts = &c.sensor.cfg().data_types;
            if use_distance_to_camera {
                dts.contains(&CameraDataType::DistanceToCamera)
            } else {
                dts.contains(&CameraDataType::DistanceToImagePlane)
                    || dts.contains(&CameraDataType::DistanceToCamera)
            }
        })
    }

    /// True when at least one differentiable kinematic sensor (`Imu` or `HeightScan`) is compiled.
    #[must_use]
    pub fn has_differentiable_kinematics(&self) -> bool {
        !self.imus.is_empty() || !self.height_scans.is_empty()
    }

    /// Evaluates differentiable world-frame linear velocities `[N, 3]` for all compiled
    /// zero-delay IMU sensors on `(qpos, qvel)`.
    #[must_use]
    pub fn eval_imu_lin_vels(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
    ) -> BTreeMap<String, Tensor<2>> {
        self.imus
            .iter()
            .filter(|(_, imu)| imu.delay_steps == 0)
            .map(|(name, imu)| {
                let (_, vel_world, _) = eval_imu_kinematics(imu, qpos, qvel);
                (name.clone(), vel_world)
            })
            .collect()
    }

    fn eval_imu_static(
        imu: &CompiledImu,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        lin_bias: Tensor<2>,
        ang_bias: Tensor<2>,
    ) -> (ImuReading, Tensor<2>) {
        let (q_imu, vel_world, ang_vel_body) = eval_imu_kinematics(imu, qpos, qvel);
        let projected_gravity = gravity(&q_imu);
        let lin_acc = -projected_gravity.clone() * GRAVITY_MPS2 + lin_bias;
        let ang_vel = ang_vel_body + ang_bias;
        (
            ImuReading {
                lin_acc,
                ang_vel,
                projected_gravity,
            },
            vel_world,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_imu_step(
        &self,
        imu: &CompiledImu,
        imu_idx: usize,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        prev_vel: Tensor<2>,
        lin_bias: Tensor<2>,
        ang_bias: Tensor<2>,
        mode: Mode,
        key: Key,
    ) -> Result<(ImuReading, Tensor<2>)> {
        let [n, _] = qpos.dims();
        let (q_imu, vel_world, ang_vel_body) = eval_imu_kinematics(imu, qpos, qvel);
        let a_world = (vel_world.clone() - prev_vel) / self.control_dt;
        let gravity_up = Tensor::from_data(
            TensorData::new(vec![0.0_f32, 0.0, GRAVITY_MPS2 as f32], [1, 3]),
            &self.device,
        );
        let f_world = a_world + gravity_up;
        let mut lin_acc = rotate(&conjugate(&q_imu), &f_world) + lin_bias;
        let mut ang_vel = ang_vel_body + ang_bias;
        let projected_gravity = gravity(&q_imu);
        if mode == Mode::Train {
            let imu_key = key.child(u32::try_from(imu_idx)?);
            if imu.lin_acc_noise > 0.0 {
                lin_acc = lin_acc
                    + sample_uniform_sym(n, 3, imu.lin_acc_noise, imu_key.child(0), &self.device)?;
            }
            if imu.ang_vel_noise > 0.0 {
                ang_vel = ang_vel
                    + sample_uniform_sym(n, 3, imu.ang_vel_noise, imu_key.child(1), &self.device)?;
            }
        }
        Ok((
            ImuReading {
                lin_acc,
                ang_vel,
                projected_gravity,
            },
            vel_world,
        ))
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

        let mut contacts = BTreeMap::new();
        for (name, contact) in &self.contacts {
            let b = contact.targets.len();
            let clear = self.compute_clearances(contact, qpos);
            let in_contact = clear.lower_equal_elem(INITIAL_CONTACT_CLEARANCE_M).float();
            contacts.insert(
                name.clone(),
                ContactReading {
                    forces: Tensor::zeros([n, b], &self.device),
                    in_contact,
                    air_time: Tensor::zeros([n, b], &self.device),
                    contact_time: Tensor::zeros([n, b], &self.device),
                },
            );
        }

        let prev_root_vel_world = part(qvel, 0, 3);
        let mut imus = BTreeMap::new();
        let mut imu_lin_biases = BTreeMap::new();
        let mut imu_ang_biases = BTreeMap::new();
        let mut imu_delay_queues = BTreeMap::new();
        let mut imu_prev_vels = BTreeMap::new();
        for (imu_idx, (name, imu)) in self.imus.iter().enumerate() {
            let imu_key = key.child(u32::try_from(imu_idx)?);
            let (lin_bias, ang_bias) = if mode == Mode::Train {
                (
                    sample_uniform_sym(n, 3, imu.lin_acc_bias, imu_key.child(0), &self.device)?,
                    sample_uniform_sym(n, 3, imu.ang_vel_bias, imu_key.child(1), &self.device)?,
                )
            } else {
                (
                    Tensor::zeros([n, 3], &self.device),
                    Tensor::zeros([n, 3], &self.device),
                )
            };
            let (reading, vel_world) =
                Self::eval_imu_static(imu, qpos, qvel, lin_bias.clone(), ang_bias.clone());
            let queue_len = imu.delay_steps.max(1);
            let queue = vec![reading.clone(); queue_len];
            imus.insert(name.clone(), reading);
            imu_lin_biases.insert(name.clone(), lin_bias);
            imu_ang_biases.insert(name.clone(), ang_bias);
            imu_delay_queues.insert(name.clone(), queue);
            imu_prev_vels.insert(name.clone(), vel_world);
        }

        let mut height_scans = BTreeMap::new();
        for (name, hs) in &self.height_scans {
            height_scans.insert(name.clone(), hs.eval(qpos, self.terrain.as_ref()));
        }

        let mut ray_casters = BTreeMap::new();
        let mut ray_caster_drifts = BTreeMap::new();
        let mut ray_caster_steps = BTreeMap::new();
        for (idx, (name, rc)) in self.ray_casters.iter().enumerate() {
            let drift_key = key.child(0x5243_0000u32.wrapping_add(u32::try_from(idx)?));
            let drift = sample_drift_xy(n, rc.drift_range, mode, drift_key, &self.device)?;
            let (pos_w, quat_w) = eval_ray_mount(&rc.mount, qpos, &self.device);
            let reading = rc.sensor.cast_with_bodyexclude(
                &pos_w,
                &quat_w,
                None,
                Some(&drift),
                rc.bodyexclude.as_ref(),
            )?;
            ray_casters.insert(name.clone(), reading);
            ray_caster_drifts.insert(name.clone(), drift);
            ray_caster_steps.insert(name.clone(), 0);
        }

        let mut ray_caster_cameras = BTreeMap::new();
        let mut ray_caster_camera_drifts = BTreeMap::new();
        let mut ray_caster_camera_rot_offsets = BTreeMap::new();
        let mut ray_caster_camera_delay_queues = BTreeMap::new();
        let mut ray_caster_camera_steps = BTreeMap::new();
        for (idx, (name, cam)) in self.ray_caster_cameras.iter().enumerate() {
            let cam_key = key.child(0x5244_0000u32.wrapping_add(u32::try_from(idx)?));
            let drift = sample_drift_xy(n, cam.drift_range, mode, cam_key.child(0), &self.device)?;
            let rot_offset =
                sample_rot_offset_quat(n, cam.rot_noise_deg, mode, cam_key.child(1), &self.device)?;
            let noise_key = (mode == Mode::Train).then(|| cam_key.child(2));
            let (pos_w, quat_w) = eval_ray_mount(&cam.mount, qpos, &self.device);
            let reading = cam.sensor.cast_with_bodyexclude(
                &pos_w,
                &quat_w,
                None,
                Some(&drift),
                cam.has_rot_noise.then_some(&rot_offset),
                cam.bodyexclude.as_ref(),
                noise_key,
            )?;
            let queue_len = cam.delay_steps.max(1);
            let queue = vec![reading.clone(); queue_len];
            ray_caster_cameras.insert(name.clone(), reading);
            ray_caster_camera_drifts.insert(name.clone(), drift);
            ray_caster_camera_rot_offsets.insert(name.clone(), rot_offset);
            ray_caster_camera_delay_queues.insert(name.clone(), queue);
            ray_caster_camera_steps.insert(name.clone(), 0);
        }

        Ok(SensorState {
            readings: SensorReadings {
                contacts,
                imus,
                height_scans,
                ray_casters,
                ray_caster_cameras,
            },
            prev_root_vel_world,
            imu_lin_biases,
            imu_ang_biases,
            imu_delay_queues,
            imu_prev_vels,
            ray_caster_drifts,
            ray_caster_camera_drifts,
            ray_caster_camera_rot_offsets,
            ray_caster_camera_delay_queues,
            ray_caster_steps,
            ray_caster_camera_steps,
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
            return Err(Error::ShapeMismatch {
                context: "SensorManager::splice",
                expected: format!("done mask len {sn}"),
                actual: format!("len {dn}"),
            });
        }
        let mask_2d = done.clone().unsqueeze_dim::<2>(1);
        let readings = next.readings.splice(done, &reset.readings);
        let imu_lin_biases =
            splice_tensor_map(&mask_2d, &reset.imu_lin_biases, next.imu_lin_biases);
        let imu_ang_biases =
            splice_tensor_map(&mask_2d, &reset.imu_ang_biases, next.imu_ang_biases);
        let imu_prev_vels = splice_tensor_map(&mask_2d, &reset.imu_prev_vels, next.imu_prev_vels);
        let ray_caster_drifts =
            splice_tensor_map(&mask_2d, &reset.ray_caster_drifts, next.ray_caster_drifts);
        let ray_caster_camera_drifts = splice_tensor_map(
            &mask_2d,
            &reset.ray_caster_camera_drifts,
            next.ray_caster_camera_drifts,
        );
        let ray_caster_camera_rot_offsets = splice_tensor_map(
            &mask_2d,
            &reset.ray_caster_camera_rot_offsets,
            next.ray_caster_camera_rot_offsets,
        );
        let ray_caster_camera_delay_queues = next
            .ray_caster_camera_delay_queues
            .into_iter()
            .map(|(name, c_queue)| {
                let spliced = match reset.ray_caster_camera_delay_queues.get(&name) {
                    Some(r_queue) if r_queue.len() == c_queue.len() => r_queue
                        .iter()
                        .zip(c_queue)
                        .map(|(r, c)| c.splice(done, r))
                        .collect(),
                    _ => c_queue,
                };
                (name, spliced)
            })
            .collect();
        let imu_delay_queues = next
            .imu_delay_queues
            .into_iter()
            .map(|(name, c_queue)| {
                let spliced = match reset.imu_delay_queues.get(&name) {
                    Some(r_queue) if r_queue.len() == c_queue.len() => r_queue
                        .iter()
                        .zip(c_queue)
                        .map(|(r, c)| splice_imu(&mask_2d, r, c))
                        .collect(),
                    _ => c_queue,
                };
                (name, spliced)
            })
            .collect();

        Ok(SensorState {
            readings,
            prev_root_vel_world: splice_tensor(
                &mask_2d,
                &reset.prev_root_vel_world,
                next.prev_root_vel_world,
            ),
            imu_lin_biases,
            imu_ang_biases,
            imu_delay_queues,
            imu_prev_vels,
            ray_caster_drifts,
            ray_caster_camera_drifts,
            ray_caster_camera_rot_offsets,
            ray_caster_camera_delay_queues,
            ray_caster_steps: next.ray_caster_steps,
            ray_caster_camera_steps: next.ray_caster_camera_steps,
        })
    }

    pub fn reset_subset(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        done_vec: &[bool],
        mode: Mode,
        key: Key,
        next: SensorState,
    ) -> Result<SensorState> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        if done_vec.len() != n {
            return Err(Error::ShapeMismatch {
                context: "SensorManager::reset_subset",
                expected: format!("done_vec len {n}"),
                actual: format!("len {}", done_vec.len()),
            });
        }
        let mut done_ids = Vec::new();
        let mut gather_idx = Vec::with_capacity(n);
        for (w, &is_done) in done_vec.iter().enumerate() {
            if is_done {
                let slot = n + done_ids.len();
                done_ids.push(i32::try_from(w)?);
                gather_idx.push(i32::try_from(slot)?);
            } else {
                gather_idx.push(i32::try_from(w)?);
            }
        }
        if done_ids.is_empty() {
            return Ok(next);
        }
        if done_ids.len() == n {
            return self.reset(qpos, qvel, mode, key);
        }
        let k = done_ids.len();
        let idx_k: Tensor<1, Int> = Tensor::from_data(TensorData::new(done_ids, [k]), &self.device);
        let qpos_k = qpos.clone().select(0, idx_k.clone());
        let qvel_k = qvel.clone().select(0, idx_k);
        let sub = self.reset(&qpos_k, &qvel_k, mode, key)?;
        let gather_t: Tensor<1, Int> =
            Tensor::from_data(TensorData::new(gather_idx, [n]), &self.device);
        let readings = next.readings.merge_subset(&sub.readings, &gather_t);
        let imu_lin_biases =
            merge_subset_tensor_map(next.imu_lin_biases, &sub.imu_lin_biases, &gather_t);
        let imu_ang_biases =
            merge_subset_tensor_map(next.imu_ang_biases, &sub.imu_ang_biases, &gather_t);
        let imu_prev_vels =
            merge_subset_tensor_map(next.imu_prev_vels, &sub.imu_prev_vels, &gather_t);
        let ray_caster_drifts =
            merge_subset_tensor_map(next.ray_caster_drifts, &sub.ray_caster_drifts, &gather_t);
        let ray_caster_camera_drifts = merge_subset_tensor_map(
            next.ray_caster_camera_drifts,
            &sub.ray_caster_camera_drifts,
            &gather_t,
        );
        let ray_caster_camera_rot_offsets = merge_subset_tensor_map(
            next.ray_caster_camera_rot_offsets,
            &sub.ray_caster_camera_rot_offsets,
            &gather_t,
        );
        let ray_caster_camera_delay_queues = next
            .ray_caster_camera_delay_queues
            .into_iter()
            .map(|(name, c_queue)| {
                let merged = match sub.ray_caster_camera_delay_queues.get(&name) {
                    Some(r_queue) if r_queue.len() == c_queue.len() => r_queue
                        .iter()
                        .zip(c_queue)
                        .map(|(r, c)| c.merge_subset(r, &gather_t))
                        .collect(),
                    _ => c_queue,
                };
                (name, merged)
            })
            .collect();
        let imu_delay_queues = next
            .imu_delay_queues
            .into_iter()
            .map(|(name, c_queue)| {
                let merged = match sub.imu_delay_queues.get(&name) {
                    Some(r_queue) if r_queue.len() == c_queue.len() => r_queue
                        .iter()
                        .zip(c_queue)
                        .map(|(r, c)| merge_subset_imu(c, r, &gather_t))
                        .collect(),
                    _ => c_queue,
                };
                (name, merged)
            })
            .collect();
        Ok(SensorState {
            readings,
            prev_root_vel_world: merge_subset_2d(
                next.prev_root_vel_world,
                &sub.prev_root_vel_world,
                &gather_t,
            ),
            imu_lin_biases,
            imu_ang_biases,
            imu_delay_queues,
            imu_prev_vels,
            ray_caster_drifts,
            ray_caster_camera_drifts,
            ray_caster_camera_rot_offsets,
            ray_caster_camera_delay_queues,
            ray_caster_steps: next.ray_caster_steps,
            ray_caster_camera_steps: next.ray_caster_camera_steps,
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
            return Err(Error::ShapeMismatch {
                context: "SensorManager::update prev state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {pn}"),
            });
        }
        if let Some(f) = engine_contact_forces {
            let [fn_rows, _] = f.dims();
            if fn_rows != n {
                return Err(Error::ShapeMismatch {
                    context: "SensorManager::update engine_contact_forces",
                    expected: format!("batch size {n}"),
                    actual: format!("batch size {fn_rows}"),
                });
            }
        }

        let mut contacts = BTreeMap::new();
        for (name, contact) in &self.contacts {
            let b = contact.targets.len();
            let forces = match engine_contact_forces {
                Some(f) if f.dims()[1] > contact.max_body_idx => {
                    f.clone().select(1, contact.body_indices.clone())
                }
                _ => self.fallback_contact_forces(contact, qpos),
            };
            let in_contact = forces.clone().greater_elem(contact.force_threshold).float();
            let (air_time, contact_time) = if contact.track_air_time {
                let (prev_air, prev_contact) = match prev.readings.contacts.get(name) {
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
            contacts.insert(
                name.clone(),
                ContactReading {
                    forces,
                    in_contact,
                    air_time,
                    contact_time,
                },
            );
        }

        let prev_root_vel_world = part(qvel, 0, 3);
        let mut imus = BTreeMap::new();
        let mut imu_delay_queues = BTreeMap::new();
        let mut imu_prev_vels = BTreeMap::new();
        for (imu_idx, (name, imu)) in self.imus.iter().enumerate() {
            let prev_vel = prev
                .imu_prev_vels
                .get(name)
                .unwrap_or(&prev.prev_root_vel_world)
                .clone();
            let lin_bias = prev
                .imu_lin_biases
                .get(name)
                .cloned()
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let ang_bias = prev
                .imu_ang_biases
                .get(name)
                .cloned()
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let (current, vel_world) = self.eval_imu_step(
                imu, imu_idx, qpos, qvel, prev_vel, lin_bias, ang_bias, mode, key,
            )?;
            let (output_reading, next_queue) = if imu.delay_steps > 0 {
                let prev_queue: &[ImuReading] =
                    prev.imu_delay_queues.get(name).map_or(&[], Vec::as_slice);
                let delayed = prev_queue
                    .first()
                    .cloned()
                    .unwrap_or_else(|| current.clone());
                let mut queue: Vec<ImuReading> = prev_queue.iter().skip(1).cloned().collect();
                queue.push(current);
                while queue.len() < imu.delay_steps {
                    queue.push(queue.last().cloned().unwrap_or_else(|| delayed.clone()));
                }
                (delayed, queue)
            } else {
                (current.clone(), vec![current])
            };
            imus.insert(name.clone(), output_reading);
            imu_delay_queues.insert(name.clone(), next_queue);
            imu_prev_vels.insert(name.clone(), vel_world);
        }

        let mut height_scans = BTreeMap::new();
        for (name, hs) in &self.height_scans {
            height_scans.insert(name.clone(), hs.eval(qpos, self.terrain.as_ref()));
        }

        let mut ray_casters = BTreeMap::new();
        let mut ray_caster_steps = BTreeMap::new();
        for (name, rc) in &self.ray_casters {
            let next_step = prev
                .ray_caster_steps
                .get(name)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            let should_cast = rc.update_period_steps <= 1
                || next_step.is_multiple_of(rc.update_period_steps)
                || !prev.readings.ray_casters.contains_key(name);
            let reading = if should_cast {
                let drift = prev.ray_caster_drifts.get(name);
                let (pos_w, quat_w) = eval_ray_mount(&rc.mount, qpos, &self.device);
                rc.sensor.cast_with_bodyexclude(
                    &pos_w,
                    &quat_w,
                    None,
                    drift,
                    rc.bodyexclude.as_ref(),
                )?
            } else {
                prev.readings.ray_casters[name].clone()
            };
            ray_casters.insert(name.clone(), reading);
            ray_caster_steps.insert(name.clone(), next_step);
        }

        let mut ray_caster_cameras = BTreeMap::new();
        let mut ray_caster_camera_delay_queues = BTreeMap::new();
        let mut ray_caster_camera_steps = BTreeMap::new();
        for (idx, (name, cam)) in self.ray_caster_cameras.iter().enumerate() {
            let next_step = prev
                .ray_caster_camera_steps
                .get(name)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            let should_cast = cam.update_period_steps <= 1
                || next_step.is_multiple_of(cam.update_period_steps)
                || !prev.readings.ray_caster_cameras.contains_key(name);
            let current = if should_cast {
                let drift = prev.ray_caster_camera_drifts.get(name);
                let rot_offset = cam
                    .has_rot_noise
                    .then(|| prev.ray_caster_camera_rot_offsets.get(name))
                    .flatten();
                let cam_idx = u32::try_from(idx)?;
                let noise_key =
                    (mode == Mode::Train).then(|| key.child(0x5245_0000u32.wrapping_add(cam_idx)));
                let (pos_w, quat_w) = eval_ray_mount(&cam.mount, qpos, &self.device);
                cam.sensor.cast_with_bodyexclude(
                    &pos_w,
                    &quat_w,
                    None,
                    drift,
                    rot_offset,
                    cam.bodyexclude.as_ref(),
                    noise_key,
                )?
            } else {
                prev.ray_caster_camera_delay_queues
                    .get(name)
                    .and_then(|q| q.last())
                    .cloned()
                    .unwrap_or_else(|| prev.readings.ray_caster_cameras[name].clone())
            };
            let (output_reading, next_queue) = if cam.delay_steps > 0 {
                let prev_queue: &[RayCasterCameraData] = prev
                    .ray_caster_camera_delay_queues
                    .get(name)
                    .map_or(&[], Vec::as_slice);
                let delayed = prev_queue
                    .first()
                    .cloned()
                    .unwrap_or_else(|| current.clone());
                let mut queue: Vec<RayCasterCameraData> =
                    prev_queue.iter().skip(1).cloned().collect();
                queue.push(current);
                while queue.len() < cam.delay_steps {
                    queue.push(queue.last().cloned().unwrap_or_else(|| delayed.clone()));
                }
                (delayed, queue)
            } else {
                (current.clone(), vec![current])
            };
            ray_caster_cameras.insert(name.clone(), output_reading);
            ray_caster_camera_delay_queues.insert(name.clone(), next_queue);
            ray_caster_camera_steps.insert(name.clone(), next_step);
        }

        Ok(SensorState {
            readings: SensorReadings {
                contacts,
                imus,
                height_scans,
                ray_casters,
                ray_caster_cameras,
            },
            prev_root_vel_world,
            imu_lin_biases: prev.imu_lin_biases.clone(),
            imu_ang_biases: prev.imu_ang_biases.clone(),
            imu_delay_queues,
            imu_prev_vels,
            ray_caster_drifts: prev.ray_caster_drifts.clone(),
            ray_caster_camera_drifts: prev.ray_caster_camera_drifts.clone(),
            ray_caster_camera_rot_offsets: prev.ray_caster_camera_rot_offsets.clone(),
            ray_caster_camera_delay_queues,
            ray_caster_steps,
            ray_caster_camera_steps,
        })
    }

    /// Refreshes kinematic sensor readings (`Imu`, `HeightScan`) and stored IMU previous
    /// velocities in `state` after an in-place state mutation (e.g., an interval velocity push),
    /// keeping `state` synchronized with `prev_state` and subsequent `obs_vjp` recomputation.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_kinematics_in_place(
        &self,
        state: &mut SensorState,
        prev_state: &SensorState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        qpos_mutated: bool,
        mode: Mode,
        key: Key,
    ) -> Result<()> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        let [pn, _] = prev_state.prev_root_vel_world.dims();
        if pn != n {
            return Err(Error::ShapeMismatch {
                context: "SensorManager::refresh_kinematics_in_place prev_state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {pn}"),
            });
        }
        state.prev_root_vel_world = part(qvel, 0, 3);
        for (imu_idx, (name, imu)) in self.imus.iter().enumerate() {
            let prev_vel = prev_state
                .imu_prev_vels
                .get(name)
                .unwrap_or(&prev_state.prev_root_vel_world)
                .clone();
            let lin_bias = prev_state
                .imu_lin_biases
                .get(name)
                .cloned()
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let ang_bias = prev_state
                .imu_ang_biases
                .get(name)
                .cloned()
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let (current, vel_world) = self.eval_imu_step(
                imu, imu_idx, qpos, qvel, prev_vel, lin_bias, ang_bias, mode, key,
            )?;
            state.imu_prev_vels.insert(name.clone(), vel_world);
            if imu.delay_steps == 0 {
                state.readings.imus.insert(name.clone(), current.clone());
                state.imu_delay_queues.insert(name.clone(), vec![current]);
            } else if let Some(queue) = state.imu_delay_queues.get_mut(name)
                && let Some(last) = queue.last_mut()
            {
                *last = current;
            }
        }
        if qpos_mutated {
            for (name, hs) in &self.height_scans {
                state
                    .readings
                    .height_scans
                    .insert(name.clone(), hs.eval(qpos, self.terrain.as_ref()));
            }
            for (name, rc) in &self.ray_casters {
                let drift = state.ray_caster_drifts.get(name);
                let (pos_w, quat_w) = eval_ray_mount(&rc.mount, qpos, &self.device);
                let reading = rc.sensor.cast_with_bodyexclude(
                    &pos_w,
                    &quat_w,
                    None,
                    drift,
                    rc.bodyexclude.as_ref(),
                )?;
                state.readings.ray_casters.insert(name.clone(), reading);
            }
            for (idx, (name, cam)) in self.ray_caster_cameras.iter().enumerate() {
                let drift = state.ray_caster_camera_drifts.get(name);
                let rot_offset = cam
                    .has_rot_noise
                    .then(|| state.ray_caster_camera_rot_offsets.get(name))
                    .flatten();
                let cam_idx = u32::try_from(idx)?;
                let noise_key =
                    (mode == Mode::Train).then(|| key.child(0x5245_0000u32.wrapping_add(cam_idx)));
                let (pos_w, quat_w) = eval_ray_mount(&cam.mount, qpos, &self.device);
                let current = cam.sensor.cast_with_bodyexclude(
                    &pos_w,
                    &quat_w,
                    None,
                    drift,
                    rot_offset,
                    cam.bodyexclude.as_ref(),
                    noise_key,
                )?;
                if cam.delay_steps == 0 {
                    state
                        .readings
                        .ray_caster_cameras
                        .insert(name.clone(), current.clone());
                    state
                        .ray_caster_camera_delay_queues
                        .insert(name.clone(), vec![current]);
                } else if let Some(queue) = state.ray_caster_camera_delay_queues.get_mut(name)
                    && let Some(last) = queue.last_mut()
                {
                    *last = current;
                }
            }
        }
        Ok(())
    }

    /// Recomputes differentiable kinematic sensor readings (`Imu`, `HeightScan`) directly on
    /// autodiff `(qpos, qvel)` tensors for BPTT backpropagation.
    ///
    /// - Preserves detached contact readings from `base_readings.contacts`.
    /// - Recomputes every compiled `HeightScan` directly on autodiff `qpos`.
    /// - Recomputes every zero-delay `Imu` on autodiff `(qpos, qvel)` using active
    ///   `prev_vels_override` when supplied (or detached previous velocities from `prev_state`),
    ///   detached biases from `prev_state`, and the same noise `key` as the forward step.
    ///   Delayed IMUs (`delay_steps > 0`) keep the queue head from `base_readings`.
    #[allow(clippy::too_many_arguments)]
    pub fn recompute_kinematic_readings(
        &self,
        prev_state: &SensorState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        base_readings: &SensorReadings,
        prev_vels_override: Option<&BTreeMap<String, Tensor<2>>>,
        mode: Mode,
        key: Key,
    ) -> Result<SensorReadings> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        let [pn, _] = prev_state.prev_root_vel_world.dims();
        if pn != n {
            return Err(Error::ShapeMismatch {
                context: "SensorManager::recompute_kinematic_readings prev_state",
                expected: format!("batch size {n}"),
                actual: format!("batch size {pn}"),
            });
        }

        let contacts = base_readings.contacts.clone();
        let mut imus = BTreeMap::new();
        for (imu_idx, (name, imu)) in self.imus.iter().enumerate() {
            if imu.delay_steps > 0 {
                if let Some(delayed) = base_readings.imus.get(name) {
                    imus.insert(name.clone(), delayed.clone());
                }
                continue;
            }
            let prev_vel = match prev_vels_override.and_then(|m| m.get(name)) {
                Some(active) => active.clone(),
                None => detach_tensor(
                    prev_state
                        .imu_prev_vels
                        .get(name)
                        .unwrap_or(&prev_state.prev_root_vel_world),
                ),
            };
            let lin_bias = prev_state
                .imu_lin_biases
                .get(name)
                .map(detach_tensor)
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let ang_bias = prev_state
                .imu_ang_biases
                .get(name)
                .map(detach_tensor)
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let (reading, _) = self.eval_imu_step(
                imu, imu_idx, qpos, qvel, prev_vel, lin_bias, ang_bias, mode, key,
            )?;
            imus.insert(name.clone(), reading);
        }

        let mut height_scans = BTreeMap::new();
        for (name, hs) in &self.height_scans {
            height_scans.insert(name.clone(), hs.eval(qpos, self.terrain.as_ref()));
        }

        Ok(SensorReadings {
            contacts,
            imus,
            height_scans,
            ray_casters: base_readings.ray_casters.clone(),
            ray_caster_cameras: base_readings.ray_caster_cameras.clone(),
        })
    }

    /// Recomputes differentiable kinematic sensor readings (`Imu`, `HeightScan`) at a reset/initial
    /// frame (matching [`Self::reset`] where linear acceleration is zero-diff `-g_body + bias` and
    /// no per-step IMU noise is applied). Delayed IMUs (`delay_steps > 0`) keep `base_readings`
    /// for symmetry with [`Self::recompute_kinematic_readings`].
    pub fn recompute_static_kinematic_readings(
        &self,
        state: &SensorState,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        base_readings: &SensorReadings,
    ) -> Result<SensorReadings> {
        let n = self.validate_kinematics_inputs(qpos, qvel)?;
        let contacts = base_readings.contacts.clone();
        let mut imus = BTreeMap::new();
        for (name, imu) in &self.imus {
            if imu.delay_steps > 0 {
                if let Some(delayed) = base_readings.imus.get(name) {
                    imus.insert(name.clone(), delayed.clone());
                }
                continue;
            }
            let lin_bias = state
                .imu_lin_biases
                .get(name)
                .map(detach_tensor)
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let ang_bias = state
                .imu_ang_biases
                .get(name)
                .map(detach_tensor)
                .unwrap_or_else(|| Tensor::zeros([n, 3], &self.device));
            let (reading, _) = Self::eval_imu_static(imu, qpos, qvel, lin_bias, ang_bias);
            imus.insert(name.clone(), reading);
        }

        let mut height_scans = BTreeMap::new();
        for (name, hs) in &self.height_scans {
            height_scans.insert(name.clone(), hs.eval(qpos, self.terrain.as_ref()));
        }

        Ok(SensorReadings {
            contacts,
            imus,
            height_scans,
            ray_casters: base_readings.ray_casters.clone(),
            ray_caster_cameras: base_readings.ray_caster_cameras.clone(),
        })
    }

    fn validate_kinematics_inputs(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Result<usize> {
        let [n, nq] = qpos.dims();
        let [nv_n, nv] = qvel.dims();
        if n != nv_n {
            return Err(Error::ShapeMismatch {
                context: "SensorManager kinematics batch size",
                expected: format!("qvel rows {n}"),
                actual: format!("qvel rows {nv_n}"),
            });
        }
        if nq < 7 || nv < 6 {
            return Err(Error::ShapeMismatch {
                context: "SensorManager kinematics width",
                expected: "qpos >= 7 and qvel >= 6".into(),
                actual: format!("({nq}, {nv})"),
            });
        }
        for contact in self.contacts.values() {
            if nq <= contact.max_qpos_idx {
                return Err(Error::ShapeMismatch {
                    context: "SensorManager contact qpos width",
                    expected: format!("> {}", contact.max_qpos_idx),
                    actual: format!("{nq}"),
                });
            }
        }
        for imu in self.imus.values() {
            if nq <= imu.max_qpos_idx || nv <= imu.max_qvel_idx {
                return Err(Error::ShapeMismatch {
                    context: "SensorManager IMU kinematics width",
                    expected: format!(
                        "qpos > {} and qvel > {}",
                        imu.max_qpos_idx, imu.max_qvel_idx
                    ),
                    actual: format!("({nq}, {nv})"),
                });
            }
        }
        for rc in self.ray_casters.values() {
            if let RayMount::Link { max_qpos_idx, .. } = &rc.mount
                && nq <= *max_qpos_idx
            {
                return Err(Error::ShapeMismatch {
                    context: "SensorManager ray_caster qpos width",
                    expected: format!("> {max_qpos_idx}"),
                    actual: format!("{nq}"),
                });
            }
        }
        for cam in self.ray_caster_cameras.values() {
            if let RayMount::Link { max_qpos_idx, .. } = &cam.mount
                && nq <= *max_qpos_idx
            {
                return Err(Error::ShapeMismatch {
                    context: "SensorManager ray_caster_camera qpos width",
                    expected: format!("> {max_qpos_idx}"),
                    actual: format!("{nq}"),
                });
            }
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
}

fn lookup_or_default<'a, T>(
    map: &'a BTreeMap<String, T>,
    name: Option<&str>,
    default_key: &str,
) -> Option<&'a T> {
    match name {
        Some(n) => map.get(n),
        None => map.get(default_key).or_else(|| map.values().next()),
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
    active_entity_name: &str,
    device: &Device,
) -> Result<Vec<ContactTarget>> {
    match filter {
        ContactBodyFilter::Feet => model
            .feet()
            .iter()
            .map(|foot| {
                if foot.body >= model.links.len() {
                    return Err(Error::IndexOutOfRange {
                        context: "contact sensor foot body",
                        index: foot.body,
                        len: model.links.len(),
                    });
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
        ContactBodyFilter::NonFeet => {
            let foot_bodies: BTreeSet<usize> = model.feet().iter().map(|f| f.body).collect();
            let targets: Vec<ContactTarget> = (0..model.links.len())
                .filter(|link_idx| !foot_bodies.contains(link_idx))
                .map(|link_idx| ContactTarget::for_link(model, link_idx, device))
                .collect();
            if targets.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` (NonFeet) matched no bodies in `{}`",
                        model.id
                    ),
                });
            }
            Ok(targets)
        }
        ContactBodyFilter::AllBodies => Ok((0..model.links.len())
            .map(|link_idx| ContactTarget::for_link(model, link_idx, device))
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
                .map(|(link_idx, _)| ContactTarget::for_link(model, link_idx, device))
                .collect();
            if targets.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` matched no bodies in `{}`",
                        model.id
                    ),
                });
            }
            Ok(targets)
        }
        ContactBodyFilter::Entity(entity_cfg) => {
            let body_ids = entity_cfg.resolve_bodies_for_entity(model, active_entity_name)?;
            if body_ids.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "contact sensor `{sensor_name}` entity `{}` matched no bodies in `{}`",
                        entity_cfg.name, model.id
                    ),
                });
            }
            body_ids
                .into_iter()
                .map(|body_idx| {
                    if body_idx >= model.links.len() {
                        return Err(Error::IndexOutOfRange {
                            context: "contact sensor entity body",
                            index: body_idx,
                            len: model.links.len(),
                        });
                    }
                    Ok(ContactTarget::for_link(model, body_idx, device))
                })
                .collect()
        }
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

fn resolve_sensor_body(
    model: &Model,
    body_name: &str,
    sensor_name: &str,
    field: &'static str,
) -> Result<usize> {
    model
        .links
        .iter()
        .position(|l| l.name.eq_ignore_ascii_case(body_name))
        .ok_or_else(|| Error::InvalidConfig {
            field,
            reason: format!(
                "sensor `{sensor_name}` body `{body_name}` not found in `{}`",
                model.id
            ),
        })
}

fn build_ray_mount(model: &Model, link: Option<usize>, device: &Device) -> Result<RayMount> {
    let base_dev = device.clone().without_autodiff();
    match link {
        None => Ok(RayMount::World),
        Some(idx) => {
            if idx >= model.links.len() {
                return Err(Error::IndexOutOfRange {
                    context: "ray sensor link",
                    index: idx,
                    len: model.links.len(),
                });
            }
            Ok(RayMount::Link {
                chain: Arc::new(Kinematics::chain(model, idx, &base_dev)),
                max_qpos_idx: max_chain_qpos_idx(model, idx),
            })
        }
    }
}

fn eval_ray_mount(mount: &RayMount, qpos: &Tensor<2>, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let [n, _] = qpos.dims();
    let base_dev = device.clone().without_autodiff();
    match mount {
        RayMount::World => {
            let pos = Tensor::zeros([n, 3], device);
            let quat = Tensor::from_data(
                TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
                device,
            )
            .repeat_dim(0, n);
            (pos, quat)
        }
        RayMount::Link { chain, .. } => {
            let q_inner = match_device(qpos.clone().inner(), &base_dev);
            let (pos, quat) = Kinematics::eval_chain(&q_inner, chain);
            (match_device(pos, device), match_device(quat, device))
        }
    }
}

fn period_steps(update_period: f32, control_dt: f64) -> u64 {
    if update_period <= 0.0 {
        1
    } else {
        ((f64::from(update_period) / control_dt).round() as u64).max(1)
    }
}

fn sample_drift_xy(
    n: usize,
    drift_range: [f32; 2],
    mode: Mode,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 || mode != Mode::Train || (drift_range[0] == 0.0 && drift_range[1] == 0.0) {
        return Ok(Tensor::zeros([n, 3], device));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(2)?;
    let xy = u * f64::from(drift_range[1] - drift_range[0]) + f64::from(drift_range[0]);
    let z = Tensor::zeros([n, 1], device);
    Ok(cat(vec![xy, z]))
}

fn sample_rot_offset_quat(
    n: usize,
    rot_noise_deg: [f32; 3],
    mode: Mode,
    key: Key,
    device: &Device,
) -> Result<Tensor<2>> {
    if n == 0 {
        return Ok(Tensor::zeros([0, 4], device));
    }
    if mode != Mode::Train || rot_noise_deg.iter().all(|&v| v == 0.0) {
        return Ok(Tensor::from_data(
            TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
            device,
        )
        .repeat_dim(0, n));
    }
    let keys = Keys::root(key, device).split(n)?;
    let u = keys.uniform(3)? * 2.0 - 1.0;
    let rad = Tensor::from_data(
        TensorData::new(rot_noise_deg.map(f32::to_radians).to_vec(), [1, 3]),
        &u.device(),
    );
    let half = u * rad * 0.5;
    let (hr, hp, hy) = (part(&half, 0, 1), part(&half, 1, 1), part(&half, 2, 1));
    let (cr, sr) = (hr.clone().cos(), hr.sin());
    let (cp, sp) = (hp.clone().cos(), hp.sin());
    let (cy, sy) = (hy.clone().cos(), hy.sin());
    let w = cy.clone() * cp.clone() * cr.clone() + sy.clone() * sp.clone() * sr.clone();
    let x = cy.clone() * cp.clone() * sr.clone() - sy.clone() * sp.clone() * cr.clone();
    let y = cy.clone() * sp.clone() * cr.clone() + sy.clone() * cp.clone() * sr.clone();
    let z = sy * cp * cr - cy * sp * sr;
    Ok(match_device(cat(vec![w, x, y, z]), device))
}

fn detach_tensor<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    t.clone().inner().autodiff()
}

fn merge_subset_2d(cur: Tensor<2>, sub: &Tensor<2>, gather_idx: &Tensor<1, Int>) -> Tensor<2> {
    Tensor::cat(vec![cur, sub.clone()], 0).select(0, gather_idx.clone())
}

fn merge_subset_imu(cur: ImuReading, sub: &ImuReading, gather_idx: &Tensor<1, Int>) -> ImuReading {
    ImuReading {
        lin_acc: merge_subset_2d(cur.lin_acc, &sub.lin_acc, gather_idx),
        ang_vel: merge_subset_2d(cur.ang_vel, &sub.ang_vel, gather_idx),
        projected_gravity: merge_subset_2d(
            cur.projected_gravity,
            &sub.projected_gravity,
            gather_idx,
        ),
    }
}

fn merge_subset_tensor_map(
    cur: BTreeMap<String, Tensor<2>>,
    sub: &BTreeMap<String, Tensor<2>>,
    gather_idx: &Tensor<1, Int>,
) -> BTreeMap<String, Tensor<2>> {
    cur.into_iter()
        .map(|(name, c)| {
            let merged = match sub.get(&name) {
                Some(r) => merge_subset_2d(c, r, gather_idx),
                None => c,
            };
            (name, merged)
        })
        .collect()
}

fn splice_tensor(mask_2d: &Tensor<2, Bool>, reset: &Tensor<2>, next: Tensor<2>) -> Tensor<2> {
    let dims = next.dims();
    next.mask_where(mask_2d.clone().expand(dims), reset.clone())
}

fn splice_tensor_map(
    mask_2d: &Tensor<2, Bool>,
    reset: &BTreeMap<String, Tensor<2>>,
    next: BTreeMap<String, Tensor<2>>,
) -> BTreeMap<String, Tensor<2>> {
    next.into_iter()
        .map(|(name, c)| {
            let spliced = match reset.get(&name) {
                Some(r) => splice_tensor(mask_2d, r, c),
                None => c,
            };
            (name, spliced)
        })
        .collect()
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
    use crate::sensors::SensorTermCfg;
    use crate::terrains::GeneratedTerrain;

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
        let b = mgr.contact_dim(None);
        assert_eq!(b, 6);

        // World 0: standing on ground (z_offset = 0.0); World 1: lifted 0.30m in air.
        let mut q_data = floats(standing_qpos(&model, n, 0.0, &device))?;
        let nq = model.qpos();
        q_data[nq + 2] += 0.30;
        let q_mixed = Tensor::from_data(TensorData::new(q_data, [n, nq]), &device);
        let v_zero = zero_qvel(&model, n, &device);

        let key = Key::seed(7);
        let state0 = mgr.reset(&q_mixed, &v_zero, Mode::Eval, key)?;
        let c0 = state0.readings.contact(None).ok_or("missing contact")?;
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
        let c2 = state2.readings.contact(None).ok_or("missing contact")?;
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
        let c3 = state3.readings.contact(None).ok_or("missing contact")?;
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
        let c4 = state4.readings.contact(None).ok_or("missing contact")?;
        let forces4 = floats(c4.forces.clone())?;
        let in_c4 = floats(c4.in_contact.clone())?;
        assert_eq!(&forces4[..6], &[123.0, 123.0, 123.0, 0.0, 0.0, 0.0]);
        assert_eq!(&forces4[6..], &[0.0, 0.0, 0.0, 88.0, 88.0, 88.0]);
        assert_eq!(&in_c4[..6], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(&in_c4[6..], &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);

        // Splicing world 0 resets its air_time to 0 while preserving world 1's air_time.
        let q_air = standing_qpos(&model, n, 0.30, &device);
        let air_reset = mgr.reset(&q_air, &v_zero, Mode::Eval, key.child(5))?;
        let air_step = mgr.update(&air_reset, &q_air, &v_zero, None, Mode::Eval, key.child(6))?;
        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), &device);
        let spliced = mgr.splice(&done, &air_reset, air_step)?;
        let sp_air = floats(
            spliced
                .readings
                .contact(None)
                .ok_or("missing contact")?
                .air_time
                .clone(),
        )?;
        assert!(sp_air[..b].iter().all(|&t| t == 0.0));
        assert!(sp_air[b..].iter().all(|&t| (t - dt as f32).abs() < 1e-5));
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
        let imu0 = state0.readings.imu(None).ok_or("missing imu")?;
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
        let acc1 = floats(s1.readings.imu(None).ok_or("imu1")?.lin_acc.clone())?;
        assert!(
            (acc1[2] - 9.81).abs() < 1e-4,
            "step 1 should still output delayed r0: {acc1:?}"
        );

        let s2 = mgr.update(&s1, &q, &v_up, None, Mode::Eval, key.child(2))?;
        let acc2 = floats(s2.readings.imu(None).ok_or("imu2")?.lin_acc.clone())?;
        assert!(
            (acc2[2] - 9.81).abs() < 1e-4,
            "step 2 should still output delayed r0: {acc2:?}"
        );

        let s3 = mgr.update(&s2, &q, &v_up, None, Mode::Eval, key.child(3))?;
        let imu3 = s3.readings.imu(None).ok_or("imu3")?;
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
        let sp_imu = spliced.readings.imu(None).ok_or("spliced imu")?;
        let sp_acc = floats(sp_imu.lin_acc.clone())?;
        let sp_ang = floats(sp_imu.ang_vel.clone())?;
        let sp_prev_v = floats(spliced.prev_root_vel_world.clone())?;
        assert!((sp_acc[2] - 9.81).abs() < 1e-4);
        assert!((sp_ang[5] - 1.5).abs() < 1e-4);
        assert!((sp_prev_v[2] - 0.0).abs() < 1e-6);

        // Verify queue entries were spliced too: updating once with v_rest keeps world 0 at rest.
        let s4 = mgr.update(&spliced, &q, &v_rest, None, Mode::Eval, key.child(4))?;
        let acc4 = floats(s4.readings.imu(None).ok_or("imu4")?.lin_acc.clone())?;
        assert!((acc4[2] - 9.81).abs() < 1e-4);
        assert!((acc4[5] - 9.81).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn height_scan_sensor_evaluates_exact_terrain_differences() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        use crate::terrains::TerrainGeometry;
        // 3x3 heightfield over x in [-2, 2], y in [-2, 2], z(x, y) = 0.5 + 0.25 * x
        let terrain_cfg = GeneratedTerrain {
            geometry: TerrainGeometry::HeightField {
                nrow: 3,
                ncol: 3,
                size: [2.0, 2.0, 1.0, 0.1],
                pos: [0.0, 0.0, 0.0],
                data: vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            },
            spawns: vec![[0.0, 0.0, 0.5]],
        };
        let sampler = TerrainSampler::from_generated(&terrain_cfg, &device)?;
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
        assert_eq!(mgr.height_scan_dim(None), 9);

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
        let scan = floats(
            state
                .readings
                .height_scan(None)
                .ok_or("missing height_scan")?
                .clone(),
        )?;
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
        let flat_scan = floats(
            flat_state
                .readings
                .height_scan(None)
                .ok_or("missing flat scan")?
                .clone(),
        )?;
        assert!(flat_scan.iter().all(|&v| (v - 1.25).abs() < 1e-5));
        Ok(())
    }

    #[test]
    fn named_multi_contact_sensors_coexist_without_overwrite_and_reject_duplicates() -> TestResult {
        let device = Device::flex();
        let model = Model::new()?;
        let dt = 0.02;

        // Duplicate sensor name must be rejected with Error::DuplicateName.
        let dup_cfg = SensorManagerCfg {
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
                    name: "contact_feet".into(),
                    kind: SensorKind::Contact {
                        bodies: ContactBodyFilter::NonFeet,
                        force_threshold: 1.0,
                        track_air_time: false,
                    },
                },
            ],
        };
        assert!(matches!(
            SensorManager::compile(&dup_cfg, &model, None, dt, &device),
            Err(Error::DuplicateName {
                kind: "sensor",
                ref name,
            }) if name == "contact_feet"
        ));

        // Coexisting "contact_feet" (Feet) + "contact_illegal" (NonFeet) must stay independent.
        let cfg = SensorManagerCfg::standard_locomotion().with_illegal_contact(1.0);
        let mgr = SensorManager::compile(&cfg, &model, None, dt, &device)?;
        assert!(mgr.has_contact(Some("contact_feet")));
        assert!(mgr.has_contact(Some("contact_illegal")));
        assert!(!mgr.has_contact(Some("nonexistent")));

        let feet_dim = mgr.contact_dim(Some("contact_feet"));
        let illegal_dim = mgr.contact_dim(Some("contact_illegal"));
        assert_eq!(feet_dim, model.feet().len());
        let unique_foot_bodies: BTreeSet<usize> = model.feet().iter().map(|f| f.body).collect();
        assert_eq!(illegal_dim, model.links.len() - unique_foot_bodies.len());
        assert_eq!(mgr.contact_dim(None), feet_dim);
        let names: Vec<&str> = mgr.contact_names().collect();
        assert_eq!(names, vec!["contact_feet", "contact_illegal"]);

        // Inject engine force on left foot (engine body 7) in world 0 and pelvis (engine body 1) in world 1.
        let n = 2usize;
        let q = standing_qpos(&model, n, 0.0, &device);
        let v = zero_qvel(&model, n, &device);
        let state0 = mgr.reset(&q, &v, Mode::Eval, Key::seed(1))?;
        let nb = model.links.len() + 1;
        let mut eng = vec![0.0_f32; n * nb];
        eng[7] = 500.0; // world 0: foot body only -> contact_feet sees 500, contact_illegal sees 0
        eng[nb + 1] = 3000.0; // world 1: pelvis (non-foot) only -> contact_illegal sees 3000, contact_feet sees 0
        let eng_tensor = Tensor::from_data(TensorData::new(eng, [n, nb]), &device);
        let state1 = mgr.update(&state0, &q, &v, Some(&eng_tensor), Mode::Eval, Key::seed(2))?;

        let feet_forces = floats(
            state1
                .readings
                .contact(Some("contact_feet"))
                .ok_or("missing contact_feet")?
                .forces
                .clone(),
        )?;
        let illegal_forces = floats(
            state1
                .readings
                .contact(Some("contact_illegal"))
                .ok_or("missing contact_illegal")?
                .forces
                .clone(),
        )?;

        // World 0: feet see 500, illegal sees 0.
        assert!(
            feet_forces[..feet_dim]
                .iter()
                .any(|&f| (f - 500.0).abs() < 1e-4)
        );
        assert!(illegal_forces[..illegal_dim].iter().all(|&f| f == 0.0));
        // World 1: feet see 0, illegal sees 3000 (on pelvis = index 0 of NonFeet).
        assert!(feet_forces[feet_dim..].iter().all(|&f| f == 0.0));
        assert!((illegal_forces[illegal_dim] - 3000.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn contact_entity_filter_and_recompute_kinematic_readings_differentiate() -> TestResult {
        use crate::scene::SceneEntityCfg;
        use crate::terrains::TerrainGeometry;

        let device = Device::flex();
        let model = Model::new()?;
        let terrain_cfg = GeneratedTerrain {
            geometry: TerrainGeometry::HeightField {
                nrow: 3,
                ncol: 3,
                size: [2.0, 2.0, 1.0, 0.1],
                pos: [0.0, 0.0, 0.0],
                data: vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            },
            spawns: vec![[0.0, 0.0, 0.5]],
        };
        let sampler = TerrainSampler::from_generated(&terrain_cfg, &device)?;
        let cfg = SensorManagerCfg {
            sensors: vec![
                SensorTermCfg {
                    name: "entity_contact".into(),
                    kind: SensorKind::Contact {
                        bodies: ContactBodyFilter::Entity(
                            SceneEntityCfg::bodies(["torso_link", "pelvis"]).preserve_order(true),
                        ),
                        force_threshold: 1.0,
                        track_air_time: false,
                    },
                },
                SensorTermCfg {
                    name: "torso_imu".into(),
                    kind: SensorKind::Imu {
                        body_name: Some("torso_link".into()),
                        lin_acc_noise: 0.0,
                        ang_vel_noise: 0.0,
                        lin_acc_bias: 0.0,
                        ang_vel_bias: 0.0,
                        delay_steps: 0,
                    },
                },
                SensorTermCfg {
                    name: "scan".into(),
                    kind: SensorKind::HeightScan {
                        size: [1.0, 1.0],
                        resolution: 0.5,
                        offset: 0.2,
                    },
                },
            ],
        };
        let mgr = SensorManager::compile(&cfg, &model, Some(sampler), 0.02, &device)?;
        assert_eq!(mgr.contact_dim(Some("entity_contact")), 2);
        assert!(mgr.has_imu(Some("torso_imu")));
        assert!(!mgr.has_imu(Some("missing_imu")));
        assert!(mgr.has_height_scan(Some("scan")));
        assert!(!mgr.has_height_scan(Some("missing_scan")));
        assert!(mgr.has_differentiable_kinematics());

        let q0 = standing_qpos(&model, 1, 0.5, &device);
        let v0 = zero_qvel(&model, 1, &device);
        let st0 = mgr.reset(&q0, &v0, Mode::Eval, Key::seed(1))?;
        let st1 = mgr.update(&st0, &q0, &v0, None, Mode::Eval, Key::seed(2))?;

        let q_leaf = q0.inner().autodiff().require_grad();
        let v_leaf = v0.inner().autodiff().require_grad();
        let diff_readings = mgr.recompute_kinematic_readings(
            &st0,
            &q_leaf,
            &v_leaf,
            &st1.readings,
            None,
            Mode::Eval,
            Key::seed(2),
        )?;
        let imu = diff_readings.imu(Some("torso_imu")).ok_or("missing imu")?;
        let scan = diff_readings
            .height_scan(Some("scan"))
            .ok_or("missing scan")?;
        let loss =
            imu.ang_vel.clone().sum() + imu.projected_gravity.clone().sum() + scan.clone().sum();
        let grads = loss.backward();
        let gq = floats(q_leaf.grad(&grads).ok_or("missing qpos grad")?)?;
        let gv = floats(v_leaf.grad(&grads).ok_or("missing qvel grad")?)?;
        // HeightScan depends on x (slope) and z (root height), IMU ang_vel depends on qvel[3..6].
        assert!(
            gq[0].abs() > 1e-3,
            "expected non-zero d(scan)/dx, got {}",
            gq[0]
        );
        assert!(
            gq[2].abs() > 1e-3,
            "expected non-zero d(scan)/dz, got {}",
            gq[2]
        );
        assert!(
            gv[3].abs() > 1e-3,
            "expected non-zero d(imu_ang)/dwx, got {}",
            gv[3]
        );
        Ok(())
    }
}
