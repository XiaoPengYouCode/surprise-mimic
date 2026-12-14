//! Composable, differentiable observation manager (`ObsManager`) driven by
//! `nabla_env::ObsGroupCfg`.
//!
//! Each configured [`ObsTerm`] is compiled once against a robot [`Model`] into
//! precomputed joint selection masks and exact feature widths so rollout and
//! BPTT backward passes pay zero per-step metadata or dispatch overhead.

use crate::geometry::{cat, conjugate, gravity, part, rotate, unit_root, yaw};
use crate::sensor_manager::SensorReadings;
use crate::{Error, Mode, Model, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use nabla_env::{GeneratedTerrain, JointMask, ObsGroupCfg, ObsGroupSpec, ObsTerm};
use nabla_random::{Key, Keys};

/// On-device differentiable heightfield sampler (`[N, P]` world `(x, y)` -> `[N, P]` surface Z).
#[derive(Clone)]
pub struct TerrainSampler {
    flat_z: Tensor<1>,
    nrow: usize,
    ncol: usize,
    rx: f64,
    ry: f64,
    inv_dx: f64,
    inv_dy: f64,
}

impl TerrainSampler {
    pub fn from_generated(terrain: &GeneratedTerrain, device: &Device) -> Self {
        let min_z = terrain.pos[2];
        let elev_z = terrain.size[2];
        let world_z: Vec<f32> = terrain
            .data
            .iter()
            .map(|&v| (min_z + f64::from(v) * elev_z) as f32)
            .collect();
        let rx = terrain.size[0].max(1e-12);
        let ry = terrain.size[1].max(1e-12);
        let inv_dx = ((terrain.ncol.saturating_sub(1)) as f64) / (2.0 * rx);
        let inv_dy = ((terrain.nrow.saturating_sub(1)) as f64) / (2.0 * ry);
        let len = world_z.len();
        Self {
            flat_z: Tensor::from_data(TensorData::new(world_z, [len]), device),
            nrow: terrain.nrow,
            ncol: terrain.ncol,
            rx,
            ry,
            inv_dx,
            inv_dy,
        }
    }

    /// Samples world surface Z at batched `(x, y)` coordinates of shape `[N, P]` on-device.
    pub fn sample_xy(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let [n, p] = x.dims();
        let m = n * p;
        let max_c = (self.ncol.saturating_sub(1)) as f64 - 1e-4;
        let max_r = (self.nrow.saturating_sub(1)) as f64 - 1e-4;
        let fx =
            ((x.reshape([m]).clamp(-self.rx, self.rx) + self.rx) * self.inv_dx).clamp(0.0, max_c);
        let fy =
            ((y.reshape([m]).clamp(-self.ry, self.ry) + self.ry) * self.inv_dy).clamp(0.0, max_r);
        let c = fx
            .clone()
            .int()
            .clamp(0, i64::try_from(self.ncol.saturating_sub(2)).unwrap_or(0));
        let r = fy
            .clone()
            .int()
            .clamp(0, i64::try_from(self.nrow.saturating_sub(2)).unwrap_or(0));
        let u = fx - c.clone().float();
        let v = fy - r.clone().float();
        let ncol_i = i64::try_from(self.ncol).unwrap_or(1);
        let idx00 = r * ncol_i + c;
        let z00 = self.flat_z.clone().select(0, idx00.clone());
        let z10 = self.flat_z.clone().select(0, idx00.clone() + 1);
        let z01 = self.flat_z.clone().select(0, idx00.clone() + ncol_i);
        let z11 = self.flat_z.clone().select(0, idx00 + (ncol_i + 1));
        let hx0 = z00.clone() + u.clone() * (z10 - z00);
        let hx1 = z01.clone() + u * (z11 - z01);
        (hx0.clone() + v * (hx1 - hx0)).reshape([n, p])
    }

    /// Samples world surface Z directly underneath each robot root `[N, 1]`.
    pub fn root_ground_z(&self, qpos: &Tensor<2>) -> Tensor<2> {
        self.sample_xy(part(qpos, 0, 1), part(qpos, 1, 1))
    }
}

/// Batched environment signals consumed by [`ObsManager::eval_frame`].
pub struct ObsContext<'a> {
    pub qpos: &'a Tensor<2>,
    pub qvel: &'a Tensor<2>,
    pub previous: &'a Tensor<2>,
    pub commands: &'a Tensor<2>,
    pub jump_cmd: Option<&'a Tensor<2>>,
    pub friction: &'a Tensor<1>,
    pub com: &'a Tensor<2>,
    pub bias: &'a Tensor<2>,
    pub terrain: Option<&'a TerrainSampler>,
    pub sensors: Option<&'a SensorReadings>,
}

#[derive(Clone)]
pub(crate) enum JointSelection {
    All(usize),
    Subset {
        indices: Box<Tensor<1, Int>>,
        count: usize,
    },
    Empty,
}

impl JointSelection {
    pub(crate) fn compile(mask: JointMask, model: &Model, device: &Device) -> Result<Self> {
        let nj = model.joints();
        let selected: Vec<i32> = match mask {
            JointMask::All => return Ok(Self::All(nj)),
            JointMask::PositionOnly => model
                .velocity_joints
                .iter()
                .enumerate()
                .filter_map(|(i, &is_vel)| (!is_vel).then_some(i))
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::VelocityOnly => model
                .velocity_joints
                .iter()
                .enumerate()
                .filter_map(|(i, &is_vel)| is_vel.then_some(i))
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::ActuatedAll => model
                .actuated_joint_indices
                .iter()
                .copied()
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::ActuatedPositionOnly => model
                .actuated_joint_indices
                .iter()
                .copied()
                .filter(|&i| !model.velocity_joints[i])
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            _ => {
                return Err(Error::Invalid(format!(
                    "unsupported JointMask variant: {mask:?}"
                )));
            }
        };
        if selected.is_empty() {
            Ok(Self::Empty)
        } else if selected.len() == nj {
            Ok(Self::All(nj))
        } else {
            let count = selected.len();
            let indices = Box::new(Tensor::from_data(
                TensorData::new(selected, [count]),
                device,
            ));
            Ok(Self::Subset { indices, count })
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Subset { count, .. } => *count,
            Self::Empty => 0,
        }
    }

    pub(crate) fn apply(&self, values: &Tensor<2>) -> Option<Tensor<2>> {
        match self {
            Self::All(_) => Some(values.clone()),
            Self::Subset { indices, .. } => Some(values.clone().select(1, (**indices).clone())),
            Self::Empty => None,
        }
    }
}

#[derive(Clone)]
enum CompiledKind {
    ProjectedGravity,
    BaseAngVel {
        scale: f64,
    },
    BaseLinVel {
        scale: f64,
    },
    JointPosRel {
        sel: JointSelection,
    },
    JointPosSinCos {
        sel: JointSelection,
    },
    JointVel {
        scale: f64,
        sel: JointSelection,
    },
    LastAction,
    VelocityCommand2D,
    JumpCommand,
    RootHeight,
    DomainContext,
    HeightScan {
        dx: Box<Tensor<2>>,
        dy: Box<Tensor<2>>,
        offset: f64,
    },
    ContactForces {
        scale: f64,
    },
    ContactMask,
    FeetAirTime,
    ImuLinAcc {
        scale: f64,
    },
    ImuAngVel {
        scale: f64,
    },
    ImuProjectedGravity,
    SensorHeightScan,
}

#[derive(Clone)]
struct CompiledTerm {
    kind: CompiledKind,
    dim: usize,
    noise: f64,
    scale: f64,
    clip: Option<[f64; 2]>,
}

fn checked_sensor_tensor(
    tensor: Option<&Tensor<2>>,
    term_name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Tensor<2>> {
    let t = tensor.ok_or_else(|| {
        Error::Invalid(format!(
            "ObsTerm::{term_name} requires corresponding sensor reading in ObsContext.sensors"
        ))
    })?;
    let [rows, cols] = t.dims();
    if rows != expected_rows || cols != expected_cols {
        return Err(Error::Invalid(format!(
            "ObsTerm::{term_name} expected sensor tensor shape [{expected_rows}, {expected_cols}], got [{rows}, {cols}]"
        )));
    }
    Ok(t.clone())
}

/// Fixed-length ring buffer of observation frames `[N, frame_dim]` ordered oldest-to-newest.
#[derive(Clone)]
pub struct ObsHistory {
    frames: Vec<Tensor<2>>,
}

impl ObsHistory {
    /// Initializes a history buffer by filling all `history_len` slots with `initial_frame`.
    pub fn reset(initial_frame: Tensor<2>, history_len: usize) -> Result<Self> {
        if history_len == 0 {
            return Err(Error::Invalid("ObsHistory history_len must be >= 1".into()));
        }
        Ok(Self {
            frames: vec![initial_frame; history_len],
        })
    }

    /// Shifts out the oldest frame (index 0) and appends `frame` at the newest slot,
    /// preserving the Burn autodiff graph through `frame` and retained frames.
    #[must_use]
    pub fn push(&self, frame: Tensor<2>) -> Self {
        let mut frames: Vec<Tensor<2>> = self.frames.iter().skip(1).cloned().collect();
        frames.push(frame);
        Self { frames }
    }

    /// Splices every history slot per world using `done` (`true` selects `reset`, `false` keeps `self`).
    #[must_use]
    pub fn splice(&self, done: &Tensor<1, Bool>, reset: &ObsHistory) -> Self {
        let mask_2d = done.clone().unsqueeze_dim::<2>(1);
        let frames = self
            .frames
            .iter()
            .zip(reset.frames.iter())
            .map(|(cur, rst)| {
                cur.clone()
                    .mask_where(mask_2d.clone().expand(cur.dims()), rst.clone())
            })
            .collect();
        Self { frames }
    }

    /// Concatenates all stacked frames along feature dim 1 into `[N, history_len * frame_dim]`.
    #[must_use]
    pub fn flatten(&self) -> Tensor<2> {
        if self.frames.len() == 1 {
            self.frames[0].clone()
        } else {
            cat(self.frames.clone())
        }
    }

    #[must_use]
    pub fn history_len(&self) -> usize {
        self.frames.len()
    }

    #[must_use]
    pub fn frames(&self) -> &[Tensor<2>] {
        &self.frames
    }
}

/// Compiled, differentiable observation group evaluator.
#[derive(Clone)]
pub struct ObsManager {
    name: String,
    history_len: usize,
    enable_corruption: bool,
    joints: usize,
    offset: Tensor<2>,
    terms: Vec<CompiledTerm>,
    frame_dim: usize,
}

impl ObsManager {
    /// Compiles an [`ObsGroupCfg`] against a robot [`Model`] on `device`.
    pub fn compile(
        group: &ObsGroupCfg,
        model: &Model,
        global_corruption: bool,
        device: &Device,
    ) -> Result<Self> {
        Self::compile_with_sensors(
            group,
            model,
            model.feet().len().max(1),
            0,
            global_corruption,
            device,
        )
    }

    /// Compiles an [`ObsGroupCfg`] against a robot [`Model`] and explicit sensor dimensions on `device`.
    pub fn compile_with_sensors(
        group: &ObsGroupCfg,
        model: &Model,
        contact_dim: usize,
        height_scan_dim: usize,
        global_corruption: bool,
        device: &Device,
    ) -> Result<Self> {
        if group.history_len == 0 {
            return Err(Error::Invalid(format!(
                "observation group `{}` history_len must be >= 1",
                group.name
            )));
        }
        let joints = model.joints();
        let num_actions = model.num_actions();
        let offset = Tensor::from_data(
            TensorData::new(
                model.offset.iter().map(|&v| v as f32).collect(),
                [1, joints],
            ),
            device,
        );
        let mut terms = Vec::with_capacity(group.terms.len());
        let mut frame_dim = 0usize;
        for entry in &group.terms {
            if !entry.noise.is_finite() || entry.noise < 0.0 {
                return Err(Error::Invalid(format!(
                    "observation term `{}` noise must be finite and >= 0, got {}",
                    entry.name, entry.noise
                )));
            }
            if !entry.scale.is_finite() {
                return Err(Error::Invalid(format!(
                    "observation term `{}` scale must be finite, got {}",
                    entry.name, entry.scale
                )));
            }
            if let Some([lo, hi]) = entry.clip
                && (!lo.is_finite() || !hi.is_finite() || lo > hi)
            {
                return Err(Error::Invalid(format!(
                    "observation term `{}` has invalid clip [{lo}, {hi}]",
                    entry.name
                )));
            }
            let (kind, dim) = match entry.term {
                ObsTerm::ProjectedGravity => (CompiledKind::ProjectedGravity, 3),
                ObsTerm::BaseAngVel { scale } => (
                    CompiledKind::BaseAngVel {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::BaseLinVel { scale } => (
                    CompiledKind::BaseLinVel {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::JointPosRel { mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len();
                    (CompiledKind::JointPosRel { sel }, d)
                }
                ObsTerm::JointPosSinCos { mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len() * 2;
                    (CompiledKind::JointPosSinCos { sel }, d)
                }
                ObsTerm::JointVel { scale, mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len();
                    (
                        CompiledKind::JointVel {
                            scale: f64::from(scale),
                            sel,
                        },
                        d,
                    )
                }
                ObsTerm::LastAction => (CompiledKind::LastAction, num_actions),
                ObsTerm::VelocityCommand2D => (CompiledKind::VelocityCommand2D, 3),
                ObsTerm::JumpCommand => (CompiledKind::JumpCommand, 4),
                ObsTerm::RootHeight => (CompiledKind::RootHeight, 1),
                ObsTerm::DomainContext => (CompiledKind::DomainContext, 4 + joints),
                ObsTerm::HeightScan {
                    size,
                    resolution,
                    offset,
                } => {
                    let nx = ((size[0] / resolution).round() as usize).max(1) + 1;
                    let ny = ((size[1] / resolution).round() as usize).max(1) + 1;
                    let mut dxs = Vec::with_capacity(nx * ny);
                    let mut dys = Vec::with_capacity(nx * ny);
                    for ix in 0..nx {
                        let x = -0.5 * size[0] + (ix as f32) * size[0] / ((nx - 1).max(1) as f32);
                        for iy in 0..ny {
                            let y =
                                -0.5 * size[1] + (iy as f32) * size[1] / ((ny - 1).max(1) as f32);
                            dxs.push(x);
                            dys.push(y);
                        }
                    }
                    let count = nx * ny;
                    let dx = Box::new(Tensor::from_data(TensorData::new(dxs, [1, count]), device));
                    let dy = Box::new(Tensor::from_data(TensorData::new(dys, [1, count]), device));
                    (
                        CompiledKind::HeightScan {
                            dx,
                            dy,
                            offset: f64::from(offset),
                        },
                        count,
                    )
                }
                ObsTerm::ContactForces { scale } => {
                    if contact_dim == 0 {
                        return Err(Error::Invalid(format!(
                            "observation term `{}` requires contact_dim >= 1",
                            entry.name
                        )));
                    }
                    (
                        CompiledKind::ContactForces {
                            scale: f64::from(scale),
                        },
                        contact_dim,
                    )
                }
                ObsTerm::ContactMask => {
                    if contact_dim == 0 {
                        return Err(Error::Invalid(format!(
                            "observation term `{}` requires contact_dim >= 1",
                            entry.name
                        )));
                    }
                    (CompiledKind::ContactMask, contact_dim)
                }
                ObsTerm::FeetAirTime => {
                    if contact_dim == 0 {
                        return Err(Error::Invalid(format!(
                            "observation term `{}` requires contact_dim >= 1",
                            entry.name
                        )));
                    }
                    (CompiledKind::FeetAirTime, contact_dim)
                }
                ObsTerm::ImuLinAcc { scale } => (
                    CompiledKind::ImuLinAcc {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::ImuAngVel { scale } => (
                    CompiledKind::ImuAngVel {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::ImuProjectedGravity => (CompiledKind::ImuProjectedGravity, 3),
                ObsTerm::SensorHeightScan => {
                    if height_scan_dim == 0 {
                        return Err(Error::Invalid(format!(
                            "observation term `{}` requires height_scan_dim >= 1",
                            entry.name
                        )));
                    }
                    (CompiledKind::SensorHeightScan, height_scan_dim)
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported ObsTerm `{}`: {other:?}",
                        entry.name
                    )));
                }
            };
            frame_dim += dim;
            terms.push(CompiledTerm {
                kind,
                dim,
                noise: f64::from(entry.noise),
                scale: f64::from(entry.scale),
                clip: entry.clip.map(|[lo, hi]| [f64::from(lo), f64::from(hi)]),
            });
        }
        if frame_dim == 0 {
            return Err(Error::Invalid(format!(
                "observation group `{}` resolved to 0 features for robot `{}`",
                group.name, model.id
            )));
        }
        Ok(Self {
            name: group.name.clone(),
            history_len: group.history_len,
            enable_corruption: global_corruption && group.enable_corruption,
            joints,
            offset,
            terms,
            frame_dim,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn frame_dim(&self) -> usize {
        self.frame_dim
    }

    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history_len
    }

    #[must_use]
    pub fn total_dim(&self) -> usize {
        self.frame_dim * self.history_len
    }

    #[must_use]
    pub fn spec(&self) -> ObsGroupSpec {
        ObsGroupSpec {
            name: self.name.clone(),
            dim: self.total_dim(),
            history_len: self.history_len,
        }
    }

    /// Evaluates one frame `[N, frame_dim]` (fully differentiable w.r.t. inputs).
    pub fn eval_frame(
        &self,
        ctx: &ObsContext<'_>,
        mode: Mode,
        key: Option<Key>,
    ) -> Result<Tensor<2>> {
        let [n, _] = ctx.qpos.dims();
        let d = ctx.qpos.device();
        let add_noise = mode == Mode::Train && self.enable_corruption;
        let split_keys = if add_noise {
            key.map(|k| Keys::root(k, &d).split(n)).transpose()?
        } else {
            None
        };
        let q_root = unit_root(ctx.qpos);
        let mut parts = Vec::with_capacity(self.terms.len());
        for (idx, term) in self.terms.iter().enumerate() {
            if term.dim == 0 {
                continue;
            }
            let block = match &term.kind {
                CompiledKind::ProjectedGravity => gravity(&q_root),
                CompiledKind::BaseAngVel { scale } => part(ctx.qvel, 3, 3) * *scale,
                CompiledKind::BaseLinVel { scale } => {
                    rotate(&conjugate(&yaw(&q_root)), &part(ctx.qvel, 0, 3)) * *scale
                }
                CompiledKind::JointPosRel { sel } => {
                    let rel =
                        part(ctx.qpos, 7, self.joints) - self.offset.clone() + ctx.bias.clone();
                    let Some(selected) = sel.apply(&rel) else {
                        continue;
                    };
                    selected
                }
                CompiledKind::JointPosSinCos { sel } => {
                    let q = part(ctx.qpos, 7, self.joints) + ctx.bias.clone();
                    let Some(selected) = sel.apply(&q) else {
                        continue;
                    };
                    cat(vec![selected.clone().sin(), selected.cos()])
                }
                CompiledKind::JointVel { scale, sel } => {
                    let qd = part(ctx.qvel, 6, self.joints) * *scale;
                    let Some(selected) = sel.apply(&qd) else {
                        continue;
                    };
                    selected
                }
                CompiledKind::LastAction => ctx.previous.clone(),
                CompiledKind::VelocityCommand2D => ctx.commands.clone(),
                CompiledKind::JumpCommand => ctx.jump_cmd.cloned().ok_or_else(|| {
                    Error::Invalid("ObsTerm::JumpCommand requires `jump_cmd` in ObsContext".into())
                })?,
                CompiledKind::RootHeight => {
                    let z = part(ctx.qpos, 2, 1);
                    match ctx.terrain {
                        Some(t) => z - t.root_ground_z(ctx.qpos),
                        None => z,
                    }
                }
                CompiledKind::DomainContext => {
                    let fric = ((ctx.friction.clone() - 0.75) / 0.25).unsqueeze_dim::<2>(1);
                    cat(vec![fric, ctx.com.clone() * 20.0, ctx.bias.clone() * 100.0])
                }
                CompiledKind::HeightScan { dx, dy, offset } => {
                    let root_z = part(ctx.qpos, 2, 1);
                    let z_surf = if let Some(t) = ctx.terrain {
                        let qy = yaw(&q_root);
                        let w = part(&qy, 0, 1);
                        let qz = part(&qy, 3, 1);
                        let cos_yaw = w.clone().square() - qz.clone().square();
                        let sin_yaw = w * qz * 2.0;
                        let px = part(ctx.qpos, 0, 1);
                        let py = part(ctx.qpos, 1, 1);
                        let wx = px + cos_yaw.clone() * (**dx).clone()
                            - sin_yaw.clone() * (**dy).clone();
                        let wy = py + sin_yaw * (**dx).clone() + cos_yaw * (**dy).clone();
                        t.sample_xy(wx, wy)
                    } else {
                        Tensor::zeros([n, term.dim], &d)
                    };
                    root_z.repeat_dim(1, term.dim) - z_surf - *offset
                }
                CompiledKind::ContactForces { scale } => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ContactForces requires `sensors` in ObsContext".into(),
                        )
                    })?;
                    let contact = readings.contact.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ContactForces requires `sensors.contact` in ObsContext"
                                .into(),
                        )
                    })?;
                    checked_sensor_tensor(Some(&contact.forces), "ContactForces", n, term.dim)?
                        * *scale
                }
                CompiledKind::ContactMask => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ContactMask requires `sensors` in ObsContext".into(),
                        )
                    })?;
                    let contact = readings.contact.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ContactMask requires `sensors.contact` in ObsContext".into(),
                        )
                    })?;
                    checked_sensor_tensor(Some(&contact.in_contact), "ContactMask", n, term.dim)?
                }
                CompiledKind::FeetAirTime => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::FeetAirTime requires `sensors` in ObsContext".into(),
                        )
                    })?;
                    let contact = readings.contact.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::FeetAirTime requires `sensors.contact` in ObsContext".into(),
                        )
                    })?;
                    checked_sensor_tensor(Some(&contact.air_time), "FeetAirTime", n, term.dim)?
                }
                CompiledKind::ImuLinAcc { scale } => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid("ObsTerm::ImuLinAcc requires `sensors` in ObsContext".into())
                    })?;
                    let imu = readings.imu.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ImuLinAcc requires `sensors.imu` in ObsContext".into(),
                        )
                    })?;
                    checked_sensor_tensor(Some(&imu.lin_acc), "ImuLinAcc", n, term.dim)? * *scale
                }
                CompiledKind::ImuAngVel { scale } => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid("ObsTerm::ImuAngVel requires `sensors` in ObsContext".into())
                    })?;
                    let imu = readings.imu.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ImuAngVel requires `sensors.imu` in ObsContext".into(),
                        )
                    })?;
                    checked_sensor_tensor(Some(&imu.ang_vel), "ImuAngVel", n, term.dim)? * *scale
                }
                CompiledKind::ImuProjectedGravity => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ImuProjectedGravity requires `sensors` in ObsContext".into(),
                        )
                    })?;
                    let imu = readings.imu.as_ref().ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::ImuProjectedGravity requires `sensors.imu` in ObsContext"
                                .into(),
                        )
                    })?;
                    checked_sensor_tensor(
                        Some(&imu.projected_gravity),
                        "ImuProjectedGravity",
                        n,
                        term.dim,
                    )?
                }
                CompiledKind::SensorHeightScan => {
                    let readings = ctx.sensors.ok_or_else(|| {
                        Error::Invalid(
                            "ObsTerm::SensorHeightScan requires `sensors` in ObsContext".into(),
                        )
                    })?;
                    checked_sensor_tensor(
                        readings.height_scan.as_ref(),
                        "SensorHeightScan",
                        n,
                        term.dim,
                    )?
                }
            };
            let block = if let Some(keys) = &split_keys
                && term.noise > 0.0
            {
                let eps =
                    (keys.child(u32::try_from(idx)?)?.uniform(term.dim)? * 2.0 - 1.0) * term.noise;
                block + eps
            } else {
                block
            };
            let block = if (term.scale - 1.0).abs() > 1e-6 {
                block * term.scale
            } else {
                block
            };
            let block = if let Some([lo, hi]) = term.clip {
                block.clamp(lo, hi)
            } else {
                block
            };
            parts.push(block);
        }
        Ok(cat(parts))
    }

    /// Evaluates one frame at reset and fills a new [`ObsHistory`] of length `self.history_len()`.
    pub fn init_history(
        &self,
        ctx: &ObsContext<'_>,
        mode: Mode,
        key: Option<Key>,
    ) -> Result<ObsHistory> {
        let frame = self.eval_frame(ctx, mode, key)?;
        ObsHistory::reset(frame, self.history_len)
    }

    /// Evaluates one frame, pushes it onto `prev`, and returns `(flattened, next_history)`.
    pub fn step_history(
        &self,
        prev: &ObsHistory,
        ctx: &ObsContext<'_>,
        mode: Mode,
        key: Option<Key>,
    ) -> Result<(Tensor<2>, ObsHistory)> {
        if prev.history_len() != self.history_len {
            return Err(Error::Invalid(format!(
                "ObsManager `{}` expected history_len {}, got {}",
                self.name,
                self.history_len,
                prev.history_len()
            )));
        }
        let frame = self.eval_frame(ctx, mode, key)?;
        let next = prev.push(frame);
        let flat = next.flatten();
        Ok((flat, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor_manager::{ContactReading, ImuReading};
    use nabla_env::ObsTermCfg;

    fn make_ctx_tensors(
        model: &Model,
        n: usize,
        device: &Device,
    ) -> (
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<1>,
        Tensor<2>,
        Tensor<2>,
    ) {
        let nq = model.qpos();
        let nv = model.qvel();
        let nu = model.num_actions();
        let nj = model.joints();
        let mut qpos_vec = vec![0.0f32; n * nq];
        for b in 0..n {
            qpos_vec[b * nq + 2] = 0.8;
            qpos_vec[b * nq + 3] = 1.0;
        }
        let qpos = Tensor::from_data(TensorData::new(qpos_vec, [n, nq]), device);
        let qvel = Tensor::zeros([n, nv], device);
        let previous = Tensor::zeros([n, nu], device);
        let commands = Tensor::zeros([n, 3], device);
        let friction = Tensor::ones([n], device);
        let com = Tensor::zeros([n, 3], device);
        let bias = Tensor::zeros([n, nj], device);
        (qpos, qvel, previous, commands, friction, com, bias)
    }

    fn floats_2d(t: Tensor<2>) -> Result<Vec<f32>> {
        Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
    }

    #[test]
    fn scale_and_clip_post_processing_values_and_autodiff() -> Result<()> {
        let d = &Device::flex();
        let model = Model::new()?;
        let group = ObsGroupCfg {
            name: "policy".into(),
            history_len: 1,
            enable_corruption: true,
            terms: vec![
                ObsTermCfg::new("ang_vel", ObsTerm::BaseAngVel { scale: 0.5 })
                    .with_noise(0.1)
                    .with_scale(2.0)
                    .with_clip(-1.5, 1.5),
            ],
        };
        let mgr = ObsManager::compile(&group, &model, true, d)?;
        let (qpos, _, previous, commands, friction, com, bias) = make_ctx_tensors(&model, 2, d);
        let nv = model.qvel();
        let mut qvel_vec = vec![0.0f32; 2 * nv];
        // World 0: raw = [0.2, 1.0, -2.0] * 0.5 = [0.1, 0.5, -1.0];
        //          after scale(2.0) = [0.2, 1.0, -2.0]; after clip[-1.5, 1.5] = [0.2, 1.0, -1.5]
        qvel_vec[3] = 0.2;
        qvel_vec[4] = 1.0;
        qvel_vec[5] = -2.0;
        // World 1: raw = [3.0, -0.4, 0.5] * 0.5 = [1.5, -0.2, 0.25];
        //          after scale(2.0) = [3.0, -0.4, 0.5]; after clip[-1.5, 1.5] = [1.5, -0.4, 0.5]
        qvel_vec[nv + 3] = 3.0;
        qvel_vec[nv + 4] = -0.4;
        qvel_vec[nv + 5] = 0.5;
        let qvel = Tensor::from_data(TensorData::new(qvel_vec.clone(), [2, nv]), d);
        let ctx = ObsContext {
            qpos: &qpos,
            qvel: &qvel,
            previous: &previous,
            commands: &commands,
            jump_cmd: None,
            friction: &friction,
            com: &com,
            bias: &bias,
            terrain: None,
            sensors: None,
        };

        let eval_out = floats_2d(mgr.eval_frame(&ctx, Mode::Eval, Some(Key::seed(7)))?)?;
        let expected = [0.2f32, 1.0, -1.5, 1.5, -0.4, 0.5];
        for (got, exp) in eval_out.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-6, "got {got}, expected {exp}");
        }

        // Verify Train mode applies noise -> scale -> clip (all outputs stay within clip bounds
        // and differ from clean Eval values on unclipped indices).
        let train_out = floats_2d(mgr.eval_frame(&ctx, Mode::Train, Some(Key::seed(7)))?)?;
        for &v in &train_out {
            assert!((-1.5 - 1e-6..=1.5 + 1e-6).contains(&v));
        }
        assert!((train_out[0] - eval_out[0]).abs() > 1e-5);

        // Differentiability: autodiff matches finite difference inside unclipped interior,
        // and clipped elements have zero gradient.
        let qvel_ad = Tensor::from_data(
            TensorData::new(qvel_vec.clone(), [2, nv]),
            &d.clone().autodiff(),
        )
        .require_grad();
        let qpos_ad = qpos.clone().inner().autodiff();
        let prev_ad = previous.clone().inner().autodiff();
        let cmd_ad = commands.clone().inner().autodiff();
        let fric_ad = friction.clone().inner().autodiff();
        let com_ad = com.clone().inner().autodiff();
        let bias_ad = bias.clone().inner().autodiff();
        let ctx_ad = ObsContext {
            qpos: &qpos_ad,
            qvel: &qvel_ad,
            previous: &prev_ad,
            commands: &cmd_ad,
            jump_cmd: None,
            friction: &fric_ad,
            com: &com_ad,
            bias: &bias_ad,
            terrain: None,
            sensors: None,
        };
        let obs_ad = mgr.eval_frame(&ctx_ad, Mode::Eval, None)?;
        let grads = obs_ad.sum().backward();
        let grad_v = qvel_ad
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing qvel gradient".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // Expected d(obs)/d(qvel) = 0.5 * 2.0 = 1.0 when unclipped, 0.0 when clipped.
        let eps = 1e-3f32;
        for idx in [3usize, 4, 5, nv + 3, nv + 4, nv + 5] {
            let mut vp = qvel_vec.clone();
            let mut vm = qvel_vec.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let tp = Tensor::from_data(TensorData::new(vp, [2, nv]), d);
            let tm = Tensor::from_data(TensorData::new(vm, [2, nv]), d);
            let cp = ObsContext { qvel: &tp, ..ctx };
            let cm = ObsContext { qvel: &tm, ..ctx };
            let fd = (mgr
                .eval_frame(&cp, Mode::Eval, None)?
                .sum()
                .into_scalar::<f32>()
                - mgr
                    .eval_frame(&cm, Mode::Eval, None)?
                    .sum()
                    .into_scalar::<f32>())
                / (2.0 * eps);
            assert!(
                (grad_v[idx] - fd).abs() < 1e-4,
                "idx {idx}: autodiff={} fd={fd}",
                grad_v[idx]
            );
        }
        assert!(
            grad_v[5].abs() < 1e-6,
            "clipped index should have zero grad"
        );
        assert!(
            grad_v[nv + 3].abs() < 1e-6,
            "clipped index should have zero grad"
        );
        Ok(())
    }

    #[test]
    fn obs_history_ring_buffer_reset_push_splice_flatten() -> Result<()> {
        let d = &Device::flex();
        let frame = |vals: [f32; 12]| Tensor::from_data(TensorData::new(vals.to_vec(), [3, 4]), d);

        let f0 = frame([1.0; 12]);
        let h0 = ObsHistory::reset(f0, 3)?;
        assert_eq!(h0.history_len(), 3);
        let flat0 = h0.flatten();
        assert_eq!(flat0.dims(), [3, 12]);
        assert!(floats_2d(flat0)?.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        // Push f1, f2, f3 -> FIFO drops f0 after 3rd push -> [f1, f2, f3]
        let f1 = frame([2.0; 12]);
        let f2 = frame([3.0; 12]);
        let f3 = frame([4.0; 12]);
        let h1 = h0.push(f1);
        let h2 = h1.push(f2);
        let h3 = h2.push(f3);
        let flat3 = floats_2d(h3.flatten())?;
        for w in 0..3 {
            let row = &flat3[w * 12..(w + 1) * 12];
            assert!(row[0..4].iter().all(|&v| (v - 2.0).abs() < 1e-6));
            assert!(row[4..8].iter().all(|&v| (v - 3.0).abs() < 1e-6));
            assert!(row[8..12].iter().all(|&v| (v - 4.0).abs() < 1e-6));
        }

        // Splice with done = [true, false, true] against reset filled with 9.0
        let rst = ObsHistory::reset(frame([9.0; 12]), 3)?;
        let done = Tensor::<1, Bool>::from_bool(TensorData::new(vec![true, false, true], [3]), d);
        let spliced = h3.splice(&done, &rst);
        let flat_spliced = floats_2d(spliced.flatten())?;
        // World 0 and 2 are reset -> all 9.0
        for w in [0usize, 2] {
            assert!(
                flat_spliced[w * 12..(w + 1) * 12]
                    .iter()
                    .all(|&v| (v - 9.0).abs() < 1e-6)
            );
        }
        // World 1 kept [2.0, 3.0, 4.0]
        let row1 = &flat_spliced[12..24];
        assert!(row1[0..4].iter().all(|&v| (v - 2.0).abs() < 1e-6));
        assert!(row1[4..8].iter().all(|&v| (v - 3.0).abs() < 1e-6));
        assert!(row1[8..12].iter().all(|&v| (v - 4.0).abs() < 1e-6));

        // Also verify ObsManager::init_history and step_history with history_len = 3 + autodiff.
        let model = Model::new()?;
        let group = ObsGroupCfg {
            name: "policy".into(),
            history_len: 3,
            enable_corruption: false,
            terms: vec![ObsTermCfg::new("cmd", ObsTerm::VelocityCommand2D)],
        };
        let mgr = ObsManager::compile(&group, &model, false, d)?;
        assert_eq!(mgr.frame_dim(), 3);
        assert_eq!(mgr.total_dim(), 9);
        let (qpos, qvel, previous, _, friction, com, bias) = make_ctx_tensors(&model, 2, d);
        let cmd0 = Tensor::from_data(TensorData::new(vec![1.0f32; 6], [2, 3]), d);
        let ctx0 = ObsContext {
            qpos: &qpos,
            qvel: &qvel,
            previous: &previous,
            commands: &cmd0,
            jump_cmd: None,
            friction: &friction,
            com: &com,
            bias: &bias,
            terrain: None,
            sensors: None,
        };
        let hist0 = mgr.init_history(&ctx0, Mode::Eval, None)?;
        let cmd1_ad = Tensor::from_data(
            TensorData::new(vec![2.0f32; 6], [2, 3]),
            &d.clone().autodiff(),
        )
        .require_grad();
        let hist0_ad = ObsHistory::reset(hist0.frames()[0].clone().inner().autodiff(), 3)?;
        let qpos_ad = qpos.inner().autodiff();
        let qvel_ad = qvel.inner().autodiff();
        let prev_ad = previous.inner().autodiff();
        let fric_ad = friction.inner().autodiff();
        let com_ad = com.inner().autodiff();
        let bias_ad = bias.inner().autodiff();
        let ctx1 = ObsContext {
            qpos: &qpos_ad,
            qvel: &qvel_ad,
            previous: &prev_ad,
            commands: &cmd1_ad,
            jump_cmd: None,
            friction: &fric_ad,
            com: &com_ad,
            bias: &bias_ad,
            terrain: None,
            sensors: None,
        };
        let (flat1, _hist1) = mgr.step_history(&hist0_ad, &ctx1, Mode::Eval, None)?;
        assert_eq!(flat1.dims(), [2, 9]);
        let grads = flat1.clone().sum().backward();
        let g_cmd = cmd1_ad
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing cmd1 grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(g_cmd.iter().all(|&g| (g - 1.0).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn sensor_obs_terms_evaluate_exact_values() -> Result<()> {
        let d = &Device::flex();
        let model = Model::new()?;
        let group = ObsGroupCfg {
            name: "sensors".into(),
            history_len: 1,
            enable_corruption: false,
            terms: vec![
                ObsTermCfg::new("c_forces", ObsTerm::ContactForces { scale: 0.5 }),
                ObsTermCfg::new("c_mask", ObsTerm::ContactMask),
                ObsTermCfg::new("air", ObsTerm::FeetAirTime),
                ObsTermCfg::new("imu_acc", ObsTerm::ImuLinAcc { scale: 0.1 }),
                ObsTermCfg::new("imu_gyro", ObsTerm::ImuAngVel { scale: 0.2 }),
                ObsTermCfg::new("imu_grav", ObsTerm::ImuProjectedGravity),
                ObsTermCfg::new("scan", ObsTerm::SensorHeightScan),
            ],
        };
        let mgr = ObsManager::compile_with_sensors(&group, &model, 2, 4, false, d)?;
        assert_eq!(mgr.frame_dim(), 19);

        let (qpos, qvel, previous, commands, friction, com, bias) = make_ctx_tensors(&model, 2, d);
        let readings = SensorReadings {
            contact: Some(ContactReading {
                forces: Tensor::from_data(
                    TensorData::new(vec![10.0f32, 20.0, 30.0, 40.0], [2, 2]),
                    d,
                ),
                in_contact: Tensor::from_data(
                    TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2]),
                    d,
                ),
                air_time: Tensor::from_data(
                    TensorData::new(vec![0.0f32, 0.25, 0.5, 0.0], [2, 2]),
                    d,
                ),
                contact_time: Tensor::zeros([2, 2], d),
            }),
            imu: Some(ImuReading {
                lin_acc: Tensor::from_data(
                    TensorData::new(vec![1.0f32, 2.0, 9.8, -1.0, 0.0, 10.0], [2, 3]),
                    d,
                ),
                ang_vel: Tensor::from_data(
                    TensorData::new(vec![0.5f32, -0.5, 1.0, 2.0, 3.0, -4.0], [2, 3]),
                    d,
                ),
                projected_gravity: Tensor::from_data(
                    TensorData::new(vec![0.0f32, 0.0, -1.0, 0.1, -0.2, -0.97], [2, 3]),
                    d,
                ),
            }),
            height_scan: Some(Tensor::from_data(
                TensorData::new(vec![0.1f32, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4], [2, 4]),
                d,
            )),
        };

        let ctx = ObsContext {
            qpos: &qpos,
            qvel: &qvel,
            previous: &previous,
            commands: &commands,
            jump_cmd: None,
            friction: &friction,
            com: &com,
            bias: &bias,
            terrain: None,
            sensors: Some(&readings),
        };
        let out = floats_2d(mgr.eval_frame(&ctx, Mode::Eval, None)?)?;
        let expected = [
            // world 0
            5.0f32, 10.0, // forces * 0.5
            1.0, 0.0, // mask
            0.0, 0.25, // air_time
            0.1, 0.2, 0.98, // imu lin_acc * 0.1
            0.1, -0.1, 0.2, // imu ang_vel * 0.2
            0.0, 0.0, -1.0, // imu projected_gravity
            0.1, 0.2, 0.3, 0.4, // height_scan
            // world 1
            15.0, 20.0, // forces * 0.5
            0.0, 1.0, // mask
            0.5, 0.0, // air_time
            -0.1, 0.0, 1.0, // imu lin_acc * 0.1
            0.4, 0.6, -0.8, // imu ang_vel * 0.2
            0.1, -0.2, -0.97, // imu projected_gravity
            -0.1, -0.2, -0.3, -0.4, // height_scan
        ];
        assert_eq!(out.len(), expected.len());
        for (i, (got, exp)) in out.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "idx {i}: got {got}, expected {exp}"
            );
        }

        // Missing sensors returns Error::Invalid cleanly (no panic).
        let missing_ctx = ObsContext {
            sensors: None,
            ..ctx
        };
        assert!(matches!(
            mgr.eval_frame(&missing_ctx, Mode::Eval, None),
            Err(Error::Invalid(_))
        ));
        Ok(())
    }
}
