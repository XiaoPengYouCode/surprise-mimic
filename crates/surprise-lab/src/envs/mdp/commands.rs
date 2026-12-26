//! Built-in framework-general command generators (`UniformVelocityCommand`, `JumpCommand`,
//! `NullCommand`) implementing [`crate::managers::command_manager::CommandTerm`].

use crate::assets::model::Model;
use crate::envs::env_state::EnvState;
use crate::envs::manager_based_rl_env_cfg::CommandTermCfg;
use crate::envs::vec_env::Mode;
use crate::error::{Error, Result};
use crate::managers::command_manager::{CommandResetPose, CommandSnapshot, CommandTerm};
use crate::managers::metrics_manager::{
    DeferredMetrics, MetricsManager, masked_max_1d, masked_mean_1d,
};
use crate::managers::observation_manager::TerrainSampler;
use crate::managers::term_registry::{CommandFactory, parse_params, register_command_term};
use crate::utils::geometry::{cat, conjugate, part, rotate, unit_root, yaw};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};

/// Registry function ID for [`UniformVelocityCommand`].
pub const FUNC_VELOCITY_2D: &str = "lab::velocity_2d";
/// Registry function ID for [`JumpCommand`].
pub const FUNC_JUMP: &str = "lab::jump";
/// Registry function ID for [`GaitPhaseCommand`].
pub const FUNC_GAIT_PHASE: &str = "lab::gait_phase";
/// Registry function ID for [`NullCommand`].
pub const FUNC_NULL: &str = "lab::null";

fn default_gait_frequency() -> f64 {
    1.25
}

fn default_gait_stance_ratio() -> f64 {
    0.55
}

fn default_gait_phase_offset() -> f64 {
    0.5
}

fn default_resample_prob() -> f32 {
    0.005
}

fn default_apex_phase() -> f32 {
    0.56
}

fn default_apex_phase_std() -> f32 {
    0.09
}

fn default_zero_u32() -> u32 {
    0
}

/// Typed parameters for [`UniformVelocityCommand`] (`"lab::velocity_2d"`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VelocityCommandParams {
    /// Body-frame forward/backward linear velocity bounds `[min, max]` (m/s).
    pub lin_vel_x: [f32; 2],
    /// Body-frame lateral linear velocity bounds `[min, max]` (m/s).
    pub lin_vel_y: [f32; 2],
    /// Body-frame yaw angular velocity bounds `[min, max]` (rad/s).
    pub ang_vel_z: [f32; 2],
    /// Per-step probability of resampling commands during training (`[0, 1]`).
    #[serde(default = "default_resample_prob")]
    pub resample_prob: f32,
    /// Probability of zeroing the sampled command to a standing target (`[0, 1]`).
    #[serde(default)]
    pub standing_prob: f32,
}

impl VelocityCommandParams {
    /// Validates command bounds and probabilities.
    pub fn validate(&self) -> Result<()> {
        for (field, pair) in [
            ("commands.lin_vel_x", self.lin_vel_x),
            ("commands.lin_vel_y", self.lin_vel_y),
            ("commands.ang_vel_z", self.ang_vel_z),
        ] {
            if !pair[0].is_finite() || !pair[1].is_finite() || pair[0] > pair[1] {
                return Err(Error::InvalidConfig {
                    field,
                    reason: format!("invalid range [{}, {}]", pair[0], pair[1]),
                });
            }
        }
        if !self.resample_prob.is_finite() || !(0.0..=1.0).contains(&self.resample_prob) {
            return Err(Error::InvalidConfig {
                field: "commands.resample_prob",
                reason: format!("expected [0, 1], got {}", self.resample_prob),
            });
        }
        if !self.standing_prob.is_finite() || !(0.0..=1.0).contains(&self.standing_prob) {
            return Err(Error::InvalidConfig {
                field: "commands.standing_prob",
                reason: format!("expected [0, 1], got {}", self.standing_prob),
            });
        }
        Ok(())
    }
}

const DEFAULT_CARROT_MAX_FWD_LEAD: f64 = 0.80;
const DEFAULT_CARROT_MAX_LAT_DEV: f64 = 2.00;

fn default_heading_xy(num_envs: usize, device: &Device) -> Tensor<2> {
    Tensor::cat(
        vec![
            Tensor::ones([num_envs, 1], device),
            Tensor::zeros([num_envs, 1], device),
        ],
        1,
    )
}

fn world_heading_from_qpos(qpos: &Tensor<2>) -> Tensor<2> {
    let q = unit_root(qpos).detach();
    let qw = part(&q, 0, 1);
    let qx = part(&q, 1, 1);
    let qy = part(&q, 2, 1);
    let qz = part(&q, 3, 1);
    let fx = (qy.clone().square() + qz.clone().square())
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let fy = (qw * qz + qx * qy).mul_scalar(2.0);
    let norm = (fx.clone().square() + fy.clone().square() + 1e-12).sqrt();
    Tensor::cat(vec![fx / norm.clone(), fy / norm], 1).inner()
}

fn rotate_heading_2d(heading: &Tensor<2>, dtheta: &Tensor<2>) -> Tensor<2> {
    let hx = part(heading, 0, 1);
    let hy = part(heading, 1, 1);
    let c = dtheta.clone().cos();
    let s = dtheta.clone().sin();
    let nx = hx.clone() * c.clone() - hy.clone() * s.clone();
    let ny = hx * s + hy * c;
    let norm = (nx.clone().square() + ny.clone().square() + 1e-12).sqrt();
    Tensor::cat(vec![nx / norm.clone(), ny / norm], 1)
}

#[derive(Clone)]
struct VelocityCommandSnapshot {
    commands: Tensor<2>,
    ref_heading: Tensor<2>,
    ref_xy: Tensor<2>,
}

/// Body-frame 2D velocity command generator `[vx_cmd, vy_cmd, wz_cmd]` (`"lab::velocity_2d"`),
/// paired with integrated world-frame heading (`ref_heading`) and forward-clamped virtual carrot
/// (`ref_xy`) references for long-horizon anti-drift tracking rewards.
#[derive(Clone)]
pub struct UniformVelocityCommand {
    cfg: VelocityCommandParams,
    commands: Tensor<2>,
    /// Integrated world-frame target heading unit vector `[hx, hy]` (`[N, 2]`).
    ref_heading: Tensor<2>,
    /// Integrated world-frame virtual carrot position `[x, y]` (`[N, 2]`).
    ref_xy: Tensor<2>,
}

impl UniformVelocityCommand {
    /// Creates a new [`UniformVelocityCommand`] validated at construction.
    pub fn new(cfg: VelocityCommandParams, device: &Device) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            commands: Tensor::zeros([1, 3], device),
            ref_heading: default_heading_xy(1, device),
            ref_xy: Tensor::zeros([1, 2], device),
        })
    }

    /// Returns the active per-world velocity command tensor `[N, 3]` (`[vx, vy, wz]`).
    #[must_use]
    pub fn commands(&self) -> &Tensor<2> {
        &self.commands
    }

    /// Returns the integrated world-frame reference heading unit vector `[N, 2]` (`[hx, hy]`).
    #[must_use]
    pub fn ref_heading(&self) -> &Tensor<2> {
        &self.ref_heading
    }

    /// Returns the integrated world-frame virtual carrot position `[N, 2]` (`[x, y]`).
    #[must_use]
    pub fn ref_xy(&self) -> &Tensor<2> {
        &self.ref_xy
    }

    /// Re-anchors `ref_heading` and `ref_xy` to `qpos` (all worlds when `mask` is `None`).
    pub fn sync_reference(
        &mut self,
        qpos: &Tensor<2>,
        mask: Option<&Tensor<1, Bool>>,
    ) -> Result<()> {
        let [n, nq] = qpos.dims();
        if nq < 7 {
            return Ok(());
        }
        let cur_h = world_heading_from_qpos(qpos);
        let cur_xy = part(qpos, 0, 2).inner();
        match mask {
            None => {
                self.ref_heading = cur_h;
                self.ref_xy = cur_xy;
            }
            Some(m) => {
                if self.ref_heading.dims() != [n, 2] || self.ref_xy.dims() != [n, 2] {
                    self.ref_heading = cur_h;
                    self.ref_xy = cur_xy;
                } else {
                    let mask_2d = m.clone().unsqueeze_dim::<2>(1).expand([n, 2]);
                    self.ref_heading = self.ref_heading.clone().mask_where(mask_2d.clone(), cur_h);
                    self.ref_xy = self.ref_xy.clone().mask_where(mask_2d, cur_xy);
                }
            }
        }
        Ok(())
    }

    /// Overwrites the active velocity command tensor `[N, 3]`.
    pub fn set_commands(&mut self, commands: Tensor<2>) -> Result<()> {
        let [rows, cols] = commands.dims();
        if rows == 0 || cols != 3 {
            return Err(Error::ShapeMismatch {
                context: "UniformVelocityCommand::set_commands",
                expected: "[>=1, 3]".into(),
                actual: format!("[{rows}, {cols}]"),
            });
        }
        let dev = commands.device();
        self.commands = commands.inner();
        if self.ref_heading.dims() != [rows, 2] {
            self.ref_heading = default_heading_xy(rows, &dev);
        }
        if self.ref_xy.dims() != [rows, 2] {
            self.ref_xy = Tensor::zeros([rows, 2], &dev);
        }
        Ok(())
    }

    /// Returns the configured [`VelocityCommandParams`].
    #[must_use]
    pub fn cfg(&self) -> &VelocityCommandParams {
        &self.cfg
    }

    fn sample_commands(&self, keys: &Keys, vel_scale: f32, device: &Device) -> Result<Tensor<2>> {
        if !vel_scale.is_finite() || vel_scale < 0.0 {
            return Err(Error::InvalidConfig {
                field: "commands.vel_scale",
                reason: format!("expected finite vel_scale >= 0, got {vel_scale}"),
            });
        }
        let u = keys.child(0)?.uniform(3)?;
        let lo = Tensor::from_data(
            TensorData::new(
                vec![
                    self.cfg.lin_vel_x[0] * vel_scale,
                    self.cfg.lin_vel_y[0] * vel_scale,
                    self.cfg.ang_vel_z[0] * vel_scale,
                ],
                [1, 3],
            ),
            device,
        );
        let span = Tensor::from_data(
            TensorData::new(
                vec![
                    (self.cfg.lin_vel_x[1] - self.cfg.lin_vel_x[0]) * vel_scale,
                    (self.cfg.lin_vel_y[1] - self.cfg.lin_vel_y[0]) * vel_scale,
                    (self.cfg.ang_vel_z[1] - self.cfg.ang_vel_z[0]) * vel_scale,
                ],
                [1, 3],
            ),
            device,
        );
        let cmd = lo + u * span;
        if self.cfg.standing_prob <= 0.0 {
            return Ok(cmd);
        }
        let stand = keys
            .child(1)?
            .uniform(1)?
            .lower_elem(f64::from(self.cfg.standing_prob))
            .expand(cmd.dims());
        Ok(cmd.mask_fill(stand, 0.0))
    }
}

impl CommandTerm for UniformVelocityCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        num_envs: usize,
        _model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        if num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "commands.num_envs",
                reason: "UniformVelocityCommand::reset_all requires num_envs >= 1".into(),
            });
        }
        self.commands = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(num_envs)?;
                self.sample_commands(&keys, scale, device)?
            }
            Mode::Eval => Tensor::zeros([num_envs, 3], device),
        };
        self.ref_heading = default_heading_xy(num_envs, device);
        self.ref_xy = Tensor::zeros([num_envs, 2], device);
        Ok(None)
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        _model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        let [n] = mask.dims();
        let [cur_n, _] = self.commands.dims();
        if cur_n != n {
            return Err(Error::ShapeMismatch {
                context: "UniformVelocityCommand::reset_masked",
                expected: format!("[{n}, 3]"),
                actual: format!("[{cur_n}, 3]"),
            });
        }
        let fresh = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(n)?;
                self.sample_commands(&keys, scale, device)?
            }
            Mode::Eval => Tensor::zeros([n, 3], device),
        };
        let mask_2d = mask.clone().unsqueeze_dim::<2>(1).expand([n, 3]);
        self.commands = self.commands.clone().mask_where(mask_2d, fresh);
        let mask_xy = mask.clone().unsqueeze_dim::<2>(1).expand([n, 2]);
        self.ref_heading = self
            .ref_heading
            .clone()
            .mask_where(mask_xy.clone(), default_heading_xy(n, device));
        self.ref_xy = self
            .ref_xy
            .clone()
            .mask_where(mask_xy, Tensor::zeros([n, 2], device));
        Ok(None)
    }

    fn sync_post_reset(&mut self, qpos: &Tensor<2>, mask: Option<&Tensor<1, Bool>>) -> Result<()> {
        self.sync_reference(qpos, mask)
    }

    fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<()> {
        if mode != Mode::Train || self.cfg.resample_prob <= 0.0 {
            return Ok(());
        }
        let [n, _] = self.commands.dims();
        let [dn] = done.dims();
        if dn != n {
            return Err(Error::ShapeMismatch {
                context: "UniformVelocityCommand::step done",
                expected: format!("[{n}]"),
                actual: format!("[{dn}]"),
            });
        }
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(81), device).split(n)?;
        let trigger = keys
            .child(0)?
            .uniform(1)?
            .squeeze_dim::<1>(1)
            .lower_elem(f64::from(self.cfg.resample_prob))
            .bool_and(not_done);
        let fresh = self.sample_commands(&keys.child(1)?, scale, device)?;
        let mask = trigger.unsqueeze_dim::<2>(1).expand([n, 3]);
        self.commands = self.commands.clone().mask_where(mask, fresh);
        Ok(())
    }

    fn step_with_state(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        _peer_commands: &std::collections::BTreeMap<String, Tensor<2>>,
        qpos: &Tensor<2>,
        dt: f64,
    ) -> Result<()> {
        let [n, _] = self.commands.dims();
        let [dn] = done.dims();
        if dn != n {
            return Err(Error::ShapeMismatch {
                context: "UniformVelocityCommand::step_with_state done",
                expected: format!("[{n}]"),
                actual: format!("[{dn}]"),
            });
        }
        if self.ref_heading.dims() != [n, 2] || self.ref_xy.dims() != [n, 2] {
            self.sync_reference(qpos, None)?;
        }

        // Integrate world-frame heading and carrot position using the pre-resample command.
        let vx_cmd = part(&self.commands, 0, 1);
        let vy_cmd = part(&self.commands, 1, 1);
        let wz_cmd = part(&self.commands, 2, 1);
        let hx = part(&self.ref_heading, 0, 1);
        let hy = part(&self.ref_heading, 1, 1);
        let v_world_x = hx.clone() * vx_cmd.clone() - hy.clone() * vy_cmd.clone();
        let v_world_y = hy * vx_cmd + hx * vy_cmd;
        let next_heading = rotate_heading_2d(&self.ref_heading, &(wz_cmd * dt)).inner();
        let raw_next_xy =
            (self.ref_xy.clone() + Tensor::cat(vec![v_world_x, v_world_y], 1) * dt).inner();

        // Clamp forward lead along `next_heading` so falling behind on steep stairs never
        // lets the carrot run away, while preserving lateral drift off the intended straight line.
        let cur_xy = part(qpos, 0, 2).inner();
        let delta = raw_next_xy - cur_xy.clone();
        let dx = part(&delta, 0, 1);
        let dy = part(&delta, 1, 1);
        let nhx = part(&next_heading, 0, 1);
        let nhy = part(&next_heading, 1, 1);
        let d_fwd = (dx.clone() * nhx.clone() + dy.clone() * nhy.clone())
            .clamp(-DEFAULT_CARROT_MAX_FWD_LEAD, DEFAULT_CARROT_MAX_FWD_LEAD);
        let d_lat = (dy * nhx.clone() - dx * nhy.clone())
            .clamp(-DEFAULT_CARROT_MAX_LAT_DEV, DEFAULT_CARROT_MAX_LAT_DEV);
        let clamped_x = d_fwd.clone() * nhx.clone() - d_lat.clone() * nhy.clone();
        let clamped_y = d_fwd * nhy + d_lat * nhx;
        self.ref_heading = next_heading;
        self.ref_xy = (cur_xy + Tensor::cat(vec![clamped_x, clamped_y], 1)).inner();

        if mode != Mode::Train || self.cfg.resample_prob <= 0.0 {
            return Ok(());
        }
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(81), device).split(n)?;
        let trigger = keys
            .child(0)?
            .uniform(1)?
            .squeeze_dim::<1>(1)
            .lower_elem(f64::from(self.cfg.resample_prob))
            .bool_and(not_done);
        let fresh = self.sample_commands(&keys.child(1)?, scale, device)?;
        let mask_cmd = trigger.clone().unsqueeze_dim::<2>(1).expand([n, 3]);
        self.commands = self.commands.clone().mask_where(mask_cmd, fresh);
        // Re-anchor integrated heading and carrot to the current robot pose on command resample.
        self.sync_reference(qpos, Some(&trigger))
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(VelocityCommandSnapshot {
            commands: self.commands.clone().inner(),
            ref_heading: self.ref_heading.clone().inner(),
            ref_xy: self.ref_xy.clone().inner(),
        })
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
        let snap = snapshot
            .downcast_ref::<VelocityCommandSnapshot>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid UniformVelocityCommand snapshot type".into(),
            })?;
        Ok(Box::new(Self {
            cfg: self.cfg,
            commands: snap.commands.clone(),
            ref_heading: snap.ref_heading.clone(),
            ref_xy: snap.ref_xy.clone(),
        }))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        let snap = snapshot
            .downcast_ref::<VelocityCommandSnapshot>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid UniformVelocityCommand snapshot type".into(),
            })?;
        let [n] = mask.dims();
        if self.commands.dims() != [n, 3] || snap.commands.dims() != [n, 3] {
            return Err(Error::ShapeMismatch {
                context: "UniformVelocityCommand::splice_from_snapshot",
                expected: format!("[{n}, 3]"),
                actual: format!(
                    "cur={:?}, snap={:?}",
                    self.commands.dims(),
                    snap.commands.dims()
                ),
            });
        }
        let mask_cmd = mask.clone().unsqueeze_dim::<2>(1).expand([n, 3]);
        let mask_xy = mask.clone().unsqueeze_dim::<2>(1).expand([n, 2]);
        self.commands = self
            .commands
            .clone()
            .mask_where(mask_cmd, snap.commands.clone());
        self.ref_heading = self
            .ref_heading
            .clone()
            .mask_where(mask_xy.clone(), snap.ref_heading.clone());
        self.ref_xy = self.ref_xy.clone().mask_where(mask_xy, snap.ref_xy.clone());
        Ok(true)
    }

    fn command_tensor(&self) -> Option<Tensor<2>> {
        Some(self.commands.clone())
    }

    fn record_metrics(
        &self,
        state: &EnvState,
        active_mask: Option<&Tensor<1, Bool>>,
        metrics: &MetricsManager,
        deferred: &mut DeferredMetrics,
    ) {
        if !metrics.tracks_velocity() {
            return;
        }
        if self.commands.dims()[0] != state.num_envs() {
            return;
        }
        let q = unit_root(&state.qpos);
        let v_body = rotate(&conjugate(&yaw(&q)), &part(&state.qvel, 0, 3));
        let wz = part(&state.qvel, 5, 1).squeeze_dim::<1>(1);
        let cmd_xy = part(&self.commands, 0, 2);
        let cmd_wz = part(&self.commands, 2, 1).squeeze_dim::<1>(1);
        let lin_vel_err = (part(&v_body, 0, 2) - cmd_xy)
            .square()
            .sum_dim(1)
            .squeeze_dim::<1>(1)
            .sqrt();
        let ang_vel_err = (wz - cmd_wz).abs();
        deferred.record_mean_tensor("vel/lin_err", masked_mean_1d(&lin_vel_err, active_mask));
        deferred.record_mean_tensor("vel/ang_err", masked_mean_1d(&ang_vel_err, active_mask));
    }
}

/// Typed parameters for [`JumpCommand`] (`"lab::jump"`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpCommandParams {
    /// Target apex height range `[min, max]` (meters above nominal standing height).
    #[serde(alias = "height_range")]
    pub target_apex_height: [f32; 2],
    /// Duration of each active jump window in control steps (`>= 5`).
    #[serde(alias = "duration_steps")]
    pub active_steps: u32,
    /// Per-step trigger probability during training when idle and off cooldown (`[0, 1]`).
    pub trigger_prob: f32,
    /// Minimum cooldown control steps after a jump finishes before another can trigger.
    #[serde(default = "default_zero_u32")]
    pub min_cooldown_steps: u32,
    /// Normalized phase in `(0.1, 0.9)` at which peak apex height is rewarded.
    #[serde(default = "default_apex_phase")]
    pub apex_phase: f32,
    /// Gaussian temporal width around `apex_phase` (`> 0`).
    #[serde(default = "default_apex_phase_std")]
    pub apex_phase_std: f32,
}

impl JumpCommandParams {
    /// Validates jump command bounds and timing parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.target_apex_height[0].is_finite()
            || !self.target_apex_height[1].is_finite()
            || self.target_apex_height[0] <= 0.0
            || self.target_apex_height[0] > self.target_apex_height[1]
        {
            return Err(Error::InvalidConfig {
                field: "commands.jump.target_apex_height",
                reason: format!("invalid target_apex_height {:?}", self.target_apex_height),
            });
        }
        if self.active_steps < 5 {
            return Err(Error::InvalidConfig {
                field: "commands.jump.active_steps",
                reason: format!("active_steps must be >= 5, got {}", self.active_steps),
            });
        }
        if !self.trigger_prob.is_finite() || !(0.0..=1.0).contains(&self.trigger_prob) {
            return Err(Error::InvalidConfig {
                field: "commands.jump.trigger_prob",
                reason: format!("expected [0, 1], got {}", self.trigger_prob),
            });
        }
        if !self.apex_phase.is_finite()
            || !(0.1..=0.9).contains(&self.apex_phase)
            || !self.apex_phase_std.is_finite()
            || self.apex_phase_std <= 0.0
        {
            return Err(Error::InvalidConfig {
                field: "commands.jump.apex_phase",
                reason: format!(
                    "invalid apex_phase={}, std={}",
                    self.apex_phase, self.apex_phase_std
                ),
            });
        }
        Ok(())
    }
}

#[derive(Clone)]
struct JumpSnapshot {
    state: Tensor<2>,
    cooldown: Tensor<1, Int>,
}

/// Periodic zero-TO jump command generator (`"lab::jump"`).
///
/// Tracks per-world `[active, target_height, phase]` (`[N, 3]`) and exposes a 4-dim
/// observation encoding `[active, target_height, sin(pi * phase) * active, cos(pi * phase) * active]`.
#[derive(Clone)]
pub struct JumpCommand {
    cfg: JumpCommandParams,
    /// Per-world `[active, target_height, phase]` (`[N, 3]`).
    state: Tensor<2>,
    target_apex: Tensor<1>,
    active_mask: Tensor<1, Bool>,
    cooldown: Tensor<1, Int>,
    terrain: Option<TerrainSampler>,
}

impl JumpCommand {
    /// Creates a new [`JumpCommand`] validated at construction.
    pub fn new(
        cfg: JumpCommandParams,
        terrain: Option<TerrainSampler>,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let state = Tensor::zeros([1, 3], device);
        let target_apex = Tensor::zeros([1], device);
        let active_mask = Tensor::<1, Bool>::from_data(TensorData::new(vec![false], [1]), device);
        Ok(Self {
            cfg,
            state,
            target_apex,
            active_mask,
            cooldown: Tensor::zeros([1], device),
            terrain,
        })
    }

    /// Returns the configured [`JumpCommandParams`].
    #[must_use]
    pub fn cfg(&self) -> &JumpCommandParams {
        &self.cfg
    }

    /// Returns the raw jump state tensor `[N, 3]` (`[active, target_height, phase]`).
    #[must_use]
    pub fn jump_state(&self) -> &Tensor<2> {
        &self.state
    }

    /// Returns per-world target apex heights `[N]` (meters above nominal standing height).
    #[must_use]
    pub fn target_apex(&self) -> &Tensor<1> {
        &self.target_apex
    }

    /// Returns per-world boolean jump activity flags `[N]`.
    #[must_use]
    pub fn active_mask(&self) -> &Tensor<1, Bool> {
        &self.active_mask
    }

    /// Computes the 4-dim observation feature encoding `[N, 4]`:
    /// `[active, target_height, sin(pi * phase) * active, cos(pi * phase) * active]`.
    #[must_use]
    pub fn obs_features(&self) -> Tensor<2> {
        let active = part(&self.state, 0, 1);
        let target_h = part(&self.state, 1, 1);
        let phase = part(&self.state, 2, 1);
        let angle = phase * std::f64::consts::PI;
        cat(vec![
            active.clone(),
            target_h,
            angle.clone().sin() * active.clone(),
            angle.cos() * active,
        ])
    }

    /// Primary 4-dim jump command observation tensor `[N, 4]`.
    #[must_use]
    pub fn command_tensor(&self) -> Option<Tensor<2>> {
        Some(self.obs_features())
    }

    /// Explicitly triggers (or clears) jumps per world with `active` `[N]` and
    /// `target_height` `[N]`, resetting phase to `0.0` and clearing cooldowns.
    pub fn set_trigger(&mut self, active: Tensor<1, Bool>, target_height: Tensor<1>) -> Result<()> {
        let [n] = active.dims();
        let [tn] = target_height.dims();
        if n == 0 || n != tn {
            return Err(Error::ShapeMismatch {
                context: "JumpCommand::set_trigger",
                expected: format!("[{n}] (n >= 1)"),
                actual: format!("[{tn}]"),
            });
        }
        let dev = target_height.device();
        let active_f = active.float().unsqueeze_dim::<2>(1);
        let masked_h = target_height.inner().unsqueeze_dim::<2>(1) * active_f.clone();
        let phase = Tensor::zeros([n, 1], &dev);
        self.state = cat(vec![active_f, masked_h, phase]);
        self.cooldown = Tensor::zeros([n], &dev);
        self.sync_views();
        Ok(())
    }

    fn sync_views(&mut self) {
        self.target_apex = part(&self.state, 1, 1).squeeze_dim::<1>(1);
        self.active_mask = part(&self.state, 0, 1)
            .squeeze_dim::<1>(1)
            .greater_elem(0.5);
    }
}

impl CommandTerm for JumpCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        num_envs: usize,
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        if num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "commands.num_envs",
                reason: "JumpCommand::reset_all requires num_envs >= 1".into(),
            });
        }
        self.state = Tensor::zeros([num_envs, 3], device);
        self.cooldown = Tensor::zeros([num_envs], device);
        self.sync_views();
        Ok(None)
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        let [n] = mask.dims();
        let [cur_n, _] = self.state.dims();
        if cur_n != n {
            return Err(Error::ShapeMismatch {
                context: "JumpCommand::reset_masked",
                expected: format!("[{n}, 3]"),
                actual: format!("[{cur_n}, 3]"),
            });
        }
        let mask_2d = mask.clone().unsqueeze_dim::<2>(1).expand([n, 3]);
        self.state = self.state.clone().mask_fill(mask_2d, 0.0);
        self.cooldown = self.cooldown.clone().mask_fill(mask.clone(), 0);
        self.sync_views();
        Ok(None)
    }

    fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<()> {
        let [n, _] = self.state.dims();
        let [dn] = done.dims();
        if dn != n {
            return Err(Error::ShapeMismatch {
                context: "JumpCommand::step done",
                expected: format!("[{n}]"),
                actual: format!("[{dn}]"),
            });
        }

        let active_col = part(&self.state, 0, 1);
        let target_h_col = part(&self.state, 1, 1);
        let phase_col = part(&self.state, 2, 1);
        let was_active = active_col.clone().greater_elem(0.5);
        let next_phase = phase_col + active_col.clone() * (1.0 / f64::from(self.cfg.active_steps));
        let keep = was_active
            .clone()
            .bool_and(next_phase.clone().lower_elem(1.0));
        let mut next_state = cat(vec![active_col, target_h_col, next_phase])
            .mask_fill(keep.clone().bool_not().expand([n, 3]), 0.0);

        // Update per-world cooldown counters purely on-device when cooldown enforcement is configured.
        let cooldown_ready = if self.cfg.min_cooldown_steps > 0 {
            let just_finished = was_active.bool_and(keep.bool_not()).squeeze_dim::<1>(1);
            let decremented = (self.cooldown.clone() - 1).clamp_min(0);
            self.cooldown =
                decremented.mask_fill(just_finished, i64::from(self.cfg.min_cooldown_steps));
            Some(self.cooldown.clone().equal_elem(0))
        } else {
            None
        };

        if mode == Mode::Train && self.cfg.trigger_prob > 0.0 {
            let not_done = done.clone().bool_not();
            let active_now = part(&next_state, 0, 1)
                .squeeze_dim::<1>(1)
                .greater_elem(0.5);
            let mut can_trigger = not_done.bool_and(active_now.bool_not());
            if let Some(ready) = cooldown_ready {
                can_trigger = can_trigger.bool_and(ready);
            }
            let keys = Keys::root(key.child(83), device).split(n)?;
            let fire = keys
                .child(0)?
                .uniform(1)?
                .squeeze_dim::<1>(1)
                .lower_elem(f64::from(self.cfg.trigger_prob))
                .bool_and(can_trigger);
            let u = keys.child(1)?.uniform(1)?;
            let lo = f64::from(self.cfg.target_apex_height[0]);
            let span = f64::from(self.cfg.target_apex_height[1] - self.cfg.target_apex_height[0]);
            let target_h = u * span + lo;
            let fresh = cat(vec![
                Tensor::ones([n, 1], device),
                target_h,
                Tensor::zeros([n, 1], device),
            ]);
            let mask = fire.unsqueeze_dim::<2>(1).expand([n, 3]);
            next_state = next_state.mask_where(mask, fresh);
        }

        self.state = next_state;
        self.sync_views();
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(JumpSnapshot {
            state: self.state.clone().inner(),
            cooldown: self.cooldown.clone(),
        })
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
        let snap = snapshot
            .downcast_ref::<JumpSnapshot>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid JumpCommand snapshot type".into(),
            })?;
        let mut cloned = Self {
            cfg: self.cfg,
            state: snap.state.clone(),
            target_apex: self.target_apex.clone(),
            active_mask: self.active_mask.clone(),
            cooldown: snap.cooldown.clone(),
            terrain: self.terrain.clone(),
        };
        cloned.sync_views();
        Ok(Box::new(cloned))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        let snap = snapshot
            .downcast_ref::<JumpSnapshot>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid JumpCommand snapshot type".into(),
            })?;
        let [n] = mask.dims();
        if self.state.dims() != [n, 3]
            || snap.state.dims() != [n, 3]
            || self.cooldown.dims() != [n]
            || snap.cooldown.dims() != [n]
        {
            return Err(Error::ShapeMismatch {
                context: "JumpCommand::splice_from_snapshot",
                expected: format!("state=[{n}, 3], cooldown=[{n}]"),
                actual: format!(
                    "cur=({:?}, {:?}), snap=({:?}, {:?})",
                    self.state.dims(),
                    self.cooldown.dims(),
                    snap.state.dims(),
                    snap.cooldown.dims()
                ),
            });
        }
        let mask_2d = mask.clone().unsqueeze_dim::<2>(1).expand([n, 3]);
        self.state = self.state.clone().mask_where(mask_2d, snap.state.clone());
        self.cooldown = self
            .cooldown
            .clone()
            .mask_where(mask.clone(), snap.cooldown.clone());
        self.sync_views();
        Ok(true)
    }

    fn command_tensor(&self) -> Option<Tensor<2>> {
        JumpCommand::command_tensor(self)
    }

    fn record_metrics(
        &self,
        state: &EnvState,
        active_mask: Option<&Tensor<1, Bool>>,
        metrics: &MetricsManager,
        deferred: &mut DeferredMetrics,
    ) {
        if !metrics.tracks_jump() {
            return;
        }
        if self.state.dims()[0] != state.num_envs() {
            return;
        }
        let z = part(&state.qpos, 2, 1);
        let root_h = match &self.terrain {
            Some(terrain) => (z - terrain.root_ground_z(&state.qpos)).squeeze_dim::<1>(1),
            None => z.squeeze_dim::<1>(1),
        };
        deferred.record_mean_tensor(
            "jump/root_height_mean",
            masked_mean_1d(&root_h, active_mask),
        );
        deferred.record_max_tensor("jump/root_height_max", masked_max_1d(&root_h, active_mask));
        let jump_active = part(&self.state, 0, 1).squeeze_dim::<1>(1);
        deferred.record_mean_tensor(
            "jump/active_frac",
            masked_mean_1d(&jump_active, active_mask),
        );
    }
}

/// No-op command generator for command-free tasks such as stand-up or balancing (`"lab::null"`).
#[derive(Clone, Copy, Debug, Default)]
pub struct NullCommand;

impl CommandTerm for NullCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        _num_envs: usize,
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        Ok(None)
    }

    fn reset_masked(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        Ok(None)
    }

    fn step(
        &mut self,
        _done: &Tensor<1, Bool>,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> Result<()> {
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(())
    }

    fn clone_with_snapshot(&self, _snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
        Ok(Box::new(Self))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

fn canonical_params(value: serde_json::Value) -> serde_json::Value {
    serde_json::to_string(&value)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(value)
}

/// Builds a [`CommandTermCfg`] for [`UniformVelocityCommand`] (`"lab::velocity_2d"`).
#[must_use]
pub fn velocity_2d(name: impl Into<String>, params: VelocityCommandParams) -> CommandTermCfg {
    CommandTermCfg::new(
        name,
        FUNC_VELOCITY_2D,
        canonical_params(serde_json::json!({
            "lin_vel_x": params.lin_vel_x,
            "lin_vel_y": params.lin_vel_y,
            "ang_vel_z": params.ang_vel_z,
            "resample_prob": params.resample_prob,
            "standing_prob": params.standing_prob,
        })),
    )
}

/// Builds a [`CommandTermCfg`] for [`JumpCommand`] (`"lab::jump"`).
#[must_use]
pub fn jump(name: impl Into<String>, params: JumpCommandParams) -> CommandTermCfg {
    CommandTermCfg::new(
        name,
        FUNC_JUMP,
        canonical_params(serde_json::json!({
            "target_apex_height": params.target_apex_height,
            "active_steps": params.active_steps,
            "trigger_prob": params.trigger_prob,
            "min_cooldown_steps": params.min_cooldown_steps,
            "apex_phase": params.apex_phase,
            "apex_phase_std": params.apex_phase_std,
        })),
    )
}

/// Builds a [`CommandTermCfg`] for [`NullCommand`] (`"lab::null"`).
#[must_use]
pub fn null(name: impl Into<String>) -> CommandTermCfg {
    CommandTermCfg::new(name, FUNC_NULL, serde_json::json!({}))
}

fn default_gait_min_frequency() -> f64 {
    0.65
}

fn default_gait_max_frequency() -> f64 {
    1.15
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseCommandParams {
    #[serde(default = "default_gait_frequency")]
    pub frequency: f64,
    #[serde(default = "default_gait_stance_ratio")]
    pub stance_ratio: f64,
    #[serde(default = "default_gait_phase_offset")]
    pub phase_offset: f64,
    /// Optional nominal half-cycle step length (m) for velocity-adaptive gait frequency:
    /// `f = clamp(v_eff / (2 * step_length), min_frequency, max_frequency)`.
    /// When `None`, uses fixed `frequency`.
    #[serde(default)]
    pub adaptive_step_length: Option<f64>,
    #[serde(default = "default_gait_min_frequency")]
    pub min_frequency: f64,
    #[serde(default = "default_gait_max_frequency")]
    pub max_frequency: f64,
}

impl Default for GaitPhaseCommandParams {
    fn default() -> Self {
        Self {
            frequency: default_gait_frequency(),
            stance_ratio: default_gait_stance_ratio(),
            phase_offset: default_gait_phase_offset(),
            adaptive_step_length: None,
            min_frequency: default_gait_min_frequency(),
            max_frequency: default_gait_max_frequency(),
        }
    }
}

impl GaitPhaseCommandParams {
    pub fn validate(&self) -> Result<()> {
        if !self.frequency.is_finite() || self.frequency <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "commands.gait_phase.frequency",
                reason: format!("frequency must be finite and > 0, got {}", self.frequency),
            });
        }
        if !self.stance_ratio.is_finite() || self.stance_ratio <= 0.0 || self.stance_ratio >= 1.0 {
            return Err(Error::InvalidConfig {
                field: "commands.gait_phase.stance_ratio",
                reason: format!("stance_ratio must be in (0, 1), got {}", self.stance_ratio),
            });
        }
        if !self.phase_offset.is_finite() || self.phase_offset < 0.0 || self.phase_offset >= 1.0 {
            return Err(Error::InvalidConfig {
                field: "commands.gait_phase.phase_offset",
                reason: format!("phase_offset must be in [0, 1), got {}", self.phase_offset),
            });
        }
        if let Some(step_len) = self.adaptive_step_length {
            if !step_len.is_finite() || step_len <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "commands.gait_phase.adaptive_step_length",
                    reason: format!("adaptive_step_length must be finite and > 0, got {step_len}"),
                });
            }
            if !self.min_frequency.is_finite() || self.min_frequency <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "commands.gait_phase.min_frequency",
                    reason: format!(
                        "min_frequency must be finite and > 0, got {}",
                        self.min_frequency
                    ),
                });
            }
            if !self.max_frequency.is_finite() || self.max_frequency < self.min_frequency {
                return Err(Error::InvalidConfig {
                    field: "commands.gait_phase.max_frequency",
                    reason: format!(
                        "max_frequency ({}) must be finite and >= min_frequency ({})",
                        self.max_frequency, self.min_frequency
                    ),
                });
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct GaitPhaseCommand {
    cfg: GaitPhaseCommandParams,
    dt: f64,
    phase: Tensor<1>,
}

impl GaitPhaseCommand {
    pub fn new(cfg: GaitPhaseCommandParams, dt: f64, device: &Device) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            dt,
            phase: Tensor::zeros([1], device),
        })
    }

    #[must_use]
    pub fn phase(&self) -> &Tensor<1> {
        &self.phase
    }

    #[must_use]
    pub fn params(&self) -> GaitPhaseCommandParams {
        self.cfg
    }

    /// Computes per-world effective gait frequency `[N]` (Hz) for a 3-col velocity command
    /// `[vx, vy, wz]`. Falls back to constant `self.cfg.frequency` when `adaptive_step_length`
    /// is `None`.
    #[must_use]
    pub fn effective_frequency(&self, vel: &Tensor<2>) -> Tensor<1> {
        let [n, _] = vel.dims();
        let dev = vel.device();
        let Some(step_len) = self.cfg.adaptive_step_length else {
            return Tensor::full([n], self.cfg.frequency, &dev);
        };
        let lin_sq = part(vel, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1);
        let ang_sq = part(vel, 2, 1).square().squeeze_dim::<1>(1);
        let v_eff = (lin_sq + ang_sq * 0.25 + 1e-8).sqrt();
        (v_eff / (2.0 * step_len)).clamp(self.cfg.min_frequency, self.cfg.max_frequency)
    }
}

impl CommandTerm for GaitPhaseCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        num_envs: usize,
        _model: &Model,
        mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        self.phase = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(num_envs)?;
                keys.child(0)?.uniform(1)?.squeeze_dim::<1>(1)
            }
            Mode::Eval => Tensor::zeros([num_envs], device),
        };
        Ok(None)
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        _model: &Model,
        mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        let [n] = mask.dims();
        let fresh = match mode {
            Mode::Train => {
                let keys = Keys::root(key, device).split(n)?;
                keys.child(0)?.uniform(1)?.squeeze_dim::<1>(1)
            }
            Mode::Eval => Tensor::zeros([n], device),
        };
        self.phase = self.phase.clone().mask_where(mask.clone(), fresh);
        Ok(None)
    }

    fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> Result<()> {
        let dphi = self.cfg.frequency * self.dt;
        let next = self.phase.clone() + dphi;
        let wrapped = next.clone() - next.int().float();
        self.phase = wrapped.mask_where(done.clone(), self.phase.clone());
        Ok(())
    }

    fn step_with_commands(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        peer_commands: &std::collections::BTreeMap<String, Tensor<2>>,
    ) -> Result<()> {
        if self.cfg.adaptive_step_length.is_none() {
            return self.step(done, mode, scale, key, device);
        }
        let vel = peer_commands
            .get("base_velocity")
            .filter(|t| t.dims()[1] >= 3)
            .or_else(|| peer_commands.values().find(|t| t.dims()[1] == 3));
        let Some(vel) = vel else {
            return self.step(done, mode, scale, key, device);
        };
        let dphi = self.effective_frequency(vel) * self.dt;
        let next = self.phase.clone() + dphi;
        let wrapped = next.clone() - next.int().float();
        self.phase = wrapped.mask_where(done.clone(), self.phase.clone());
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(self.phase.clone().inner())
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
        let saved = snapshot
            .downcast_ref::<Tensor<1>>()
            .ok_or_else(|| Error::Invalid("invalid GaitPhaseCommand snapshot type".into()))?;
        Ok(Box::new(Self {
            cfg: self.cfg,
            dt: self.dt,
            phase: saved.clone(),
        }))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        let saved = snapshot
            .downcast_ref::<Tensor<1>>()
            .ok_or_else(|| Error::Invalid("invalid GaitPhaseCommand snapshot type".into()))?;
        self.phase = self.phase.clone().mask_where(mask.clone(), saved.clone());
        Ok(true)
    }
}

#[must_use]
pub fn gait_phase(name: impl Into<String>, params: GaitPhaseCommandParams) -> CommandTermCfg {
    CommandTermCfg::new(
        name,
        FUNC_GAIT_PHASE,
        serde_json::json!({
            "frequency": params.frequency,
            "stance_ratio": params.stance_ratio,
            "phase_offset": params.phase_offset,
            "adaptive_step_length": params.adaptive_step_length,
            "min_frequency": params.min_frequency,
            "max_frequency": params.max_frequency,
        }),
    )
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

pub(crate) fn register_terms() {
    register_command_term(
        FUNC_VELOCITY_2D,
        CommandFactory {
            validate: |raw| {
                let p: VelocityCommandParams = parse_params(FUNC_VELOCITY_2D, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: VelocityCommandParams = parse_params(FUNC_VELOCITY_2D, raw)?;
                Ok(Box::new(UniformVelocityCommand::new(p, ctx.device)?))
            }),
        },
    );

    register_command_term(
        FUNC_JUMP,
        CommandFactory {
            validate: |raw| {
                let p: JumpCommandParams = parse_params(FUNC_JUMP, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: JumpCommandParams = parse_params(FUNC_JUMP, raw)?;
                Ok(Box::new(JumpCommand::new(
                    p,
                    ctx.terrain.cloned(),
                    ctx.device,
                )?))
            }),
        },
    );

    register_command_term(
        FUNC_GAIT_PHASE,
        CommandFactory {
            validate: |raw| {
                let p: GaitPhaseCommandParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseCommandParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                Ok(Box::new(GaitPhaseCommand::new(p, ctx.dt, ctx.device)?))
            }),
        },
    );

    register_command_term(
        FUNC_NULL,
        CommandFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_NULL, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| Ok(Box::new(NullCommand))),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_command_reset_step_and_snapshot() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let params = VelocityCommandParams {
            lin_vel_x: [-1.0, 1.0],
            lin_vel_y: [-0.5, 0.5],
            ang_vel_z: [-1.5, 1.5],
            resample_prob: 1.0,
            standing_prob: 0.0,
        };
        let mut cmd = UniformVelocityCommand::new(params, &d)?;
        cmd.reset_all(4, &model, Mode::Train, 1.0, Key::seed(7), &d)?;
        assert_eq!(cmd.commands().dims(), [4, 3]);

        let snap = cmd.snapshot();
        let before = cmd
            .commands()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let done = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; 4], [4]), &d);
        cmd.step(&done, Mode::Train, 1.0, Key::seed(99), &d)?;
        let after = cmd
            .commands()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_ne!(before, after);

        let restored = cmd.clone_with_snapshot(&snap)?;
        let restored_vel = restored
            .as_any()
            .downcast_ref::<UniformVelocityCommand>()
            .ok_or_else(|| Error::Invalid("downcast UniformVelocityCommand".into()))?;
        let restored_vals = restored_vel
            .commands()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_eq!(before, restored_vals);
        Ok(())
    }

    #[test]
    fn jump_command_trigger_advance_and_obs_encoding() -> Result<()> {
        let d = Device::flex();
        let params = JumpCommandParams {
            target_apex_height: [0.22, 0.42],
            active_steps: 10,
            trigger_prob: 0.0,
            min_cooldown_steps: 2,
            apex_phase: 0.56,
            apex_phase_std: 0.09,
        };
        let mut cmd = JumpCommand::new(params, None, &d)?;
        let active = Tensor::<1, Bool>::from_data(TensorData::new(vec![true, false], [2]), &d);
        let heights = Tensor::<1>::from_data(TensorData::new(vec![0.30_f32, 0.25], [2]), &d);
        cmd.set_trigger(active, heights)?;
        assert_eq!(cmd.obs_features().dims(), [2, 4]);
        let apex = cmd
            .target_apex()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!((apex[0] - 0.30).abs() < 1e-6);
        assert!(apex[1].abs() < 1e-6);

        let done = Tensor::<1, Bool>::from_data(TensorData::new(vec![false, false], [2]), &d);
        for _ in 0..10 {
            cmd.step(&done, Mode::Eval, 1.0, Key::seed(1), &d)?;
        }
        // After 10 steps, active_steps=10 jump finishes and returns to inactive.
        let mask = cmd
            .active_mask()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<bool>()?;
        assert_eq!(mask, vec![false, false]);
        Ok(())
    }

    #[test]
    fn builtin_commands_support_gpu_snapshot_splice() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;

        // 1. UniformVelocityCommand GPU snapshot splice.
        let mut vel = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [-1.0, 1.0],
                lin_vel_y: [-0.5, 0.5],
                ang_vel_z: [-1.0, 1.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        assert!(vel.supports_gpu_splice());
        vel.set_commands(Tensor::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]),
            &d,
        ))?;
        let vel_snap = vel.snapshot();
        vel.set_commands(Tensor::from_data(
            TensorData::new(vec![-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0], [2, 3]),
            &d,
        ))?;
        let mask = Tensor::<1, Bool>::from_data(TensorData::new(vec![true, false], [2]), &d);
        assert!(vel.splice_from_snapshot(&mask, &vel_snap, &d)?);
        let spliced_vel = vel
            .commands()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_eq!(spliced_vel, vec![1.0, 2.0, 3.0, -4.0, -5.0, -6.0]);

        // 2. JumpCommand GPU snapshot splice (state + cooldown).
        let mut jmp = JumpCommand::new(
            JumpCommandParams {
                target_apex_height: [0.22, 0.42],
                active_steps: 5,
                trigger_prob: 0.0,
                min_cooldown_steps: 3,
                apex_phase: 0.56,
                apex_phase_std: 0.09,
            },
            None,
            &d,
        )?;
        assert!(jmp.supports_gpu_splice());
        jmp.reset_all(2, &model, Mode::Eval, 1.0, Key::seed(1), &d)?;
        let jmp_snap = jmp.snapshot();
        jmp.set_trigger(
            Tensor::<1, Bool>::from_data(TensorData::new(vec![true, true], [2]), &d),
            Tensor::from_data(TensorData::new(vec![0.35f32, 0.40], [2]), &d),
        )?;
        assert!(jmp.splice_from_snapshot(&mask, &jmp_snap, &d)?);
        let active = jmp
            .active_mask()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<bool>()?;
        assert_eq!(active, vec![false, true]);
        let apex = jmp
            .target_apex()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(apex[0].abs() < 1e-6);
        assert!((apex[1] - 0.40).abs() < 1e-6);

        // 3. NullCommand GPU snapshot splice.
        let mut null_cmd = NullCommand;
        assert!(null_cmd.supports_gpu_splice());
        let null_snap = null_cmd.snapshot();
        assert!(null_cmd.splice_from_snapshot(&mask, &null_snap, &d)?);
        Ok(())
    }

    #[test]
    fn adaptive_gait_phase_scales_frequency_with_velocity() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let mut mgr = crate::managers::command_manager::CommandManager::new();
        mgr.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [-0.3, 1.0],
                    lin_vel_y: [-0.3, 0.3],
                    ang_vel_z: [-0.8, 0.8],
                    resample_prob: 0.0,
                    standing_prob: 0.0,
                },
                &d,
            )?),
        );
        mgr.insert(
            "gait_phase",
            Box::new(GaitPhaseCommand::new(
                GaitPhaseCommandParams {
                    frequency: 0.85,
                    stance_ratio: 0.55,
                    phase_offset: 0.5,
                    adaptive_step_length: Some(0.33),
                    min_frequency: 0.65,
                    max_frequency: 1.15,
                },
                dt,
                &d,
            )?),
        );
        mgr.reset_all(5, &model, Mode::Eval, 1.0, Key::seed(7), &d)?;
        let v_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, // clamped to min 0.65 Hz
            0.40, 0.0, 0.0, // 0.40 / 0.66 = 0.606 -> clamped to 0.65 Hz
            0.55, 0.0, 0.0, // 0.55 / 0.66 = 0.8333 Hz
            0.75, 0.0, 0.0, // 0.75 / 0.66 = 1.1364 Hz
            1.20, 0.0, 0.0, // clamped to max 1.15 Hz
        ];
        mgr.get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(v_data, [5, 3]), &d))?;
        let done = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; 5], [5]), &d);
        mgr.step(&done, Mode::Eval, 1.0, Key::seed(9), &d)?;

        let phases = mgr
            .get::<GaitPhaseCommand>("gait_phase")?
            .phase()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let expected_freqs = [0.65_f64, 0.65, 0.55 / 0.66, 0.75 / 0.66, 1.15];
        for (i, &ef) in expected_freqs.iter().enumerate() {
            let expected_phi = (ef * dt) as f32;
            assert!(
                (phases[i] - expected_phi).abs() < 1e-5,
                "world {i}: expected phase {expected_phi}, got {}",
                phases[i]
            );
        }
        Ok(())
    }
}
