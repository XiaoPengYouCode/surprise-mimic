//! Motion-tracking command generator (`MotionCommand`) and reference base controller
//! (`MotionReferenceBaseController`) for `surprise-lab`.

use crate::motion::MotionLibrary;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::sync::Arc;
use surprise_lab::assets::Model;
use surprise_lab::envs::{CommandTermCfg, EnvState, EnvView, Mode, SensorNoiseCfg};
use surprise_lab::managers::{
    BaseController, CommandFactory, CommandManager, CommandResetPose, CommandSnapshot, CommandTerm,
    DeferredMetrics, MetricsManager, masked_mean_rows, parse_params, register_command_term,
};
use surprise_lab::utils::geometry::{
    angle_squared, cat, columns, conjugate, gravity, multiply, part, rotate, yaw,
};
use surprise_lab::{Error as LabError, Result as LabResult};
use surprise_random::{Key, Keys};

/// Key inside [`surprise_lab::managers::CompileContext::extras`] / [`surprise_lab::envs::EnvBuildOptions::extras`]
/// storing the `Arc<MotionLibrary>` consumed by [`MotionCommand`].
pub const EXTRA_MOTION_LIBRARY: &str = "mimic::motion_library";

/// Registry function ID for [`MotionCommand`].
pub const FUNC_MOTION: &str = "mimic::motion";

fn default_anchor_ori_noise() -> f32 {
    0.02
}

fn mimic_err(err: crate::Error) -> LabError {
    LabError::Backend(Box::new(err))
}

fn param_row(xs: &[f64], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
        device,
    )
}

fn canonical_params(value: serde_json::Value) -> serde_json::Value {
    serde_json::to_string(&value)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(value)
}

/// Typed parameters for [`MotionCommand`] (`"mimic::motion"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionCommandParams {
    /// Uniform half-width for actor anchor-orientation noise during training (default `0.02`).
    #[serde(default = "default_anchor_ori_noise")]
    pub anchor_ori_noise: f32,
    /// Per-channel proprioceptive sensor noise half-widths during training.
    #[serde(default)]
    pub sensor_noise: SensorNoiseCfg,
    /// Precompute per-frame post-jump touchdown/settle mask for `soft_landing_absorption`
    /// (`true` for `beni_stunts`).
    #[serde(default)]
    pub compute_settle_mask: bool,
}

impl Default for MotionCommandParams {
    fn default() -> Self {
        Self {
            anchor_ori_noise: default_anchor_ori_noise(),
            sensor_noise: SensorNoiseCfg::default(),
            compute_settle_mask: false,
        }
    }
}

impl MotionCommandParams {
    /// Validates noise half-widths at configuration and compile boundaries.
    pub fn validate(&self) -> LabResult<()> {
        if !self.anchor_ori_noise.is_finite() || self.anchor_ori_noise < 0.0 {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.anchor_ori_noise",
                reason: format!(
                    "anchor_ori_noise must be finite and >= 0, got {}",
                    self.anchor_ori_noise
                ),
            });
        }
        let sn = &self.sensor_noise;
        for (field, val) in [
            ("commands.motion.sensor_noise.joint_pos", sn.joint_pos),
            (
                "commands.motion.sensor_noise.joint_vel_and_ang_vel",
                sn.joint_vel_and_ang_vel,
            ),
            ("commands.motion.sensor_noise.gravity", sn.gravity),
            (
                "commands.motion.sensor_noise.previous_action",
                sn.previous_action,
            ),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(LabError::InvalidConfig {
                    field,
                    reason: format!("expected finite value >= 0, got {val}"),
                });
            }
        }
        Ok(())
    }
}

/// Yaw-aligned tracked body states for motion-tracking reward terms.
#[derive(Clone)]
pub struct AlignedBodies {
    pub actual: Tensor<3>,
    pub reference: Tensor<3>,
    pub ap: Tensor<3>,
    pub aq: Tensor<3>,
    pub av: Tensor<3>,
    pub rv: Tensor<3>,
    pub pa: Tensor<3>,
    pub pr: Tensor<3>,
    pub qa: Tensor<3>,
    pub qr: Tensor<3>,
    pub delta: Tensor<3>,
    pub pos: Tensor<3>,
    pub rot: Tensor<3>,
}

/// Geodesic squared rotation error `[N, B, 1]` between quaternions `q` and `r`,
/// dispatching to `ForestEngine::rotation_error` on untracked forward passes when available.
pub fn rotation_error(view: &EnvView<'_>, q: &Tensor<3>, r: &Tensor<3>) -> LabResult<Tensor<3>> {
    if !q.is_tracked()
        && !r.is_tracked()
        && let Some(forest) = view.forest
    {
        let [n, bodies, _] = q.dims();
        let q_flat = q.clone().reshape([n * bodies, 4]).inner();
        let r_flat = r.clone().reshape([n * bodies, 4]).inner();
        return Ok(forest
            .rotation_error(&q_flat, &r_flat)
            .map_err(|err| LabError::Backend(Box::new(err)))?
            .reshape([n, bodies, 1]));
    }
    Ok(angle_squared(q, r))
}

#[derive(Clone)]
struct MotionCommandSnapshot {
    frames: Vec<u32>,
    noise_keys: Keys,
}

/// Reference motion trajectory command term (`"mimic::motion"`).
///
/// Tracks per-world clip frame indices, per-world reproducible noise keys, tracked body indices,
/// optional post-jump settle masks, and pre-step frame logs for BPTT/prioritized sampling.
pub struct MotionCommand {
    library: Arc<MotionLibrary>,
    frames: Vec<u32>,
    starts: Vec<u32>,
    window_frames: Vec<u32>,
    reset_pool_frames: Option<Vec<u32>>,
    tracked_ids: Tensor<1, Int>,
    torso_tracked: usize,
    pelvis_tracked: Option<usize>,
    foot_tracked: Vec<(usize, f32)>,
    settle_mask: Tensor<1>,
    noise_keys: Keys,
    anchor_ori_noise: f32,
    sensor_noise: SensorNoiseCfg,
    device: Device,
    model_joints: usize,
    vel_mask: Tensor<2>,
    pos_mask: Tensor<2>,
    vel_slot0: Tensor<2>,
    vel_slot1: Tensor<2>,
    has_vel_joints: bool,
}

impl MotionCommand {
    /// Compiles a [`MotionCommand`] from a [`MotionLibrary`], [`Model`], and [`MotionCommandParams`].
    pub fn new(
        library: Arc<MotionLibrary>,
        model: &Model,
        params: &MotionCommandParams,
        device: &Device,
    ) -> LabResult<Self> {
        params.validate()?;
        if library.frames == 0 {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.library",
                reason: "MotionLibrary must contain at least one frame".into(),
            });
        }
        let library = if library.qpos.device() != *device {
            match Arc::try_unwrap(library) {
                Ok(lib) => Arc::new(lib.into_device(device)),
                Err(shared) => Arc::new(MotionLibrary {
                    clips: shared.clips.clone(),
                    frames: shared.frames,
                    qpos: shared.qpos.clone().to_device(device),
                    qvel: shared.qvel.clone().to_device(device),
                    bodies: shared.bodies.clone().to_device(device),
                    goal: shared.goal.clone().to_device(device),
                    last: shared.last.clone(),
                }),
            }
        } else {
            library
        };
        let qpos_cols = library.qpos.dims()[1];
        if qpos_cols != model.qpos() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::new library.qpos",
                expected: format!("[{}, {}]", library.frames, model.qpos()),
                actual: format!("[{}, {qpos_cols}]", library.qpos.dims()[0]),
            });
        }
        let qvel_cols = library.qvel.dims()[1];
        if qvel_cols != model.qvel() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::new library.qvel",
                expected: format!("[{}, {}]", library.frames, model.qvel()),
                actual: format!("[{}, {qvel_cols}]", library.qvel.dims()[0]),
            });
        }

        let torso_tracked = model
            .tracked
            .iter()
            .position(|&id| id == model.torso)
            .ok_or_else(|| LabError::Invalid("torso link is not tracked".into()))?;
        let pelvis_tracked = model.tracked.iter().position(|&id| id == 0);
        let tracked_ids = {
            let ids = model
                .tracked
                .iter()
                .map(|id| i32::try_from(id + 1))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Tensor::from_data(TensorData::new(ids, [model.tracked.len()]), device)
        };
        let foot_tracked: Vec<(usize, f32)> = model
            .tracked
            .iter()
            .enumerate()
            .filter_map(|(ti, &body_id)| {
                let has_foot = model.feet().iter().any(|f| f.body == body_id);
                if !has_foot {
                    return None;
                }
                let sole_offset = model
                    .feet()
                    .iter()
                    .filter(|f| f.body == body_id)
                    .flat_map(|f| f.points.iter().map(move |p| f.radius - p[2]))
                    .fold(0.0_f64, f64::max) as f32;
                Some((ti, sole_offset))
            })
            .collect();

        let model_joints = model.joints();
        let has_vel_joints = model.velocity_joints.iter().any(|&v| v);
        let pos_mask_vals: Vec<f64> = model
            .velocity_joints
            .iter()
            .map(|&v| if v { 0.0 } else { 1.0 })
            .collect();
        let vel_mask_vals: Vec<f64> = model
            .velocity_joints
            .iter()
            .map(|&v| if v { 1.0 } else { 0.0 })
            .collect();
        let vel_indices: Vec<usize> = model
            .velocity_joints
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let mut vel_slot0_vals = vec![0.0; model_joints];
        let mut vel_slot1_vals = vec![0.0; model_joints];
        if let Some(&i0) = vel_indices.first() {
            vel_slot0_vals[i0] = 1.0;
        }
        if let Some(&i1) = vel_indices.get(1) {
            vel_slot1_vals[i1] = 1.0;
        }

        let settle_mask = {
            let total = usize::try_from(library.frames)?;
            let mut mask = vec![0.0f32; total];
            if params.compute_settle_mask && total > 0 {
                let ref_z: Vec<f32> = part(&library.qpos, 2, 1)
                    .squeeze_dim::<1>(1)
                    .try_into_data()?
                    .try_into_vec_as::<f32>()?;
                for clip in &library.clips {
                    let start = usize::try_from(clip.start)?;
                    let end = (start + usize::try_from(clip.frames)?).min(total);
                    let mut seen_airborne = false;
                    for f in start..end {
                        if ref_z[f] > 0.22 {
                            seen_airborne = true;
                        }
                        if !seen_airborne {
                            continue;
                        }
                        let look_end = (f + 15).min(end);
                        let future_max = ref_z[f..look_end]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        if ref_z[f] < 0.155 && future_max < 0.165 {
                            mask[f] = 1.0;
                        }
                    }
                }
            }
            Tensor::from_data(TensorData::new(mask, [total]), device)
        };

        let noise_keys = Keys::root(Key::seed(0), device).split(1)?;

        Ok(Self {
            library,
            frames: Vec::new(),
            starts: Vec::new(),
            window_frames: Vec::new(),
            reset_pool_frames: None,
            tracked_ids,
            torso_tracked,
            pelvis_tracked,
            foot_tracked,
            settle_mask,
            noise_keys,
            anchor_ori_noise: params.anchor_ori_noise,
            sensor_noise: params.sensor_noise,
            device: device.clone(),
            model_joints,
            vel_mask: param_row(&vel_mask_vals, device),
            pos_mask: param_row(&pos_mask_vals, device),
            vel_slot0: param_row(&vel_slot0_vals, device),
            vel_slot1: param_row(&vel_slot1_vals, device),
            has_vel_joints,
        })
    }

    fn frame_ids(frames: &[u32], device: &Device) -> Tensor<1, Int> {
        Tensor::from_data(TensorData::new(frames.to_vec(), [frames.len()]), device)
    }

    /// Reference motion library backing this command term.
    #[must_use]
    pub fn library(&self) -> &Arc<MotionLibrary> {
        &self.library
    }

    /// Active per-world reference frame indices (`len == num_envs`).
    #[must_use]
    pub fn frames(&self) -> &[u32] {
        &self.frames
    }

    /// Advances each active frame index by 1, clamped to its clip end.
    pub fn next_frames(&self) -> LabResult<Vec<u32>> {
        self.frames
            .iter()
            .map(|&f| {
                let end = self.library.clip_end(f).map_err(mimic_err)?;
                Ok(f.saturating_add(1).min(end))
            })
            .collect()
    }

    /// Reference frames aligned with `view.next`: during a physics step transition
    /// (`view.next.steps != view.prev.steps`, i.e., `finish_step` / `step_vjp` before
    /// `CommandManager::step` runs), returns `next_frames()`; otherwise returns `frames()`.
    pub fn target_frames_for_view(&self, view: &EnvView<'_>) -> LabResult<Vec<u32>> {
        if view.next.steps != view.prev.steps {
            self.next_frames()
        } else {
            Ok(self.frames.clone())
        }
    }

    /// Configures start frames for subsequent resets, invalidating any prepared reset pool.
    pub fn set_starts(&mut self, frames: Vec<u32>) -> LabResult<()> {
        if frames.is_empty() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.starts",
                reason: "start frames must be non-empty".into(),
            });
        }
        if !self.frames.is_empty() && frames.len() != self.frames.len() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::set_starts",
                expected: format!("len {}", self.frames.len()),
                actual: format!("len {}", frames.len()),
            });
        }
        for &f in &frames {
            self.library.clip_end(f).map_err(mimic_err)?;
        }
        self.starts = frames;
        self.reset_pool_frames = None;
        Ok(())
    }

    /// Pre-stages reset frame indices for subsequent `reset_all` and `reset_masked` splices.
    pub fn prepare_reset_frames(&mut self, frames: &[u32]) -> LabResult<()> {
        if frames.is_empty() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.reset_pool_frames",
                reason: "reset pool frames must be non-empty".into(),
            });
        }
        if !self.frames.is_empty() && frames.len() != self.frames.len() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::prepare_reset_frames",
                expected: format!("len {}", self.frames.len()),
                actual: format!("len {}", frames.len()),
            });
        }
        for &f in frames {
            self.library.clip_end(f).map_err(mimic_err)?;
        }
        let cloned = frames.to_vec();
        self.reset_pool_frames = Some(cloned.clone());
        self.starts = cloned;
        Ok(())
    }

    /// Drains pre-step reference frame indices accumulated across `CommandTerm::step` calls.
    pub fn drain_window_frames(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.window_frames)
    }

    #[must_use]
    pub fn tracked_ids(&self) -> &Tensor<1, Int> {
        &self.tracked_ids
    }

    #[must_use]
    pub fn torso_tracked(&self) -> usize {
        self.torso_tracked
    }

    #[must_use]
    pub fn pelvis_tracked(&self) -> Option<usize> {
        self.pelvis_tracked
    }

    #[must_use]
    pub fn foot_tracked(&self) -> &[(usize, f32)] {
        &self.foot_tracked
    }

    #[must_use]
    pub fn settle_mask(&self) -> &Tensor<1> {
        &self.settle_mask
    }

    /// Gathers per-world settle indicators `[N]` at `frames`.
    #[must_use]
    pub fn settle_mask_at(&self, frames: &[u32], device: &Device) -> Tensor<1> {
        self.settle_mask
            .clone()
            .select(0, Self::frame_ids(frames, device))
    }

    #[must_use]
    pub fn pos_mask(&self) -> &Tensor<2> {
        &self.pos_mask
    }

    #[must_use]
    pub fn vel_mask(&self) -> &Tensor<2> {
        &self.vel_mask
    }

    #[must_use]
    pub fn vel_slot0(&self) -> &Tensor<2> {
        &self.vel_slot0
    }

    #[must_use]
    pub fn vel_slot1(&self) -> &Tensor<2> {
        &self.vel_slot1
    }

    #[must_use]
    pub fn has_vel_joints(&self) -> bool {
        self.has_vel_joints
    }

    #[must_use]
    pub fn model_joints(&self) -> usize {
        self.model_joints
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn noise_keys(&self) -> &Keys {
        &self.noise_keys
    }

    #[must_use]
    pub fn anchor_ori_noise(&self) -> f32 {
        self.anchor_ori_noise
    }

    #[must_use]
    pub fn sensor_noise(&self) -> &SensorNoiseCfg {
        &self.sensor_noise
    }

    /// Gathers tracked reference body kinematics `[N, B, 13]` at active `frames`.
    #[must_use]
    pub fn reference_bodies(&self, device: &Device) -> Tensor<3> {
        self.reference_bodies_at(&self.frames, device)
    }

    /// Gathers tracked reference body kinematics `[N, B, 13]` at arbitrary `frames`.
    #[must_use]
    pub fn reference_bodies_at(&self, frames: &[u32], device: &Device) -> Tensor<3> {
        self.library
            .bodies
            .clone()
            .select(0, Self::frame_ids(frames, device))
    }

    /// Gathers reference generalized positions `[N, nq]` at active `frames`.
    #[must_use]
    pub fn reference_qpos(&self, device: &Device) -> Tensor<2> {
        self.reference_qpos_at(&self.frames, device)
    }

    /// Gathers reference generalized positions `[N, nq]` at arbitrary `frames`.
    #[must_use]
    pub fn reference_qpos_at(&self, frames: &[u32], device: &Device) -> Tensor<2> {
        self.library
            .qpos
            .clone()
            .select(0, Self::frame_ids(frames, device))
    }

    /// Gathers reference generalized velocities `[N, nv]` at active `frames`.
    #[must_use]
    pub fn reference_qvel(&self, device: &Device) -> Tensor<2> {
        self.reference_qvel_at(&self.frames, device)
    }

    /// Gathers reference generalized velocities `[N, nv]` at arbitrary `frames`.
    #[must_use]
    pub fn reference_qvel_at(&self, frames: &[u32], device: &Device) -> Tensor<2> {
        self.library
            .qvel
            .clone()
            .select(0, Self::frame_ids(frames, device))
    }

    /// Reference PD base setpoint `[N, joints]` at `frames`: position joints take `ref_q_joints`,
    /// while continuous velocity joints (wheels) take `ref_v_joints`.
    #[must_use]
    pub fn base_setpoint_at(&self, frames: &[u32], device: &Device) -> Tensor<2> {
        let q = part(
            &self.reference_qpos_at(frames, device),
            7,
            self.model_joints,
        );
        if self.has_vel_joints {
            let v = part(
                &self.reference_qvel_at(frames, device),
                6,
                self.model_joints,
            );
            q * self.pos_mask.clone() + v * self.vel_mask.clone()
        } else {
            q
        }
    }

    /// Ten future reference goal frames `[N, 10 * goal_channels]`, padded at each clip's end.
    pub fn static_actor_goal(&self, device: &Device) -> LabResult<Tensor<2>> {
        self.static_actor_goal_at(&self.frames, device)
    }

    /// Ten future reference goal frames `[N, 10 * goal_channels]` for explicit `frames`.
    pub fn static_actor_goal_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<2>> {
        let mut ids = Vec::with_capacity(frames.len() * 10);
        for &frame in frames {
            let end = self.library.clip_end(frame).map_err(mimic_err)?;
            ids.extend((0..10).map(|offset| frame.saturating_add(offset).min(end)));
        }
        let goal_channels = self.library.goal.dims()[1];
        Ok(self
            .library
            .goal
            .clone()
            .select(0, Self::frame_ids(&ids, device))
            .reshape([frames.len(), 10 * goal_channels]))
    }

    /// Extracts `(torso_pos [N, 3], torso_quat [N, 4])` from tracked bodies `[N, B, 13]`.
    #[must_use]
    pub fn torso_pose_from_bodies(&self, actual: &Tensor<3>) -> (Tensor<2>, Tensor<2>) {
        let torso = actual
            .clone()
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim::<2>(1);
        (part(&torso, 0, 3), part(&torso, 3, 4))
    }

    /// Computes torso-frame anchor `[rel_pos(3), ori_6d(6)]` (`[N, 9]`) at active `frames`.
    #[must_use]
    pub fn anchor_from_torso(
        &self,
        position: Tensor<2>,
        orientation: Tensor<2>,
        device: &Device,
    ) -> Tensor<2> {
        let reference = self
            .reference_bodies(device)
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim::<2>(1);
        let inv = conjugate(&orientation);
        cat(vec![
            rotate(&inv, &(part(&reference, 0, 3) - position)),
            columns(&multiply(&inv, &part(&reference, 3, 4))),
        ])
    }

    /// Computes (and caches per [`EnvView`] step) yaw-aligned actual and reference tracked body
    /// kinematics using [`EnvView::tracked_bodies`] (100% `ForestEngine::kinematics_vjp`-compatible).
    pub fn anchor_aligned_bodies(&self, view: &EnvView<'_>) -> LabResult<AlignedBodies> {
        view.get_or_try_cache(|| {
            let target_frames = self.target_frames_for_view(view)?;
            let actual = view.tracked_bodies(&self.tracked_ids)?;
            let reference = self.reference_bodies_at(&target_frames, view.device);
            let (ap, aq) = (part(&actual, 0, 3), part(&actual, 3, 4));
            let (rp, rq) = (part(&reference, 0, 3), part(&reference, 3, 4));
            let av = part(&actual, 7, 3);
            let rv = part(&reference, 7, 3);
            let ti = self.torso_tracked;
            let torso = |x: &Tensor<3>| x.clone().slice_dim(1, ti..ti + 1);
            let (pa, pr) = (torso(&ap), torso(&rp));
            let (qa, qr) = (torso(&aq), torso(&rq));
            let delta = yaw(&multiply(&qa, &conjugate(&qr)));
            let origin = cat(vec![part(&pa, 0, 2), part(&pr, 2, 1)]);
            let pos = rotate(&delta, &(rp - pr.clone())) + origin;
            let rot = multiply(&delta, &rq);
            Ok(AlignedBodies {
                actual,
                reference,
                ap,
                aq,
                av,
                rv,
                pa,
                pr,
                qa,
                qr,
                delta,
                pos,
                rot,
            })
        })
    }

    /// Computes (and caches per [`EnvView`] step) `(z_err [N], tilt_err [N])` between
    /// `view.next.qpos` and the target reference frame.
    pub fn term_errors(&self, view: &EnvView<'_>) -> LabResult<(Tensor<1>, Tensor<1>)> {
        #[derive(Clone)]
        struct CachedTermErrors(Tensor<1>, Tensor<1>);
        let cached = view.get_or_try_cache(|| {
            let (z, tilt) = self.compute_term_errors(view)?;
            Ok(CachedTermErrors(z, tilt))
        })?;
        Ok((cached.0, cached.1))
    }

    fn compute_term_errors(&self, view: &EnvView<'_>) -> LabResult<(Tensor<1>, Tensor<1>)> {
        let target_frames = self.target_frames_for_view(view)?;
        let reference = self.reference_qpos_at(&target_frames, view.device);
        let z = (part(&view.next.qpos, 2, 1) - part(&reference, 2, 1))
            .abs()
            .squeeze_dim(1);
        let tilt = (part(&gravity(&part(&view.next.qpos, 3, 4)), 2, 1)
            - part(&gravity(&part(&reference, 3, 4)), 2, 1))
        .abs()
        .squeeze_dim(1);
        Ok((z, tilt))
    }

    /// Computes per-world signed joint tracking errors `q_actual - q_ref` (`[N, joints]`),
    /// masking continuous velocity joints to zero.
    #[must_use]
    pub fn joint_tracking_errors(
        &self,
        qpos: &Tensor<2>,
        frames: &[u32],
        device: &Device,
    ) -> Tensor<2> {
        let reference = self.reference_qpos_at(frames, device);
        let joint_err = part(qpos, 7, self.model_joints) - part(&reference, 7, self.model_joints);
        if self.has_vel_joints {
            joint_err * self.pos_mask.clone()
        } else {
            joint_err
        }
    }
}

impl CommandTerm for MotionCommand {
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
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        if num_envs == 0 {
            return Err(LabError::InvalidConfig {
                field: "commands.num_envs",
                reason: "MotionCommand::reset_all requires num_envs >= 1".into(),
            });
        }
        if self.starts.len() != num_envs {
            self.starts = vec![0; num_envs];
        }
        for &f in &self.starts {
            self.library.clip_end(f).map_err(mimic_err)?;
        }
        self.frames = self.starts.clone();
        self.noise_keys = Keys::root(key.child(5), device).split(num_envs)?;
        let qpos = self.reference_qpos(device);
        let qvel = self.reference_qvel(device);
        Ok(Some(CommandResetPose { qpos, qvel }))
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        let [n] = mask.dims();
        if self.frames.len() != n || done_vec.len() != n {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::reset_masked",
                expected: format!("len {}", self.frames.len()),
                actual: format!("mask={n}, done_vec={}", done_vec.len()),
            });
        }
        let source = self.reset_pool_frames.as_deref().unwrap_or(&self.starts);
        if source.len() != n {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::reset_masked starts",
                expected: format!("len {n}"),
                actual: format!("len {}", source.len()),
            });
        }
        let mut reset_frames = Vec::with_capacity(n);
        for (i, &is_done) in done_vec.iter().enumerate() {
            let target = source[i];
            self.library.clip_end(target).map_err(mimic_err)?;
            reset_frames.push(target);
            if is_done {
                self.frames[i] = target;
            }
        }
        let fresh_keys = Keys::root(key.child(5), device).split(n)?;
        self.noise_keys = self.noise_keys.replace(mask.clone(), &fresh_keys);
        let qpos = self.reference_qpos_at(&reset_frames, device);
        let qvel = self.reference_qvel_at(&reset_frames, device);
        Ok(Some(CommandResetPose { qpos, qvel }))
    }

    fn step(
        &mut self,
        _done: &Tensor<1, Bool>,
        _mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> LabResult<()> {
        self.window_frames.extend_from_slice(&self.frames);
        for frame in &mut self.frames {
            let end = self.library.clip_end(*frame).map_err(mimic_err)?;
            *frame = frame.saturating_add(1).min(end);
        }
        self.noise_keys = self.noise_keys.child(0)?;
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(MotionCommandSnapshot {
            frames: self.frames.clone(),
            noise_keys: self.noise_keys.clone(),
        })
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> LabResult<Box<dyn CommandTerm>> {
        let snap = snapshot
            .downcast_ref::<MotionCommandSnapshot>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid MotionCommand snapshot type".into(),
            })?;
        Ok(Box::new(Self {
            library: Arc::clone(&self.library),
            frames: snap.frames.clone(),
            starts: self.starts.clone(),
            window_frames: Vec::new(),
            reset_pool_frames: self.reset_pool_frames.clone(),
            tracked_ids: self.tracked_ids.clone(),
            torso_tracked: self.torso_tracked,
            pelvis_tracked: self.pelvis_tracked,
            foot_tracked: self.foot_tracked.clone(),
            settle_mask: self.settle_mask.clone(),
            noise_keys: snap.noise_keys.clone(),
            anchor_ori_noise: self.anchor_ori_noise,
            sensor_noise: self.sensor_noise,
            device: self.device.clone(),
            model_joints: self.model_joints,
            vel_mask: self.vel_mask.clone(),
            pos_mask: self.pos_mask.clone(),
            vel_slot0: self.vel_slot0.clone(),
            vel_slot1: self.vel_slot1.clone(),
            has_vel_joints: self.has_vel_joints,
        }))
    }

    fn record_metrics(
        &self,
        state: &EnvState,
        active_mask: Option<&Tensor<1, Bool>>,
        metrics: &MetricsManager,
        deferred: &mut DeferredMetrics,
    ) {
        if !metrics.tracks_tracking_stats() {
            return;
        }
        if self.frames.len() != state.num_envs() {
            return;
        }
        let Ok(target_frames) = self.next_frames() else {
            return;
        };
        let device = state.qpos.device();
        let jerr = self
            .joint_tracking_errors(&state.qpos, &target_frames, &device)
            .inner();
        let jerr_abs = jerr.clone().abs().mean_dim(1).squeeze_dim::<1>(1);
        let jerr_signed = jerr.mean_dim(1).squeeze_dim::<1>(1);
        let stacked: Tensor<2> = Tensor::stack(vec![jerr_abs, jerr_signed], 0);
        let means = masked_mean_rows(&stacked, active_mask);
        deferred.record_mean_batch(
            vec![
                "tracking/joint_abs_err".into(),
                "tracking/joint_signed_err".into(),
            ],
            means,
        );
    }
}

/// Default motion-tracking [`BaseController`] supplying the next reference frame's joint
/// setpoints (`ref_q_joints` for position joints, `ref_v_joints` for velocity joints) so the
/// policy predicts residual corrections on top of the reference clip.
#[derive(Clone)]
pub struct MotionReferenceBaseController {
    base_ctrl: Option<Tensor<2>>,
    model_offset: Tensor<2>,
}

impl MotionReferenceBaseController {
    /// Creates a new [`MotionReferenceBaseController`] bound to `model` on `device`.
    #[must_use]
    pub fn new(model: &Model, device: &Device) -> Self {
        Self {
            base_ctrl: None,
            model_offset: param_row(&model.offset, device),
        }
    }

    fn compute_ctrl(
        &self,
        num_envs: usize,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        if let Some((_, cmd)) = commands.first_of_type::<MotionCommand>() {
            let next_frames = cmd.next_frames()?;
            Ok(cmd.base_setpoint_at(&next_frames, device).inner())
        } else {
            Ok(self.model_offset.clone().repeat_dim(0, num_envs).inner())
        }
    }
}

impl BaseController for MotionReferenceBaseController {
    fn reset_all(
        &mut self,
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn reset_masked(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn step(
        &mut self,
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn current_base_ctrl(&self) -> Option<&Tensor<2>> {
        self.base_ctrl.as_ref()
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(self.base_ctrl.as_ref().map(|t| t.clone().inner()))
    }

    fn clone_with_snapshot(&self, snap: &CommandSnapshot) -> LabResult<Box<dyn BaseController>> {
        let base_ctrl =
            snap.downcast_ref::<Option<Tensor<2>>>()
                .ok_or_else(|| LabError::InvalidConfig {
                    field: "base_controller.snapshot",
                    reason: "invalid MotionReferenceBaseController snapshot type".into(),
                })?;
        Ok(Box::new(Self {
            base_ctrl: base_ctrl.clone(),
            model_offset: self.model_offset.clone(),
        }))
    }
}

/// Builds a declarative [`CommandTermCfg`] for [`MotionCommand`] (`"mimic::motion"`).
#[must_use]
pub fn motion(name: impl Into<String>, params: MotionCommandParams) -> CommandTermCfg {
    let raw = serde_json::to_value(&params).unwrap_or(serde_json::Value::Null);
    CommandTermCfg::new(name, FUNC_MOTION, canonical_params(raw))
}

pub(crate) fn register_terms() {
    register_command_term(
        FUNC_MOTION,
        CommandFactory {
            validate: |raw| {
                let p: MotionCommandParams = parse_params(FUNC_MOTION, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: MotionCommandParams = parse_params(FUNC_MOTION, raw)?;
                let library = ctx.extra_arc::<MotionLibrary>(EXTRA_MOTION_LIBRARY)?;
                Ok(Box::new(MotionCommand::new(
                    library, ctx.model, &p, ctx.device,
                )?))
            }),
        },
    );
}
