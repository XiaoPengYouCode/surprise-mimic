use crate::Result;
use crate::{
    BeniOnnxBase, Fall, Model, MotionLibrary,
    geometry::{
        ChainStep, Kinematics, angle_squared, cat, columns, conjugate, cross, gravity, multiply,
        part, rotate, yaw,
    },
    randomization::{Randomization, sensor_noise},
};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation::relu};
use nabla_env::{
    ActionSpec, ManagerBasedRlEnvCfg, ObsGroupSpec, ObsGroupsSpec, PushEventSpec, PushGate,
    ResetRandomizationParams, RewardTerm, TerminationTerm,
};
use nabla_random::{Key, Keys};
use std::sync::Arc;

#[cfg(feature = "metal")]
use nabla_engine::{Domain, ForestEngine};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

/// Batched simulation state, observation history, and episode metadata.
#[derive(Clone)]
pub struct State {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub warm: Tensor<2>,
    pub history: Tensor<3>,
    pub previous: Tensor<2>,
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
    pub bias: Tensor<2>,
    pub frames: Vec<u32>,
    pub steps: Vec<u32>,
    pub noise_keys: Keys,
    /// Optional precomputed frozen base-policy setpoint for the current step (`[N, joints]`).
    pub base_ctrl: Option<Tensor<2>>,
    /// Optional frozen base-policy recurrent hidden state (`[N, 512]`).
    pub base_hidden: Option<Tensor<2>>,
    /// Optional frozen base-policy previous action (`[N, 7]`).
    pub base_last_action: Option<Tensor<2>>,
}

/// Actor and critic inputs for the current tracking frame.
pub struct Observation {
    pub history: Tensor<2>,
    pub goal: Tensor<2>,
    pub critic: Tensor<2>,
}

pub const TERM_NAMES: [&str; 8] = [
    "body_pos",
    "body_ori",
    "body_lin_vel",
    "body_ang_vel",
    "root_pos",
    "root_ori",
    "action_rate",
    "joint_limit",
];

/// Per-world rewards ordered by [`crate::TERM_NAMES`].
pub struct Terms {
    pub values: Tensor<2>,
}
impl Terms {
    pub fn total(&self) -> Result<Tensor<1>> {
        Ok(self.values.clone().sum_dim(1).squeeze_dim(1))
    }
}

struct ClearanceTarget {
    chain: Vec<ChainStep>,
    center: Tensor<2>,
    axes: [Tensor<2>; 3],
    radius: f32,
}

/// Differentiable tracking task using Burn on the supplied device.
pub struct TrackingTask {
    env_cfg: ManagerBasedRlEnvCfg,
    reset_params: ResetRandomizationParams,
    interval_pushes: Vec<PushEventSpec>,
    obs_spec: ObsGroupsSpec,
    action_spec: ActionSpec,
    library: MotionLibrary,
    model: Model,
    kin: Kinematics,
    device: Device,
    offset: Tensor<2>,
    scale: Tensor<2>,
    lo: Tensor<2>,
    hi: Tensor<2>,
    soft_lo: Tensor<2>,
    soft_hi: Tensor<2>,
    pos_mask: Tensor<2>,
    vel_mask: Tensor<2>,
    vel_slot0: Tensor<2>,
    vel_slot1: Tensor<2>,
    has_vel_joints: bool,
    /// Per-frame `[total_frames]` indicator (`1.0` during post-jump touchdown & settle phase,
    /// `0.0` before takeoff and mid-air) used for differentiable soft-landing absorption rewards.
    settle_mask: Tensor<1>,
    clearance_targets: Vec<ClearanceTarget>,
    base_policy: Option<Arc<BeniOnnxBase>>,
    #[cfg(feature = "metal")]
    forest: Option<Arc<ForestEngine>>,
    tracked_ids: Tensor<1, Int>,
    torso_tracked: usize,
}

fn data<const D: usize>(v: Vec<f32>, dims: [usize; D], d: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, dims), d)
}

impl TrackingTask {
    pub fn new(library: MotionLibrary, d: &Device) -> Result<Self> {
        Self::from_model(library, Model::new()?, d)
    }

    /// Construct a tracking task for an arbitrary [`Model`] using the default clean humanoid config.
    pub fn from_model(library: MotionLibrary, model: Model, d: &Device) -> Result<Self> {
        Self::from_model_with_cfg(
            library,
            model,
            ManagerBasedRlEnvCfg::humanoid_mimic_flat(),
            d,
        )
    }

    /// Construct a tracking task driven by a validated [`ManagerBasedRlEnvCfg`].
    pub fn from_model_with_cfg(
        library: MotionLibrary,
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        d: &Device,
    ) -> Result<Self> {
        env_cfg
            .validate()
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let parameter = |xs: &[f64]| data(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()], d);
        let torso_tracked = model
            .tracked
            .iter()
            .position(|&id| id == model.torso)
            .ok_or_else(|| crate::Error::Invalid("torso link is not tracked".into()))?;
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
        let mut vel_slot0_vals = vec![0.0; model.joints()];
        let mut vel_slot1_vals = vec![0.0; model.joints()];
        if let Some(&i0) = vel_indices.first() {
            vel_slot0_vals[i0] = 1.0;
        }
        if let Some(&i1) = vel_indices.get(1) {
            vel_slot1_vals[i1] = 1.0;
        }
        let clearance_targets = if env_cfg.uses_torso_clearance() {
            model
                .clearance_boxes
                .iter()
                .map(|cb| ClearanceTarget {
                    chain: Kinematics::chain(&model, cb.body, d),
                    center: parameter(&cb.center),
                    axes: [
                        parameter(&cb.axes[0]),
                        parameter(&cb.axes[1]),
                        parameter(&cb.axes[2]),
                    ],
                    radius: cb.radius as f32,
                })
                .collect()
        } else {
            Vec::new()
        };
        let library = library.into_device(d);
        let uses_soft_landing = env_cfg
            .rewards
            .terms
            .iter()
            .any(|t| matches!(t.term, RewardTerm::SoftLandingAbsorption { .. }));
        let settle_mask = {
            let total = usize::try_from(library.frames)?;
            let mut mask = vec![0.0f32; total];
            if uses_soft_landing && total > 0 {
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
            data(mask, [total], d)
        };
        let reset_params = env_cfg.events.reset_params();
        let interval_pushes = env_cfg.events.interval_pushes();
        let obs_spec = ObsGroupsSpec {
            groups: vec![
                ObsGroupSpec {
                    name: "history".into(),
                    dim: model.history_dim(),
                    history_len: 10,
                },
                ObsGroupSpec {
                    name: "goal".into(),
                    dim: model.goal_dim(),
                    history_len: 10,
                },
                ObsGroupSpec {
                    name: "critic".into(),
                    dim: model.critic_dim(),
                    history_len: 1,
                },
            ],
        };
        let action_spec = ActionSpec {
            dim: model.joints(),
        };
        Ok(Self {
            env_cfg,
            reset_params,
            interval_pushes,
            obs_spec,
            action_spec,
            kin: Kinematics::new(&model, d)?,
            offset: parameter(&model.offset),
            scale: parameter(&model.scale),
            lo: parameter(&model.control[0]),
            hi: parameter(&model.control[1]),
            soft_lo: parameter(&model.soft[0]),
            soft_hi: parameter(&model.soft[1]),
            pos_mask: parameter(&pos_mask_vals),
            vel_mask: parameter(&vel_mask_vals),
            vel_slot0: parameter(&vel_slot0_vals),
            vel_slot1: parameter(&vel_slot1_vals),
            has_vel_joints,
            settle_mask,
            clearance_targets,
            base_policy: None,
            #[cfg(feature = "metal")]
            forest: None,
            tracked_ids: {
                let ids = model
                    .tracked
                    .iter()
                    .map(|id| i32::try_from(id + 1))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                Tensor::from_data(TensorData::new(ids, [model.tracked.len()]), d)
            },
            model,
            library,
            device: d.clone(),
            torso_tracked,
        })
    }

    /// Access the active [`ManagerBasedRlEnvCfg`] driving events, rewards, and terminations.
    #[must_use]
    pub fn env_cfg(&self) -> &ManagerBasedRlEnvCfg {
        &self.env_cfg
    }

    #[must_use]
    pub fn obs_spec(&self) -> &ObsGroupsSpec {
        &self.obs_spec
    }

    #[must_use]
    pub fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    /// Maximum episode steps before timeout truncation from the active [`ManagerBasedRlEnvCfg`].
    #[must_use]
    pub fn max_episode_steps(&self) -> u32 {
        self.env_cfg
            .terminations
            .max_episode_steps()
            .unwrap_or(self.env_cfg.sim.episode_max_steps)
    }

    /// Execute any registered `EventMode::Interval` perturbations (such as BeyondMimic-style
    /// `PushRobot`) between training rollout steps. Returns `state` unchanged when none exist.
    pub fn apply_interval_events(
        &self,
        mut state: State,
        done: &Tensor<1, Bool>,
        key: Key,
    ) -> Result<State> {
        if self.interval_pushes.is_empty() {
            return Ok(state);
        }
        let [n, nv] = state.qvel.dims();
        if nv < 6 {
            return Ok(state);
        }
        let d = &self.device;
        let not_done = done.clone().bool_not().unsqueeze_dim::<2>(1);
        for (idx, push) in self.interval_pushes.iter().enumerate() {
            let push_key = Keys::root(key.child(11 + u32::try_from(idx)?), d);
            let trigger = push_key
                .child(0)?
                .uniform(n)?
                .reshape([n, 1])
                .lower_elem(push.prob_per_step);
            let gated = match push.gate {
                PushGate::Always => trigger.bool_and(not_done.clone()),
                PushGate::UprightGrounded {
                    min_up_z,
                    min_z,
                    max_z,
                } => {
                    let z = state.qpos.clone().narrow(1, 2, 1);
                    let qx = state.qpos.clone().narrow(1, 4, 1);
                    let qy = state.qpos.clone().narrow(1, 5, 1);
                    let up_z = (qx.square() + qy.square()) * -2.0 + 1.0;
                    let upright = up_z.greater_elem(min_up_z);
                    let grounded = z.clone().greater_elem(min_z).bool_and(z.lower_elem(max_z));
                    trigger
                        .bool_and(upright)
                        .bool_and(grounded)
                        .bool_and(not_done.clone())
                }
                _ => trigger.bool_and(not_done.clone()),
            };
            let u = push_key.child(1)?.uniform(n * 6)?.reshape([n, 6]) * 2.0 - 1.0;
            let limits = Tensor::from_data(
                TensorData::new(
                    vec![
                        push.lin_vel[0],
                        push.lin_vel[1],
                        push.lin_vel[2],
                        push.ang_vel[0],
                        push.ang_vel[1],
                        push.ang_vel[2],
                    ],
                    [1, 6],
                ),
                d,
            );
            let dv6 = (u * limits).mask_fill(gated.bool_not(), 0.0);
            let dv = if nv > 6 {
                Tensor::cat(vec![dv6, Tensor::zeros([n, nv - 6], d)], 1)
            } else {
                dv6
            };
            state.qvel = state.qvel + dv;
        }
        Ok(state)
    }

    /// Access the robot model metadata & derived observation/action dimensions.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Attach a frozen pretrained upright base policy for Residual RL.
    pub fn with_base_policy(mut self, base: Arc<BeniOnnxBase>) -> Self {
        self.base_policy = Some(base);
        self
    }

    /// Use the generic multi-robot [`ForestEngine`] Metal kernels for kinematics & rotation error.
    #[cfg(feature = "metal")]
    pub fn with_forest_engine(mut self, forest: Arc<ForestEngine>) -> Self {
        self.forest = Some(forest);
        self
    }

    pub fn library(&self) -> &MotionLibrary {
        &self.library
    }

    pub fn action_scale(&self) -> Tensor<1> {
        self.scale.clone().squeeze_dim(0)
    }

    fn ids(&self, frames: &[u32]) -> Tensor<1, Int> {
        Tensor::from_data(
            TensorData::new(frames.to_vec(), [frames.len()]),
            &self.device,
        )
    }

    fn next(&self, frames: &[u32]) -> Result<Vec<u32>> {
        frames
            .iter()
            .map(|&f| Ok(f.saturating_add(1).min(self.library.clip_end(f)?)))
            .collect()
    }

    fn proprio(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        bias: &Tensor<2>,
        previous: &Tensor<2>,
        frames: &[u32],
    ) -> Tensor<2> {
        let joints = self.model.joints();
        let q_rel = part(qpos, 7, joints) - self.offset.clone() + bias.clone();
        let q_rel = if self.has_vel_joints {
            // Repurpose the two unbounded wheel-angle slots to carry torso-frame (dx, dz)
            // spatial offset to the reference trajectory (giving wall-approach distance
            // feedback without changing checkpoint tensor shapes or affecting non-wheeled robots).
            let reference = self
                .library
                .bodies
                .clone()
                .select(0, self.ids(frames))
                .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
                .squeeze_dim(1);
            let (position, orientation) = self.kin.torso_pose(qpos);
            let rel_pos = rotate(
                &conjugate(&orientation),
                &(part(&reference, 0, 3) - position),
            );
            let dx = (part(&rel_pos, 0, 1) * 2.0).clamp(-2.0, 2.0);
            let dz = (part(&rel_pos, 2, 1) * 2.0).clamp(-2.0, 2.0);
            q_rel * self.pos_mask.clone()
                + dx * self.vel_slot0.clone()
                + dz * self.vel_slot1.clone()
        } else {
            q_rel
        };
        cat(vec![
            q_rel,
            part(qvel, 6, joints) * 0.2,
            part(qvel, 3, 3) * 0.5,
            gravity(&part(qpos, 3, 4)),
            previous.clone(),
        ])
    }

    pub fn reset(&self, frames: &[u32], mode: Mode, key: Key) -> Result<State> {
        if frames.is_empty() {
            return Err(crate::Error::Invalid(
                "an environment batch must contain a reference frame".into(),
            ));
        }
        for &frame in frames {
            self.library.clip_end(frame)?;
        }
        let n = frames.len();
        let d = &self.device;
        let joints = self.model.joints();
        let ids = self.ids(frames);
        let qpos = self.library.qpos.clone().select(0, ids.clone());
        let qvel = self.library.qvel.clone().select(0, ids);
        let keys = Keys::root(key, d).split(n)?;
        let (qpos, qvel, friction, com, bias) = match mode {
            Mode::Train => {
                let r = Randomization::sample(
                    &keys,
                    qpos,
                    qvel,
                    &self.soft_lo,
                    &self.soft_hi,
                    self.model.height_scale as f32,
                    &self.reset_params,
                )?;
                (r.qpos, r.qvel, r.friction, r.com, r.bias)
            }
            Mode::Eval => (
                qpos,
                qvel,
                Tensor::ones([n], d),
                Tensor::zeros([n, 3], d),
                Tensor::zeros([n, joints], d),
            ),
        };
        let previous = Tensor::zeros([n, joints], d);
        let mut reading = self.proprio(&qpos, &qvel, &bias, &previous, frames);
        if mode == Mode::Train && self.env_cfg.observations.enable_corruption {
            reading = reading
                + sensor_noise(
                    &keys.child(4)?,
                    joints,
                    &self.env_cfg.observations.sensor_noise,
                )?;
        }
        let noise_keys = keys.child(5)?;
        let (base_ctrl, base_hidden, base_last_action) = if let Some(bp) = &self.base_policy {
            let next_frames = self.next(frames)?;
            let next_ids = self.ids(&next_frames);
            let ref_qpos = self.library.qpos.clone().select(0, next_ids.clone());
            let ref_qvel = self.library.qvel.clone().select(0, next_ids);
            let ref_base = self.base_at(&next_frames);
            let h0 = Tensor::zeros([n, BeniOnnxBase::HIDDEN_DIM], d);
            let a0 = Tensor::zeros([n, BeniOnnxBase::ACT_DIM], d);
            let (bc, bh, ba) = bp.step(&qpos, &qvel, &ref_qpos, &ref_qvel, &ref_base, &h0, &a0);
            (Some(bc), Some(bh), Some(ba))
        } else {
            (None, None, None)
        };
        Ok(State {
            qpos,
            qvel,
            warm: Tensor::zeros([n, self.model.qvel()], d),
            history: reading.unsqueeze_dim(1).repeat_dim(1, 10),
            previous,
            friction,
            com,
            bias,
            frames: frames.to_owned(),
            steps: vec![0; n],
            noise_keys,
            base_ctrl,
            base_hidden,
            base_last_action,
        })
    }

    fn base_at(&self, frames: &[u32]) -> Tensor<2> {
        let ids = self.ids(frames);
        let q = part(
            &self.library.qpos.clone().select(0, ids.clone()),
            7,
            self.model.joints(),
        );
        if self.has_vel_joints {
            let v = part(
                &self.library.qvel.clone().select(0, ids),
                6,
                self.model.joints(),
            );
            q * self.pos_mask.clone() + v * self.vel_mask.clone()
        } else {
            q
        }
    }

    fn base(&self, frames: &[u32]) -> Result<Tensor<2>> {
        Ok(self.base_at(&self.next(frames)?))
    }

    fn base_for(&self, state: &State) -> Result<Tensor<2>> {
        if let Some(bc) = &state.base_ctrl {
            Ok(bc.clone())
        } else {
            self.base(&state.frames)
        }
    }

    fn ctrl(&self, action: &Tensor<2>, base: &Tensor<2>) -> Tensor<2> {
        (action.clone() * self.scale.clone() + base.clone())
            .max_pair(self.lo.clone())
            .min_pair(self.hi.clone())
    }

    fn applied(&self, action: &Tensor<2>, base: &Tensor<2>) -> Tensor<2> {
        (self.ctrl(action, base) - base.clone()) / self.scale.clone()
    }

    pub fn control(&self, state: &State, action: &Tensor<2>) -> Result<Tensor<2>> {
        Ok(self.ctrl(action, &self.base_for(state)?))
    }

    pub fn action_bounds(&self, state: &State) -> Result<(Tensor<2>, Tensor<2>)> {
        let base = self.base_for(state)?;
        Ok((
            (self.lo.clone() - base.clone()) / self.scale.clone(),
            (self.hi.clone() - base) / self.scale.clone(),
        ))
    }

    pub fn advance(
        &self,
        state: &State,
        action: &Tensor<2>,
        physics: (Tensor<2>, Tensor<2>, Tensor<2>),
        mode: Mode,
    ) -> Result<State> {
        let (qpos, qvel, warm) = physics;
        let frames = self.next(&state.frames)?;
        let applied = self.applied(action, &self.base_for(state)?);
        let reading = self.proprio(&qpos, &qvel, &state.bias, &applied, &frames);
        let reading = match mode {
            Mode::Train if self.env_cfg.observations.enable_corruption => {
                reading
                    + sensor_noise(
                        &state.noise_keys.child(1)?,
                        self.model.joints(),
                        &self.env_cfg.observations.sensor_noise,
                    )?
            }
            _ => reading,
        };
        let noise_keys = state.noise_keys.child(0)?;
        let history = Tensor::cat(
            vec![
                state.history.clone().slice_dim(1, 1..10),
                reading.unsqueeze_dim(1),
            ],
            1,
        );
        let (base_ctrl, base_hidden, base_last_action) = if let Some(bp) = &self.base_policy {
            let next_frames = self.next(&frames)?;
            let next_ids = self.ids(&next_frames);
            let ref_qpos = self.library.qpos.clone().select(0, next_ids.clone());
            let ref_qvel = self.library.qvel.clone().select(0, next_ids);
            let ref_base = self.base_at(&next_frames);
            let [n, _] = qpos.dims();
            let d = &self.device;
            let prev_h = state
                .base_hidden
                .clone()
                .unwrap_or_else(|| Tensor::zeros([n, BeniOnnxBase::HIDDEN_DIM], d));
            let prev_a = state
                .base_last_action
                .clone()
                .unwrap_or_else(|| Tensor::zeros([n, BeniOnnxBase::ACT_DIM], d));
            let (bc, bh, ba) = bp.step(
                &qpos, &qvel, &ref_qpos, &ref_qvel, &ref_base, &prev_h, &prev_a,
            );
            (Some(bc), Some(bh), Some(ba))
        } else {
            (None, None, None)
        };
        Ok(State {
            qpos,
            qvel,
            warm,
            history,
            previous: action.clone(),
            friction: state.friction.clone(),
            com: state.com.clone(),
            bias: state.bias.clone(),
            frames,
            steps: state.steps.iter().map(|step| step + 1).collect(),
            noise_keys,
            base_ctrl,
            base_hidden,
            base_last_action,
        })
    }

    pub fn bodies(&self, state: &State) -> Result<Tensor<3>> {
        #[cfg(feature = "metal")]
        if !state.qpos.is_tracked() && !state.qvel.is_tracked() {
            let physical = nabla_engine::State {
                qpos: state.qpos.clone().inner(),
                qvel: state.qvel.clone().inner(),
                warm: state.warm.clone().inner(),
            };
            let domain = Domain {
                friction: state.friction.clone().inner(),
                com: state.com.clone().inner(),
            };
            if let Some(forest) = &self.forest {
                let k = forest.kinematics(&physical, &domain)?;
                return Ok(self.tracked_bodies(k.xpos, k.xquat, k.cvel, k.subtree_com));
            }
        }
        Ok(self.kin.bodies(&state.qpos, &state.qvel))
    }

    /// Select the tracked links and express their linear velocity at each body origin.
    pub fn tracked_bodies(
        &self,
        xpos: Tensor<3>,
        xquat: Tensor<3>,
        cvel: Tensor<3>,
        subtree_com: Tensor<3>,
    ) -> Tensor<3> {
        let root_com = subtree_com.slice_dim(1, 1..2);
        let ids = self.tracked_ids.clone();
        let pos = xpos.select(1, ids.clone());
        let q = xquat.select(1, ids.clone());
        let cvel = cvel.select(1, ids);
        let w = part(&cvel, 0, 3);
        let v = part(&cvel, 3, 3) - cross(&(pos.clone() - root_com), &w);
        cat(vec![pos, q, v, w])
    }

    /// Ten 68-channel reference frames padded with the clip's last frame.
    pub fn static_actor_goal(&self, frames: &[u32]) -> Result<Tensor<2>> {
        let mut ids = Vec::with_capacity(frames.len() * 10);
        for &frame in frames {
            let end = self.library.clip_end(frame)?;
            ids.extend((0..10).map(|offset| frame.saturating_add(offset).min(end)));
        }
        Ok(self
            .library
            .goal
            .clone()
            .select(0, self.ids(&ids))
            .reshape([frames.len(), 10 * self.model.goal_channels()]))
    }

    fn anchor(&self, state: &State) -> Result<Tensor<2>> {
        let reference = self
            .library
            .bodies
            .clone()
            .select(0, self.ids(&state.frames))
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim(1);
        let (position, orientation) = self.kin.torso_pose(&state.qpos);
        let inv = conjugate(&orientation);
        Ok(cat(vec![
            rotate(&inv, &(part(&reference, 0, 3) - position)),
            columns(&multiply(&inv, &part(&reference, 3, 4))),
        ]))
    }

    fn critic(&self, state: &State, anchor: &Tensor<2>, goal: Tensor<2>) -> Result<Tensor<2>> {
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let applied = if self.base_policy.is_some() {
            self.applied(&state.previous, &self.base_for(state)?)
        } else {
            let prev_frames: Vec<_> = state.frames.iter().map(|f| f.saturating_sub(1)).collect();
            self.applied(&state.previous, &self.base(&prev_frames)?)
        };
        let proprio = self.proprio(
            &state.qpos,
            &state.qvel,
            &state.bias,
            &applied,
            &state.frames,
        );
        let linear = rotate(
            &conjugate(&yaw(&part(&state.qpos, 3, 4))),
            &part(&state.qvel, 0, 3),
        );
        Ok(cat(vec![
            proprio,
            goal,
            part(&state.qpos, 2, 1) - part(&reference, 2, 1),
            linear,
            anchor.clone(),
            (state.friction.clone().unsqueeze_dim(1) - 0.75) / 0.45,
            state.bias.clone() * 100.,
            state.com.clone() * 20.,
        ]))
    }

    pub fn critic_obs(&self, state: &State) -> Result<Tensor<2>> {
        let anchor = self.anchor(state)?;
        let goal = cat(vec![
            self.static_actor_goal(&state.frames)?,
            part(&anchor, 3, 6),
        ]);
        self.critic(state, &anchor, goal)
    }

    fn orientation_noise(&self, orientation: Tensor<2>, mode: Mode, key: Key) -> Result<Tensor<2>> {
        let half = f64::from(self.env_cfg.observations.anchor_ori_noise);
        if mode == Mode::Eval || !self.env_cfg.observations.enable_corruption || half == 0.0 {
            return Ok(orientation);
        }
        let keys = Keys::root(key, &self.device).split(orientation.dims()[0])?;
        Ok(orientation + (keys.uniform(6)? * 2. - 1.) * half)
    }

    pub fn actor_orientation(&self, state: &State, mode: Mode, key: Key) -> Result<Tensor<2>> {
        self.orientation_noise(part(&self.anchor(state)?, 3, 6), mode, key)
    }

    pub fn eval_actor_inputs(&self, state: &State) -> Result<(Tensor<2>, Tensor<2>)> {
        let orientation = part(&self.anchor(state)?, 3, 6);
        let goal = cat(vec![self.static_actor_goal(&state.frames)?, orientation]);
        Ok((
            state
                .history
                .clone()
                .reshape([state.frames.len(), 10 * self.model.proprio_channels()]),
            goal,
        ))
    }

    pub fn observe(&self, state: &State, mode: Mode, key: Key) -> Result<Observation> {
        let anchor = self.anchor(state)?;
        let reference = self.static_actor_goal(&state.frames)?;
        let orientation = part(&anchor, 3, 6);
        let critic = self.critic(
            state,
            &anchor,
            cat(vec![reference.clone(), orientation.clone()]),
        )?;
        let orientation = self.orientation_noise(orientation, mode, key)?;
        Ok(Observation {
            history: state
                .history
                .clone()
                .reshape([state.frames.len(), 10 * self.model.proprio_channels()]),
            goal: cat(vec![reference, orientation]),
            critic,
        })
    }

    fn term_errors(&self, state: &State) -> (Tensor<1>, Tensor<1>) {
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let z = (part(&state.qpos, 2, 1) - part(&reference, 2, 1))
            .abs()
            .squeeze_dim(1);
        let tilt = (part(&gravity(&part(&state.qpos, 3, 4)), 2, 1)
            - part(&gravity(&part(&reference, 3, 4)), 2, 1))
        .abs()
        .squeeze_dim(1);
        (z, tilt)
    }

    fn finite(&self, state: &State) -> Tensor<1, Bool> {
        cat(vec![state.qpos.clone(), state.qvel.clone()])
            .is_finite()
            .all_dim(1)
            .squeeze_dim(1)
    }

    /// Minimum world-Z clearance of all upper-body / torso collision primitives.
    /// Returns `None` when `clearance_boxes` is empty (e.g. embedded G1 golden model).
    pub fn torso_clearance(&self, state: &State) -> Option<Tensor<1>> {
        if self.clearance_targets.is_empty() {
            return None;
        }
        let mut min_z: Option<Tensor<1>> = None;
        for target in &self.clearance_targets {
            let (pos, q) = Kinematics::eval_chain(&state.qpos, &target.chain);
            // Third row of R_body in local coordinates: R^T * [0, 0, +1] = -gravity(q).
            let rz = -gravity(&q);
            let cz = (rz.clone() * target.center.clone()).sum_dim(1);
            let mut ext =
                ((rz.clone() * target.axes[0].clone()).sum_dim(1).square() + 1e-10).sqrt();
            ext = ext + ((rz.clone() * target.axes[1].clone()).sum_dim(1).square() + 1e-10).sqrt();
            ext = ext + ((rz * target.axes[2].clone()).sum_dim(1).square() + 1e-10).sqrt();
            let z = (part(&pos, 2, 1) + cz - ext - target.radius).squeeze_dim(1);
            min_z = Some(match min_z {
                Some(prev) => prev.min_pair(z),
                None => z,
            });
        }
        min_z
    }

    pub fn penalty(&self, state: &State) -> Result<Tensor<1>> {
        let n = state.frames.len();
        let dt = self.env_cfg.sim.control_dt;
        let (z, tilt) = self.term_errors(state);
        let mut pen = Tensor::zeros([n], &self.device);
        for entry in &self.env_cfg.rewards.terms {
            match entry.term {
                RewardTerm::TermBarrier {
                    height_margin,
                    height_scale,
                    tilt_margin,
                    tilt_scale,
                } => {
                    pen = pen
                        + ((relu(z.clone() - height_margin) / height_scale).square()
                            + (relu(tilt.clone() - tilt_margin) / tilt_scale).square())
                            * (dt * entry.weight);
                }
                RewardTerm::TorsoClearancePenalty {
                    margin,
                    linear,
                    quadratic,
                } => {
                    if let Some(clear) = self.torso_clearance(state) {
                        let violation = relu(clear.mul_scalar(-1.0).add_scalar(margin)) / margin;
                        let clear_pen = (violation.clone() * linear
                            + violation.square() * quadratic)
                            * entry.weight;
                        pen = pen + clear_pen;
                    }
                }
                RewardTerm::SoftLandingAbsorption {
                    rebound_v,
                    rebound_std,
                    rebound_w,
                    overshoot_z,
                    overshoot_std,
                    overshoot_w,
                    calm_std,
                    calm_w,
                    leg_speed_limit,
                    leg_speed_scale,
                    leg_speed_w,
                } => {
                    let settle = self.settle_mask.clone().select(0, self.ids(&state.frames));
                    let vz = part(&state.qvel, 2, 1).squeeze_dim::<1>(1);
                    let actual_z = part(&state.qpos, 2, 1).squeeze_dim::<1>(1);
                    let soft_rebound = (relu(vz.clone() - rebound_v).square()
                        * (-1.0 / (rebound_std * rebound_std)))
                        .exp()
                        * rebound_w;
                    let soft_overshoot = (relu(actual_z - overshoot_z).square()
                        * (-1.0 / (overshoot_std * overshoot_std)))
                        .exp()
                        * overshoot_w;
                    let soft_calm = (vz.square() * (-1.0 / (calm_std * calm_std))).exp() * calm_w;
                    let leg_qv = part(&state.qvel, 6, self.model.joints()) * self.pos_mask.clone();
                    let speed_excess = (relu(leg_qv.abs() - leg_speed_limit) / leg_speed_scale)
                        .square()
                        .sum_dim(1)
                        .squeeze_dim::<1>(1)
                        * leg_speed_w;
                    pen = pen
                        + ((soft_rebound + soft_overshoot + soft_calm) * settle + speed_excess)
                            * entry.weight;
                }
                _ => {}
            }
        }
        Ok(pen)
    }

    pub fn ends(&self, state: &State) -> Result<(Tensor<1, Bool>, Tensor<1, Bool>)> {
        let n = state.frames.len();
        let (z, tilt) = self.term_errors(state);
        let mut terminated =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), &self.device);
        let mut check_clip_end = false;
        for entry in &self.env_cfg.terminations.terms {
            match entry.term {
                TerminationTerm::HeightError { threshold } => {
                    terminated = terminated.bool_or(z.clone().greater_elem(threshold));
                }
                TerminationTerm::TiltError { threshold } => {
                    terminated = terminated.bool_or(tilt.clone().greater_elem(threshold));
                }
                TerminationTerm::NonFiniteState => {
                    terminated = terminated.bool_or(self.finite(state).bool_not());
                }
                TerminationTerm::TorsoClearance { min_clearance } => {
                    if let Some(clear) = self.torso_clearance(state) {
                        terminated = terminated.bool_or(clear.lower_elem(min_clearance));
                    }
                }
                TerminationTerm::ClipEnd => {
                    check_clip_end = true;
                }
                TerminationTerm::MaxEpisodeSteps { .. } => {}
                _ => {}
            }
        }
        let truncated = if check_clip_end {
            state
                .frames
                .iter()
                .map(|&f| Ok(f >= self.library.clip_end(f)?))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![false; n]
        };
        Ok((
            terminated,
            Tensor::from_data(TensorData::new(truncated, [n]), &self.device),
        ))
    }

    pub fn eval_errors(&self, state: &State) -> Result<(Tensor<2>, Vec<Option<Fall>>)> {
        let n = state.frames.len();
        let (height_err, tilt_err) = self.term_errors(state);
        let mut height_bad =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), &self.device);
        let mut tilt_bad =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), &self.device);
        let mut check_finite = false;
        for entry in &self.env_cfg.terminations.terms {
            match entry.term {
                TerminationTerm::HeightError { threshold } => {
                    height_bad = height_bad.bool_or(height_err.clone().greater_elem(threshold));
                }
                TerminationTerm::TiltError { threshold } => {
                    tilt_bad = tilt_bad.bool_or(tilt_err.clone().greater_elem(threshold));
                }
                TerminationTerm::TorsoClearance { min_clearance } => {
                    if let Some(clear) = self.torso_clearance(state) {
                        height_bad = height_bad.bool_or(clear.lower_elem(min_clearance));
                    }
                }
                TerminationTerm::NonFiniteState => {
                    check_finite = true;
                }
                TerminationTerm::ClipEnd | TerminationTerm::MaxEpisodeSteps { .. } => {}
                _ => {}
            }
        }
        let height = height_bad.try_into_data()?.try_into_vec_as::<bool>()?;
        let tilt = tilt_bad.try_into_data()?.try_into_vec_as::<bool>()?;
        let finite = if check_finite {
            self.finite(state)
                .try_into_data()?
                .try_into_vec_as::<bool>()?
        } else {
            vec![true; n]
        };
        let falls = height
            .into_iter()
            .zip(tilt)
            .zip(finite)
            .map(|((h, t), ok)| match (h, t, ok) {
                (true, true, _) => Some(Fall::Both),
                (true, false, _) => Some(Fall::Height),
                (false, true, _) => Some(Fall::Tilt),
                (false, false, false) => Some(Fall::Nonfinite),
                (false, false, true) => None,
            })
            .collect();
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let joints = self.model.joints();
        let joint_err = part(&state.qpos, 7, joints) - part(&reference, 7, joints);
        let joint_err = if self.has_vel_joints {
            joint_err * self.pos_mask.clone()
        } else {
            joint_err
        };
        Ok((joint_err, falls))
    }

    fn change(&self, state: &State, action: &Tensor<2>) -> Result<Tensor<2>> {
        let base = self.base(&state.frames)?;
        let now = self.base_at(&state.frames);
        let fresh: Vec<_> = state.steps.iter().map(|&step| step == 0).collect();
        let fresh = Tensor::<2, Bool>::from_data(
            TensorData::new(fresh, [state.steps.len(), 1]),
            &self.device,
        );
        let same = state
            .history
            .clone()
            .equal(state.history.clone().slice_dim(1, 0..1))
            .reshape([state.steps.len(), 10 * self.model.proprio_channels()])
            .all_dim(1);
        let rest = state.previous.clone().equal_elem(0.).all_dim(1);
        let reset = fresh.bool_or(same.bool_and(rest));
        if self.base_policy.is_some() {
            let running = action.clone() - state.previous.clone();
            return Ok(running.mask_where(reset.expand(action.dims()), action.clone()));
        }
        let delta = if self.has_vel_joints {
            (base.clone() - now) * self.pos_mask.clone()
        } else {
            base.clone() - now
        };
        let first_delta = if self.has_vel_joints {
            (base - self.offset.clone()) * self.pos_mask.clone()
        } else {
            base - self.offset.clone()
        };
        let first = action.clone() + first_delta / self.scale.clone();
        let running = action.clone() - state.previous.clone() + delta / self.scale.clone();
        Ok(running.mask_where(reset.expand(action.dims()), first))
    }

    fn rotation_error(&self, q: &Tensor<3>, r: &Tensor<3>) -> Result<Tensor<3>> {
        #[cfg(feature = "metal")]
        if !q.is_tracked() && !r.is_tracked() {
            let [n, bodies, _] = q.dims();
            let q = q.clone().reshape([n * bodies, 4]).inner();
            let r = r.clone().reshape([n * bodies, 4]).inner();
            if let Some(forest) = &self.forest {
                return Ok(forest.rotation_error(&q, &r)?.reshape([n, bodies, 1]));
            }
        }
        Ok(angle_squared(q, r))
    }

    pub fn reward(&self, previous: &State, state: &State, action: &Tensor<2>) -> Result<Terms> {
        self.reward_from_bodies(previous, state, action, self.bodies(state)?)
    }

    /// Compute reward using the tracked links for the reached state.
    pub fn reward_from_bodies(
        &self,
        previous: &State,
        state: &State,
        action: &Tensor<2>,
        actual: Tensor<3>,
    ) -> Result<Terms> {
        let reference = self
            .library
            .bodies
            .clone()
            .select(0, self.ids(&state.frames));
        let (ap, aq) = (part(&actual, 0, 3), part(&actual, 3, 4));
        let (rp, rq) = (part(&reference, 0, 3), part(&reference, 3, 4));
        let torso = |x: &Tensor<3>| {
            x.clone()
                .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
        };
        let (pa, pr) = (torso(&ap), torso(&rp));
        let (qa, qr) = (torso(&aq), torso(&rq));
        let delta = yaw(&multiply(&qa, &conjugate(&qr)));
        let origin = cat(vec![part(&pa, 0, 2), part(&pr, 2, 1)]);
        let pos = rotate(&delta, &(rp - pr.clone())) + origin;
        let rot = multiply(&delta, &rq);
        let dt = self.env_cfg.sim.control_dt;
        let err =
            |a: Tensor<3>, b: Tensor<3>| (a - b).square().sum_dim(2).mean_dim(1).squeeze_dim(2);
        let term = |x: Tensor<2>, std: f64, w: f64| (x * (-1. / (std * std))).exp() * (dt * w);
        let mut bp = (0.3, 0.0);
        let mut bo = (0.4, 0.0);
        let mut bv = (1.0, 0.0);
        let mut bw = (314.0 / 100.0, 0.0);
        let mut rp = (0.3, 0.0);
        let mut ro = (0.4, 0.0);
        let mut act_w = 0.0;
        let mut lim_w = 0.0;
        for entry in &self.env_cfg.rewards.terms {
            match entry.term {
                RewardTerm::BodyPos { std } => bp = (std, entry.weight),
                RewardTerm::BodyOri { std } => bo = (std, entry.weight),
                RewardTerm::BodyLinVel { std } => bv = (std, entry.weight),
                RewardTerm::BodyAngVel { std } => bw = (std, entry.weight),
                RewardTerm::RootPos { std } => rp = (std, entry.weight),
                RewardTerm::RootOri { std } => ro = (std, entry.weight),
                RewardTerm::ActionRate => act_w = entry.weight,
                RewardTerm::JointLimit => lim_w = entry.weight,
                _ => {}
            }
        }
        let q = part(&state.qpos, 7, self.model.joints());
        let limit = (relu(q.clone() - self.soft_hi.clone()) + relu(self.soft_lo.clone() - q))
            .sum_dim(1)
            * (dt * lim_w);
        let pos_std = bp.0 * self.model.height_scale.sqrt().max(0.35);
        let vel_std = bv.0 * self.model.height_scale.sqrt().max(0.45);
        let values = cat(vec![
            term(err(ap, pos), pos_std, bp.1),
            term(
                self.rotation_error(&rot, &aq)?.mean_dim(1).squeeze_dim(2),
                bo.0,
                bo.1,
            ),
            term(
                err(part(&actual, 7, 3), part(&reference, 7, 3)),
                vel_std,
                bv.1,
            ),
            term(
                err(part(&actual, 10, 3), part(&reference, 10, 3)),
                bw.0,
                bw.1,
            ),
            term(err(pa, pr), rp.0, rp.1),
            term(self.rotation_error(&qa, &qr)?.squeeze_dim(2), ro.0, ro.1),
            self.change(previous, action)?.square().sum_dim(1) * (dt * act_w),
            limit,
        ]);
        Ok(Terms { values })
    }
}
