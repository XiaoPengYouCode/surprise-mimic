//! Isaac Lab-aligned [`crate::envs::VecEnv`] and [`crate::envs::DiffVecEnv`] runtime environment.
//!
//! [`ManagerBasedRlEnv`] is the single unified runtime for all manager-based RL environments
//! (locomotion, jump, stand-up, RMA, motion tracking, and custom user tasks). It directly
//! composes all nine peer managers ([`CommandManager`], [`ActionManager`], [`ObsManager`],
//! [`SensorManager`], [`EventManager`], [`RewardManager`], [`TerminationManager`],
//! [`CurriculumManager`], [`MetricsManager`]), per-group [`ObsHistory`] ring buffers,
//! optional [`BaseController`] residual policies, per-world [`PhysicsDrBatch`], and a
//! pluggable [`PhysicsBackend`] supporting exact multi-step BPTT.

use crate::assets::model::Model;
use crate::envs::env_state::EnvState;
use crate::envs::env_view::{
    ClearanceTarget, DetachedStepCache, EnvView, KinematicsLeaves, compile_clearance_targets,
};
use crate::envs::manager_based_rl_env_cfg::{
    EventMode, ManagerBasedRlEnvCfg, StartupRandomizationParams,
};
use crate::envs::mdp::commands::{JumpCommand, UniformVelocityCommand};
use crate::envs::vec_env::{
    ActionSpec, CurriculumSnapshot, DiffVecEnv, Mode, ObsBatch, ObsGroupsSpec, StepGrads,
    StepOutput, VecEnv,
};
use crate::error::{Error, Result};
use crate::managers::action_manager::{ActionManager, ActionState, BaseController};
use crate::managers::command_manager::{CommandManager, CommandResetPose, CommandSnapshot};
use crate::managers::curriculum_cfg::CurriculumState;
use crate::managers::curriculum_manager::{CurriculumManager, EpisodeTerrainStats};
use crate::managers::custom_terms::{CustomEventEntry, CustomTerms};
use crate::managers::event_manager::EventManager;
use crate::managers::metrics_manager::{
    DeferredMetrics, MetricsManager, masked_max_1d, masked_mean_1d, masked_mean_rows,
};
use crate::managers::observation_manager::{ObsHistory, ObsManager, TerrainSampler};
use crate::managers::reward_manager::{CompiledRewardTerm, RewardManager};
use crate::managers::term_registry::{self, CompileContext};
use crate::managers::termination_manager::{CompiledTerminationTerm, TerminationManager};
use crate::sensors::sensor_manager::{SensorManager, SensorReadings, SensorState};
use crate::terrains::{GeneratedTerrain, TerrainCfg};
use crate::utils::geometry::{Kinematics, cat, part};
use crate::utils::randomization::{PhysicsDrBatch, Randomization};
use burn::tensor::{Bool, Device, Gradients, Tensor, TensorData};
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};

pub use surprise_engine::{Domain, PhysicsDr, State as Physics, StepResult};

/// Minimal physics engine abstraction allowing [`ManagerBasedRlEnv`] to run identically
/// against Metal [`surprise_engine::ForestEngine`] or CPU test doubles.
pub trait PhysicsBackend {
    type Tape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult>;

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)>;

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)>;

    /// Compute forward rigid-body kinematics when supported by the backend (default `Ok(None)`).
    fn kinematics(
        &self,
        _state: &Physics,
        _domain: &Domain,
    ) -> Result<Option<surprise_engine::Kinematics>> {
        Ok(None)
    }

    /// Backpropagate kinematics sensitivities into `(dq, dv)` when supported (default `Ok(None)`).
    fn kinematics_vjp(
        &self,
        _state: &Physics,
        _domain: &Domain,
        _grad: &surprise_engine::Kinematics,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        Ok(None)
    }
}

impl PhysicsBackend for Arc<surprise_engine::ForestEngine> {
    type Tape = surprise_engine::ForestTape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        Ok(self.as_ref().forward_with_dr(state, ctrl, domain, dr)?)
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)> {
        Ok(self.as_ref().step_with_dr(state, ctrl, domain, dr)?)
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Ok(self
            .as_ref()
            .vjp_with_dr(tape, domain, dr, dq_out, dv_out)?)
    }

    fn kinematics(
        &self,
        state: &Physics,
        domain: &Domain,
    ) -> Result<Option<surprise_engine::Kinematics>> {
        Ok(Some(self.as_ref().kinematics(state, domain)?))
    }

    fn kinematics_vjp(
        &self,
        state: &Physics,
        domain: &Domain,
        grad: &surprise_engine::Kinematics,
    ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
        Ok(Some(self.as_ref().kinematics_vjp(state, domain, grad)?))
    }
}

/// Optional runtime extensions and user hooks passed to [`ManagerBasedRlEnv::with_options`].
#[derive(Default)]
pub struct EnvBuildOptions {
    /// Open extension bag forwarded to [`CompileContext::extras`] so downstream task plugins
    /// can inject domain-specific runtime resources.
    pub extras: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    /// User-supplied differentiable observation, reward, termination, and event closures.
    pub custom: CustomTerms,
    /// Optional frozen/residual base controller supplying dynamic per-step PD setpoints.
    pub base_controller: Option<Box<dyn BaseController>>,
    /// Optional Metal [`surprise_engine::ForestEngine`] handle for lazy [`EnvView`] FK queries.
    pub forest: Option<Arc<surprise_engine::ForestEngine>>,
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.0)
}

fn leaf<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    t.clone().inner().autodiff().require_grad()
}

fn gradient_opt<const D: usize>(t: &Tensor<D>, g: Option<&Gradients>) -> Tensor<D> {
    g.and_then(|grads| t.grad(grads))
        .unwrap_or_else(|| t.zeros_like().inner())
}

fn dot<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>) -> Tensor<1> {
    (lhs * rhs).sum()
}

fn epoch_key(seed: u64, salt: u32, counter: u64) -> Key {
    Key::seed(seed)
        .child(salt)
        .child((counter >> 32) as u32)
        .child(counter as u32)
}

fn bool_vec(mask: &Tensor<1, Bool>) -> Result<Vec<bool>> {
    Ok(mask.clone().try_into_data()?.try_into_vec_as::<bool>()?)
}

fn read_xy(qpos: &Tensor<2>) -> Result<Vec<[f32; 2]>> {
    let flat = part(qpos, 0, 2).try_into_data()?.try_into_vec_as::<f32>()?;
    Ok(flat.as_chunks::<2>().0.to_vec())
}

fn param_row(values: &[f64], device: &Device) -> Tensor<2> {
    let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Tensor::from_data(TensorData::new(data, [1, values.len()]), device)
}

fn splice_tensor_2(mask: &Tensor<1, Bool>, fresh: &Tensor<2>, current: Tensor<2>) -> Tensor<2> {
    let m = mask.clone().unsqueeze_dim::<2>(1).expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn splice_tensor_3(mask: &Tensor<1, Bool>, fresh: &Tensor<3>, current: Tensor<3>) -> Tensor<3> {
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn splice_kinematics(
    mask: &Tensor<1, Bool>,
    fresh: &surprise_engine::Kinematics,
    current: surprise_engine::Kinematics,
) -> surprise_engine::Kinematics {
    surprise_engine::Kinematics {
        qpos: splice_tensor_2(mask, &fresh.qpos, current.qpos),
        xpos: splice_tensor_3(mask, &fresh.xpos, current.xpos),
        xquat: splice_tensor_3(mask, &fresh.xquat, current.xquat),
        cvel: splice_tensor_3(mask, &fresh.cvel, current.cvel),
        subtree_com: splice_tensor_3(mask, &fresh.subtree_com, current.subtree_com),
    }
}

fn fk_to_leaves(fk: &surprise_engine::Kinematics) -> KinematicsLeaves {
    KinematicsLeaves {
        xpos: fk.xpos.clone(),
        xquat: fk.xquat.clone(),
        cvel: fk.cvel.clone(),
        subtree_com: fk.subtree_com.clone(),
    }
}

fn fk_to_diff_leaves(fk: &surprise_engine::Kinematics) -> (Tensor<2>, KinematicsLeaves) {
    (
        fk.qpos.clone(),
        KinematicsLeaves {
            xpos: leaf(&fk.xpos),
            xquat: leaf(&fk.xquat),
            cvel: leaf(&fk.cvel),
            subtree_com: leaf(&fk.subtree_com),
        },
    )
}

fn mask_rows_zero(mask: &Tensor<1, Bool>, t: &Tensor<2>) -> Tensor<2> {
    let rows = mask.clone().unsqueeze_dim::<2>(1).expand(t.dims());
    t.clone().mask_fill(rows, 0.0)
}

fn to_engine_dr(dr: Option<&PhysicsDrBatch>) -> Option<PhysicsDr> {
    dr.map(|b| PhysicsDr {
        params: b.params.clone(),
    })
}

fn max_episode_steps_from_cfg(cfg: &ManagerBasedRlEnvCfg) -> u32 {
    cfg.terminations
        .terms
        .iter()
        .find_map(|entry| {
            entry
                .params
                .get("max_steps")
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
        })
        .unwrap_or(cfg.sim.episode_max_steps)
}

/// Folds a stacked observation gradient (`[N, L * D]`) together with contiguous pending gradients
/// from future steps (`pending`: `[N, (L - 1) * D]`, oldest-to-newest) into:
/// - `d_current_frame`: total sensitivity on the current frame `f_t` (`[N, D]`)
/// - `next_pending`: updated contiguous pending gradients `[N, (L - 1) * D]` for frames
///   `[f_{t-(L-1)} .. f_{t-1}]`
///
/// When `was_reset` is `Some(mask)`, worlds where `mask[i]` is true had all `L` history slots
/// filled with `f_t` via [`ObsHistory::reset`], so all `L` slices accumulate into `f_t` and
/// their carried `next_pending` slices are zeroed out.
fn fold_history_grad(
    stacked_grad: Option<&Tensor<2>>,
    pending: Option<Tensor<2>>,
    history_len: usize,
    frame_dim: usize,
    was_reset: Option<&Tensor<1, Bool>>,
    num_envs: usize,
    device: &Device,
) -> (Option<Tensor<2>>, Option<Tensor<2>>) {
    if history_len <= 1 {
        return (stacked_grad.cloned(), None);
    }
    let slots = history_len - 1;
    let pend_cols = slots * frame_dim;
    let pending = pending.filter(|p| p.dims() == [num_envs, pend_cols]);
    if stacked_grad.is_none() && pending.is_none() {
        return (None, None);
    }

    if let Some((d_frame, next_pending)) = surprise_engine::fold_history_grad_metal(
        stacked_grad,
        pending.as_ref(),
        was_reset,
        history_len,
        frame_dim,
        num_envs,
    ) {
        return (Some(d_frame), Some(next_pending));
    }

    // Generic Burn fallback (CPU / Flex / autodiff-tracked inputs).
    let zero_frame = || Tensor::zeros([num_envs, frame_dim], device);
    let newest_pending = pending
        .as_ref()
        .map(|p| p.clone().slice_dim(1, (slots - 1) * frame_dim..pend_cols));
    let older_pending = (slots > 1)
        .then(|| {
            pending
                .as_ref()
                .map(|p| p.clone().slice_dim(1, 0..(slots - 1) * frame_dim))
        })
        .flatten();

    let (d_current, next_pending) = match stacked_grad {
        Some(grad) => {
            let mut d_frame = grad
                .clone()
                .slice_dim(1, slots * frame_dim..history_len * frame_dim);
            if let Some(p) = &newest_pending {
                d_frame = d_frame + p.clone();
            }

            let mut np = grad.clone().slice_dim(1, 0..pend_cols);
            if let Some(older) = &older_pending {
                let first = np.clone().slice_dim(1, 0..frame_dim);
                let rest = np.slice_dim(1, frame_dim..pend_cols) + older.clone();
                np = cat(vec![first, rest]);
            }

            if let Some(reset_mask) = was_reset {
                let mut reset_sum = grad.clone().slice_dim(1, 0..frame_dim);
                for slot in 1..history_len {
                    reset_sum = reset_sum
                        + grad
                            .clone()
                            .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                }
                if let Some(p) = &pending {
                    for slot in 0..slots {
                        reset_sum = reset_sum
                            + p.clone()
                                .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                    }
                }
                d_frame = splice_tensor_2(reset_mask, &reset_sum, d_frame);
                np = mask_rows_zero(reset_mask, &np);
            }

            (Some(d_frame), np)
        }
        None => {
            let mut d_frame = newest_pending;
            let mut np = match older_pending {
                Some(older) => cat(vec![zero_frame(), older]),
                None => zero_frame(),
            };
            if let Some(reset_mask) = was_reset {
                let mut reset_sum = d_frame.clone().unwrap_or_else(zero_frame);
                if let Some(p) = &pending {
                    for slot in 0..slots.saturating_sub(1) {
                        reset_sum = reset_sum
                            + p.clone()
                                .slice_dim(1, slot * frame_dim..(slot + 1) * frame_dim);
                    }
                }
                d_frame = Some(match d_frame {
                    Some(cur) => splice_tensor_2(reset_mask, &reset_sum, cur),
                    None => reset_sum,
                });
                np = mask_rows_zero(reset_mask, &np);
            }
            (d_frame, np)
        }
    };

    (d_current, Some(next_pending))
}

fn splice_env_state(
    done: &Tensor<1, Bool>,
    done_vec: Option<&[bool]>,
    startup: &StartupRandomizationParams,
    preserve_custom_startup: bool,
    reset: &EnvState,
    mut next: EnvState,
) -> EnvState {
    if let Some(done_flags) = done_vec {
        for (i, &is_done) in done_flags.iter().enumerate() {
            if is_done {
                next.terrain_tiles[i] = reset.terrain_tiles[i];
            }
        }
    }
    next.steps = next.steps.mask_where(done.clone(), reset.steps.clone());
    next.qpos = splice_tensor_2(done, &reset.qpos, next.qpos);
    next.qvel = splice_tensor_2(done, &reset.qvel, next.qvel);
    next.warm = splice_tensor_2(done, &reset.warm, next.warm);
    next.previous = splice_tensor_2(done, &reset.previous, next.previous);
    next.prev_previous = splice_tensor_2(done, &reset.prev_previous, next.prev_previous);
    if startup.com.is_none() && !preserve_custom_startup {
        next.com = splice_tensor_2(done, &reset.com, next.com);
    }
    if startup.encoder_bias.is_none() && !preserve_custom_startup {
        next.bias = splice_tensor_2(done, &reset.bias, next.bias);
    }
    if startup.friction.is_none() && !preserve_custom_startup {
        next.friction = next
            .friction
            .mask_where(done.clone(), reset.friction.clone());
    }
    next
}

/// Pre-sampled reset bundle cached for one training rollout window to avoid repeated GPU resets
/// whenever a subset of worlds finishes within the horizon.
struct ResetPool {
    state: EnvState,
    action_state: ActionState,
    sensor_state: SensorState,
    dr: Option<PhysicsDrBatch>,
    obs_frames: BTreeMap<String, ObsHistory>,
    fk: Option<surprise_engine::Kinematics>,
    reset_obs_key: Key,
    command_snap: BTreeMap<String, CommandSnapshot>,
    base_ctrl_snap: Option<CommandSnapshot>,
    spawn_xy: Vec<[f32; 2]>,
}

/// Differentiable state cotangent carried backward across time steps in [`ManagerBasedRlEnv`].
#[derive(Clone)]
pub struct ManagerBasedCotangent {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub previous: Tensor<2>,
    pub prev_previous: Tensor<2>,
    pub action_delay_grad: Vec<Tensor<2>>,
    pub action_filter_grad: Tensor<2>,
    /// Contiguous pending observation history frame gradients `[N, (L - 1) * D]`
    /// (oldest-to-newest) keyed by observation group name (for any group with `history_len > 1`).
    pub history_grads: BTreeMap<String, Tensor<2>>,
    /// Per-IMU world-frame previous linear velocity gradients `[N, 3]` carried from step `t + 1`'s
    /// `obs_vjp` (`ImuLinAcc`) back into step `t`'s `prev_state` kinematics.
    pub imu_prev_vel_grad: BTreeMap<String, Tensor<2>>,
}

impl ManagerBasedCotangent {
    fn leaves(s: &EnvState) -> EnvState {
        EnvState {
            qpos: leaf(&s.qpos),
            qvel: leaf(&s.qvel),
            previous: leaf(&s.previous),
            prev_previous: leaf(&s.prev_previous),
            ..s.clone()
        }
    }

    fn contribute_action(&self, act: &ActionState, done: &Tensor<1, Bool>) -> Tensor<1> {
        let mut obj = dot(
            act.last_filtered.clone(),
            mask_rows_zero(done, &self.action_filter_grad),
        );
        for (buf_t, dbuf) in act.delay_buffer.iter().zip(self.action_delay_grad.iter()) {
            obj = obj + dot(buf_t.clone(), mask_rows_zero(done, dbuf));
        }
        obj
    }
}

/// Tape recorded by [`ManagerBasedRlEnv::step_diff`] for [`DiffVecEnv::step_vjp`] and
/// [`DiffVecEnv::obs_vjp`].
pub struct ManagerBasedRlEnvTape<T> {
    pub prev_state: EnvState,
    pub prev_action_state: ActionState,
    pub prev_sensor_state: SensorState,
    pub prev_prev_sensor_state: Option<SensorState>,
    pub prev_sensor_key: Option<Key>,
    pub prev_sensor_readings: SensorReadings,
    pub next_sensor_readings: SensorReadings,
    pub prev_command_snap: BTreeMap<String, CommandSnapshot>,
    pub post_command_snap: BTreeMap<String, CommandSnapshot>,
    pub base_ctrl: Option<Tensor<2>>,
    pub raw_action: Tensor<2>,
    pub ctrl: Tensor<2>,
    pub reached: Physics,
    pub physics_tape: T,
    pub dr: Option<PhysicsDr>,
    pub done: Tensor<1, Bool>,
    pub prev_obs_key: Key,
    pub prev_reset_obs_key: Option<Key>,
    pub prev_was_reset: Option<Tensor<1, Bool>>,
    pub prev_fk: Option<surprise_engine::Kinematics>,
    pub reached_fk: Option<surprise_engine::Kinematics>,
    pub detached_cache: DetachedStepCache,
    pub step_key: Key,
}

struct FinishStepResult {
    out: StepOutput,
    next_sensor_readings: SensorReadings,
    done: Tensor<1, Bool>,
    post_cmd_snap: Option<BTreeMap<String, CommandSnapshot>>,
    reached_fk: Option<surprise_engine::Kinematics>,
    detached_cache: DetachedStepCache,
}

/// Unified Isaac Lab-aligned manager-based vectorized RL environment implementing [`VecEnv`]
/// and [`DiffVecEnv`].
///
/// Directly composes all nine peer managers (`commands`, `actions`, `obs`, `sensors`, `events`,
/// `rewards`, `terminations`, `curriculum`, `metrics`) alongside batched simulation, action,
/// sensor, observation-history, and domain-randomization state.
pub struct ManagerBasedRlEnv<B: PhysicsBackend> {
    pub backend: B,
    model: Model,
    env_cfg: ManagerBasedRlEnvCfg,
    device: Device,
    mode: Mode,
    num_envs: usize,
    seed: u64,
    step_count: u64,
    auto_reset: bool,
    skip_critic_obs: bool,
    skip_rewards: bool,
    nominal_z: f64,
    nominal_qpos: Tensor<2>,
    soft_lo: Tensor<2>,
    soft_hi: Tensor<2>,
    max_episode_steps: u32,
    action_spec: ActionSpec,
    kin: Kinematics,
    clearance_targets: Vec<ClearanceTarget>,
    forest: Option<Arc<surprise_engine::ForestEngine>>,
    generated_terrain: Option<GeneratedTerrain>,
    terrain: Option<TerrainSampler>,
    needs_kinematics: bool,
    // The 9 peer managers:
    commands: CommandManager,
    actions: ActionManager,
    base_controller: Option<Box<dyn BaseController>>,
    obs: ObsManager,
    histories: BTreeMap<String, ObsHistory>,
    sensors: SensorManager,
    events: EventManager,
    custom_events: Vec<CustomEventEntry>,
    rewards: RewardManager,
    terminations: TerminationManager,
    curriculum: CurriculumManager,
    metrics: MetricsManager,
    deferred_metrics: DeferredMetrics,
    // State & tape buffers:
    state: EnvState,
    action_state: ActionState,
    sensor_state: SensorState,
    prev_sensor_state: Option<SensorState>,
    dr: Option<PhysicsDrBatch>,
    active_mask: Option<Tensor<1, Bool>>,
    episode_spawn_xy: Vec<[f32; 2]>,
    episode_cmd_dist: Vec<f32>,
    reset_pool: Option<ResetPool>,
    last_fk: Option<surprise_engine::Kinematics>,
    last_obs_key: Key,
    last_reset_obs_key: Option<Key>,
    last_sensor_key: Option<Key>,
    last_was_reset: Option<Tensor<1, Bool>>,
    reset_epoch: u64,
    last_lin_vel_err: f32,
}

impl<B: PhysicsBackend> ManagerBasedRlEnv<B> {
    /// Builds a [`ManagerBasedRlEnv`] with default [`EnvBuildOptions`].
    pub fn new(
        backend: B,
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        num_envs: usize,
        mode: Mode,
        seed: u64,
        device: &Device,
    ) -> Result<Self> {
        Self::with_options(
            backend,
            model,
            env_cfg,
            num_envs,
            mode,
            seed,
            device,
            EnvBuildOptions::default(),
        )
    }

    /// Builds a [`ManagerBasedRlEnv`] with explicit [`EnvBuildOptions`] (custom closures,
    /// plugin `extras`, optional [`BaseController`], and optional Metal `ForestEngine`).
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        backend: B,
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        num_envs: usize,
        mode: Mode,
        seed: u64,
        device: &Device,
        options: EnvBuildOptions,
    ) -> Result<Self> {
        if num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "num_envs",
                reason: "ManagerBasedRlEnv requires num_envs >= 1".into(),
            });
        }
        env_cfg.validate()?;
        if env_cfg.scene.rigid_objects.iter().any(|o| !o.is_static)
            || env_cfg.scene.articulations.len() != 1
        {
            return Err(Error::InvalidConfig {
                field: "scene",
                reason: "dynamic rigid-object and multi-articulation simulation is not yet supported; scene must declare exactly 1 articulation and only static rigid_objects".into(),
            });
        }
        let active_entity_name = env_cfg
            .scene
            .primary_articulation()
            .map_or("robot", |a| a.name.as_str());

        for entry in &options.custom.events {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "custom_event.name",
                    reason: "custom event name must be non-empty".into(),
                });
            }
            if let EventMode::Interval { prob_per_step } = entry.mode
                && (!prob_per_step.is_finite() || prob_per_step <= 0.0 || prob_per_step > 1.0)
            {
                return Err(Error::InvalidConfig {
                    field: "custom_event.mode.prob_per_step",
                    reason: format!("expected value in (0, 1], got {prob_per_step}"),
                });
            }
        }

        let generated_terrain = env_cfg.terrain.generate()?;
        let terrain = generated_terrain
            .as_ref()
            .map(|t| TerrainSampler::from_generated(t, device))
            .transpose()?;
        let (terrain_rows, terrain_cols) = match &env_cfg.terrain {
            TerrainCfg::Generator(g) => (g.num_rows, g.num_cols),
            _ => (1, 1),
        };

        // Compile all 9 peer managers in Isaac Lab order:
        // 1. Actions
        let actions = ActionManager::compile_for_entity(
            &env_cfg.actions,
            &model,
            active_entity_name,
            device,
        )?;
        // 2. Sensors
        let sensors = SensorManager::compile_for_entity_with_scene(
            &env_cfg.sensors,
            &model,
            terrain.clone(),
            generated_terrain.as_ref(),
            &env_cfg.scene.rigid_objects,
            env_cfg.sim.control_dt,
            active_entity_name,
            device,
        )?;
        // 3. Events
        let events = EventManager::compile(&env_cfg.events)?;
        // 4. Curriculum
        let curriculum =
            CurriculumManager::new(&env_cfg.curriculum, num_envs, terrain_rows, terrain_cols)?;
        // 5. Metrics
        let metrics = MetricsManager::new(&env_cfg.metrics)?;
        // 6. Commands
        let mut commands = CommandManager::new();
        for entry in &env_cfg.commands.terms {
            let cmd_ctx = CompileContext {
                model: &model,
                device,
                active_entity_name,
                actions: &actions,
                sensors: &sensors,
                terrain: terrain.as_ref(),
                commands: &commands,
                dt: env_cfg.sim.control_dt,
                extras: &options.extras,
            };
            let compiled =
                term_registry::compile_command_term(&cmd_ctx, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), compiled);
        }

        // Shared compile context for observations, rewards, and terminations.
        let ctx = CompileContext {
            model: &model,
            device,
            active_entity_name,
            actions: &actions,
            sensors: &sensors,
            terrain: terrain.as_ref(),
            commands: &commands,
            dt: env_cfg.sim.control_dt,
            extras: &options.extras,
        };
        // 7. Observations + custom obs
        let mut obs = ObsManager::compile(&env_cfg.observations, &ctx)?;
        let has_custom_obs = !options.custom.obs.is_empty();
        for entry in options.custom.obs {
            obs.add_custom_term(&entry.group, entry.name, entry.dim, entry.func)?;
        }
        if !has_custom_obs
            && let Some(fused) = term_registry::compile_fused_obs(&ctx, &env_cfg.observations)?
        {
            obs.set_fused_evaluator(fused);
        }
        // 8. Rewards + custom rewards
        let mut compiled_rewards =
            Vec::with_capacity(env_cfg.rewards.terms.len() + options.custom.rewards.len());
        let mut any_reward_needs_kin = false;
        for entry in &env_cfg.rewards.terms {
            let (func, scale_by_dt, needs_kin) =
                term_registry::compile_reward_term(&ctx, &entry.func, &entry.params)?;
            any_reward_needs_kin |= needs_kin;
            compiled_rewards.push(CompiledRewardTerm {
                name: entry.name.clone(),
                weight: entry.weight,
                scale_by_dt,
                func,
            });
        }
        let mut rewards = RewardManager::new(compiled_rewards)?;
        let has_custom_rewards = !options.custom.rewards.is_empty();
        for entry in options.custom.rewards {
            rewards.add_term(CompiledRewardTerm {
                name: entry.name,
                weight: entry.weight,
                scale_by_dt: entry.scale_by_dt,
                func: entry.func,
            })?;
        }
        if !has_custom_rewards
            && let Some(fused) = term_registry::compile_fused_reward(&ctx, &env_cfg.rewards.terms)?
        {
            rewards.set_fused_evaluator(fused);
        }
        // 9. Terminations + custom terminations
        let mut compiled_terms = Vec::with_capacity(
            env_cfg.terminations.terms.len() + options.custom.terminations.len(),
        );
        let mut any_term_needs_kin = false;
        for entry in &env_cfg.terminations.terms {
            let (func, needs_kin) =
                term_registry::compile_termination_term(&ctx, &entry.func, &entry.params)?;
            any_term_needs_kin |= needs_kin;
            compiled_terms.push(CompiledTerminationTerm {
                name: entry.name.clone(),
                kind: entry.kind,
                func,
            });
        }
        let mut terminations = TerminationManager::new(compiled_terms)?;
        for entry in options.custom.terminations {
            terminations.add_term(CompiledTerminationTerm {
                name: entry.name,
                kind: entry.kind,
                func: entry.func,
            })?;
        }

        let needs_kinematics = obs.needs_kinematics() || any_reward_needs_kin || any_term_needs_kin;

        let kin = Kinematics::new(&model, device)?;
        let clearance_targets = compile_clearance_targets(&model, device);
        let nominal_z = model.nominal_standing_z();
        let mut q0 = vec![0.0f32; model.qpos()];
        q0[2] = nominal_z as f32;
        q0[3] = 1.0;
        for (dst, &src) in q0[7..].iter_mut().zip(&model.offset) {
            *dst = src as f32;
        }
        let nominal_qpos = Tensor::from_data(TensorData::new(q0, [1, model.qpos()]), device);
        let soft_lo = param_row(&model.soft[0], device);
        let soft_hi = param_row(&model.soft[1], device);
        let max_episode_steps = max_episode_steps_from_cfg(&env_cfg);
        let action_spec = actions.action_spec();

        let placeholder_state = EnvState {
            qpos: nominal_qpos.clone().repeat_dim(0, num_envs),
            qvel: Tensor::zeros([num_envs, model.qvel()], device),
            warm: Tensor::zeros([num_envs, model.qvel()], device),
            previous: Tensor::zeros([num_envs, actions.action_dim()], device),
            prev_previous: Tensor::zeros([num_envs, actions.action_dim()], device),
            friction: Tensor::ones([num_envs], device) * 0.75,
            com: Tensor::zeros([num_envs, 3], device),
            bias: Tensor::zeros([num_envs, model.joints()], device),
            terrain_tiles: vec![0; num_envs],
            steps: Tensor::zeros([num_envs], device),
        };
        let placeholder_action = actions.reset(num_envs, Key::seed(seed))?;
        let placeholder_sensor = sensors.reset(
            &placeholder_state.qpos,
            &placeholder_state.qvel,
            mode,
            Key::seed(seed),
        )?;

        let mut env = Self {
            backend,
            model,
            env_cfg,
            device: device.clone(),
            mode,
            num_envs,
            seed,
            step_count: 0,
            auto_reset: true,
            skip_critic_obs: false,
            skip_rewards: false,
            nominal_z,
            nominal_qpos,
            soft_lo,
            soft_hi,
            max_episode_steps,
            action_spec,
            kin,
            clearance_targets,
            forest: options.forest,
            generated_terrain,
            terrain,
            needs_kinematics,
            commands,
            actions,
            base_controller: options.base_controller,
            obs,
            histories: BTreeMap::new(),
            sensors,
            events,
            custom_events: options.custom.events,
            rewards,
            terminations,
            curriculum,
            metrics,
            deferred_metrics: DeferredMetrics::default(),
            state: placeholder_state,
            action_state: placeholder_action,
            sensor_state: placeholder_sensor,
            prev_sensor_state: None,
            dr: None,
            active_mask: None,
            episode_spawn_xy: vec![[0.0, 0.0]; num_envs],
            episode_cmd_dist: vec![0.0; num_envs],
            reset_pool: None,
            last_fk: None,
            last_obs_key: Key::seed(seed),
            last_reset_obs_key: None,
            last_sensor_key: None,
            last_was_reset: None,
            reset_epoch: 0,
            last_lin_vel_err: 0.0,
        };

        let init_key = Key::seed(seed);
        let _ = env.initialize_or_reset_all(init_key, true, None, None)?;
        Ok(env)
    }

    // -----------------------------------------------------------------------
    // Public ergonomic accessors & controls
    // -----------------------------------------------------------------------

    #[must_use]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    #[must_use]
    pub fn env_cfg(&self) -> &ManagerBasedRlEnvCfg {
        &self.env_cfg
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    #[must_use]
    pub fn state(&self) -> &EnvState {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut EnvState {
        self.last_fk = None;
        &mut self.state
    }

    #[must_use]
    pub fn commands(&self) -> &CommandManager {
        &self.commands
    }

    pub fn commands_mut(&mut self) -> &mut CommandManager {
        &mut self.commands
    }

    #[must_use]
    pub fn actions(&self) -> &ActionManager {
        &self.actions
    }

    #[must_use]
    pub fn obs(&self) -> &ObsManager {
        &self.obs
    }

    #[must_use]
    pub fn sensors(&self) -> &SensorManager {
        &self.sensors
    }

    #[must_use]
    pub fn events(&self) -> &EventManager {
        &self.events
    }

    #[must_use]
    pub fn rewards(&self) -> &RewardManager {
        &self.rewards
    }

    pub fn rewards_mut(&mut self) -> &mut RewardManager {
        &mut self.rewards
    }

    #[must_use]
    pub fn terminations(&self) -> &TerminationManager {
        &self.terminations
    }

    pub fn terminations_mut(&mut self) -> &mut TerminationManager {
        &mut self.terminations
    }

    #[must_use]
    pub fn curriculum(&self) -> &CurriculumManager {
        &self.curriculum
    }

    pub fn curriculum_mut(&mut self) -> &mut CurriculumManager {
        &mut self.curriculum
    }

    #[must_use]
    pub fn metrics(&self) -> &MetricsManager {
        &self.metrics
    }

    #[must_use]
    pub fn action_state(&self) -> &ActionState {
        &self.action_state
    }

    #[must_use]
    pub fn sensor_state(&self) -> &SensorState {
        &self.sensor_state
    }

    #[must_use]
    pub fn dr(&self) -> Option<&PhysicsDrBatch> {
        self.dr.as_ref()
    }

    #[must_use]
    pub fn nominal_z(&self) -> f64 {
        self.nominal_z
    }

    #[must_use]
    pub fn max_episode_steps(&self) -> u32 {
        self.max_episode_steps
    }

    #[must_use]
    pub fn generated_terrain(&self) -> Option<&GeneratedTerrain> {
        self.generated_terrain.as_ref()
    }

    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    pub fn action_scales(&self) -> &[f64] {
        self.actions.action_scales()
    }

    /// Returns the per-action scale tensor used by learners for regression weighting.
    #[must_use]
    pub fn action_scale(&self) -> Tensor<1> {
        self.actions.action_scale_tensor()
    }

    #[must_use]
    pub fn action_velocity_flags(&self) -> &[bool] {
        self.actions.action_velocity_flags()
    }

    /// Returns the current stacked observation batch without mutating environment state.
    #[must_use]
    pub fn current_obs(&self) -> ObsBatch {
        self.obs_batch_from_buffers()
    }

    /// Returns the current batched generalized coordinates `[num_envs, nq]`.
    #[must_use]
    pub fn current_qpos(&self) -> &Tensor<2> {
        &self.state.qpos
    }

    /// Returns the mean body-frame 2D linear velocity tracking error recorded on the last drain.
    #[must_use]
    pub fn last_lin_vel_err(&self) -> f32 {
        self.last_lin_vel_err
    }

    /// Configures whether completed worlds automatically reset inside `step` / `step_diff`.
    /// Disable for deterministic evaluation or `--follow` trajectory recording.
    pub fn set_auto_reset(&mut self, enabled: bool) {
        self.auto_reset = enabled;
        self.active_mask = if enabled {
            None
        } else {
            Some(Self::all_active_mask(self.num_envs, &self.device))
        };
    }

    /// Builder-style configuration for [`Self::set_auto_reset`].
    #[must_use]
    pub fn with_auto_reset(mut self, enabled: bool) -> Self {
        self.set_auto_reset(enabled);
        self
    }

    /// Configures whether the `"critic"` observation group is skipped during forward steps and
    /// resets (useful during evaluation or rollout recording where only actor observations are
    /// consumed).
    pub fn set_skip_critic_obs(&mut self, skip: bool) {
        if self.skip_critic_obs != skip {
            self.skip_critic_obs = skip;
            self.reset_pool = None;
            if skip {
                self.histories.remove("critic");
            }
        }
    }

    /// Builder-style configuration for [`Self::set_skip_critic_obs`].
    #[must_use]
    pub fn with_skip_critic_obs(mut self, skip: bool) -> Self {
        self.set_skip_critic_obs(skip);
        self
    }

    pub fn set_terrain_level_all(&mut self, level: usize) {
        self.curriculum.set_terrain_level_all(level);
        self.reset_pool = None;
    }

    /// Configures whether reward evaluation is skipped during forward steps (returning zero
    /// rewards while still evaluating observations and terminations). Useful for lean failure
    /// probes that only inspect survival and termination frames.
    pub fn set_skip_rewards(&mut self, skip: bool) {
        self.skip_rewards = skip;
    }

    /// Builder-style configuration for [`Self::set_skip_rewards`].
    #[must_use]
    pub fn with_skip_rewards(mut self, skip: bool) -> Self {
        self.set_skip_rewards(skip);
        self
    }

    /// Randomizes initial episode ages in `0..max_episode_steps` (matching `rsl_rl`
    /// `OnPolicyRunner`) so parallel worlds do not time out in lockstep during training.
    pub fn randomize_episode_lengths(&mut self, key: Key) -> Result<()> {
        let max_steps = self.max_episode_steps.max(1);
        let vals: Vec<i32> = key
            .randints(u32::try_from(self.num_envs)?, max_steps)
            .map(i32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.state.steps = Tensor::from_data(TensorData::new(vals, [self.num_envs]), &self.device);
        Ok(())
    }

    /// Overwrites the active velocity commands `[num_envs, 3]` on the first registered
    /// [`UniformVelocityCommand`]. Call [`Self::refresh_current_obs`] if you want
    /// [`Self::current_obs`] to reflect the new command immediately before the next step.
    pub fn set_velocity_commands(&mut self, cmd: Tensor<2>) -> Result<()> {
        let [rows, cols] = cmd.dims();
        if rows != self.num_envs || cols != 3 {
            return Err(Error::ShapeMismatch {
                context: "ManagerBasedRlEnv::set_velocity_commands",
                expected: format!("[{}, 3]", self.num_envs),
                actual: format!("[{rows}, {cols}]"),
            });
        }
        let (_, vel_cmd) = self
            .commands
            .first_of_type_mut::<UniformVelocityCommand>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: "no UniformVelocityCommand registered in CommandManager".into(),
            })?;
        vel_cmd.set_commands(cmd)?;
        vel_cmd.sync_reference(&self.state.qpos, None)
    }

    /// Resets all worlds with an explicit `[num_envs, 3]` velocity command tensor and optional
    /// terrain tile spawn override (used by deterministic evaluation and trajectory recording).
    pub fn reset_with_velocity_commands(
        &mut self,
        cmd: Tensor<2>,
        tile_override: Option<usize>,
    ) -> Result<ObsBatch> {
        let [rows, cols] = cmd.dims();
        if rows != self.num_envs || cols != 3 {
            return Err(Error::ShapeMismatch {
                context: "ManagerBasedRlEnv::reset_with_velocity_commands",
                expected: format!("[{}, 3]", self.num_envs),
                actual: format!("[{rows}, {cols}]"),
            });
        }
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        let reset_key = epoch_key(self.seed, 1000, self.reset_epoch);
        self.initialize_or_reset_all(reset_key, false, Some(cmd), tile_override)
    }

    /// Re-evaluates all observation groups from the current state/commands/sensors without
    /// advancing physics, replacing the newest frame in each history buffer.
    pub fn refresh_current_obs(&mut self, key: Key) -> Result<ObsBatch> {
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
        let fk_full = self.compute_state_fk(&self.state)?;
        let fk_leaves = fk_full.as_ref().map(fk_to_leaves);
        let view = self.make_view(
            &self.state,
            &self.state,
            &zero_act,
            &zero_ctrl,
            &self.commands,
            Some(&self.sensor_state.readings),
            key,
            fk_leaves.as_ref(),
            false,
        );
        let frames = self
            .obs
            .compute_filtered(&view, key, self.obs_skip_group())?;
        for (name, frame) in frames {
            if let Some(hist) = self.histories.get_mut(&name) {
                *hist = hist.replace_latest(frame);
            } else {
                let len = self.obs.group(&name).map_or(1, |g| g.history_len);
                self.histories.insert(name, ObsHistory::reset(frame, len)?);
            }
        }
        self.last_fk = fk_full;
        self.last_obs_key = key;
        Ok(self.obs_batch_from_buffers())
    }

    /// Pre-samples one reset batch on the current curriculum tiles to reuse across `done` splices
    /// within the upcoming rollout window, eliminating redundant GPU resets whenever a world's
    /// curriculum tile has not changed mid-window.
    pub fn prepare_reset_pool(&mut self, key: Key) -> Result<()> {
        let spawn_tiles: Vec<usize> = (0..self.num_envs)
            .map(|w| self.curriculum.spawn_tile_index(w))
            .collect();
        let mut pool_commands = self.commands.at_snapshot(&self.commands.snapshot())?;
        let pose_override = pool_commands.reset_all(
            self.num_envs,
            &self.model,
            self.mode,
            self.curriculum.command_vel_scale(),
            key.child(7),
            &self.device,
        )?;
        let mut state = self.sample_reset_state(
            &spawn_tiles,
            pose_override,
            self.curriculum.dr_scale(),
            key.child(1),
        )?;

        let startup = self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();
        if startup.friction.is_some() || preserve_custom {
            state.friction = self.state.friction.clone();
        }
        if startup.com.is_some() || preserve_custom {
            state.com = self.state.com.clone();
        }
        if startup.encoder_bias.is_some() || preserve_custom {
            state.bias = self.state.bias.clone();
        }
        pool_commands.sync_post_reset(&state.qpos, None)?;

        let base_ctrl_snap = if let Some(bc) = &self.base_controller {
            let mut pool_bc = bc.clone_with_snapshot(&bc.snapshot())?;
            let _ = pool_bc.reset_all(&state.qpos, &state.qvel, &pool_commands, &self.device)?;
            Some(pool_bc.snapshot())
        } else {
            None
        };

        let action_state = self.actions.reset(self.num_envs, key.child(2))?;
        let sensor_state = self
            .sensors
            .reset(&state.qpos, &state.qvel, self.mode, key.child(3))?;
        let reset_obs_key = key.child(5);
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
        let pool_fk = self.compute_state_fk(&state)?;
        let pool_fk_leaves = pool_fk.as_ref().map(fk_to_leaves);
        let view = self.make_view(
            &state,
            &state,
            &zero_act,
            &zero_ctrl,
            &pool_commands,
            Some(&sensor_state.readings),
            reset_obs_key,
            pool_fk_leaves.as_ref(),
            false,
        );
        let raw_frames = self
            .obs
            .compute_filtered(&view, reset_obs_key, self.obs_skip_group())?;
        let obs_frames = self.init_histories_from_frames(raw_frames)?;
        let dr = self
            .events
            .sample_reset_physics_dr(
                self.num_envs,
                self.mode,
                self.curriculum.dr_scale(),
                key.child(4),
                &self.device,
            )?
            .map(|d| PhysicsDrBatch { params: d.params });
        let command_snap = pool_commands.snapshot();
        let spawn_xy = if self.env_cfg.curriculum.has_terrain_levels() {
            read_xy(&state.qpos)?
        } else {
            Vec::new()
        };

        self.reset_pool = Some(ResetPool {
            state,
            action_state,
            sensor_state,
            dr,
            obs_frames,
            fk: pool_fk,
            reset_obs_key,
            command_snap,
            base_ctrl_snap,
            spawn_xy,
        });
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn all_active_mask(num_envs: usize, device: &Device) -> Tensor<1, Bool> {
        Tensor::from_data(TensorData::new(vec![true; num_envs], [num_envs]), device)
    }

    fn relative_root_z(&self, qpos: &Tensor<2>) -> Tensor<1> {
        let z = part(qpos, 2, 1);
        match &self.terrain {
            Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
            None => z.squeeze_dim::<1>(1),
        }
    }

    fn compute_state_fk(&self, state: &EnvState) -> Result<Option<surprise_engine::Kinematics>> {
        if !self.needs_kinematics {
            return Ok(None);
        }
        let phys = Physics {
            qpos: state.qpos.clone().inner(),
            qvel: state.qvel.clone().inner(),
            warm: state.warm.clone().inner(),
        };
        let domain = Domain {
            friction: state.friction.clone().inner(),
            com: state.com.clone().inner(),
        };
        self.backend.kinematics(&phys, &domain)
    }

    fn can_use_gpu_reset_pool(&self) -> bool {
        self.reset_pool.is_some()
            && !self.env_cfg.curriculum.has_terrain_levels()
            && !self.has_custom_reset_events()
            && self
                .base_controller
                .as_ref()
                .is_none_or(|bc| bc.supports_gpu_splice())
            && self.commands.supports_gpu_splice()
    }

    fn splice_from_reset_pool(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: Option<&[bool]>,
        all_done: bool,
    ) -> Result<()> {
        let Some(pool) = &self.reset_pool else {
            return Err(Error::Invalid(
                "splice_from_reset_pool called without reset_pool".into(),
            ));
        };
        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();

        self.state = splice_env_state(
            mask,
            done_vec,
            &startup,
            preserve_custom,
            &pool.state,
            self.state.clone(),
        );
        if all_done {
            self.commands = self.commands.at_snapshot(&pool.command_snap)?;
            if let (Some(bc), Some(snap)) = (&mut self.base_controller, &pool.base_ctrl_snap) {
                *bc = bc.clone_with_snapshot(snap)?;
            }
        } else {
            self.commands
                .splice_from_snapshot(mask, &pool.command_snap, &self.device)?;
            if let (Some(bc), Some(bc_snap)) = (&mut self.base_controller, &pool.base_ctrl_snap) {
                let spliced = bc.splice_from_snapshot(mask, bc_snap, &self.device)?;
                if !spliced {
                    return Err(Error::Invalid(
                        "base_controller claimed supports_gpu_splice but returned false".into(),
                    ));
                }
            }
        }
        self.action_state =
            self.actions
                .splice(mask, &pool.action_state, self.action_state.clone())?;
        self.sensor_state =
            self.sensors
                .splice(mask, &pool.sensor_state, self.sensor_state.clone())?;
        if startup.physics.is_none() {
            self.dr = match (&self.dr, &pool.dr) {
                (Some(cur), Some(fresh)) => Some(PhysicsDrBatch {
                    params: splice_tensor_2(mask, &fresh.params, cur.params.clone()),
                }),
                (_, Some(fresh)) => Some(fresh.clone()),
                _ => None,
            };
        }
        self.histories = Self::splice_histories(&self.histories, mask, &pool.obs_frames);
        self.last_reset_obs_key = Some(pool.reset_obs_key);
        self.last_fk = match (self.last_fk.take(), &pool.fk) {
            (Some(cur_fk), Some(pool_fk)) => Some(splice_kinematics(mask, pool_fk, cur_fk)),
            _ => None,
        };
        Ok(())
    }

    fn apply_masked_reset_pool_gpu(&mut self, mask: &Tensor<1, Bool>) -> Result<ObsBatch> {
        self.splice_from_reset_pool(mask, None, false)?;
        Ok(self.obs_batch_from_buffers())
    }

    #[allow(clippy::too_many_arguments)]
    fn backprop_kinematics_vjp(
        &self,
        phys: &Physics,
        domain: &Domain,
        fk_qpos: &Tensor<2>,
        xpos: Tensor<3>,
        xquat: Tensor<3>,
        cvel: Tensor<3>,
        subtree_com: Tensor<3>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let fk_grad = surprise_engine::Kinematics {
            qpos: fk_qpos.zeros_like().inner(),
            xpos,
            xquat,
            cvel,
            subtree_com,
        };
        self.backend
            .kinematics_vjp(phys, domain, &fk_grad)?
            .ok_or_else(|| {
                Error::Invalid("backend returned kinematics without kinematics_vjp".into())
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_view<'a>(
        &'a self,
        prev: &'a EnvState,
        next: &'a EnvState,
        action: &'a Tensor<2>,
        ctrl: &'a Tensor<2>,
        commands: &'a CommandManager,
        sensors: Option<&'a SensorReadings>,
        obs_key: Key,
        fk_leaves: Option<&'a KinematicsLeaves>,
        is_post_step: bool,
    ) -> EnvView<'a> {
        EnvView::new(
            &self.model,
            &self.device,
            self.mode,
            self.env_cfg.sim.control_dt,
            self.max_episode_steps,
            prev,
            next,
            action,
            ctrl,
            &self.actions,
            commands,
            sensors,
            self.terrain.as_ref(),
            obs_key,
            &self.clearance_targets,
            self.forest.as_ref(),
            fk_leaves,
            &self.kin,
        )
        .with_post_step(is_post_step)
    }

    fn obs_skip_group(&self) -> Option<&'static str> {
        self.skip_critic_obs.then_some("critic")
    }

    fn init_histories_from_frames(&self, frames: ObsBatch) -> Result<BTreeMap<String, ObsHistory>> {
        let mut histories = BTreeMap::new();
        for (name, frame) in frames {
            let len = self.obs.group(&name).map_or(1, |g| g.history_len);
            histories.insert(name, ObsHistory::reset(frame, len)?);
        }
        Ok(histories)
    }

    fn push_histories(
        &self,
        histories: &BTreeMap<String, ObsHistory>,
        frames: ObsBatch,
    ) -> Result<BTreeMap<String, ObsHistory>> {
        let mut next = BTreeMap::new();
        for (name, frame) in frames {
            let updated = match histories.get(&name) {
                Some(hist) => hist.push(frame),
                None => {
                    let len = self.obs.group(&name).map_or(1, |g| g.history_len);
                    ObsHistory::reset(frame, len)?
                }
            };
            next.insert(name, updated);
        }
        Ok(next)
    }

    fn flatten_histories(histories: &BTreeMap<String, ObsHistory>) -> ObsBatch {
        histories
            .iter()
            .map(|(name, hist)| (name.clone(), hist.flatten()))
            .collect()
    }

    fn splice_histories(
        current: &BTreeMap<String, ObsHistory>,
        mask: &Tensor<1, Bool>,
        reset: &BTreeMap<String, ObsHistory>,
    ) -> BTreeMap<String, ObsHistory> {
        current
            .iter()
            .map(|(name, hist)| {
                let spliced = match reset.get(name) {
                    Some(rst) => hist.splice(mask, rst),
                    None => hist.clone(),
                };
                (name.clone(), spliced)
            })
            .collect()
    }

    fn obs_batch_from_buffers(&self) -> ObsBatch {
        Self::flatten_histories(&self.histories)
    }

    fn has_custom_startup_events(&self) -> bool {
        self.custom_events
            .iter()
            .any(|e| matches!(e.mode, EventMode::Startup))
    }

    fn has_custom_reset_events(&self) -> bool {
        self.custom_events
            .iter()
            .any(|e| matches!(e.mode, EventMode::Reset))
    }

    fn has_custom_interval_events(&self) -> bool {
        self.custom_events.iter().any(|e| {
            matches!(e.mode, EventMode::Interval { .. })
                && (self.mode == Mode::Train || e.preserve_on_play)
        })
    }

    fn apply_custom_startup_events(&self, state: &mut EnvState, key: Key) -> Result<()> {
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if matches!(entry.mode, EventMode::Startup)
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                (entry.func)(state, None, key.child(u32::try_from(idx)?))?;
            }
        }
        Ok(())
    }

    fn apply_custom_reset_events(
        &self,
        state: &mut EnvState,
        env_mask: Option<&Tensor<1, Bool>>,
        key: Key,
    ) -> Result<()> {
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if matches!(entry.mode, EventMode::Reset)
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                (entry.func)(state, env_mask, key.child(u32::try_from(idx)?))?;
            }
        }
        Ok(())
    }

    fn apply_custom_interval_events(
        &self,
        state: &mut EnvState,
        done: &Tensor<1, Bool>,
        key: Key,
    ) -> Result<()> {
        if !self.has_custom_interval_events() {
            return Ok(());
        }
        let n = state.num_envs();
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(109), &self.device).split(n)?;
        for (idx, entry) in self.custom_events.iter().enumerate() {
            if let EventMode::Interval { prob_per_step } = entry.mode
                && (self.mode == Mode::Train || entry.preserve_on_play)
            {
                let idx_u32 = u32::try_from(idx)?;
                let fire = if prob_per_step >= 1.0 {
                    not_done.clone()
                } else {
                    keys.child(idx_u32)?
                        .uniform(1)?
                        .squeeze_dim::<1>(1)
                        .lower_elem(f64::from(prob_per_step))
                        .bool_and(not_done.clone())
                };
                (entry.func)(state, Some(&fire), key.child(113).child(idx_u32))?;
            }
        }
        Ok(())
    }

    fn sample_reset_state(
        &self,
        tile_indices: &[usize],
        pose_override: Option<CommandResetPose>,
        dr_scale: f32,
        key: Key,
    ) -> Result<EnvState> {
        let count = self.num_envs;
        let d = &self.device;
        let joints = self.model.joints();
        let action_dim = self.actions.action_dim();

        let (base_qpos, base_qvel) = match pose_override {
            Some(pose) => (pose.qpos, pose.qvel),
            None => {
                let qpos = if let Some(terrain) = &self.generated_terrain
                    && !terrain.spawns.is_empty()
                {
                    let nq = self.model.qpos();
                    let mut rows = Vec::with_capacity(count * nq);
                    let n_spawns = terrain.spawns.len();
                    for &tile in tile_indices.iter().take(count) {
                        let sp = terrain.spawns[tile % n_spawns];
                        rows.push(sp[0] as f32);
                        rows.push(sp[1] as f32);
                        rows.push((sp[2] + self.nominal_z) as f32);
                        rows.push(1.0);
                        rows.push(0.0);
                        rows.push(0.0);
                        rows.push(0.0);
                        for &v in &self.model.offset {
                            rows.push(v as f32);
                        }
                    }
                    Tensor::from_data(TensorData::new(rows, [count, nq]), d)
                } else {
                    self.nominal_qpos.clone().repeat_dim(0, count)
                };
                let qvel = Tensor::zeros([count, self.model.qvel()], d);
                (qpos, qvel)
            }
        };

        let keys = Keys::root(key, d).split(count)?;
        let (qpos, qvel, friction, com, bias) = match self.mode {
            Mode::Train => {
                let mut params = self.events.reset_params().scaled(dr_scale);
                let startup = self.events.startup_params().scaled(dr_scale);
                if let Some(f) = startup.friction {
                    params.friction = f;
                }
                if let Some(c) = startup.com {
                    params.com = c;
                }
                if let Some(b) = startup.encoder_bias {
                    params.encoder_bias = b;
                }
                if self.model.has_closed_chain {
                    // Preserve exact closed-chain joint closure on reset; root pose/vel/DR still randomize.
                    params.joints = 0.0;
                }
                let r = Randomization::sample(
                    &keys,
                    base_qpos,
                    base_qvel,
                    &self.soft_lo,
                    &self.soft_hi,
                    self.model.height_scale as f32,
                    &params,
                )?;
                (r.qpos, r.qvel, r.friction, r.com, r.bias)
            }
            Mode::Eval => {
                if let Some(eval_params) = self.events.eval_reset_params() {
                    let mut params = *eval_params;
                    if self.model.has_closed_chain {
                        params.joints = 0.0;
                    }
                    let r = Randomization::sample(
                        &keys,
                        base_qpos,
                        base_qvel,
                        &self.soft_lo,
                        &self.soft_hi,
                        self.model.height_scale as f32,
                        &params,
                    )?;
                    (r.qpos, r.qvel, r.friction, r.com, r.bias)
                } else {
                    (
                        base_qpos,
                        base_qvel,
                        Tensor::ones([count], d) * 0.75,
                        Tensor::zeros([count, 3], d),
                        Tensor::zeros([count, joints], d),
                    )
                }
            }
        };

        Ok(EnvState {
            qpos,
            qvel,
            warm: Tensor::zeros([count, self.model.qvel()], d),
            previous: Tensor::zeros([count, action_dim], d),
            prev_previous: Tensor::zeros([count, action_dim], d),
            friction,
            com,
            bias,
            terrain_tiles: tile_indices.to_vec(),
            steps: Tensor::zeros([count], d),
        })
    }

    fn initialize_or_reset_all(
        &mut self,
        reset_key: Key,
        run_startup: bool,
        vel_cmd_override: Option<Tensor<2>>,
        tile_override: Option<usize>,
    ) -> Result<ObsBatch> {
        let tile_indices: Vec<usize> = if let Some(tile_idx) = tile_override
            && let Some(terrain) = &self.generated_terrain
            && !terrain.spawns.is_empty()
        {
            vec![tile_idx.min(terrain.spawns.len() - 1); self.num_envs]
        } else {
            (0..self.num_envs)
                .map(|w| self.curriculum.spawn_tile_index(w))
                .collect()
        };

        let pose_override = self.commands.reset_all(
            self.num_envs,
            &self.model,
            self.mode,
            self.curriculum.command_vel_scale(),
            reset_key.child(7),
            &self.device,
        )?;
        if let Some(cmd) = vel_cmd_override {
            self.set_velocity_commands(cmd)?;
        }

        let mut fresh = self.sample_reset_state(
            &tile_indices,
            pose_override,
            self.curriculum.dr_scale(),
            reset_key.child(0),
        )?;

        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();
        let dr = if run_startup {
            self.apply_custom_startup_events(&mut fresh, reset_key.child(5))?;
            self.events
                .sample_startup_physics_dr(
                    self.num_envs,
                    self.mode,
                    self.curriculum.dr_scale(),
                    reset_key.child(3),
                    &self.device,
                )?
                .map(|d| PhysicsDrBatch { params: d.params })
        } else {
            if startup.friction.is_some() || preserve_custom {
                fresh.friction = self.state.friction.clone();
            }
            if startup.com.is_some() || preserve_custom {
                fresh.com = self.state.com.clone();
            }
            if startup.encoder_bias.is_some() || preserve_custom {
                fresh.bias = self.state.bias.clone();
            }
            if startup.physics.is_some() {
                self.dr.clone()
            } else if self.mode == Mode::Eval {
                None
            } else {
                self.events
                    .sample_reset_physics_dr(
                        self.num_envs,
                        self.mode,
                        self.curriculum.dr_scale(),
                        reset_key.child(3),
                        &self.device,
                    )?
                    .map(|d| PhysicsDrBatch { params: d.params })
            }
        };

        self.apply_custom_reset_events(&mut fresh, None, reset_key.child(6))?;
        self.commands.sync_post_reset(&fresh.qpos, None)?;

        if let Some(bc) = &mut self.base_controller {
            let _ = bc.reset_all(&fresh.qpos, &fresh.qvel, &self.commands, &self.device)?;
        }

        let action_state = self.actions.reset(self.num_envs, reset_key.child(1))?;
        let sensor_state =
            self.sensors
                .reset(&fresh.qpos, &fresh.qvel, self.mode, reset_key.child(2))?;
        let episode_spawn_xy = if self.env_cfg.curriculum.has_terrain_levels() {
            read_xy(&fresh.qpos)?
        } else {
            vec![[0.0, 0.0]; self.num_envs]
        };

        let obs_key = reset_key.child(4);
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
        let reset_fk = self.compute_state_fk(&fresh)?;
        let reset_fk_leaves = reset_fk.as_ref().map(fk_to_leaves);
        let view = self.make_view(
            &fresh,
            &fresh,
            &zero_act,
            &zero_ctrl,
            &self.commands,
            Some(&sensor_state.readings),
            obs_key,
            reset_fk_leaves.as_ref(),
            false,
        );
        let raw_frames = self
            .obs
            .compute_filtered(&view, obs_key, self.obs_skip_group())?;
        let histories = self.init_histories_from_frames(raw_frames)?;

        self.state = fresh;
        self.last_fk = reset_fk;
        self.action_state = action_state;
        self.sensor_state = sensor_state;
        self.prev_sensor_state = None;
        self.last_sensor_key = None;
        self.dr = dr;
        self.episode_spawn_xy = episode_spawn_xy;
        self.episode_cmd_dist.fill(0.0);
        self.histories = histories;
        self.last_obs_key = obs_key;
        self.last_reset_obs_key = Some(obs_key);
        self.last_was_reset = Some(Self::all_active_mask(self.num_envs, &self.device));
        self.metrics.clear();
        self.deferred_metrics.clear();
        self.active_mask = if self.auto_reset {
            None
        } else {
            Some(Self::all_active_mask(self.num_envs, &self.device))
        };
        Ok(self.obs_batch_from_buffers())
    }

    fn apply_masked_reset(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        fell_flags: Option<&[bool]>,
        reset_key: Key,
    ) -> Result<ObsBatch> {
        if !done_vec.iter().any(|&d| d) {
            return Ok(self.obs_batch_from_buffers());
        }

        let completed_terrain = if self.env_cfg.curriculum.has_terrain_levels() {
            let cur_xy = read_xy(&self.state.qpos)?;
            let fell_owned;
            let fell_slice = match fell_flags {
                Some(f) => f,
                None => {
                    let zero_act =
                        Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
                    let zero_ctrl =
                        Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
                    let view = self.make_view(
                        &self.state,
                        &self.state,
                        &zero_act,
                        &zero_ctrl,
                        &self.commands,
                        Some(&self.sensor_state.readings),
                        reset_key,
                        None,
                        false,
                    );
                    let (term, _) = self.terminations.compute(&view)?;
                    fell_owned = bool_vec(&term)?;
                    &fell_owned
                }
            };
            let mut completed = Vec::new();
            for (w, &is_done) in done_vec.iter().enumerate() {
                if is_done {
                    let dx = cur_xy[w][0] - self.episode_spawn_xy[w][0];
                    let dy = cur_xy[w][1] - self.episode_spawn_xy[w][1];
                    completed.push((
                        w,
                        EpisodeTerrainStats {
                            distance_traveled: (dx * dx + dy * dy).sqrt(),
                            commanded_distance: self.episode_cmd_dist[w],
                            fell: fell_slice.get(w).copied().unwrap_or(false),
                        },
                    ));
                }
            }
            completed
        } else {
            Vec::new()
        };

        let all_done = done_vec.iter().all(|&d| d);
        let can_splice_all = all_done
            || (self.commands.supports_gpu_splice()
                && self
                    .base_controller
                    .as_ref()
                    .is_none_or(|bc| bc.supports_gpu_splice()));
        let use_reset_pool =
            !self.has_custom_reset_events() && can_splice_all && self.reset_pool.is_some();

        let startup = *self.events.startup_params();
        let preserve_custom = self.has_custom_startup_events();

        if use_reset_pool {
            self.splice_from_reset_pool(mask, Some(done_vec), all_done)?;
            if self.env_cfg.curriculum.has_terrain_levels() {
                if let Some(pool) = &self.reset_pool
                    && pool.spawn_xy.len() == self.num_envs
                {
                    for (w, &is_done) in done_vec.iter().enumerate() {
                        if is_done {
                            self.episode_spawn_xy[w] = pool.spawn_xy[w];
                            self.episode_cmd_dist[w] = 0.0;
                        }
                    }
                }
                if !completed_terrain.is_empty() {
                    self.curriculum.on_episode_end(&completed_terrain);
                }
            }
        } else {
            if !completed_terrain.is_empty() {
                self.curriculum.on_episode_end(&completed_terrain);
            }
            let tile_indices: Vec<usize> = (0..self.num_envs)
                .map(|w| self.curriculum.spawn_tile_index(w))
                .collect();
            let pose_override = self.commands.reset_masked(
                mask,
                done_vec,
                &self.model,
                self.mode,
                self.curriculum.command_vel_scale(),
                reset_key.child(7),
                &self.device,
            )?;
            let fresh_state = self.sample_reset_state(
                &tile_indices,
                pose_override,
                self.curriculum.dr_scale(),
                reset_key.child(0),
            )?;
            let fresh_action = self.actions.reset(self.num_envs, reset_key.child(1))?;

            self.state = splice_env_state(
                mask,
                Some(done_vec),
                &startup,
                preserve_custom,
                &fresh_state,
                self.state.clone(),
            );
            for (idx, entry) in self.custom_events.iter().enumerate() {
                if matches!(entry.mode, EventMode::Reset)
                    && (self.mode == Mode::Train || entry.preserve_on_play)
                {
                    (entry.func)(
                        &mut self.state,
                        Some(mask),
                        reset_key.child(6).child(u32::try_from(idx)?),
                    )?;
                }
            }
            self.commands
                .sync_post_reset(&self.state.qpos, Some(mask))?;

            if let Some(bc) = &mut self.base_controller {
                let _ = bc.reset_masked(
                    mask,
                    done_vec,
                    &self.state.qpos,
                    &self.state.qvel,
                    &self.commands,
                    &self.device,
                )?;
            }

            self.action_state =
                self.actions
                    .splice(mask, &fresh_action, self.action_state.clone())?;
            self.sensor_state = self.sensors.reset_subset(
                &self.state.qpos,
                &self.state.qvel,
                done_vec,
                self.mode,
                reset_key.child(2),
                self.sensor_state.clone(),
            )?;

            if startup.physics.is_none() {
                if let Some(fresh_dr) = self.events.sample_reset_physics_dr(
                    self.num_envs,
                    self.mode,
                    self.curriculum.dr_scale(),
                    reset_key.child(3),
                    &self.device,
                )? {
                    match &mut self.dr {
                        Some(cur_dr) => {
                            cur_dr.params =
                                splice_tensor_2(mask, &fresh_dr.params, cur_dr.params.clone());
                        }
                        None => {
                            self.dr = Some(PhysicsDrBatch {
                                params: fresh_dr.params,
                            });
                        }
                    }
                } else {
                    self.dr = None;
                }
            }

            let reset_obs_key = reset_key.child(4);
            let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
            let zero_ctrl =
                Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);
            let reset_fk = self.compute_state_fk(&self.state)?;
            let reset_fk_leaves = reset_fk.as_ref().map(fk_to_leaves);
            let view = self.make_view(
                &self.state,
                &self.state,
                &zero_act,
                &zero_ctrl,
                &self.commands,
                Some(&self.sensor_state.readings),
                reset_obs_key,
                reset_fk_leaves.as_ref(),
                false,
            );
            let raw_frames =
                self.obs
                    .compute_filtered(&view, reset_obs_key, self.obs_skip_group())?;
            let fresh_histories = self.init_histories_from_frames(raw_frames)?;
            self.histories = Self::splice_histories(&self.histories, mask, &fresh_histories);
            self.last_reset_obs_key = Some(reset_obs_key);
            self.last_fk = reset_fk;

            if self.env_cfg.curriculum.has_terrain_levels() {
                let updated_xy = read_xy(&self.state.qpos)?;
                for (w, &is_done) in done_vec.iter().enumerate() {
                    if is_done {
                        self.episode_spawn_xy[w] = updated_xy[w];
                        self.episode_cmd_dist[w] = 0.0;
                    }
                }
            }
        }

        Ok(self.obs_batch_from_buffers())
    }

    fn advance_state(
        prev: &EnvState,
        actions: &Tensor<2>,
        physics: (Tensor<2>, Tensor<2>, Tensor<2>),
    ) -> EnvState {
        let (qpos, qvel, warm) = physics;
        EnvState {
            qpos,
            qvel,
            warm,
            previous: actions.clone(),
            prev_previous: prev.previous.clone(),
            friction: prev.friction.clone(),
            com: prev.com.clone(),
            bias: prev.bias.clone(),
            terrain_tiles: prev.terrain_tiles.clone(),
            steps: prev.steps.clone() + 1,
        }
    }

    fn record_step_metrics(
        &mut self,
        next_state: &EnvState,
        next_sensor_state: &SensorState,
        actions: &Tensor<2>,
        reward_terms: Vec<(String, Tensor<1>)>,
    ) {
        let active_mask = self.active_mask.as_ref();
        if self.metrics.tracks_reward_breakdown() && !reward_terms.is_empty() {
            let mut names = Vec::with_capacity(reward_terms.len());
            let mut vals = Vec::with_capacity(reward_terms.len());
            for (name, contrib) in reward_terms {
                names.push(format!("reward/{name}"));
                vals.push(contrib.inner());
            }
            let stacked: Tensor<2> = Tensor::stack(vals, 0);
            let means = masked_mean_rows(&stacked, active_mask);
            self.deferred_metrics.record_mean_batch(names, means);
        }

        // Delegate command-owned metrics (vel/lin_err, vel/ang_err, jump/*, tracking/*).
        self.commands.record_metrics(
            next_state,
            active_mask,
            &self.metrics,
            &mut self.deferred_metrics,
        );

        // If JumpStats metrics are enabled without a JumpCommand, still record root height stats.
        if self.metrics.tracks_jump() && self.commands.first_of_type::<JumpCommand>().is_none() {
            let root_h = self.relative_root_z(&next_state.qpos);
            self.deferred_metrics.record_mean_tensor(
                "jump/root_height_mean",
                masked_mean_1d(&root_h, active_mask),
            );
            self.deferred_metrics
                .record_max_tensor("jump/root_height_max", masked_max_1d(&root_h, active_mask));
        }

        if self.metrics.tracks_contact()
            && let Some(c) = next_sensor_state.readings.contact(None)
        {
            let forces = c.forces.clone().mean_dim(1).squeeze_dim::<1>(1).inner();
            let in_contact = c.in_contact.clone().mean_dim(1).squeeze_dim::<1>(1).inner();
            let air_time = c.air_time.clone().mean_dim(1).squeeze_dim::<1>(1).inner();
            let stacked: Tensor<2> = Tensor::stack(vec![forces, in_contact, air_time], 0);
            let means = masked_mean_rows(&stacked, active_mask);
            self.deferred_metrics.record_mean_batch(
                vec![
                    "contact/force_mean".to_owned(),
                    "contact/frac".to_owned(),
                    "contact/air_time_mean".to_owned(),
                ],
                means,
            );
        }

        if self.metrics.tracks_action_energy() {
            let action_rate_sq = (actions.clone() - self.state.previous.clone())
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
            self.deferred_metrics.record_mean_tensor(
                "energy/action_rate_sq",
                masked_mean_1d(&action_rate_sq, active_mask),
            );
        }

        if self.metrics.tracks_curriculum() {
            let c = self.curriculum.snapshot();
            self.metrics
                .record_scalar("curriculum/mean_terrain_level", c.mean_terrain_level);
            self.metrics
                .record_scalar("curriculum/command_vel_scale", c.command_vel_scale);
            self.metrics
                .record_scalar("curriculum/dr_scale", c.dr_scale);
            self.metrics
                .record_max_scalar("curriculum/max_terrain_level", c.max_terrain_level as f64);
        }

        const MAX_DEFERRED_METRIC_TENSORS: usize = 256;
        if self.deferred_metrics.pending_tensors() >= MAX_DEFERRED_METRIC_TENSORS {
            let _ = self.deferred_metrics.flush_into(&mut self.metrics);
        }
    }

    #[allow(clippy::type_complexity)]
    fn finish_step(
        &mut self,
        actions: &Tensor<2>,
        ctrl: &Tensor<2>,
        next_action_state: ActionState,
        step_res: StepResult,
        step_key: Key,
        capture_post_cmd_snap: bool,
    ) -> Result<FinishStepResult> {
        let next_state = Self::advance_state(
            &self.state,
            actions,
            (
                step_res.state.qpos,
                step_res.state.qvel,
                step_res.state.warm,
            ),
        );
        let next_sensor_state = self.sensors.update(
            &self.sensor_state,
            &next_state.qpos,
            &next_state.qvel,
            Some(&step_res.contact_forces),
            self.mode,
            step_key.child(0),
        )?;
        let next_sensor_readings = next_sensor_state.readings.detached();

        let pre_fk_full = self.compute_state_fk(&next_state)?;
        let pre_fk_leaves = pre_fk_full.as_ref().map(fk_to_leaves);
        let (reward, reward_terms, terminated, truncated, pre_fk, detached_cache) = {
            let mut pre_view = self.make_view(
                &self.state,
                &next_state,
                actions,
                ctrl,
                &self.commands,
                Some(&next_sensor_state.readings),
                step_key.child(4),
                pre_fk_leaves.as_ref(),
                true,
            );
            let (reward, reward_terms) = if self.skip_rewards {
                (Tensor::zeros([self.num_envs], &self.device), Vec::new())
            } else {
                let rew_out = self.rewards.compute(
                    &pre_view,
                    Some(self.curriculum.reward_multipliers()),
                    self.metrics.tracks_reward_breakdown(),
                )?;
                (sanitize(rew_out.total), rew_out.breakdown)
            };
            let (term, trunc) = self.terminations.compute(&pre_view)?;
            let pre_fk = pre_view.take_kinematics_leaves();
            let detached_cache = if capture_post_cmd_snap {
                pre_view.take_detached_cache()
            } else {
                DetachedStepCache::default()
            };
            (reward, reward_terms, term, trunc, pre_fk, detached_cache)
        };
        let done = terminated.clone().bool_or(truncated.clone());

        if self.env_cfg.curriculum.has_terrain_levels()
            && let Some((_, vel_cmd)) = self.commands.first_of_type::<UniformVelocityCommand>()
        {
            let dt = self.env_cfg.sim.control_dt as f32;
            let cmd_flat = part(vel_cmd.commands(), 0, 2)
                .try_into_data()?
                .try_into_vec_as::<f32>()?;
            for (dist, pair) in self
                .episode_cmd_dist
                .iter_mut()
                .zip(cmd_flat.as_chunks::<2>().0)
            {
                let vx = pair[0];
                let vy = pair[1];
                *dist += (vx * vx + vy * vy).sqrt() * dt;
            }
        }

        self.record_step_metrics(&next_state, &next_sensor_state, actions, reward_terms);
        if let Some(prev) = self.active_mask.take() {
            self.active_mask = Some(prev.bool_and(done.clone().bool_not()));
        }

        self.prev_sensor_state = Some(self.sensor_state.detached());
        self.last_sensor_key = Some(step_key.child(0));
        self.state = next_state;
        self.action_state = next_action_state;
        self.sensor_state = next_sensor_state;

        // Advance command generators (resampling, heading/carrot integration, jump phase tick,
        // motion frame advance) and optional residual base controller on the post-physics state.
        self.commands.step_with_state(
            &done,
            self.mode,
            self.curriculum.command_vel_scale(),
            step_key.child(1),
            &self.device,
            &self.state.qpos,
            self.env_cfg.sim.control_dt,
        )?;
        let post_cmd_snap = capture_post_cmd_snap.then(|| self.commands.snapshot());

        if let Some(bc) = &mut self.base_controller {
            let _ = bc.step(
                &self.state.qpos,
                &self.state.qvel,
                &self.commands,
                &self.device,
            )?;
        }

        // Compute pre-reset post-step observations once (reused directly for `obs` whenever
        // neither an interval push nor an auto-reset mutates state!).
        let obs_key = step_key.child(4);
        let pre_frames = {
            let obs_view = self.make_view(
                &self.state,
                &self.state,
                actions,
                ctrl,
                &self.commands,
                Some(&self.sensor_state.readings),
                obs_key,
                pre_fk.as_ref(),
                false,
            );
            self.obs
                .compute_filtered(&obs_view, obs_key, self.obs_skip_group())?
        };
        let pre_histories = self.push_histories(&self.histories, pre_frames)?;
        let pre_reset_obs = Self::flatten_histories(&pre_histories);

        // Apply optional interval perturbations (PushRobot & custom interval events).
        let mut state_mutated_by_interval = false;
        let mut qpos_mutated_by_interval = false;
        if self.mode == Mode::Train && !self.events.interval_pushes().is_empty() {
            let rel_z = self.relative_root_z(&self.state.qpos);
            self.state.qvel = self.events.apply_interval_pushes(
                &self.state.qvel,
                &self.state.qpos,
                &done,
                Some(&rel_z),
                self.model.height_scale as f32,
                step_key.child(2),
                &self.device,
            )?;
            state_mutated_by_interval = true;
        }
        if self.has_custom_interval_events() {
            let mut next_state_mut = self.state.clone();
            self.apply_custom_interval_events(&mut next_state_mut, &done, step_key.child(5))?;
            self.state = next_state_mut;
            state_mutated_by_interval = true;
            qpos_mutated_by_interval = true;
        }

        if state_mutated_by_interval {
            if let Some(prev_sensor) = &self.prev_sensor_state {
                self.sensors.refresh_kinematics_in_place(
                    &mut self.sensor_state,
                    prev_sensor,
                    &self.state.qpos,
                    &self.state.qvel,
                    qpos_mutated_by_interval,
                    self.mode,
                    step_key.child(0),
                )?;
            }
            let post_fk_full = self.compute_state_fk(&self.state)?;
            let post_fk_leaves = post_fk_full.as_ref().map(fk_to_leaves);
            let post_frames = {
                let post_view = self.make_view(
                    &self.state,
                    &self.state,
                    actions,
                    ctrl,
                    &self.commands,
                    Some(&self.sensor_state.readings),
                    obs_key,
                    post_fk_leaves.as_ref(),
                    false,
                );
                self.obs
                    .compute_filtered(&post_view, obs_key, self.obs_skip_group())?
            };
            self.histories = self.push_histories(&self.histories, post_frames)?;
            self.last_fk = post_fk_full;
        } else {
            // Zero-overhead reuse of `pre_histories` and `pre_fk_full` (no double `observe` or FK).
            self.histories = pre_histories;
            self.last_fk = pre_fk_full.clone();
        }
        self.last_obs_key = obs_key;

        let obs = if self.auto_reset {
            if self.can_use_gpu_reset_pool() {
                self.last_was_reset = Some(done.clone());
                self.apply_masked_reset_pool_gpu(&done)?
            } else {
                let done_vec = bool_vec(&done)?;
                if done_vec.iter().any(|&d| d) {
                    let term_vec = bool_vec(&terminated)?;
                    self.last_was_reset = Some(done.clone());
                    self.apply_masked_reset(&done, &done_vec, Some(&term_vec), step_key.child(3))?
                } else {
                    self.last_was_reset = None;
                    self.last_reset_obs_key = None;
                    if state_mutated_by_interval {
                        self.obs_batch_from_buffers()
                    } else {
                        pre_reset_obs.clone()
                    }
                }
            }
        } else {
            self.last_was_reset = None;
            self.last_reset_obs_key = None;
            if state_mutated_by_interval {
                self.obs_batch_from_buffers()
            } else {
                pre_reset_obs.clone()
            }
        };

        Ok(FinishStepResult {
            out: StepOutput {
                obs,
                pre_reset_obs,
                reward,
                terminated,
                truncated,
                metrics: BTreeMap::new(),
            },
            next_sensor_readings,
            done,
            post_cmd_snap,
            reached_fk: pre_fk_full,
            detached_cache,
        })
    }
}

impl<B: PhysicsBackend> VecEnv for ManagerBasedRlEnv<B> {
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn obs_spec(&self) -> &ObsGroupsSpec {
        self.obs.spec()
    }

    fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> Result<ObsBatch> {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        let reset_key = epoch_key(self.seed, 1000, self.reset_epoch);
        match env_mask {
            None => self.initialize_or_reset_all(reset_key, false, None, None),
            Some(mask) => {
                if let Some(active) = self.active_mask.take() {
                    self.active_mask = Some(active.bool_or(mask.clone()));
                }
                self.last_was_reset = Some(match self.last_was_reset.take() {
                    Some(prev) => prev.bool_or(mask.clone()),
                    None => mask.clone(),
                });
                if self.can_use_gpu_reset_pool() {
                    self.apply_masked_reset_pool_gpu(mask)
                } else {
                    let done_vec = bool_vec(mask)?;
                    self.apply_masked_reset(mask, &done_vec, None, reset_key)
                }
            }
        }
    }

    fn step(&mut self, actions: &Tensor<2>) -> Result<StepOutput> {
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 2000, self.step_count);
        let domain = Domain {
            friction: self.state.friction.clone(),
            com: self.state.com.clone(),
        };
        let phys = Physics {
            qpos: self.state.qpos.clone(),
            qvel: self.state.qvel.clone(),
            warm: self.state.warm.clone(),
        };
        let base_ctrl = self
            .base_controller
            .as_ref()
            .and_then(|bc| bc.current_base_ctrl().cloned());
        let (ctrl, next_action_state) =
            self.actions
                .process_with_base(&self.action_state, actions, base_ctrl.as_ref())?;
        let dr = to_engine_dr(self.dr.as_ref());
        let step_res = self
            .backend
            .forward_with_dr(&phys, &ctrl, &domain, dr.as_ref())?;
        let finished =
            self.finish_step(actions, &ctrl, next_action_state, step_res, step_key, false)?;
        Ok(finished.out)
    }

    fn update_curriculum(
        &mut self,
        update_idx: u64,
        metrics: &BTreeMap<String, f64>,
    ) -> CurriculumSnapshot {
        self.curriculum.on_update(update_idx, metrics)
    }

    fn curriculum_state(&self) -> Option<CurriculumState> {
        Some(self.curriculum.state_dict())
    }

    fn load_curriculum_state(&mut self, state: &CurriculumState) -> Result<()> {
        self.curriculum.load_state_dict(state)?;
        self.reset_pool = None;
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        let reset_key = epoch_key(self.seed, 1000, self.reset_epoch);
        let _ = self.initialize_or_reset_all(reset_key, true, None, None)?;
        Ok(())
    }

    fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
        let _ = self.deferred_metrics.flush_into(&mut self.metrics);
        let out = self.metrics.drain();
        if let Some(&err) = out.get("vel/lin_err") {
            self.last_lin_vel_err = err as f32;
        }
        out
    }
}

impl<B: PhysicsBackend> DiffVecEnv for ManagerBasedRlEnv<B> {
    type Tape = ManagerBasedRlEnvTape<B::Tape>;
    type StateCotangent = ManagerBasedCotangent;

    fn step_diff(&mut self, actions: &Tensor<2>) -> Result<(StepOutput, Self::Tape)> {
        if self.sensors.has_delayed_imu() {
            return Err(Error::UnsupportedDiffFeature {
                feature: "Imu(delay_steps > 0)",
                reason: "delayed IMU BPTT cotangent buffering is not yet implemented; set delay_steps: 0 for differentiable training",
            });
        }
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 2000, self.step_count);
        let prev_state = self.state.detached();
        let prev_action_state = self.action_state.clone();
        let prev_sensor_state = self.sensor_state.detached();
        let prev_prev_sensor_state = self.prev_sensor_state.clone();
        let prev_sensor_key = self.last_sensor_key;
        let prev_sensor_readings = self.sensor_state.readings.detached();
        let prev_command_snap = self.commands.snapshot();
        let base_ctrl = self
            .base_controller
            .as_ref()
            .and_then(|bc| bc.current_base_ctrl().map(|t| t.clone().inner()));
        let prev_obs_key = self.last_obs_key;
        let prev_reset_obs_key = self.last_reset_obs_key;
        let prev_was_reset = self.last_was_reset.clone();
        let prev_fk = self.last_fk.clone();
        let dr = to_engine_dr(self.dr.as_ref());
        let domain = Domain {
            friction: prev_state.friction.clone(),
            com: prev_state.com.clone(),
        };
        let phys = Physics {
            qpos: prev_state.qpos.clone(),
            qvel: prev_state.qvel.clone(),
            warm: prev_state.warm.clone(),
        };
        let (ctrl, next_action_state) =
            self.actions
                .process_with_base(&prev_action_state, actions, base_ctrl.as_ref())?;
        let (step_res, physics_tape) =
            self.backend
                .step_with_dr(&phys, &ctrl, &domain, dr.as_ref())?;
        let reached = step_res.state.clone();
        let finished =
            self.finish_step(actions, &ctrl, next_action_state, step_res, step_key, true)?;
        let post_command_snap = finished.post_cmd_snap.ok_or_else(|| {
            Error::Invalid("missing post-step command snapshot in step_diff".into())
        })?;
        let tape = ManagerBasedRlEnvTape {
            prev_state,
            prev_action_state,
            prev_sensor_state,
            prev_prev_sensor_state,
            prev_sensor_key,
            prev_sensor_readings,
            next_sensor_readings: finished.next_sensor_readings,
            prev_command_snap,
            post_command_snap,
            base_ctrl,
            raw_action: actions.clone(),
            ctrl: ctrl.inner().autodiff(),
            reached,
            physics_tape,
            dr,
            done: finished.done,
            prev_obs_key,
            prev_reset_obs_key,
            prev_was_reset,
            prev_fk,
            reached_fk: finished.reached_fk,
            detached_cache: finished.detached_cache,
            step_key,
        };
        Ok((finished.out, tape))
    }

    fn step_vjp(
        &self,
        tape: &Self::Tape,
        grads: &StepGrads,
        next_state_grad: Option<&Self::StateCotangent>,
    ) -> Result<(Tensor<2>, Self::StateCotangent)> {
        let domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let fk_raw = if self.needs_kinematics {
            match &tape.reached_fk {
                Some(fk) => Some(fk.clone()),
                None => self.backend.kinematics(&tape.reached, &domain)?,
            }
        } else {
            None
        };

        let prev_commands = self.commands.at_snapshot(&tape.prev_command_snap)?;
        let raw_next = Self::advance_state(
            &tape.prev_state,
            &tape.raw_action,
            (
                tape.reached.qpos.clone(),
                tape.reached.qvel.clone(),
                tape.reached.warm.clone(),
            ),
        );
        let raw_fk_leaves = fk_raw.as_ref().map(fk_to_leaves);
        let fused_rew_vjp = if self.rewards.has_fused_evaluator() {
            let raw_reward_view = self.make_view(
                &tape.prev_state,
                &raw_next,
                &tape.raw_action,
                &tape.ctrl,
                &prev_commands,
                Some(&tape.next_sensor_readings),
                tape.step_key.child(4),
                raw_fk_leaves.as_ref(),
                true,
            );
            self.rewards.compute_vjp(
                &raw_reward_view,
                Some(self.curriculum.reward_multipliers()),
                &grads.d_reward,
            )?
        } else {
            None
        };

        let post_commands = if grads.d_obs.is_empty() {
            None
        } else {
            Some(self.commands.at_snapshot(&tape.post_command_snap)?)
        };

        let has_imu_carry = next_state_grad.is_some_and(|c| !c.imu_prev_vel_grad.is_empty());
        let fused_post_obs = if !grads.d_obs.is_empty()
            && !has_imu_carry
            && fused_rew_vjp.is_some()
            && self.obs.has_fused_evaluator()
            && !self.sensors.has_differentiable_kinematics()
            && let Some(cmds) = &post_commands
        {
            let mut d_frames: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            let mut carried_fast: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            for group_name in self.obs.group_names() {
                let Some(grp) = self.obs.group(group_name) else {
                    continue;
                };
                let mut carried = next_state_grad
                    .and_then(|c| c.history_grads.get(group_name))
                    .map(|p| mask_rows_zero(&tape.done, p));
                if let Some(d_grp) = grads.d_obs.get(group_name) {
                    if grp.history_len <= 1 {
                        d_frames.insert(group_name.clone(), d_grp.clone().inner());
                    } else {
                        let slots = grp.history_len - 1;
                        let pend_cols = slots * grp.step_dim;
                        let d_newest = d_grp.clone().slice_dim(1, pend_cols..grp.total_dim).inner();
                        let d_older = d_grp.clone().slice_dim(1, 0..pend_cols);
                        d_frames.insert(group_name.clone(), d_newest);
                        carried = Some(match carried {
                            Some(prev) => prev + d_older,
                            None => d_older,
                        });
                    }
                }
                if let Some(c) = carried {
                    carried_fast.insert(group_name.clone(), c);
                }
            }
            let raw_post_view = self.make_view(
                &raw_next,
                &raw_next,
                &tape.raw_action,
                &tape.ctrl,
                cmds,
                Some(&tape.next_sensor_readings),
                tape.step_key.child(4),
                raw_fk_leaves.as_ref(),
                false,
            );
            self.obs
                .compute_vjp(&raw_post_view, &d_frames)?
                .map(|v| (v, carried_fast))
        } else {
            None
        };

        let (
            mut d_qpos,
            mut d_qvel,
            mut d_action_direct,
            d_ctrl_direct,
            s_qpos_grad,
            s_qvel_grad,
            mut s_prev_grad,
            s_prev_prev_grad,
            carried_history_grads,
        ) = if !has_imu_carry
            && (grads.d_obs.is_empty() || fused_post_obs.is_some())
            && let Some(fused) = fused_rew_vjp
        {
            // Pure analytical fast path: zero Burn autodiff graph construction or backward pass.
            let (fused_obs_opt, carried_history_grads) = match fused_post_obs {
                Some((obs_vjp, carried)) => (Some(obs_vjp), carried),
                None => {
                    let mut carried_history_grads: BTreeMap<String, Tensor<2>> = BTreeMap::new();
                    if let Some(carry) = next_state_grad {
                        for group_name in self.obs.group_names() {
                            if let Some(pending) = carry.history_grads.get(group_name) {
                                carried_history_grads.insert(
                                    group_name.clone(),
                                    mask_rows_zero(&tape.done, pending),
                                );
                            }
                        }
                    }
                    (None, carried_history_grads)
                }
            };

            let mut d_qpos = fused.d_qpos;
            let mut d_qvel = tape.reached.qvel.zeros_like();
            let mut d_action_direct = fused.d_action;
            let d_ctrl_direct = tape.ctrl.zeros_like();

            let mut xpos_g = fused.d_xpos.inner();
            let mut xquat_g = fused.d_xquat.inner();
            let mut cvel_g = fused.d_cvel.inner();
            let mut sub_g = fused.d_subtree_com.inner();

            if let Some(obs_vjp) = fused_obs_opt {
                d_qpos = d_qpos + obs_vjp.d_qpos;
                d_qvel = d_qvel + obs_vjp.d_qvel;
                d_action_direct = d_action_direct + obs_vjp.d_previous;
                if let Some(g) = obs_vjp.d_xpos {
                    xpos_g = xpos_g + g.inner();
                }
                if let Some(g) = obs_vjp.d_xquat {
                    xquat_g = xquat_g + g.inner();
                }
                if let Some(g) = obs_vjp.d_cvel {
                    cvel_g = cvel_g + g.inner();
                }
                if let Some(g) = obs_vjp.d_subtree_com {
                    sub_g = sub_g + g.inner();
                }
            }

            if let Some(fk) = &fk_raw {
                let (dq_fk, dv_fk) = self.backprop_kinematics_vjp(
                    &tape.reached,
                    &domain,
                    &fk.qpos,
                    xpos_g,
                    xquat_g,
                    cvel_g,
                    sub_g,
                )?;
                d_qpos = d_qpos + dq_fk;
                d_qvel = d_qvel + dv_fk;
            }

            (
                d_qpos,
                d_qvel,
                d_action_direct,
                d_ctrl_direct,
                tape.prev_state.qpos.zeros_like(),
                tape.prev_state.qvel.zeros_like(),
                fused.d_prev_action,
                tape.prev_state.prev_previous.zeros_like(),
                carried_history_grads,
            )
        } else {
            let s = ManagerBasedCotangent::leaves(&tape.prev_state);
            let a = leaf(&tape.raw_action);
            let ctrl_leaf = leaf(&tape.ctrl);
            let q = leaf(&tape.reached.qpos);
            let v = leaf(&tape.reached.qvel);
            let next =
                Self::advance_state(&s, &a, (q.clone(), v.clone(), tape.reached.warm.clone()));

            let prev_imu_vels = if self.sensors.has_differentiable_kinematics() {
                Some(self.sensors.eval_imu_lin_vels(&s.qpos, &s.qvel))
            } else {
                None
            };
            let next_sensors = if self.sensors.has_differentiable_kinematics() {
                self.sensors.recompute_kinematic_readings(
                    &tape.prev_sensor_state,
                    &next.qpos,
                    &next.qvel,
                    &tape.next_sensor_readings,
                    prev_imu_vels.as_ref(),
                    self.mode,
                    tape.step_key.child(0),
                )?
            } else {
                tape.next_sensor_readings.clone()
            };

            let fk_bundle = fk_raw.as_ref().map(fk_to_diff_leaves);
            let fk_ref = fk_bundle.as_ref().map(|(_, leaves)| leaves);

            let mut objective: Option<Tensor<1>> = if fused_rew_vjp.is_none() {
                let reward_view = self
                    .make_view(
                        &s,
                        &next,
                        &a,
                        &ctrl_leaf,
                        &prev_commands,
                        Some(&next_sensors),
                        tape.step_key.child(4),
                        fk_ref,
                        true,
                    )
                    .with_detached_cache(tape.detached_cache.clone());
                let rew_out = self.rewards.compute(
                    &reward_view,
                    Some(self.curriculum.reward_multipliers()),
                    false,
                )?;
                let rew = sanitize(rew_out.total);
                Some(dot(rew, grads.d_reward.clone().inner()))
            } else {
                None
            };

            // Evaluate ONLY observation groups present in `grads.d_obs` and carry generalized
            // history gradients for every group with `history_len > 1`.
            let post_obs_view = post_commands.as_ref().map(|cmds| {
                self.make_view(
                    &next,
                    &next,
                    &a,
                    &ctrl_leaf,
                    cmds,
                    Some(&next_sensors),
                    tape.step_key.child(4),
                    fk_ref,
                    false,
                )
            });

            let mut carried_history_grads: BTreeMap<String, Tensor<2>> = BTreeMap::new();
            for (idx, group_name) in self.obs.group_names().iter().enumerate() {
                let Some(grp) = self.obs.group(group_name) else {
                    continue;
                };
                let mut carried: Option<Tensor<2>> = next_state_grad
                    .and_then(|c| c.history_grads.get(group_name))
                    .map(|pending| mask_rows_zero(&tape.done, pending));

                if let Some(d_grp) = grads.d_obs.get(group_name)
                    && let Some(obs_view) = &post_obs_view
                {
                    let (d_newest, d_older) = if grp.history_len <= 1 {
                        (d_grp.clone().inner(), None)
                    } else {
                        let pend_cols = (grp.history_len - 1) * grp.step_dim;
                        (
                            d_grp.clone().slice_dim(1, pend_cols..grp.total_dim).inner(),
                            Some(d_grp.clone().slice_dim(1, 0..pend_cols)),
                        )
                    };
                    let grp_key = tape.step_key.child(4).child(u32::try_from(idx)?);
                    let obs_dot = self
                        .obs
                        .compute_group_vjp_dot(group_name, obs_view, grp_key, d_newest)?;
                    objective = Some(match objective {
                        Some(acc) => acc + obs_dot,
                        None => obs_dot,
                    });
                    if let Some(older) = d_older {
                        carried = Some(match carried {
                            Some(prev) => prev + older,
                            None => older,
                        });
                    }
                }

                if let Some(c) = carried {
                    carried_history_grads.insert(group_name.clone(), c);
                }
            }

            // Carry step `t + 1` `obs_vjp` (`ImuLinAcc`) previous-velocity sensitivity back into
            // step `t`'s `prev_state` IMU linear velocity `v_imu(s.qpos, s.qvel)`.
            if let Some(carry) = next_state_grad
                && !carry.imu_prev_vel_grad.is_empty()
                && let Some(prev_vels) = &prev_imu_vels
            {
                for (name, d_prev_vel) in &carry.imu_prev_vel_grad {
                    if let Some(v_prev) = prev_vels.get(name) {
                        let term = dot(v_prev.clone(), mask_rows_zero(&tape.done, d_prev_vel));
                        objective = Some(match objective {
                            Some(acc) => acc + term,
                            None => term,
                        });
                    }
                }
            }

            let direct = objective.and_then(|o| o.is_tracked().then(|| o.backward()));
            let mut d_qpos = gradient_opt(&q, direct.as_ref());
            let mut d_qvel = gradient_opt(&v, direct.as_ref());
            let mut d_action_direct = gradient_opt(&a, direct.as_ref());
            let d_ctrl_direct = gradient_opt(&ctrl_leaf, direct.as_ref());
            let s_qpos_grad = gradient_opt(&s.qpos, direct.as_ref());
            let s_qvel_grad = gradient_opt(&s.qvel, direct.as_ref());
            let mut s_prev_grad = gradient_opt(&s.previous, direct.as_ref());
            let s_prev_prev_grad = gradient_opt(&s.prev_previous, direct.as_ref());

            if let Some((fk_qpos, leaves)) = fk_bundle {
                let g_xpos = direct.as_ref().and_then(|g| leaves.xpos.grad(g));
                let g_xquat = direct.as_ref().and_then(|g| leaves.xquat.grad(g));
                let g_cvel = direct.as_ref().and_then(|g| leaves.cvel.grad(g));
                let g_subtree = direct.as_ref().and_then(|g| leaves.subtree_com.grad(g));
                let has_diff_fk = g_xpos.is_some()
                    || g_xquat.is_some()
                    || g_cvel.is_some()
                    || g_subtree.is_some();
                if has_diff_fk || fused_rew_vjp.is_some() {
                    let (mut xpos_g, mut xquat_g, mut cvel_g, mut sub_g) =
                        if let Some(fused) = fused_rew_vjp {
                            d_qpos = d_qpos + fused.d_qpos;
                            d_action_direct = d_action_direct + fused.d_action;
                            s_prev_grad = s_prev_grad + fused.d_prev_action;
                            (
                                fused.d_xpos.inner(),
                                fused.d_xquat.inner(),
                                fused.d_cvel.inner(),
                                fused.d_subtree_com.inner(),
                            )
                        } else {
                            (
                                leaves.xpos.zeros_like().inner(),
                                leaves.xquat.zeros_like().inner(),
                                leaves.cvel.zeros_like().inner(),
                                leaves.subtree_com.zeros_like().inner(),
                            )
                        };
                    if let Some(g) = g_xpos {
                        xpos_g = xpos_g + g;
                    }
                    if let Some(g) = g_xquat {
                        xquat_g = xquat_g + g;
                    }
                    if let Some(g) = g_cvel {
                        cvel_g = cvel_g + g;
                    }
                    if let Some(g) = g_subtree {
                        sub_g = sub_g + g;
                    }
                    let (dq_fk, dv_fk) = self.backprop_kinematics_vjp(
                        &tape.reached,
                        &domain,
                        &fk_qpos,
                        xpos_g,
                        xquat_g,
                        cvel_g,
                        sub_g,
                    )?;
                    d_qpos = d_qpos + dq_fk;
                    d_qvel = d_qvel + dv_fk;
                }
            } else if let Some(fused) = fused_rew_vjp {
                d_qpos = d_qpos + fused.d_qpos;
                d_action_direct = d_action_direct + fused.d_action;
                s_prev_grad = s_prev_grad + fused.d_prev_action;
            }

            (
                d_qpos,
                d_qvel,
                d_action_direct,
                d_ctrl_direct,
                s_qpos_grad,
                s_qvel_grad,
                s_prev_grad,
                s_prev_prev_grad,
                carried_history_grads,
            )
        };

        // Carry masked state cotangent from step `t + 1` analytically (`next.qpos = q`,
        // `next.qvel = v`, `next.previous = a`).
        if let Some(carry) = next_state_grad {
            d_qpos = d_qpos + mask_rows_zero(&tape.done, &carry.qpos);
            d_qvel = d_qvel + mask_rows_zero(&tape.done, &carry.qvel);
            d_action_direct = d_action_direct + mask_rows_zero(&tape.done, &carry.previous);
            s_prev_grad = s_prev_grad + mask_rows_zero(&tape.done, &carry.prev_previous);
        }

        let (dq_in, dv_in, d_ctrl_phys) = self.backend.vjp_with_dr(
            &tape.physics_tape,
            &domain,
            tape.dr.as_ref(),
            &d_qpos,
            &d_qvel,
        )?;
        let d_ctrl = d_ctrl_phys + d_ctrl_direct;

        // Backpropagate through ActionManager: analytical fast path when stateless (no delay or
        // low-pass filter), otherwise full Burn autodiff through delay ring & EMA filter.
        let (d_action, action_filter_grad, action_delay_grad) = if self.actions.is_direct_linear() {
            let d_act_ctrl = self.actions.vjp_direct_with_base(
                &tape.raw_action,
                tape.base_ctrl.as_ref(),
                &d_ctrl,
            )?;
            let action_filter_grad = tape.prev_action_state.last_filtered.zeros_like().inner();
            let action_delay_grad = tape
                .prev_action_state
                .delay_buffer
                .iter()
                .map(|b| b.zeros_like().inner())
                .collect();
            (
                d_action_direct + d_act_ctrl,
                action_filter_grad,
                action_delay_grad,
            )
        } else {
            let a_ctrl = leaf(&tape.raw_action);
            let act_leaves = ActionState {
                last_filtered: leaf(&tape.prev_action_state.last_filtered),
                delay_buffer: tape
                    .prev_action_state
                    .delay_buffer
                    .iter()
                    .map(leaf)
                    .collect(),
                world_delays: tape.prev_action_state.world_delays.clone(),
            };
            let (ctrl, next_act_state) =
                self.actions
                    .process_with_base(&act_leaves, &a_ctrl, tape.base_ctrl.as_ref())?;
            let mut control_obj = dot(ctrl, d_ctrl.inner());
            if let Some(carry) = next_state_grad {
                control_obj = control_obj + carry.contribute_action(&next_act_state, &tape.done);
            }
            let control = control_obj.is_tracked().then(|| control_obj.backward());

            let d_action = d_action_direct + gradient_opt(&a_ctrl, control.as_ref());
            let action_filter_grad = gradient_opt(&act_leaves.last_filtered, control.as_ref());
            let action_delay_grad = act_leaves
                .delay_buffer
                .iter()
                .map(|b| gradient_opt(b, control.as_ref()))
                .collect();
            (d_action, action_filter_grad, action_delay_grad)
        };

        let state_grad = ManagerBasedCotangent {
            qpos: s_qpos_grad + dq_in,
            qvel: s_qvel_grad + dv_in,
            previous: s_prev_grad,
            prev_previous: s_prev_prev_grad,
            action_delay_grad,
            action_filter_grad,
            history_grads: carried_history_grads,
            imu_prev_vel_grad: BTreeMap::new(),
        };
        Ok((d_action, state_grad))
    }

    fn obs_vjp(
        &self,
        tape: &Self::Tape,
        d_obs: &ObsBatch,
        mut state_grad: Self::StateCotangent,
    ) -> Result<Self::StateCotangent> {
        // Fold generalized history gradients for EVERY group that has either an incoming
        // `d_obs` entry or pending `history_grads` from future steps (zero work on untouched groups).
        let mut active_groups: Vec<(usize, &str, bool, Tensor<2>)> = Vec::new();
        for (idx, group_name) in self.obs.group_names().iter().enumerate() {
            let Some(grp) = self.obs.group(group_name) else {
                continue;
            };
            let incoming = d_obs.get(group_name);
            let pending = state_grad.history_grads.remove(group_name);
            if incoming.is_none() && pending.is_none() {
                continue;
            }
            let (d_frame, next_pending) = fold_history_grad(
                incoming,
                pending,
                grp.history_len,
                grp.step_dim,
                tape.prev_was_reset.as_ref(),
                self.num_envs,
                &self.device,
            );
            if let Some(np) = next_pending {
                state_grad.history_grads.insert(group_name.clone(), np);
            }
            if let Some(d_f) = d_frame {
                active_groups.push((idx, group_name.as_str(), grp.enable_corruption, d_f));
            }
        }

        if active_groups.is_empty() {
            return Ok(state_grad);
        }

        let any_obs_needs_kin = active_groups
            .iter()
            .any(|(_, name, _, _)| self.obs.group(name).is_some_and(|g| g.needs_kinematics));
        let prev_phys = Physics {
            qpos: tape.prev_state.qpos.clone(),
            qvel: tape.prev_state.qvel.clone(),
            warm: tape.prev_state.warm.clone(),
        };
        let prev_domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let prev_fk_raw = if any_obs_needs_kin {
            match &tape.prev_fk {
                Some(fk) => Some(fk.clone()),
                None => self.backend.kinematics(&prev_phys, &prev_domain)?,
            }
        } else {
            None
        };
        let prev_commands = self.commands.at_snapshot(&tape.prev_command_snap)?;
        let zero_act = Tensor::zeros([self.num_envs, self.actions.action_dim()], &self.device);
        let zero_ctrl = Tensor::zeros([self.num_envs, self.actions.num_actuators()], &self.device);

        // Pure analytical zero-autodiff obs_vjp fast path when fused evaluator is attached.
        let any_needs_reset_splice = active_groups.iter().any(|(_, group_name, grp_corr, _)| {
            let has_clipped_noise = self
                .obs
                .group(group_name)
                .is_some_and(|g| g.terms.iter().any(|t| t.noise > 0.0 && t.clip.is_some()));
            self.mode == Mode::Train
                && self.obs.enable_corruption()
                && *grp_corr
                && has_clipped_noise
                && matches!(
                    (&tape.prev_was_reset, tape.prev_reset_obs_key),
                    (Some(_), Some(rk)) if rk != tape.prev_obs_key
                )
        });
        if self.obs.has_fused_evaluator()
            && !self.sensors.has_differentiable_kinematics()
            && !any_needs_reset_splice
        {
            let raw_fk_leaves = prev_fk_raw.as_ref().map(fk_to_leaves);
            let raw_view = self.make_view(
                &tape.prev_state,
                &tape.prev_state,
                &zero_act,
                &zero_ctrl,
                &prev_commands,
                Some(&tape.prev_sensor_readings),
                tape.prev_obs_key,
                raw_fk_leaves.as_ref(),
                false,
            );
            let d_frames: BTreeMap<String, Tensor<2>> = active_groups
                .iter()
                .map(|(_, name, _, d_f)| ((*name).to_owned(), d_f.clone().inner()))
                .collect();
            if let Some(fused) = self.obs.compute_vjp(&raw_view, &d_frames)? {
                state_grad.qpos = state_grad.qpos + fused.d_qpos;
                state_grad.qvel = state_grad.qvel + fused.d_qvel;
                state_grad.previous = state_grad.previous + fused.d_previous;
                let has_fk_grad = fused.d_xpos.is_some()
                    || fused.d_xquat.is_some()
                    || fused.d_cvel.is_some()
                    || fused.d_subtree_com.is_some();
                if has_fk_grad && let Some(fk) = &prev_fk_raw {
                    let (dq_fk, dv_fk) = self.backprop_kinematics_vjp(
                        &prev_phys,
                        &prev_domain,
                        &fk.qpos,
                        fused
                            .d_xpos
                            .map_or_else(|| fk.xpos.zeros_like().inner(), Tensor::inner),
                        fused
                            .d_xquat
                            .map_or_else(|| fk.xquat.zeros_like().inner(), Tensor::inner),
                        fused
                            .d_cvel
                            .map_or_else(|| fk.cvel.zeros_like().inner(), Tensor::inner),
                        fused
                            .d_subtree_com
                            .map_or_else(|| fk.subtree_com.zeros_like().inner(), Tensor::inner),
                    )?;
                    state_grad.qpos = state_grad.qpos + dq_fk;
                    state_grad.qvel = state_grad.qvel + dv_fk;
                }
                return Ok(state_grad);
            }
        }

        let s = ManagerBasedCotangent::leaves(&tape.prev_state);
        let mut prev_vel_leaves: BTreeMap<String, Tensor<2>> = BTreeMap::new();
        let prev_sensors = if self.sensors.has_differentiable_kinematics() {
            if let (Some(pp_state), Some(sensor_key)) =
                (&tape.prev_prev_sensor_state, tape.prev_sensor_key)
            {
                for name in self.sensors.zero_delay_imu_names() {
                    let v_prev = pp_state
                        .imu_prev_vels()
                        .get(name)
                        .unwrap_or(&pp_state.prev_root_vel_world);
                    prev_vel_leaves.insert(name.to_owned(), leaf(v_prev));
                }
                let stepped = self.sensors.recompute_kinematic_readings(
                    pp_state,
                    &s.qpos,
                    &s.qvel,
                    &tape.prev_sensor_readings,
                    Some(&prev_vel_leaves),
                    self.mode,
                    sensor_key,
                )?;
                if let Some(reset_mask) = &tape.prev_was_reset {
                    let static_r = self.sensors.recompute_static_kinematic_readings(
                        &tape.prev_sensor_state,
                        &s.qpos,
                        &s.qvel,
                        &tape.prev_sensor_readings,
                    )?;
                    stepped.splice(reset_mask, &static_r)
                } else {
                    stepped
                }
            } else {
                self.sensors.recompute_static_kinematic_readings(
                    &tape.prev_sensor_state,
                    &s.qpos,
                    &s.qvel,
                    &tape.prev_sensor_readings,
                )?
            }
        } else {
            tape.prev_sensor_readings.clone()
        };

        let fk_bundle = prev_fk_raw.as_ref().map(fk_to_diff_leaves);
        let fk_ref = fk_bundle.as_ref().map(|(_, leaves)| leaves);

        let view = self.make_view(
            &s,
            &s,
            &zero_act,
            &zero_ctrl,
            &prev_commands,
            Some(&prev_sensors),
            tape.prev_obs_key,
            fk_ref,
            false,
        );

        let mut obj: Option<Tensor<1>> = None;
        for (idx, group_name, grp_corruption, d_frame) in active_groups {
            let idx_u32 = u32::try_from(idx)?;
            let step_grp_key = tape.prev_obs_key.child(idx_u32);
            // Additive observation noise only affects derivatives when a term also clips;
            // otherwise d/dx(scale * (obs + eps)) is independent of eps.
            let has_clipped_noise = self
                .obs
                .group(group_name)
                .is_some_and(|g| g.terms.iter().any(|t| t.noise > 0.0 && t.clip.is_some()));
            let needs_reset_splice = self.mode == Mode::Train
                && self.obs.enable_corruption()
                && grp_corruption
                && has_clipped_noise
                && matches!(
                    (&tape.prev_was_reset, tape.prev_reset_obs_key),
                    (Some(_), Some(rk)) if rk != tape.prev_obs_key
                );
            let contrib = if needs_reset_splice
                && let (Some(reset_mask), Some(reset_key)) =
                    (&tape.prev_was_reset, tape.prev_reset_obs_key)
            {
                let stepped = self.obs.compute_group(group_name, &view, step_grp_key)?;
                let reset_grp_key = reset_key.child(idx_u32);
                let reset_f = self.obs.compute_group(group_name, &view, reset_grp_key)?;
                let frame = splice_tensor_2(reset_mask, &reset_f, stepped);
                dot(frame, d_frame.inner())
            } else {
                self.obs
                    .compute_group_vjp_dot(group_name, &view, step_grp_key, d_frame.inner())?
            };
            obj = Some(match obj {
                Some(acc) => acc + contrib,
                None => contrib,
            });
        }

        let Some(objective) = obj else {
            return Ok(state_grad);
        };
        if !objective.is_tracked() {
            return Ok(state_grad);
        }
        let obs_grads = objective.backward();
        if let Some(g) = s.qpos.grad(&obs_grads) {
            state_grad.qpos = state_grad.qpos + g;
        }
        if let Some(g) = s.qvel.grad(&obs_grads) {
            state_grad.qvel = state_grad.qvel + g;
        }
        if let Some(g) = s.previous.grad(&obs_grads) {
            state_grad.previous = state_grad.previous + g;
        }

        if let Some((fk_qpos, leaves)) = fk_bundle {
            let g_xpos = leaves.xpos.grad(&obs_grads);
            let g_xquat = leaves.xquat.grad(&obs_grads);
            let g_cvel = leaves.cvel.grad(&obs_grads);
            let g_subtree = leaves.subtree_com.grad(&obs_grads);
            if g_xpos.is_some() || g_xquat.is_some() || g_cvel.is_some() || g_subtree.is_some() {
                let (dq_fk, dv_fk) = self.backprop_kinematics_vjp(
                    &prev_phys,
                    &prev_domain,
                    &fk_qpos,
                    g_xpos.unwrap_or_else(|| leaves.xpos.zeros_like().inner()),
                    g_xquat.unwrap_or_else(|| leaves.xquat.zeros_like().inner()),
                    g_cvel.unwrap_or_else(|| leaves.cvel.zeros_like().inner()),
                    g_subtree.unwrap_or_else(|| leaves.subtree_com.zeros_like().inner()),
                )?;
                state_grad.qpos = state_grad.qpos + dq_fk;
                state_grad.qvel = state_grad.qvel + dv_fk;
            }
        }

        for (name, v_leaf) in prev_vel_leaves {
            if let Some(mut g) = v_leaf.grad(&obs_grads) {
                if let Some(reset_mask) = &tape.prev_was_reset {
                    g = mask_rows_zero(reset_mask, &g);
                }
                state_grad
                    .imu_prev_vel_grad
                    .entry(name)
                    .and_modify(|acc| *acc = acc.clone() + g.clone())
                    .or_insert(g);
            }
        }
        Ok(state_grad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{FootCapsule, Link, RobotSpec};
    use crate::envs::{EventTerm, EventTermCfg, mdp};
    use crate::managers::{ActionDelayCfg, ActionFilterCfg, MetricKind, MetricTermCfg};
    use crate::sensors::{SensorKind, SensorManagerCfg, SensorTermCfg};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct MockLinearTape {
        w_ctrl: Tensor<2>,
        a_qv: Tensor<2>,
        motor_scale: Option<Tensor<2>>,
    }

    #[derive(Clone, Copy)]
    struct MockPhysicsBackend {
        dt: f32,
        vel_decay: f32,
    }

    impl MockPhysicsBackend {
        fn build_mats(
            nq: usize,
            nv: usize,
            nu: usize,
            dt: f32,
            device: &Device,
        ) -> (Tensor<2>, Tensor<2>) {
            let mut w = vec![0.0f32; nu * nv];
            for u in 0..nu {
                let j = u % (nv - 6).max(1);
                w[u * nv + 6 + j] = 0.25;
                w[u * nv] = 0.015 * if u % 2 == 0 { 1.0 } else { -0.5 };
                w[u * nv + 1] = 0.01 * if u % 3 == 0 { 1.0 } else { -0.4 };
                w[u * nv + 5] = 0.02 * if u % 2 == 0 { 1.0 } else { -1.0 };
            }
            let mut a = vec![0.0f32; nv * nq];
            for c in 0..3.min(nv).min(nq) {
                a[c * nq + c] = dt;
            }
            let nj = (nv.saturating_sub(6)).min(nq.saturating_sub(7));
            for j in 0..nj {
                a[(6 + j) * nq + 7 + j] = dt;
            }
            (
                Tensor::from_data(TensorData::new(w, [nu, nv]), device),
                Tensor::from_data(TensorData::new(a, [nv, nq]), device),
            )
        }
    }

    impl PhysicsBackend for MockPhysicsBackend {
        type Tape = MockLinearTape;

        fn forward_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<StepResult> {
            let (res, _) = self.step_with_dr(state, ctrl, domain, dr)?;
            Ok(res)
        }

        fn step_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            _domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<(StepResult, Self::Tape)> {
            let [n, nq] = state.qpos.dims();
            let [_, nv] = state.qvel.dims();
            let [_, nu] = ctrl.dims();
            let device = ctrl.device();
            let (w_ctrl, a_qv) = Self::build_mats(nq, nv, nu, self.dt, &device);
            let motor_scale = dr.map(|d| part(&d.params, 3, 1));
            let eff_ctrl = match &motor_scale {
                Some(s) => ctrl.clone() * s.clone(),
                None => ctrl.clone(),
            };
            let qvel_next =
                state.qvel.clone() * f64::from(self.vel_decay) + eff_ctrl.matmul(w_ctrl.clone());
            let qpos_next = state.qpos.clone() + qvel_next.clone().matmul(a_qv.clone());
            Ok((
                StepResult {
                    state: Physics {
                        qpos: qpos_next,
                        qvel: qvel_next,
                        warm: state.warm.clone(),
                    },
                    contact_forces: Tensor::ones([n, 2], &device),
                },
                MockLinearTape {
                    w_ctrl,
                    a_qv,
                    motor_scale,
                },
            ))
        }

        fn vjp_with_dr(
            &self,
            tape: &Self::Tape,
            _domain: &Domain,
            _dr: Option<&PhysicsDr>,
            dq_out: &Tensor<2>,
            dv_out: &Tensor<2>,
        ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
            let dv_total = dv_out.clone() + dq_out.clone().matmul(tape.a_qv.clone().transpose());
            let dq_in = dq_out.clone();
            let dv_in = dv_total.clone() * f64::from(self.vel_decay);
            let mut d_ctrl = dv_total.matmul(tape.w_ctrl.clone().transpose());
            if let Some(s) = &tape.motor_scale {
                d_ctrl = d_ctrl * s.clone();
            }
            Ok((dq_in, dv_in, d_ctrl))
        }
    }

    fn floats<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
        Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
    }

    fn deterministic_weights(shape: [usize; 2], scale: f32, device: &Device) -> Tensor<2> {
        let count = shape[0] * shape[1];
        let vals: Vec<f32> = (0..count)
            .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1 * scale)
            .collect();
        Tensor::from_data(TensorData::new(vals, shape), device)
    }

    fn with_history_lens(
        mut cfg: ManagerBasedRlEnvCfg,
        history_len: usize,
    ) -> ManagerBasedRlEnvCfg {
        for group in &mut cfg.observations.groups {
            if group.name == "policy" || group.name == "critic" {
                group.history_len = history_len;
            }
        }
        cfg
    }

    fn synthetic_serialleg_spec(with_feet: bool) -> RobotSpec {
        let mut links = Vec::with_capacity(11);
        links.push(Link {
            name: "base_link".into(),
            parent: 0,
            offset: [0.0; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            joint: "root".into(),
            limit: [-1.0, 1.0],
            stiffness: 0.0,
            damping: 0.0,
            effort: 0.0,
            armature: 0.01,
        });
        for i in 1..=10 {
            links.push(Link {
                name: format!("link_{i}"),
                parent: 0,
                offset: [0.0, if i <= 5 { 0.12 } else { -0.12 }, -0.1],
                rotation: [1.0, 0.0, 0.0, 0.0],
                axis: [0.0, 1.0, 0.0],
                joint: format!("j_{i}"),
                limit: [-2.0, 2.0],
                stiffness: 60.0,
                damping: 3.0,
                effort: 20.0,
                armature: 0.01,
            });
        }
        let default_pose = vec![-0.17, -1.23, 0.0, -1.47, 1.38, 0.17, 1.23, 0.0, 1.47, -1.38];
        let mut vel = vec![false; 10];
        vel[2] = true;
        vel[7] = true;
        let feet = if with_feet {
            vec![
                FootCapsule {
                    body: 3,
                    points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                    radius: 0.04,
                },
                FootCapsule {
                    body: 8,
                    points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                    radius: 0.04,
                },
            ]
        } else {
            Vec::new()
        };
        RobotSpec {
            id: "test_serialleg".into(),
            name: "Test SerialLeg".into(),
            joints: 10,
            qpos: 17,
            qvel: 16,
            links,
            feet,
            tracked: vec![0],
            tracked_bodies: vec!["base_link".into()],
            joint_names: (1..=10).map(|i| format!("j_{i}")).collect(),
            joint_limits: vec![[-2.0, 2.0]; 10],
            torso: 0,
            default_pose,
            velocity_joints: vel,
            action_scales: Some(vec![
                0.25, 0.25, 15.0, 0.25, 0.25, 0.25, 0.25, 15.0, 0.25, 0.25,
            ]),
            position_step_delta: None,
            velocity_step_delta: None,
            ctrl_limit_scale_margin: None,
            clearance_boxes: Vec::new(),
            limb_capsules: Vec::new(),
            actuated_joint_indices: vec![0, 2, 3, 5, 7, 8],
            actuator_slots: vec![0, 1, 2, 3, 4, 5],
            num_actuators: 8,
            init_root_z: Some(0.22),
            has_closed_chain: true,
            cameras: Vec::new(),
        }
    }

    fn test_velocity_flat_cfg() -> ManagerBasedRlEnvCfg {
        use crate::envs::manager_based_rl_env_cfg::{
            CommandManagerCfg, EventManagerCfg, JointMask, ObsGroupCfg, ObservationManagerCfg,
            RewardManagerCfg, SimCfg, TerminationManagerCfg,
        };
        use crate::envs::mdp;
        use crate::envs::mdp::commands::VelocityCommandParams;
        use crate::managers::action_cfg::ActionManagerCfg;
        use crate::managers::curriculum_cfg::CurriculumManagerCfg;
        use crate::managers::metrics_cfg::MetricsManagerCfg;
        use crate::scene::InteractiveSceneCfg;
        use crate::sensors::SensorManagerCfg;
        use crate::terrains::TerrainCfg;

        let sim = SimCfg::default();
        let policy_terms = vec![
            mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
            mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
            mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly).with_noise(0.01),
            mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All).with_noise(0.10),
            mdp::observations::last_action("last_action"),
            mdp::observations::velocity_command("velocity_command", None),
        ];
        let mut critic_terms = policy_terms.clone();
        for term in &mut critic_terms {
            term.noise = 0.0;
        }
        critic_terms.extend([
            mdp::observations::base_lin_vel("base_lin_vel", 1.0),
            mdp::observations::root_height("root_height"),
            mdp::observations::domain_context("domain_context"),
        ]);
        ManagerBasedRlEnvCfg {
            task_id: "test_velocity_flat".into(),
            sim,
            scene: InteractiveSceneCfg::default(),
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: CommandManagerCfg {
                terms: vec![mdp::commands::velocity_2d(
                    "base_velocity",
                    VelocityCommandParams {
                        lin_vel_x: [-0.8, 1.2],
                        lin_vel_y: [-0.4, 0.4],
                        ang_vel_z: [-1.0, 1.0],
                        resample_prob: 0.005,
                        standing_prob: 0.15,
                    },
                )],
            },
            observations: ObservationManagerCfg {
                enable_corruption: true,
                groups: vec![
                    ObsGroupCfg {
                        name: "policy".into(),
                        history_len: 1,
                        enable_corruption: true,
                        terms: policy_terms,
                    },
                    ObsGroupCfg {
                        name: "critic".into(),
                        history_len: 1,
                        enable_corruption: false,
                        terms: critic_terms,
                    },
                ],
            },
            events: EventManagerCfg::standard_reset_dr(),
            rewards: RewardManagerCfg {
                terms: vec![
                    mdp::rewards::track_lin_vel_xy("track_lin_vel_xy", 2.0, 0.5, None),
                    mdp::rewards::track_ang_vel_z("track_ang_vel_z", 1.0, 0.5, None),
                    mdp::rewards::base_height_target("base_height", 1.0, 0.0, 0.15),
                    mdp::rewards::action_rate_l2("action_rate", -0.05),
                    mdp::rewards::joint_pos_limits("joint_limit", -2.0),
                ],
            },
            terminations: TerminationManagerCfg {
                terms: vec![
                    mdp::terminations::time_out("time_out", Some(sim.episode_max_steps)),
                    mdp::terminations::non_finite_state("non_finite"),
                    mdp::terminations::base_height_below_ratio("low_root", 0.55),
                    mdp::terminations::base_tilt_exceeds("bad_ori", 0.6),
                ],
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    fn test_velocity_rough_cfg() -> ManagerBasedRlEnvCfg {
        use crate::managers::curriculum_cfg::CurriculumManagerCfg;
        use crate::terrains::TerrainCfg;

        let mut cfg = test_velocity_flat_cfg();
        cfg.task_id = "test_velocity_rough".into();
        cfg.terrain = TerrainCfg::rough_locomotion();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        if let Some(critic) = cfg.observations.group_mut("critic") {
            critic.terms.push(mdp::observations::height_scan(
                "height_scan",
                [1.2, 0.8],
                0.2,
                0.75,
                true,
            ));
        }
        cfg
    }

    fn test_standup_cfg() -> ManagerBasedRlEnvCfg {
        use crate::envs::manager_based_rl_env_cfg::{EventMode, EventTerm, EventTermCfg};

        let mut cfg = test_velocity_flat_cfg();
        cfg.task_id = "test_standup".into();
        cfg.events.upsert(
            EventTermCfg::new(
                "reset_pose",
                EventMode::Reset,
                EventTerm::ResetPoseNoise {
                    pos: [0.05, 0.05, 0.02],
                    rot_axis: [0.45, 0.45, 0.40],
                    joints: 0.0,
                },
            )
            .with_preserve_on_play(true),
        );
        cfg
    }

    #[test]
    fn manager_env_reset_step_and_vjp_match_finite_differences() -> Result<()> {
        let d = Device::flex();
        let cfg = test_velocity_flat_cfg().into_play();
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 7, &d)?;
        let init_obs = env.reset(None)?;
        let pol_dim = env.obs().group("policy").unwrap().total_dim;
        let crit_dim = env.obs().group("critic").unwrap().total_dim;
        let act_dim = env.action_spec().dim;
        assert_eq!(init_obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);

        // Verify partial reset via mask and step() advance.
        let zero_act = Tensor::zeros([2, act_dim], &d);
        let step_out = env.step(&zero_act)?;
        assert_eq!(step_out.reward.dims(), [2]);
        assert_eq!(step_out.pre_reset_obs["critic"].dims(), [2, crit_dim]);
        assert_eq!(env.state().steps_vec()?, vec![1, 1]);
        let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
        let masked_obs = env.reset(Some(&mask))?;
        assert_eq!(masked_obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(env.state().steps_vec()?, vec![0, 1]);
        let _ = env.update_curriculum(1, &BTreeMap::from([("vel/lin_err".into(), 0.25)]));
        let _ = env.drain_metrics();

        let _ = env.reset(None)?;
        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_step_count = env.step_count;

        let actions_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.37).sin() * 0.15)
            .collect();
        let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);

        let w_pol = deterministic_weights([2, pol_dim], 0.25, &d);
        let w_crit = deterministic_weights([2, crit_dim], 0.15, &d);
        let w_rew = Tensor::from_data(TensorData::new(vec![1.2f32, -0.7], [2]), &d);

        let (diff_out, tape) = env.step_diff(&actions)?;
        assert_eq!(floats(diff_out.terminated.clone().float())?, vec![0.0, 0.0]);
        assert_eq!(floats(diff_out.truncated.clone().float())?, vec![0.0, 0.0]);

        let mut d_obs = BTreeMap::new();
        d_obs.insert("policy".into(), w_pol.clone());
        d_obs.insert("critic".into(), w_crit.clone());
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew.clone(),
        };
        let (da, _state_grad) = env.step_vjp(&tape, &grads, None)?;
        let analytic = floats(da)?;
        assert!(analytic.iter().all(|v| v.is_finite()));

        let eval_obj = |a_vec: Vec<f32>| -> Result<f32> {
            let mut probe = ManagerBasedRlEnv::new(
                backend,
                Model::new()?,
                test_velocity_flat_cfg().into_play(),
                2,
                Mode::Eval,
                7,
                &d,
            )?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.step_count = saved_step_count;
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
            let out = probe.step(&a_t)?;
            let scalar = (out.obs["policy"].clone() * w_pol.clone()).sum()
                + (out.obs["critic"].clone() * w_crit.clone()).sum()
                + (out.reward * w_rew.clone()).sum();
            Ok(scalar.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 3, 12, act_dim + 2, act_dim + 15] {
            let mut ap = actions_vec.clone();
            let mut am = actions_vec.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_obj(ap)? - eval_obj(am)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3,
                "ManagerBasedRlEnv step_vjp[{idx}] analytic={} fd={fd}",
                analytic[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn manager_env_multistep_bptt_with_delay_filter_and_history_matches_fd() -> Result<()> {
        let d = Device::flex();
        let make_cfg = || {
            let mut cfg = with_history_lens(test_velocity_flat_cfg().into_play(), 3);
            cfg.actions.delay = ActionDelayCfg::fixed(1);
            cfg.actions.filter = ActionFilterCfg { alpha: 0.6 };
            cfg
        };
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.92,
        };
        let mut env =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 31, &d)?;
        let pol_dim = env.obs().group("policy").unwrap().total_dim;
        let crit_dim = env.obs().group("critic").unwrap().total_dim;
        let act_dim = env.action_spec().dim;

        // Warm up 1 step so initial history and delay buffer are non-trivial.
        let _ = env.reset(None)?;
        let warm_a = deterministic_weights([2, act_dim], 0.1, &d);
        let init_obs = env.step(&warm_a)?.obs;

        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_histories = env.histories.clone();
        let saved_step_count = env.step_count;
        let saved_last_obs_key = env.last_obs_key;
        let saved_last_was_reset = env.last_was_reset.clone();

        let w_pi = deterministic_weights([pol_dim, act_dim], 0.08, &d);
        let u0_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.27).sin() * 0.12)
            .collect();
        let u1_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.43).cos() * 0.10)
            .collect();
        let u2_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.61).sin() * 0.08)
            .collect();

        let w_rew = [
            Tensor::from_data(TensorData::new(vec![0.7f32, -0.5], [2]), &d),
            Tensor::from_data(TensorData::new(vec![-0.4f32, 0.9], [2]), &d),
            Tensor::from_data(TensorData::new(vec![1.1f32, 0.6], [2]), &d),
        ];
        let w_final_crit = deterministic_weights([2, crit_dim], 0.12, &d);

        let u_seq = [
            Tensor::from_data(TensorData::new(u0_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
        ];
        let mut obs = init_obs;
        let mut tapes = Vec::with_capacity(3);
        for u_t in &u_seq {
            let a_t = obs["policy"].clone().matmul(w_pi.clone()) + u_t.clone();
            let (out, tape) = env.step_diff(&a_t)?;
            tapes.push(tape);
            obs = out.obs;
        }

        let mut carry: Option<ManagerBasedCotangent> = None;
        let mut d_u = Vec::with_capacity(3);
        for t in (0..3).rev() {
            let mut d_obs = BTreeMap::new();
            if t == 2 {
                d_obs.insert("critic".into(), w_final_crit.clone());
            }
            let grads = StepGrads {
                d_obs,
                d_reward: w_rew[t].clone(),
            };
            let (ga, state_grad) = env.step_vjp(&tapes[t], &grads, carry.as_ref())?;
            d_u.push(ga.clone());
            if t > 0 {
                let d_pol_obs = ga.matmul(w_pi.clone().transpose());
                let feedback = BTreeMap::from([("policy".into(), d_pol_obs)]);
                carry = Some(env.obs_vjp(&tapes[t], &feedback, state_grad)?);
            }
        }
        d_u.reverse();
        let analytic_du0 = floats(d_u[0].clone())?;
        assert!(analytic_du0.iter().all(|v| v.is_finite()));

        let eval_window = |u0_cand: Vec<f32>| -> Result<f32> {
            let mut probe =
                ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 31, &d)?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.histories = saved_histories.clone();
            probe.step_count = saved_step_count;
            probe.last_obs_key = saved_last_obs_key;
            probe.last_was_reset = saved_last_was_reset.clone();

            let u_cand = [
                Tensor::from_data(TensorData::new(u0_cand, [2, act_dim]), &d),
                Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
                Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
            ];
            let mut cur_obs = probe.current_obs();
            let mut total = Tensor::zeros([1], &d);
            for t in 0..3 {
                let a_t = cur_obs["policy"].clone().matmul(w_pi.clone()) + u_cand[t].clone();
                let out = probe.step(&a_t)?;
                total = total + (out.reward * w_rew[t].clone()).sum();
                if t == 2 {
                    total =
                        total + (out.pre_reset_obs["critic"].clone() * w_final_crit.clone()).sum();
                }
                cur_obs = out.obs;
            }
            Ok(total.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 5, 11, act_dim + 2, act_dim + 13] {
            let mut up = u0_vec.clone();
            let mut um = u0_vec.clone();
            up[idx] += eps;
            um[idx] -= eps;
            let fd = (eval_window(up)? - eval_window(um)?) / (2.0 * eps);
            assert!(
                (analytic_du0[idx] - fd).abs() < 5e-3,
                "3-step BPTT dL/du0[{idx}] analytic={} fd={fd}",
                analytic_du0[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn manager_env_bptt_masks_gradients_across_episode_reset() -> Result<()> {
        let d = Device::flex();
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(
            backend,
            Model::new()?,
            test_velocity_flat_cfg().into_play(),
            2,
            Mode::Eval,
            53,
            &d,
        )?;
        let _ = env.reset(None)?;
        let act_dim = env.action_spec().dim;
        let nq = env.model().qpos();

        let mut q = floats(env.state.qpos.clone())?;
        q[2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        let a0 = deterministic_weights([2, act_dim], 0.15, &d);
        let a1 = deterministic_weights([2, act_dim], 0.12, &d);
        let (out0, tape0) = env.step_diff(&a0)?;
        assert_eq!(floats(out0.terminated.float())?, vec![1.0, 0.0]);
        let (_out1, tape1) = env.step_diff(&a1)?;

        let grads1 = StepGrads {
            d_obs: BTreeMap::new(),
            d_reward: Tensor::ones([2], &d),
        };
        let (_da1, carry1) = env.step_vjp(&tape1, &grads1, None)?;

        let grads0 = StepGrads {
            d_obs: BTreeMap::new(),
            d_reward: Tensor::zeros([2], &d),
        };
        let (da0, _) = env.step_vjp(&tape0, &grads0, Some(&carry1))?;
        let da0_vals = floats(da0)?;
        let w0_norm: f32 = da0_vals[..act_dim].iter().map(|v| v.abs()).sum();
        let w1_norm: f32 = da0_vals[act_dim..].iter().map(|v| v.abs()).sum();
        assert!(
            w0_norm < 1e-6,
            "world 0 leaked gradient across episode reset: norm={w0_norm}"
        );
        assert!(
            w1_norm > 1e-4,
            "world 1 failed to carry multi-step gradient into step 0: norm={w1_norm}"
        );
        Ok(())
    }

    #[test]
    fn fold_history_grad_accumulates_all_pending_slots_on_reset() -> Result<()> {
        let d = Device::flex();
        let stacked = Tensor::from_data(
            TensorData::new(
                vec![
                    1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
                ],
                [2, 6],
            ),
            &d,
        );
        let pending = Tensor::from_data(
            TensorData::new(
                vec![7.0f32, 8.0, 9.0, 10.0, 70.0, 80.0, 90.0, 100.0],
                [2, 4],
            ),
            &d,
        );
        let reset_mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);

        let (d_cur, next_pending) = fold_history_grad(
            Some(&stacked),
            Some(pending),
            3,
            2,
            Some(&reset_mask),
            2,
            &d,
        );
        let cur = floats(d_cur.ok_or_else(|| Error::Invalid("missing d_cur".into()))?)?;
        assert_eq!(cur, vec![25.0, 30.0, 140.0, 160.0]);
        let np = next_pending.ok_or_else(|| Error::Invalid("missing next_pending".into()))?;
        assert_eq!(np.dims(), [2, 4]);
        assert_eq!(
            floats(np.clone().slice_dim(1, 0..2))?,
            vec![0.0, 0.0, 10.0, 20.0]
        );
        assert_eq!(floats(np.slice_dim(1, 2..4))?, vec![0.0, 0.0, 100.0, 120.0]);
        Ok(())
    }

    #[test]
    fn torque_l2_with_delay_filter_step_vjp_matches_finite_differences() -> Result<()> {
        let d = Device::flex();
        let make_cfg = || {
            let mut cfg = test_velocity_flat_cfg().into_play();
            cfg.actions.delay = ActionDelayCfg::fixed(1);
            cfg.actions.filter = ActionFilterCfg { alpha: 0.5 };
            cfg.rewards.terms = vec![
                mdp::rewards::torque_l2("torque_l2", -1e-2),
                mdp::rewards::action_l2("action_l2", -0.1),
            ];
            cfg
        };
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 61, &d)?;
        let act_dim = env.action_spec().dim;
        let _ = env.reset(None)?;

        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_step_count = env.step_count;

        let a0_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.31).sin() * 0.25)
            .collect();
        let a1_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.47).cos() * 0.20)
            .collect();
        let a0 = Tensor::from_data(TensorData::new(a0_vec.clone(), [2, act_dim]), &d);
        let a1 = Tensor::from_data(TensorData::new(a1_vec.clone(), [2, act_dim]), &d);
        let w_rew = Tensor::from_data(TensorData::new(vec![1.0f32, -0.6], [2]), &d);

        let (_, tape0) = env.step_diff(&a0)?;
        let (_, tape1) = env.step_diff(&a1)?;

        let grads1 = StepGrads {
            d_obs: BTreeMap::new(),
            d_reward: w_rew.clone(),
        };
        let (_, carry1) = env.step_vjp(&tape1, &grads1, None)?;
        let grads0 = StepGrads {
            d_obs: BTreeMap::new(),
            d_reward: w_rew.clone(),
        };
        let (da0, _) = env.step_vjp(&tape0, &grads0, Some(&carry1))?;
        let analytic = floats(da0)?;

        let eval_two_steps = |a0_cand: Vec<f32>| -> Result<f32> {
            let mut probe =
                ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 61, &d)?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.step_count = saved_step_count;
            let t0 = Tensor::from_data(TensorData::new(a0_cand, [2, act_dim]), &d);
            let t1 = Tensor::from_data(TensorData::new(a1_vec.clone(), [2, act_dim]), &d);
            let o0 = probe.step(&t0)?;
            let o1 = probe.step(&t1)?;
            Ok(((o0.reward + o1.reward) * w_rew.clone())
                .sum()
                .into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 3, 10, act_dim + 1, act_dim + 8] {
            let mut ap = a0_vec.clone();
            let mut am = a0_vec.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_two_steps(ap)? - eval_two_steps(am)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3,
                "TorqueL2+delay+filter step_vjp[{idx}] analytic={} fd={fd}",
                analytic[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn manager_env_imu_and_sensor_height_scan_bptt_matches_fd() -> Result<()> {
        let d = Device::flex();
        let make_cfg = || {
            let mut cfg = test_velocity_rough_cfg().into_play();
            cfg.sensors = SensorManagerCfg {
                sensors: vec![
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
                        name: "height_scan".into(),
                        kind: SensorKind::HeightScan {
                            size: [1.0, 0.8],
                            resolution: 0.25,
                            offset: 0.75,
                        },
                    },
                ],
            };
            let sensor_terms = vec![
                mdp::observations::imu_lin_acc("imu_lin_acc", 0.1, Some("torso_imu".into())),
                mdp::observations::imu_ang_vel("imu_ang_vel", 0.5, Some("torso_imu".into())),
                mdp::observations::imu_projected_gravity("imu_proj_grav", Some("torso_imu".into())),
                mdp::observations::sensor_height_scan("sensor_scan", Some("height_scan".into())),
            ];
            for group in &mut cfg.observations.groups {
                group.history_len = 1;
                group.enable_corruption = false;
                group.terms = sensor_terms.clone();
            }
            cfg
        };

        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.94,
        };
        let mut env =
            ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 73, &d)?;
        let pol_dim = env.obs().group("policy").unwrap().total_dim;
        let crit_dim = env.obs().group("critic").unwrap().total_dim;
        let act_dim = env.action_spec().dim;
        assert_eq!(pol_dim, 29);
        assert_eq!(crit_dim, 29);

        let _ = env.reset(None)?;
        let warm_a = deterministic_weights([2, act_dim], 0.15, &d);
        let init_obs = env.step(&warm_a)?.obs;

        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_prev_sensor_state = env.prev_sensor_state.clone();
        let saved_last_sensor_key = env.last_sensor_key;
        let saved_histories = env.histories.clone();
        let saved_step_count = env.step_count;
        let saved_last_obs_key = env.last_obs_key;
        let saved_last_reset_obs_key = env.last_reset_obs_key;
        let saved_last_was_reset = env.last_was_reset.clone();

        let w_pi = deterministic_weights([pol_dim, act_dim], 0.08, &d);
        let u0_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.33).sin() * 0.14)
            .collect();
        let u1_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.51).cos() * 0.11)
            .collect();
        let u2_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.29).sin() * 0.09)
            .collect();
        let w_rew = [
            Tensor::from_data(TensorData::new(vec![0.8f32, -0.6], [2]), &d),
            Tensor::from_data(TensorData::new(vec![-0.5f32, 1.0], [2]), &d),
            Tensor::from_data(TensorData::new(vec![0.7f32, 0.4], [2]), &d),
        ];
        let w_final_crit = deterministic_weights([2, crit_dim], 0.25, &d);

        let u_seq = [
            Tensor::from_data(TensorData::new(u0_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
            Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
        ];
        let mut obs = init_obs;
        let mut tapes = Vec::with_capacity(3);
        for u_t in &u_seq {
            let a_t = obs["policy"].clone().matmul(w_pi.clone()) + u_t.clone();
            let (out, tape) = env.step_diff(&a_t)?;
            tapes.push(tape);
            obs = out.obs;
        }

        let mut carry: Option<ManagerBasedCotangent> = None;
        let mut d_u = Vec::with_capacity(3);
        for t in (0..3).rev() {
            let mut d_obs = BTreeMap::new();
            if t == 2 {
                d_obs.insert("critic".into(), w_final_crit.clone());
            }
            let grads = StepGrads {
                d_obs,
                d_reward: w_rew[t].clone(),
            };
            let (ga, state_grad) = env.step_vjp(&tapes[t], &grads, carry.as_ref())?;
            d_u.push(ga.clone());
            if t > 0 {
                let d_pol_obs = ga.matmul(w_pi.clone().transpose());
                let feedback = BTreeMap::from([("policy".into(), d_pol_obs)]);
                carry = Some(env.obs_vjp(&tapes[t], &feedback, state_grad)?);
            }
        }
        d_u.reverse();
        let analytic_du0 = floats(d_u[0].clone())?;
        assert!(analytic_du0.iter().all(|v| v.is_finite()));
        let grad_norm: f32 = analytic_du0.iter().map(|v| v.abs()).sum();
        assert!(
            grad_norm > 1e-3,
            "expected non-zero kinematic sensor BPTT gradient, got norm={grad_norm}"
        );

        let eval_three_steps = |u0_cand: Vec<f32>| -> Result<f32> {
            let mut probe =
                ManagerBasedRlEnv::new(backend, Model::new()?, make_cfg(), 2, Mode::Eval, 73, &d)?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.prev_sensor_state = saved_prev_sensor_state.clone();
            probe.last_sensor_key = saved_last_sensor_key;
            probe.histories = saved_histories.clone();
            probe.step_count = saved_step_count;
            probe.last_obs_key = saved_last_obs_key;
            probe.last_reset_obs_key = saved_last_reset_obs_key;
            probe.last_was_reset = saved_last_was_reset.clone();

            let u_cand = [
                Tensor::from_data(TensorData::new(u0_cand, [2, act_dim]), &d),
                Tensor::from_data(TensorData::new(u1_vec.clone(), [2, act_dim]), &d),
                Tensor::from_data(TensorData::new(u2_vec.clone(), [2, act_dim]), &d),
            ];
            let mut cur_obs = probe.current_obs();
            let mut total = Tensor::zeros([1], &d);
            for t in 0..3 {
                let a_t = cur_obs["policy"].clone().matmul(w_pi.clone()) + u_cand[t].clone();
                let out = probe.step(&a_t)?;
                total = total + (out.reward * w_rew[t].clone()).sum();
                if t == 2 {
                    total =
                        total + (out.pre_reset_obs["critic"].clone() * w_final_crit.clone()).sum();
                }
                cur_obs = out.obs;
            }
            Ok(total.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 12, 13, 14, act_dim + 1, act_dim + 13] {
            let mut up = u0_vec.clone();
            let mut um = u0_vec.clone();
            up[idx] += eps;
            um[idx] -= eps;
            let fd = (eval_three_steps(up)? - eval_three_steps(um)?) / (2.0 * eps);
            assert!(
                (analytic_du0[idx] - fd).abs() < 1e-2,
                "kinematic sensor BPTT dL/du0[{idx}] analytic={} fd={fd}",
                analytic_du0[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn step_diff_rejects_delayed_imu_instead_of_silently_detaching() -> Result<()> {
        let d = Device::flex();
        let mut cfg = test_velocity_flat_cfg().into_play();
        cfg.sensors = SensorManagerCfg {
            sensors: vec![SensorTermCfg {
                name: "delayed_imu".into(),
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
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 17, &d)?;
        let zero_act = Tensor::zeros([2, env.action_spec().dim], &d);

        let _ = env.step(&zero_act)?;
        assert_eq!(env.step_count(), 1);

        let err = env
            .step_diff(&zero_act)
            .err()
            .ok_or_else(|| Error::Invalid("expected UnsupportedDiffFeature error".into()))?;
        assert!(matches!(
            err,
            Error::UnsupportedDiffFeature {
                feature: "Imu(delay_steps > 0)",
                ..
            }
        ));
        assert_eq!(env.step_count(), 1);
        Ok(())
    }

    #[test]
    fn standup_preserve_on_play_perturbs_eval_reset_while_velocity_flat_stays_nominal() -> Result<()>
    {
        let d = Device::flex();
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };

        let standup = ManagerBasedRlEnv::new(
            backend,
            Model::from_spec(&synthetic_serialleg_spec(true))?,
            test_standup_cfg().into_play(),
            8,
            Mode::Eval,
            707,
            &d,
        )?;
        assert!(standup.events().eval_reset_params().is_some());
        let nq_st = standup.model().qpos();
        let q_st = floats(standup.current_qpos().clone())?;
        let mut max_pos_dev = 0.0_f32;
        let mut max_ori_dev = 0.0_f32;
        for w in 0..8 {
            let base = w * nq_st;
            max_pos_dev = max_pos_dev
                .max(q_st[base].abs())
                .max(q_st[base + 1].abs())
                .max((q_st[base + 2] - standup.nominal_z() as f32).abs());
            max_ori_dev = max_ori_dev.max((1.0 - q_st[base + 3].abs()).abs());
        }
        assert!(
            max_pos_dev > 1e-3,
            "expected StandUp Mode::Eval to perturb root position, max_pos_dev={max_pos_dev}"
        );
        assert!(
            max_ori_dev > 1e-3,
            "expected StandUp Mode::Eval to perturb root orientation, max_ori_dev={max_ori_dev}"
        );

        let vel = ManagerBasedRlEnv::new(
            backend,
            Model::new()?,
            test_velocity_flat_cfg().into_play(),
            4,
            Mode::Eval,
            707,
            &d,
        )?;
        assert!(vel.events().eval_reset_params().is_none());
        let nq_vel = vel.model().qpos();
        let q_vel = floats(vel.current_qpos().clone())?;
        for w in 0..4 {
            let base = w * nq_vel;
            assert!(q_vel[base].abs() < 1e-6);
            assert!(q_vel[base + 1].abs() < 1e-6);
            assert!((q_vel[base + 2] - vel.nominal_z() as f32).abs() < 1e-5);
            assert!((q_vel[base + 3] - 1.0).abs() < 1e-6);
            assert!(q_vel[base + 4].abs() < 1e-6);
            assert!(q_vel[base + 5].abs() < 1e-6);
            assert!(q_vel[base + 6].abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn startup_events_preserve_friction_com_bias_and_physics_dr_across_masked_resets() -> Result<()>
    {
        let d = Device::flex();
        let mut cfg = test_velocity_flat_cfg();
        cfg.events.upsert(EventTermCfg {
            name: "foot_friction".into(),
            mode: EventMode::Startup,
            term: EventTerm::RandomizeFriction { min: 0.3, max: 1.3 },
            preserve_on_play: false,
        });
        cfg.events.upsert(EventTermCfg {
            name: "base_com".into(),
            mode: EventMode::Startup,
            term: EventTerm::RandomizeComOffset {
                range: [0.05, 0.05, 0.05],
            },
            preserve_on_play: false,
        });
        cfg.events.upsert(EventTermCfg {
            name: "encoder_bias".into(),
            mode: EventMode::Startup,
            term: EventTerm::RandomizeEncoderBias { range: 0.02 },
            preserve_on_play: false,
        });
        cfg.events.upsert(EventTermCfg {
            name: "phys_dr".into(),
            mode: EventMode::Startup,
            term: EventTerm::RandomizePhysics {
                mass_scale: [0.8, 1.2],
                kp_scale: [0.85, 1.15],
                kv_scale: [0.85, 1.15],
                motor_strength_scale: [0.85, 1.15],
                joint_friction_scale: [0.5, 1.5],
                restitution_range: [0.0, 0.1],
            },
            preserve_on_play: false,
        });

        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Train, 123, &d)?;
        let init_friction = floats(env.state.friction.clone())?;
        let init_com = floats(env.state.com.clone())?;
        let init_bias = floats(env.state.bias.clone())?;
        let init_dr = floats(
            env.dr
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                .params
                .clone(),
        )?;

        let act_dim = env.action_spec().dim;
        let _ = env.step(&Tensor::zeros([2, act_dim], &d))?;
        assert_eq!(env.state.steps_vec()?, vec![1, 1]);
        let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
        let _ = env.reset(Some(&mask))?;
        assert_eq!(env.state.steps_vec()?, vec![0, 1]);

        assert_eq!(floats(env.state.friction.clone())?, init_friction);
        assert_eq!(floats(env.state.com.clone())?, init_com);
        assert_eq!(floats(env.state.bias.clone())?, init_bias);
        assert_eq!(
            floats(
                env.dr
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                    .params
                    .clone()
            )?,
            init_dr
        );

        // Pool-backed masked reset also preserves Startup DR fields.
        env.prepare_reset_pool(Key::seed(777))?;
        let _ = env.reset(Some(&mask))?;
        assert_eq!(floats(env.state.friction.clone())?, init_friction);
        assert_eq!(floats(env.state.com.clone())?, init_com);
        assert_eq!(floats(env.state.bias.clone())?, init_bias);
        assert_eq!(
            floats(
                env.dr
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                    .params
                    .clone()
            )?,
            init_dr
        );

        // Full reset preserves Startup DR fields.
        let _ = env.reset(None)?;
        assert_eq!(floats(env.state.friction.clone())?, init_friction);
        assert_eq!(floats(env.state.com.clone())?, init_com);
        assert_eq!(floats(env.state.bias.clone())?, init_bias);
        assert_eq!(
            floats(
                env.dr
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing startup PhysicsDr".into()))?
                    .params
                    .clone()
            )?,
            init_dr
        );

        // Restoring curriculum state invalidates cached reset_pool and re-runs startup initialization.
        env.prepare_reset_pool(Key::seed(404))?;
        assert!(env.reset_pool.is_some());
        let saved_curr = env
            .curriculum_state()
            .ok_or_else(|| Error::Invalid("missing curriculum_state".into()))?;
        env.load_curriculum_state(&saved_curr)?;
        assert!(env.reset_pool.is_none());
        assert_ne!(floats(env.state.friction.clone())?, init_friction);
        assert_ne!(
            floats(
                env.dr
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing resampled PhysicsDr".into()))?
                    .params
                    .clone()
            )?,
            init_dr
        );
        Ok(())
    }

    #[test]
    fn custom_events_respect_mode_eval_and_preserve_startup_state_across_masked_reset() -> Result<()>
    {
        let d = Device::flex();
        let train_only_calls = Arc::new(AtomicUsize::new(0));
        let preserved_startup_calls = Arc::new(AtomicUsize::new(0));
        let preserved_reset_calls = Arc::new(AtomicUsize::new(0));
        let preserved_interval_calls = Arc::new(AtomicUsize::new(0));

        let t1 = Arc::clone(&train_only_calls);
        let t2 = Arc::clone(&train_only_calls);
        let t3 = Arc::clone(&train_only_calls);
        let ps = Arc::clone(&preserved_startup_calls);
        let pr = Arc::clone(&preserved_reset_calls);
        let pi = Arc::clone(&preserved_interval_calls);

        let options = EnvBuildOptions {
            custom: CustomTerms {
                events: vec![
                    CustomEventEntry {
                        name: "train_startup".into(),
                        mode: EventMode::Startup,
                        preserve_on_play: false,
                        func: Arc::new(move |_state, _mask, _| {
                            t1.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    },
                    CustomEventEntry {
                        name: "train_reset".into(),
                        mode: EventMode::Reset,
                        preserve_on_play: false,
                        func: Arc::new(move |_state, _mask, _| {
                            t2.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    },
                    CustomEventEntry {
                        name: "train_interval".into(),
                        mode: EventMode::Interval { prob_per_step: 1.0 },
                        preserve_on_play: false,
                        func: Arc::new(move |_state, _mask, _| {
                            t3.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    },
                    CustomEventEntry {
                        name: "eval_startup".into(),
                        mode: EventMode::Startup,
                        preserve_on_play: true,
                        func: Arc::new(move |state, _mask, _| {
                            ps.fetch_add(1, Ordering::SeqCst);
                            state.friction =
                                Tensor::ones([state.num_envs()], &state.friction.device()) * 1.15;
                            Ok(())
                        }),
                    },
                    CustomEventEntry {
                        name: "eval_reset".into(),
                        mode: EventMode::Reset,
                        preserve_on_play: true,
                        func: Arc::new(move |_state, _mask, _| {
                            pr.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    },
                    CustomEventEntry {
                        name: "eval_interval".into(),
                        mode: EventMode::Interval { prob_per_step: 1.0 },
                        preserve_on_play: true,
                        func: Arc::new(move |_state, _mask, _| {
                            pi.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                    },
                ],
                ..CustomTerms::default()
            },
            ..EnvBuildOptions::default()
        };

        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::with_options(
            backend,
            Model::new()?,
            test_velocity_flat_cfg().into_play(),
            2,
            Mode::Eval,
            101,
            &d,
            options,
        )?;
        assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
        assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 1);
        assert_eq!(preserved_interval_calls.load(Ordering::SeqCst), 0);
        assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);

        let act_dim = env.action_spec().dim;
        let _ = env.step(&Tensor::zeros([2, act_dim], &d))?;
        assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
        assert_eq!(preserved_interval_calls.load(Ordering::SeqCst), 1);

        let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
        let _ = env.reset(Some(&mask))?;
        assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
        assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 2);
        assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);

        let _ = env.reset(None)?;
        assert_eq!(train_only_calls.load(Ordering::SeqCst), 0);
        assert_eq!(preserved_startup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(preserved_reset_calls.load(Ordering::SeqCst), 3);
        assert!((floats(env.state.friction.clone())?[0] - 1.15).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn eval_mode_masks_dead_and_nan_worlds_from_drain_metrics() -> Result<()> {
        let d = Device::flex();
        let mut cfg = test_velocity_flat_cfg().into_play();
        cfg.metrics.upsert(MetricTermCfg {
            name: "jump".into(),
            kind: MetricKind::JumpStats,
        });
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 505, &d)?
            .with_auto_reset(false);
        let _ = env.reset(None)?;

        let act_dim = env.action_spec().dim;
        let nq = env.model().qpos();
        let nv = env.model().qvel();
        let zero_act = Tensor::zeros([2, act_dim], &d);

        // Step 0: world 0 falls below height threshold while world 1 remains upright.
        let mut q = floats(env.state.qpos.clone())?;
        q[2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        let out0 = env.step(&zero_act)?;
        assert!(out0.metrics.is_empty());
        assert_eq!(floats(out0.terminated.float())?, vec![1.0, 0.0]);
        let step0_metrics = env.drain_metrics();
        assert!(step0_metrics.contains_key("jump/root_height_mean"));
        assert!(step0_metrics["jump/root_height_mean"] < 0.6);

        // Step 1: dead world 0 gets extreme finite height & velocity; must be masked out.
        let mut q1 = floats(env.state.qpos.clone())?;
        q1[2] = 10_000.0;
        env.state.qpos = Tensor::from_data(TensorData::new(q1, [2, nq]), &d);
        let mut v1 = floats(env.state.qvel.clone())?;
        v1[0] = 500.0;
        v1[2] = 0.0;
        env.state.qvel = Tensor::from_data(TensorData::new(v1, [2, nv]), &d);

        let out1 = env.step(&zero_act)?;
        assert!(out1.metrics.is_empty());

        let drained_huge = env.drain_metrics();
        assert!(
            drained_huge.values().all(|v| v.is_finite()),
            "non-finite drained metrics: {drained_huge:?}"
        );
        let nominal_z = env.nominal_z();
        assert!(
            (drained_huge["jump/root_height_mean"] - nominal_z).abs() < 0.05,
            "dead world corrupted jump/root_height_mean: got {}, expected ~{nominal_z}",
            drained_huge["jump/root_height_mean"]
        );
        assert!(
            (drained_huge["jump/root_height_max"] - nominal_z).abs() < 0.05,
            "dead world corrupted jump/root_height_max: got {}, expected ~{nominal_z}",
            drained_huge["jump/root_height_max"]
        );
        assert!(
            drained_huge["vel/lin_err"] < 1.0,
            "dead world corrupted vel/lin_err: {}",
            drained_huge["vel/lin_err"]
        );

        // Step 2: corrupt dead world 0 with NaN state/velocities; world 1 stays healthy.
        let mut v_nan = floats(env.state.qvel.clone())?;
        for slot in &mut v_nan[..nv] {
            *slot = f32::NAN;
        }
        env.state.qvel = Tensor::from_data(TensorData::new(v_nan, [2, nv]), &d);

        let out2 = env.step(&zero_act)?;
        assert!(out2.metrics.is_empty());

        let drained_nan = env.drain_metrics();
        assert!(!drained_nan.is_empty());
        assert!(
            drained_nan.values().all(|v| v.is_finite()),
            "non-finite drained metrics after NaN dead world: {drained_nan:?}"
        );
        let first_reward = format!("reward/{}", env.env_cfg().rewards.terms[0].name);
        assert!(drained_nan.contains_key(&first_reward));
        assert!(drained_nan.contains_key("vel/lin_err"));
        assert!(drained_nan.contains_key("vel/ang_err"));
        assert!(drained_nan.contains_key("energy/action_rate_sq"));
        assert!(drained_nan.contains_key("jump/root_height_mean"));
        assert!(drained_nan.contains_key("jump/root_height_max"));
        assert!(
            (drained_nan["jump/root_height_max"] - nominal_z).abs() < 0.05,
            "NaN dead world corrupted jump/root_height_max: got {}, expected ~{nominal_z}",
            drained_nan["jump/root_height_max"]
        );

        // Step 3: terminate world 1 as well, then drain.
        let mut q3 = floats(env.state.qpos.clone())?;
        q3[nq + 2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q3, [2, nq]), &d);
        let _ = env.step(&zero_act)?;
        let _ = env.drain_metrics();

        // Step 4: both worlds inactive; GPU-derived metrics must be skipped cleanly.
        let _ = env.step(&zero_act)?;
        let all_dead = env.drain_metrics();
        assert!(!all_dead.contains_key(&first_reward));
        assert!(!all_dead.contains_key("vel/lin_err"));
        assert!(!all_dead.contains_key("jump/root_height_mean"));
        assert!(!all_dead.contains_key("jump/root_height_max"));
        assert!(!all_dead.contains_key("energy/action_rate_sq"));

        // Full reset clears queued deferred metrics and restores active_mask.
        let _ = env.reset(None)?;
        assert!(env.drain_metrics().is_empty());
        let _ = env.step(&zero_act)?;
        let post_reset = env.drain_metrics();
        assert!(post_reset.contains_key("vel/lin_err"));
        assert!(post_reset.values().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn prepare_reset_pool_aligns_obs_with_curriculum_tiles() -> Result<()> {
        let d = Device::flex();
        let cfg = test_velocity_rough_cfg().into_play();
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = ManagerBasedRlEnv::new(backend, Model::new()?, cfg, 2, Mode::Eval, 77, &d)?;
        let act_dim = env.action_spec().dim;
        let nq = env.model().qpos();

        env.curriculum_mut().on_episode_end(&[(
            0,
            EpisodeTerrainStats {
                distance_traveled: 10.0,
                commanded_distance: 10.0,
                fell: false,
            },
        )]);
        env.prepare_reset_pool(Key::seed(88))?;

        let mut q = floats(env.state.qpos.clone())?;
        q[2] = -5.0;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        let out = env.step(&Tensor::zeros([2, act_dim], &d))?;
        assert_eq!(floats(out.terminated.float())?, vec![1.0, 0.0]);

        let recomputed_sensors =
            env.sensors
                .reset(&env.state.qpos, &env.state.qvel, Mode::Eval, Key::seed(1))?;
        let zero_act = Tensor::zeros([2, act_dim], &d);
        let zero_ctrl = Tensor::zeros([2, env.actions.num_actuators()], &d);
        let view = env.make_view(
            &env.state,
            &env.state,
            &zero_act,
            &zero_ctrl,
            &env.commands,
            Some(&recomputed_sensors.readings),
            Key::seed(1),
            None,
            false,
        );
        let recomputed_critic = env.obs.compute_group("critic", &view, Key::seed(1))?;
        let crit_dim = env.obs.group("critic").unwrap().step_dim;
        let got = floats(out.obs["critic"].clone())?;
        let expected = floats(recomputed_critic)?;
        for j in 0..crit_dim {
            assert!(
                (got[j] - expected[j]).abs() < 1e-4,
                "world 0 reset-pool critic[{j}] mismatch after curriculum spawn: got={} expected={}",
                got[j],
                expected[j]
            );
        }
        Ok(())
    }

    #[test]
    fn gpu_reset_pool_fk_cache_and_is_post_step_work_end_to_end() -> Result<()> {
        use crate::managers::command_manager::CommandTerm;
        use crate::managers::term_registry::{
            CommandFactory, ObsFactory, RewardFactory, register_command_term, register_obs_term,
            register_reward_term,
        };

        #[derive(Clone)]
        struct PoseOverrideSpliceCmd {
            tag: Tensor<2>,
            reset_val: f32,
        }

        impl CommandTerm for PoseOverrideSpliceCmd {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }

            fn reset_all(
                &mut self,
                num_envs: usize,
                model: &Model,
                _mode: Mode,
                _scale: f32,
                _key: Key,
                device: &Device,
            ) -> Result<Option<CommandResetPose>> {
                self.reset_val += 1.0;
                self.tag = Tensor::ones([num_envs, 1], device) * f64::from(self.reset_val);
                let mut qpos = vec![0.0f32; num_envs * model.qpos()];
                for w in 0..num_envs {
                    qpos[w * model.qpos() + 2] = 0.78;
                    qpos[w * model.qpos() + 3] = 1.0;
                }
                Ok(Some(CommandResetPose {
                    qpos: Tensor::from_data(
                        TensorData::new(qpos, [num_envs, model.qpos()]),
                        device,
                    ),
                    qvel: Tensor::zeros([num_envs, model.qvel()], device),
                }))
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
                Err(Error::Invalid(
                    "GPU reset pool fast path must not fall back to reset_masked".into(),
                ))
            }

            fn step(
                &mut self,
                _done: &Tensor<1, Bool>,
                _mode: Mode,
                _scale: f32,
                _key: Key,
                _device: &Device,
            ) -> Result<()> {
                self.tag = self.tag.clone() + 10.0;
                Ok(())
            }

            fn snapshot(&self) -> CommandSnapshot {
                Box::new((self.tag.clone().inner(), self.reset_val))
            }

            fn clone_with_snapshot(
                &self,
                snapshot: &CommandSnapshot,
            ) -> Result<Box<dyn CommandTerm>> {
                let (tag, reset_val) = snapshot
                    .downcast_ref::<(Tensor<2>, f32)>()
                    .ok_or_else(|| Error::Invalid("bad PoseOverrideSpliceCmd snapshot".into()))?;
                Ok(Box::new(Self {
                    tag: tag.clone(),
                    reset_val: *reset_val,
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
                let (snap_tag, _) = snapshot
                    .downcast_ref::<(Tensor<2>, f32)>()
                    .ok_or_else(|| Error::Invalid("bad PoseOverrideSpliceCmd snapshot".into()))?;
                self.tag = splice_tensor_2(mask, snap_tag, self.tag.clone());
                Ok(true)
            }

            fn command_tensor(&self) -> Option<Tensor<2>> {
                Some(self.tag.clone())
            }
        }

        struct CountingFkBackend {
            inner: MockPhysicsBackend,
            nb: usize,
            fk_calls: Arc<AtomicUsize>,
            fk_vjp_calls: Arc<AtomicUsize>,
        }

        impl PhysicsBackend for CountingFkBackend {
            type Tape = MockLinearTape;

            fn forward_with_dr(
                &self,
                state: &Physics,
                ctrl: &Tensor<2>,
                domain: &Domain,
                dr: Option<&PhysicsDr>,
            ) -> Result<StepResult> {
                self.inner.forward_with_dr(state, ctrl, domain, dr)
            }

            fn step_with_dr(
                &self,
                state: &Physics,
                ctrl: &Tensor<2>,
                domain: &Domain,
                dr: Option<&PhysicsDr>,
            ) -> Result<(StepResult, Self::Tape)> {
                self.inner.step_with_dr(state, ctrl, domain, dr)
            }

            fn vjp_with_dr(
                &self,
                tape: &Self::Tape,
                domain: &Domain,
                dr: Option<&PhysicsDr>,
                dq_out: &Tensor<2>,
                dv_out: &Tensor<2>,
            ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
                self.inner.vjp_with_dr(tape, domain, dr, dq_out, dv_out)
            }

            fn kinematics(
                &self,
                state: &Physics,
                _domain: &Domain,
            ) -> Result<Option<surprise_engine::Kinematics>> {
                self.fk_calls.fetch_add(1, Ordering::SeqCst);
                let [n, _] = state.qpos.dims();
                let d = state.qpos.device();
                let root_xyz = part(&state.qpos, 0, 3)
                    .unsqueeze_dim::<3>(1)
                    .repeat_dim(1, self.nb);
                let root_q = part(&state.qpos, 3, 4)
                    .unsqueeze_dim::<3>(1)
                    .repeat_dim(1, self.nb);
                Ok(Some(surprise_engine::Kinematics {
                    qpos: state.qpos.clone().inner(),
                    xpos: root_xyz.inner(),
                    xquat: root_q.inner(),
                    cvel: Tensor::zeros([n, self.nb, 6], &d),
                    subtree_com: Tensor::zeros([n, self.nb, 3], &d),
                }))
            }

            fn kinematics_vjp(
                &self,
                state: &Physics,
                _domain: &Domain,
                grad: &surprise_engine::Kinematics,
            ) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
                self.fk_vjp_calls.fetch_add(1, Ordering::SeqCst);
                let [n, nq] = state.qpos.dims();
                let [_, nv] = state.qvel.dims();
                let d = state.qpos.device();
                // Simple linear propagation of xpos[:, 0, 0..3] into qpos[:, 0..3].
                let d_root = grad.xpos.clone().sum_dim(1).squeeze_dim::<2>(1);
                let pad = Tensor::zeros([n, nq - 3], &d);
                Ok(Some((
                    crate::utils::geometry::cat(vec![d_root, pad]),
                    Tensor::zeros([n, nv], &d),
                )))
            }
        }

        let obs_post_step_seen = Arc::new(AtomicUsize::new(0));
        let rew_post_step_seen = Arc::new(AtomicUsize::new(0));
        let obs_flag = Arc::clone(&obs_post_step_seen);
        let rew_flag = Arc::clone(&rew_post_step_seen);

        register_command_term(
            "test::pose_override_splice",
            CommandFactory {
                validate: |_| Ok(()),
                compile: Arc::new(|ctx, _| {
                    Ok(Box::new(PoseOverrideSpliceCmd {
                        tag: Tensor::zeros([1, 1], ctx.device),
                        reset_val: 0.0,
                    }))
                }),
            },
        );
        register_obs_term(
            "test::fk_root_z_obs",
            ObsFactory {
                validate: |_| Ok(()),
                compile: Arc::new(move |_ctx, _| {
                    let flag = Arc::clone(&obs_flag);
                    Ok((
                        Arc::new(move |view| {
                            if view.is_post_step {
                                flag.fetch_add(1, Ordering::SeqCst);
                            }
                            let (pos, _) = view.torso_pose()?;
                            Ok(part(&pos, 2, 1))
                        }),
                        1,
                    ))
                }),
                needs_kinematics: true,
            },
        );
        register_reward_term(
            "test::fk_post_step_rew",
            RewardFactory {
                validate: |_| Ok(()),
                compile: Arc::new(move |_ctx, _| {
                    let flag = Arc::clone(&rew_flag);
                    Ok((
                        Arc::new(move |view| {
                            if view.is_post_step {
                                flag.fetch_add(1, Ordering::SeqCst);
                            }
                            let (pos, _) = view.torso_pose()?;
                            Ok(part(&pos, 2, 1).squeeze_dim::<1>(1))
                        }),
                        false,
                    ))
                }),
                needs_kinematics: true,
            },
        );

        let d = Device::flex();
        let model = Model::new()?;
        let nb = model.links.len() + 1;
        let fk_calls = Arc::new(AtomicUsize::new(0));
        let fk_vjp_calls = Arc::new(AtomicUsize::new(0));
        let backend = CountingFkBackend {
            inner: MockPhysicsBackend {
                dt: 0.02,
                vel_decay: 0.95,
            },
            nb,
            fk_calls: Arc::clone(&fk_calls),
            fk_vjp_calls: Arc::clone(&fk_vjp_calls),
        };

        let mut cfg = test_velocity_flat_cfg().into_play();
        cfg.commands.terms = vec![crate::envs::CommandTermCfg::new(
            "pose_cmd",
            "test::pose_override_splice",
            serde_json::json!({}),
        )];
        for grp in &mut cfg.observations.groups {
            grp.history_len = 1;
            grp.terms = vec![crate::envs::ObsTermCfg {
                name: "fk_z".into(),
                func: "test::fk_root_z_obs".into(),
                params: serde_json::json!({}),
                noise: 0.0,
                scale: 1.0,
                clip: None,
            }];
        }
        cfg.rewards.terms = vec![crate::envs::RewardTermCfg::new(
            "fk_rew",
            1.0,
            "test::fk_post_step_rew",
            serde_json::json!({}),
        )];

        let mut env = ManagerBasedRlEnv::new(backend, model, cfg, 2, Mode::Eval, 19, &d)?;
        assert_eq!(fk_calls.load(Ordering::SeqCst), 1); // initial reset FK

        // Prepare reset pool: 1 FK for pool state.
        env.prepare_reset_pool(Key::seed(20))?;
        assert!(env.can_use_gpu_reset_pool());
        assert_eq!(fk_calls.load(Ordering::SeqCst), 2);

        // Force world 0 to fall so it auto-resets via the pure-GPU pool splice.
        let nq = env.model().qpos();
        let mut q = floats(env.state.qpos.clone())?;
        q[2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        let act = Tensor::zeros([2, env.action_spec().dim], &d);
        let (out, tape) = env.step_diff(&act)?;
        // Exactly 1 FK in finish_step (shared by pre_view, obs_view, cached in tape.reached_fk & last_fk);
        // 0 extra FKs for GPU reset pool splice!
        assert_eq!(fk_calls.load(Ordering::SeqCst), 3);
        assert_eq!(floats(out.terminated.float())?, vec![1.0, 0.0]);
        assert_eq!(env.state().steps_vec()?, vec![0, 1]);
        // World 0 command tag spliced from pool (2.0), world 1 stepped (1.0 + 10.0 = 11.0).
        let tag_vals = floats(
            env.commands()
                .command_tensor("pose_cmd")
                .ok_or_else(|| Error::Invalid("missing pose_cmd tensor".into()))?,
        )?;
        assert_eq!(tag_vals, vec![2.0, 11.0]);
        assert!(tape.prev_fk.is_some());
        assert!(tape.reached_fk.is_some());

        // Verify is_post_step: true in reward (step_diff + step_vjp), never true in obs.
        assert_eq!(obs_post_step_seen.load(Ordering::SeqCst), 0);
        assert_eq!(rew_post_step_seen.load(Ordering::SeqCst), 1);

        // Backward step_vjp + obs_vjp must perform ZERO additional forward kinematics() calls!
        let grads = StepGrads {
            d_obs: BTreeMap::from([("policy".into(), Tensor::ones([2, 1], &d))]),
            d_reward: Tensor::ones([2], &d),
        };
        let (_da, state_grad) = env.step_vjp(&tape, &grads, None)?;
        let _carried = env.obs_vjp(
            &tape,
            &BTreeMap::from([("policy".into(), Tensor::ones([2, 1], &d))]),
            state_grad,
        )?;
        assert_eq!(
            fk_calls.load(Ordering::SeqCst),
            3,
            "step_vjp and obs_vjp must reuse cached tape FK without calling backend.kinematics"
        );
        assert_eq!(fk_vjp_calls.load(Ordering::SeqCst), 2);
        assert_eq!(obs_post_step_seen.load(Ordering::SeqCst), 0);
        assert_eq!(rew_post_step_seen.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn skip_rewards_returns_zero_rewards_with_identical_terminations() -> Result<()> {
        let d = Device::flex();
        let cfg = test_velocity_flat_cfg().into_play();
        let mut full_env = ManagerBasedRlEnv::new(
            MockPhysicsBackend {
                dt: 0.02,
                vel_decay: 0.95,
            },
            Model::new()?,
            cfg.clone(),
            2,
            Mode::Eval,
            7,
            &d,
        )?
        .with_auto_reset(false);
        let mut lean_env = ManagerBasedRlEnv::new(
            MockPhysicsBackend {
                dt: 0.02,
                vel_decay: 0.95,
            },
            Model::new()?,
            cfg,
            2,
            Mode::Eval,
            7,
            &d,
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true)
        .with_skip_rewards(true);

        let _ = full_env.reset(None)?;
        let lean_obs0 = lean_env.reset(None)?;
        assert!(!lean_obs0.contains_key("critic"));

        let act = Tensor::zeros([2, full_env.action_spec().dim], &d);
        let full_out = full_env.step(&act)?;
        let lean_out = lean_env.step(&act)?;

        assert_eq!(floats(lean_out.reward)?, vec![0.0, 0.0]);
        assert!(floats(full_out.reward)?.iter().any(|&v| v.abs() > 1e-6));
        assert_eq!(
            floats(full_out.terminated.float())?,
            floats(lean_out.terminated.float())?
        );
        assert_eq!(
            floats(full_out.truncated.float())?,
            floats(lean_out.truncated.float())?
        );
        assert!(!lean_out.obs.contains_key("critic"));
        Ok(())
    }
}
