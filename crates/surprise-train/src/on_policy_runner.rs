//! Surprise Lab / `rsl_rl`-aligned on-policy differentiable BPTT runner, rollout collector,
//! deterministic evaluator, and trajectory recorder built directly on [`surprise_lab::envs::VecEnv`]
//! and [`surprise_lab::envs::DiffVecEnv`].
//!
//! All tasks (motion tracking, velocity locomotion, jump, stand-up, RMA, and custom user tasks)
//! execute through ONE unified [`surprise_lab::envs::ManagerBasedRlEnv`] runtime and ONE
//! [`BpttRolloutCollector`] pipeline across all [`surprise_po::PolicyArch`] topologies
//! (`MimicDualStream`, `FeedForward`, and `Recurrent`).

use crate::checkpoint::put_json;
use crate::continuation::TrainingRun;
use crate::registry::{ResolvedTask, is_motion_tracking_cfg};
use crate::sampler::{ProbeSchedule, ProbeStart, Sampler};
use crate::sim_engine::SimEngine;
use crate::swanlab::{CurriculumMetrics, SwanLabConfig, TrainingTracker, UpdateMetrics};
use crate::{Error, Result, RobotConfig};
use burn::tensor::{Bool, Device, FloatDType, Tensor, TensorData};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::commands::{
    JumpCommand, UniformVelocityCommand, VelocityCommandParams,
};
use surprise_lab::envs::{
    DiffVecEnv, EnvBuildOptions, EnvState, ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, ObsBatch,
    PhysicsBackend, StepGrads, VecEnv,
};
use surprise_lab::managers::{CurriculumState, CustomTerms, TerrainSampler};
use surprise_lab::terrains::TerrainCfg;
use surprise_lab::utils::geometry::{Kinematics, conjugate, part, rotate, unit_root, yaw};
use surprise_mimic::base_policy::BeniOnnxBase;
use surprise_mimic::mdp::commands::MotionCommand;
use surprise_mimic::mdp::rewards::SoftLandingAbsorptionParams;
use surprise_mimic::motion::Clip;
use surprise_mimic::tracking_env_cfg::build_mimic_env_options;
use surprise_po::{
    ActionKind, ActionLayout, Checkpoint, FeedForwardBatch, HORIZON, Learner, PolicyArch,
    RecurrentBatch, UPDATES, WORLDS, WindowBatch, clip_cotangents_grouped,
};
use surprise_random::{Key, Keys};

const GAMMA: f64 = 0.99;
const PERIODIC_EVAL_EVERY: usize = 1000;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dimensions {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
}

impl Default for Dimensions {
    fn default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 16384,
        }
    }
}

/// Training run schedule, checkpointing options, and robot/task selection.
pub struct Schedule<'a> {
    pub seed: u64,
    pub chunk_rows: Option<usize>,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
    pub robot: RobotConfig<'a>,
}

impl Schedule<'_> {
    pub(crate) fn dimensions(&self, base: Dimensions) -> Result<Dimensions> {
        let dims = Dimensions {
            worlds: self.worlds.unwrap_or(base.worlds),
            horizon: self.horizon.unwrap_or(base.horizon),
            regression_rows: self.regression_rows.unwrap_or(base.regression_rows),
        };
        let rows = dims
            .worlds
            .checked_mul(dims.horizon)
            .ok_or_else(|| Error::InvalidSchedule {
                field: "window",
                reason: "worlds * horizon overflow".into(),
            })?;
        if rows < 4 || !rows.is_multiple_of(4) || u32::try_from(rows).is_err() {
            return Err(Error::InvalidSchedule {
                field: "window",
                reason: "must fit u32 and contain four equal nonempty critic minibatches".into(),
            });
        }
        if dims.regression_rows == 0 {
            return Err(Error::InvalidSchedule {
                field: "regression_rows",
                reason: "must be positive".into(),
            });
        }
        Ok(dims)
    }
}

fn noise(shape: [usize; 2], d: &Device, key: Key) -> Result<Tensor<2>> {
    Ok(Keys::root(key.child(7), d)
        .normal(shape[0] * shape[1])?
        .reshape(shape)
        * 0.1)
}

fn motion_tracking_gmax(env_cfg: &ManagerBasedRlEnvCfg) -> f64 {
    let dt = env_cfg.sim.control_dt;
    let mut dt_scaled_weights = 0.0_f64;
    let mut unscaled_step_reward = 0.0_f64;
    for entry in &env_cfg.rewards.terms {
        if entry.weight <= 0.0 {
            continue;
        }
        if entry.func == surprise_mimic::mdp::rewards::FUNC_SOFT_LANDING_ABSORPTION {
            if let Ok(p) =
                serde_json::from_value::<SoftLandingAbsorptionParams>(entry.params.clone())
            {
                let inner = p.rebound_w.max(0.0) + p.overshoot_w.max(0.0) + p.calm_w.max(0.0);
                unscaled_step_reward += entry.weight * inner;
            }
        } else {
            dt_scaled_weights += entry.weight;
        }
    }
    let max_step_reward = dt_scaled_weights * dt + unscaled_step_reward;
    let max_steps = env_cfg
        .terminations
        .max_episode_steps()
        .unwrap_or(env_cfg.sim.episode_max_steps);
    let steps = i32::try_from(max_steps).unwrap_or(i32::MAX);
    let gmax = max_step_reward * (1.0 - GAMMA.powi(steps)) / (1.0 - GAMMA);
    if gmax > 0.0 { gmax } else { 1.0 }
}

fn disable_timeout_for_clip_eval(env_cfg: &mut ManagerBasedRlEnvCfg) {
    env_cfg.sim.episode_max_steps = u32::MAX;
    for entry in &mut env_cfg.terminations.terms {
        if entry.func == surprise_lab::envs::mdp::terminations::FUNC_TIME_OUT {
            entry.params = json!({ "max_steps": u32::MAX });
        }
    }
}

fn velocity_command_params(env_cfg: &ManagerBasedRlEnvCfg) -> Option<VelocityCommandParams> {
    env_cfg.commands.terms.iter().find_map(|entry| {
        if entry.func == surprise_lab::envs::mdp::commands::FUNC_VELOCITY_2D {
            serde_json::from_value(entry.params.clone()).ok()
        } else {
            None
        }
    })
}

fn command_funcs(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<String> {
    env_cfg
        .commands
        .terms
        .iter()
        .map(|c| c.func.clone())
        .collect()
}

fn base_velocity_2d(state: &EnvState) -> (Tensor<2>, Tensor<1>) {
    let q_root = unit_root(&state.qpos);
    let v_body = rotate(&conjugate(&yaw(&q_root)), &part(&state.qvel, 0, 3));
    let v_xy = part(&v_body, 0, 2);
    let wz = part(&state.qvel, 5, 1).squeeze_dim::<1>(1);
    (v_xy, wz)
}

fn root_height_above_ground(qpos: &Tensor<2>, terrain: Option<&TerrainSampler>) -> Tensor<1> {
    let z = part(qpos, 2, 1);
    match terrain {
        Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
        None => z.squeeze_dim::<1>(1),
    }
}

fn compute_min_foot_clearance(
    qpos: &Tensor<2>,
    model: &Model,
    terrain: Option<&TerrainSampler>,
    device: &Device,
) -> Option<Tensor<1>> {
    if model.feet().is_empty() {
        return None;
    }
    let ground_z = terrain.map(|t| t.root_ground_z(qpos).squeeze_dim::<1>(1));
    let mut min_z: Option<Tensor<1>> = None;
    for foot in model.feet() {
        let mid = [
            (0.5 * (foot.points[0][0] + foot.points[1][0])) as f32,
            (0.5 * (foot.points[0][1] + foot.points[1][1])) as f32,
            (0.5 * (foot.points[0][2] + foot.points[1][2])) as f32,
        ];
        let chain = Kinematics::chain(model, foot.body, device);
        let mid_t = Tensor::from_data(TensorData::new(mid.to_vec(), [1, 3]), device);
        let (pos, q) = Kinematics::eval_chain(qpos, &chain);
        let world_pt = pos + rotate(&q, &mid_t);
        let mut clear = part(&world_pt, 2, 1).squeeze_dim::<1>(1) - foot.radius;
        if let Some(gz) = &ground_z {
            clear = clear - gz.clone();
        }
        min_z = Some(match min_z {
            Some(prev) => prev.min_pair(clear),
            None => clear,
        });
    }
    min_z
}

fn trigger_jump<B: PhysicsBackend>(env: &mut ManagerBasedRlEnv<B>, target_h: f32) -> Result<()> {
    let n = env.num_envs();
    let device = env.device().clone();
    let (_, jump) = env
        .commands_mut()
        .first_of_type_mut::<JumpCommand>()
        .ok_or_else(|| Error::Invalid("missing JumpCommand in jump environment".into()))?;
    let active = Tensor::<1, Bool>::from_data(TensorData::new(vec![true; n], [n]), &device);
    let target = Tensor::<1>::from_data(TensorData::new(vec![target_h; n], [n]), &device);
    jump.set_trigger(active, target)?;
    Ok(())
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.0)
}

fn action_groups_json(action_layout: &ActionLayout) -> Vec<serde_json::Value> {
    action_layout
        .groups()
        .iter()
        .map(|g| {
            let kind = match g.kind() {
                ActionKind::Position => "position",
                ActionKind::Velocity => "velocity",
                _ => "other",
            };
            json!({
                "kind": kind,
                "indices": g.indices(),
                "delta": g.delta(),
            })
        })
        .collect()
}

fn policy_arch_label(arch: PolicyArch) -> &'static str {
    match arch {
        PolicyArch::FeedForward => "feed_forward",
        PolicyArch::Recurrent => "recurrent",
        _ => "mimic_dual_stream",
    }
}

fn init_hidden_opt(learner: &Learner, batch: usize, device: &Device) -> Result<Option<Tensor<2>>> {
    if learner.spec().arch() == PolicyArch::Recurrent {
        Ok(Some(learner.init_hidden(batch, device)?))
    } else {
        Ok(None)
    }
}

fn mask_done_hidden(hidden: Option<Tensor<2>>, done: &Tensor<1, Bool>) -> Option<Tensor<2>> {
    hidden.map(|h| {
        let mask = done.clone().unsqueeze_dim::<2>(1).expand(h.dims());
        h.mask_fill(mask, 0.0)
    })
}

fn eval_act_step(
    learner: &Learner,
    obs: &ObsBatch,
    hidden: &mut Option<Tensor<2>>,
) -> Result<Tensor<2>> {
    match learner.spec().arch() {
        PolicyArch::FeedForward => Ok(learner.eval_act_obs(required_obs(obs, "policy")?)?),
        PolicyArch::Recurrent => {
            let h = hidden
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
            let (action, next_h) = learner.eval_act_recurrent(required_obs(obs, "policy")?, h)?;
            *hidden = Some(next_h);
            Ok(action)
        }
        PolicyArch::MimicDualStream => {
            Ok(learner.eval_act(required_obs(obs, "history")?, required_obs(obs, "goal")?)?)
        }
        arch => Err(Error::Invalid(format!(
            "unsupported policy architecture {arch:?} in evaluation rollout"
        ))),
    }
}

fn required_obs<'a>(obs: &'a ObsBatch, group: &str) -> Result<&'a Tensor<2>> {
    obs.get(group)
        .ok_or_else(|| Error::Invalid(format!("missing `{group}` observation group")))
}

fn curriculum_sidecar_path(ckpt_path: &Path) -> PathBuf {
    if ckpt_path.extension().and_then(|ext| ext.to_str()) == Some("bpk") {
        ckpt_path.with_extension("curriculum.json")
    } else {
        let mut os = ckpt_path.as_os_str().to_os_string();
        os.push(".curriculum.json");
        PathBuf::from(os)
    }
}

/// Summary returned by [`BpttRolloutCollector::eval_episode`] for any [`VecEnv`].
#[derive(Clone, Debug, PartialEq)]
pub struct VecEvalSummary {
    pub num_envs: usize,
    pub steps_executed: usize,
    pub mean_episode_return: f64,
    pub mean_step_reward: f64,
    pub survival_rate: f64,
    pub terminated_count: usize,
    pub truncated_count: usize,
    pub world_steps: Vec<u32>,
    pub world_terminated: Vec<bool>,
    pub world_returns: Vec<f64>,
    pub metrics: BTreeMap<String, f64>,
}

/// Policy-architecture-specific rollout batch produced by [`BpttRolloutCollector::collect_bptt`].
pub enum RolloutBatch {
    FeedForward(Box<FeedForwardBatch>),
    Recurrent(Box<RecurrentBatch>),
    DualStream(Box<WindowBatch>),
}

impl RolloutBatch {
    #[must_use]
    pub fn reward(&self) -> &Tensor<2> {
        match self {
            Self::FeedForward(b) => &b.reward,
            Self::Recurrent(b) => &b.reward,
            Self::DualStream(b) => &b.reward,
        }
    }
}

/// Differentiable BPTT rollout output returned by [`BpttRolloutCollector::collect_bptt`].
pub struct BpttRollout {
    pub loss: f32,
    pub forward_s: f64,
    pub backward_s: f64,
    pub batch: RolloutBatch,
    pub done_frac: f32,
    pub metrics: BTreeMap<String, f64>,
}

struct DualStreamStepObs {
    history_frames: Tensor<2>,
    dynamic_goal: Tensor<2>,
    latent: Tensor<2>,
}

enum StepActorObs {
    Single(Box<Tensor<2>>),
    DualStream(Box<DualStreamStepObs>),
}

struct BpttStep<T> {
    actor_obs: StepActorObs,
    critic_post: Tensor<2>,
    hidden: Option<Tensor<2>>,
    discount: Tensor<1>,
    terminated: Tensor<1, Bool>,
    truncated: Tensor<1, Bool>,
    done: Tensor<1, Bool>,
    tape: T,
}

/// Algorithm- and environment-agnostic rollout collector over [`VecEnv`] and [`DiffVecEnv`].
///
/// Executes forward windows through [`DiffVecEnv::step_diff`] and exact multi-step reverse-mode
/// BPTT through [`DiffVecEnv::step_vjp`], [`Learner::value_vjp`],
/// [`Learner::actor_vjp_from_latent`] / [`Learner::actor_vjp_obs`] / [`Learner::actor_vjp_recurrent`],
/// and [`DiffVecEnv::obs_vjp`].
#[derive(Clone, Copy, Debug)]
pub struct BpttRolloutCollector {
    horizon: usize,
}

impl BpttRolloutCollector {
    pub fn new(horizon: usize) -> Result<Self> {
        if horizon == 0 {
            return Err(Error::InvalidSchedule {
                field: "horizon",
                reason: "must be > 0".into(),
            });
        }
        Ok(Self { horizon })
    }

    #[must_use]
    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Evaluates a policy closure over an arbitrary [`VecEnv`] (resetting all worlds first) and
    /// returns per-world survival, episode returns, and drained `MetricsManager` diagnostics.
    pub fn eval_episode<E, F>(&self, env: &mut E, policy: F) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        let initial_obs = env.reset(None)?;
        self.eval_from_obs_with_hook(env, initial_obs, policy, |_, _| Ok(()))
    }

    /// Evaluates a policy closure starting from an already-reset `initial_obs` batch (e.g., after
    /// [`ManagerBasedRlEnv::reset_with_velocity_commands`]).
    pub fn eval_from_obs<E, F>(
        &self,
        env: &mut E,
        initial_obs: ObsBatch,
        policy: F,
    ) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        self.eval_from_obs_with_hook(env, initial_obs, policy, |_, _| Ok(()))
    }

    fn eval_from_obs_with_hook<E, F, H>(
        &self,
        env: &mut E,
        mut obs: ObsBatch,
        mut policy: F,
        mut on_step: H,
    ) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
        H: FnMut(&E, &[bool]) -> Result<()>,
    {
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "VecEnv must have at least 1 environment".into(),
            ));
        }
        let _ = u32::try_from(self.horizon)?;
        let _ = env.drain_metrics();
        let mut live = vec![true; n];
        let mut terminated_flags = vec![false; n];
        let mut truncated_flags = vec![false; n];
        let mut world_returns = vec![0.0f64; n];
        let mut world_steps = vec![0u32; n];
        let mut steps_executed = 0usize;

        for _ in 0..self.horizon {
            let actions = policy(&obs)?;
            let out = env.step(&actions)?;
            steps_executed += 1;
            on_step(env, &live)?;
            if out.reward.dims() != [n]
                || out.terminated.dims() != [n]
                || out.truncated.dims() != [n]
            {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != n * 3 {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let rew_i = packed[3 * i];
                let term_i = packed[3 * i + 1] > 0.5;
                let trunc_i = packed[3 * i + 2] > 0.5;
                world_steps[i] += 1;
                world_returns[i] += f64::from(rew_i);
                if term_i {
                    terminated_flags[i] = true;
                    live[i] = false;
                } else if trunc_i {
                    truncated_flags[i] = true;
                    live[i] = false;
                }
            }
            obs = out.obs;
            if !live.iter().any(|&v| v) {
                break;
            }
        }

        let terminated_count = terminated_flags.iter().filter(|&&f| f).count();
        let truncated_count = truncated_flags.iter().filter(|&&f| f).count();
        let survived = n.saturating_sub(terminated_count);
        let total_return: f64 = world_returns.iter().sum();
        let total_steps: u64 = world_steps.iter().map(|&s| u64::from(s)).sum();

        Ok(VecEvalSummary {
            num_envs: n,
            steps_executed,
            mean_episode_return: total_return / n as f64,
            mean_step_reward: total_return / total_steps.max(1) as f64,
            survival_rate: survived as f64 / n as f64,
            terminated_count,
            truncated_count,
            world_steps,
            world_terminated: terminated_flags,
            world_returns,
            metrics: env.drain_metrics(),
        })
    }

    /// Runs one differentiable SHAC / SurprisePO rollout window over any [`DiffVecEnv`], updating
    /// `obs` and `hidden` in place for the next window and returning exact multi-step BPTT
    /// action gradients packaged into a [`RolloutBatch`].
    pub fn collect_bptt<E: DiffVecEnv>(
        &self,
        env: &mut E,
        obs: &mut ObsBatch,
        learner: &Learner,
        hidden: &mut Option<Tensor<2>>,
        window_key: Key,
    ) -> Result<BpttRollout> {
        let horizon = self.horizon;
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "DiffVecEnv must have at least 1 environment".into(),
            ));
        }
        let arch = learner.spec().arch();
        let d = match arch {
            PolicyArch::MimicDualStream => required_obs(obs, "history")?.device(),
            PolicyArch::FeedForward | PolicyArch::Recurrent => {
                required_obs(obs, "policy")?.device()
            }
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported policy architecture {other:?} in BPTT rollout"
                )));
            }
        };
        let storage = if d.supports_dtype(FloatDType::BF16) {
            FloatDType::BF16
        } else {
            FloatDType::F32
        };
        let is_dual_stream = arch == PolicyArch::MimicDualStream;
        let static_dim = if is_dual_stream {
            learner.static_goal_dim()
        } else {
            0
        };
        let initial_hidden = hidden.clone();

        let mut discount = Tensor::ones([n], &d);
        let mut returns = discount.zeros_like();
        let mut steps = Vec::with_capacity(horizon);
        let mut policy_obs_seq = Vec::with_capacity(if is_dual_stream { 0 } else { horizon });
        let mut history_seq = Vec::with_capacity(if is_dual_stream { horizon } else { 0 });
        let mut goal_seq = Vec::with_capacity(if is_dual_stream { horizon } else { 0 });
        let mut actions = Vec::with_capacity(horizon);
        let mut critic_pre = Vec::with_capacity(horizon);
        let mut critic_post_seq = Vec::with_capacity(horizon);
        let mut rewards = Vec::with_capacity(horizon);
        let mut terminals = Vec::with_capacity(horizon);
        let mut dones = Vec::with_capacity(horizon);
        let mut next_values = Vec::with_capacity(horizon);
        let mut last_tail: Option<(Tensor<1>, Tensor<1, Bool>)> = None;

        let timer = Instant::now();
        for t in 0..horizon {
            let key = window_key.child(u32::try_from(t)?);
            let critic_obs = required_obs(obs, "critic")?.clone();
            let prev_hidden = hidden.clone();

            let (action, next_hidden, actor_obs) = match arch {
                PolicyArch::MimicDualStream => {
                    let history = required_obs(obs, "history")?;
                    let goal = required_obs(obs, "goal")?;
                    let step_out = learner.act_with_latent_compact(history, goal)?;
                    history_seq.push(step_out.history_frames.clone().cast(storage));
                    goal_seq.push(step_out.goal_compact.cast(storage));
                    (
                        step_out.action.inner(),
                        None,
                        StepActorObs::DualStream(Box::new(DualStreamStepObs {
                            history_frames: step_out.history_frames,
                            dynamic_goal: step_out.dynamic_goal,
                            latent: step_out.latent.inner(),
                        })),
                    )
                }
                PolicyArch::Recurrent => {
                    let policy_obs = required_obs(obs, "policy")?.clone();
                    let h = hidden
                        .as_ref()
                        .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
                    let (act, next_h) = learner.act_recurrent(&policy_obs, h)?;
                    policy_obs_seq.push(policy_obs.clone().cast(storage));
                    (
                        act.inner(),
                        Some(next_h.inner()),
                        StepActorObs::Single(Box::new(policy_obs)),
                    )
                }
                PolicyArch::FeedForward => {
                    let policy_obs = required_obs(obs, "policy")?.clone();
                    let action = learner.act_obs(&policy_obs)?.inner();
                    policy_obs_seq.push(policy_obs.clone().cast(storage));
                    (action, None, StepActorObs::Single(Box::new(policy_obs)))
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported policy architecture {other:?} in BPTT rollout"
                    )));
                }
            };
            let actual = action.clone() + noise(action.dims(), &d, key)?;

            let (out, tape) = env.step_diff(&actual)?;
            let reward = sanitize(out.reward);
            let terminated = out.terminated;
            let truncated = out.truncated;
            let done = terminated.clone().bool_or(truncated.clone());

            let post_critic = out
                .pre_reset_obs
                .get("critic")
                .or_else(|| out.obs.get("critic"))
                .ok_or_else(|| Error::Invalid("missing post-step critic observation".into()))?
                .clone();
            let value = sanitize(learner.value(&post_critic)?.inner());
            let bootstrap = done.clone().bool_and(terminated.clone().bool_not());
            let boot = (value.clone() * GAMMA).mask_fill(bootstrap.bool_not(), 0.0);
            returns = returns + discount.clone() * (reward.clone() + boot);

            if t + 1 == horizon {
                last_tail = Some((value.clone(), done.clone()));
            }

            actions.push(action);
            critic_pre.push(critic_obs);
            critic_post_seq.push(post_critic.clone());
            rewards.push(reward);
            terminals.push(terminated.clone());
            dones.push(done.clone());
            next_values.push(value);

            let new_discount = (discount.clone() * GAMMA).mask_fill(done.clone(), 1.0);
            *hidden = mask_done_hidden(next_hidden, &done);
            *obs = out.obs;

            steps.push(BpttStep {
                actor_obs,
                critic_post: post_critic,
                hidden: prev_hidden,
                discount,
                terminated,
                truncated,
                done,
                tape,
            });
            discount = new_discount;
        }

        let (last_value, last_done) = last_tail.ok_or_else(|| {
            Error::Invalid("BPTT rollout horizon must execute at least one step".into())
        })?;
        let tail_term = (discount * last_value).mask_fill(last_done, 0.0);
        let loss = (returns + tail_term).mean().neg().into_scalar::<f32>();
        let forward_s = timer.elapsed().as_secs_f64();

        // Exact reverse-mode multi-step BPTT through `DiffVecEnv`.
        let timer = Instant::now();
        let inv_n = -1.0 / (n as f64);
        let mut raw = Vec::with_capacity(horizon);
        let mut carry: Option<E::StateCotangent> = None;
        let mut d_hidden: Option<Tensor<2>> = None;
        let d_static_zeros = is_dual_stream.then(|| Tensor::<2>::zeros([n, static_dim], &d));
        let hist_gap_zeros = is_dual_stream.then(|| learner.history_gap_zeros(n, &d));
        let trunc_t: Tensor<2, Bool> =
            Tensor::stack(steps.iter().map(|s| s.truncated.clone()).collect(), 0);
        let any_trunc_per_step: Vec<bool> = trunc_t
            .any_dim(1)
            .squeeze_dim::<1>(1)
            .try_into_data_as::<bool>()?
            .try_into_vec::<bool>()?;

        for (t, step) in steps.into_iter().enumerate().rev() {
            let last = carry.is_none();
            let mut d_obs = BTreeMap::new();
            if last || any_trunc_per_step[t] {
                let skip = if last {
                    step.terminated.clone()
                } else {
                    step.terminated
                        .clone()
                        .bool_or(step.truncated.clone().bool_not())
                };
                let w_val = (step.discount.clone() * (inv_n * GAMMA)).mask_fill(skip, 0.0);
                let d_critic = learner.value_vjp(&step.critic_post, &w_val)?;
                d_obs.insert("critic".into(), d_critic);
            }
            let d_reward = step.discount * inv_n;
            let (ga, state_grad) =
                env.step_vjp(&step.tape, &StepGrads { d_obs, d_reward }, carry.as_ref())?;
            raw.push(ga.clone());

            if t > 0 {
                let clipped_ga = clip_cotangents_grouped(&ga, learner.action_layout())?;
                match (arch, &step.actor_obs) {
                    (PolicyArch::MimicDualStream, StepActorObs::DualStream(dual)) => {
                        let gap_zeros = hist_gap_zeros.as_ref().ok_or_else(|| {
                            Error::Invalid(
                                "missing history gap zero buffer in BPTT backward".into(),
                            )
                        })?;
                        let (d_hist, d_dyn_goal) = learner.actor_vjp_from_latent_compact(
                            &dual.history_frames,
                            &dual.latent,
                            &dual.dynamic_goal,
                            &clipped_ga,
                            gap_zeros,
                        )?;
                        let d_static = d_static_zeros.as_ref().ok_or_else(|| {
                            Error::Invalid(
                                "missing static goal zero cotangent in BPTT backward".into(),
                            )
                        })?;
                        let d_goal = Tensor::cat(vec![d_static.clone(), d_dyn_goal], 1);
                        let feedback =
                            BTreeMap::from([("history".into(), d_hist), ("goal".into(), d_goal)]);
                        carry = Some(env.obs_vjp(&step.tape, &feedback, state_grad)?);
                    }
                    (PolicyArch::Recurrent, StepActorObs::Single(policy_obs)) => {
                        let h_in = step.hidden.as_ref().ok_or_else(|| {
                            Error::Invalid("missing recurrent hidden state in backward".into())
                        })?;
                        let d_next_h = match d_hidden.as_ref() {
                            Some(dh) => {
                                let rows =
                                    step.done.clone().unsqueeze_dim::<2>(1).expand(dh.dims());
                                dh.clone().mask_fill(rows, 0.0)
                            }
                            None => h_in.zeros_like(),
                        };
                        let (d_policy_obs, prev_d_hidden) = learner.actor_vjp_recurrent(
                            policy_obs,
                            h_in,
                            &clipped_ga,
                            &d_next_h,
                        )?;
                        let feedback = BTreeMap::from([("policy".into(), d_policy_obs)]);
                        carry = Some(env.obs_vjp(&step.tape, &feedback, state_grad)?);
                        d_hidden = Some(prev_d_hidden);
                    }
                    (PolicyArch::FeedForward, StepActorObs::Single(policy_obs)) => {
                        let d_policy_obs = learner.actor_vjp_obs(policy_obs, &clipped_ga)?;
                        let feedback = BTreeMap::from([("policy".into(), d_policy_obs)]);
                        carry = Some(env.obs_vjp(&step.tape, &feedback, state_grad)?);
                    }
                    _ => {
                        return Err(Error::Invalid(
                            "mismatched actor observation variant in BPTT backward".into(),
                        ));
                    }
                }
            }
        }
        raw.reverse();

        let action_t = Tensor::stack(actions, 0);
        let raw_loss_action_grad = Tensor::stack(raw, 0);
        let critic_pre_t = Tensor::stack(critic_pre, 0);
        let critic_post_t = Tensor::stack(critic_post_seq, 0);
        let reward_t = Tensor::stack(rewards, 0);
        let terminal_t = Tensor::stack(terminals, 0);
        let done_t: Tensor<2, Bool> = Tensor::stack(dones, 0);
        let done_frac = done_t.clone().float().mean().into_scalar::<f32>();
        let next_value_t = Tensor::stack(next_values, 0);

        let batch = match arch {
            PolicyArch::MimicDualStream => RolloutBatch::DualStream(Box::new(WindowBatch {
                history: Tensor::stack(history_seq, 0),
                goal: Tensor::stack(goal_seq, 0),
                action: action_t,
                raw_loss_action_grad,
                critic_pre: critic_pre_t,
                critic_post: critic_post_t,
                reward: reward_t,
                terminal: terminal_t,
                done: done_t,
                next_value: next_value_t,
            })),
            PolicyArch::Recurrent => {
                let initial_hidden = initial_hidden.ok_or_else(|| {
                    Error::Invalid("missing initial recurrent hidden state".into())
                })?;
                RolloutBatch::Recurrent(Box::new(RecurrentBatch {
                    obs: Tensor::stack(policy_obs_seq, 0),
                    initial_hidden,
                    action: action_t,
                    raw_loss_action_grad,
                    critic_pre: critic_pre_t,
                    critic_post: critic_post_t,
                    reward: reward_t,
                    terminal: terminal_t,
                    done: done_t,
                    next_value: next_value_t,
                }))
            }
            PolicyArch::FeedForward => RolloutBatch::FeedForward(Box::new(FeedForwardBatch {
                obs: Tensor::stack(policy_obs_seq, 0),
                action: action_t,
                raw_loss_action_grad,
                critic_pre: critic_pre_t,
                critic_post: critic_post_t,
                reward: reward_t,
                terminal: terminal_t,
                done: done_t,
                next_value: next_value_t,
            })),
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported policy architecture {other:?} in BPTT rollout"
                )));
            }
        };
        d.sync()?;
        Ok(BpttRollout {
            loss,
            forward_s,
            backward_s: timer.elapsed().as_secs_f64(),
            batch,
            done_frac,
            metrics: env.drain_metrics(),
        })
    }
}

enum ActiveLearner {
    Motion {
        run: Box<TrainingRun>,
        probes: ProbeSchedule,
        probe_env: Option<Box<PersistentMotionProbeEnv>>,
        eval_env: Option<Box<PeriodicMotionEvalEnv>>,
        valid: Vec<bool>,
        gmax: f64,
        base_policy: Option<Arc<BeniOnnxBase>>,
    },
    Standard {
        learner: Box<Learner>,
        seconds: f64,
    },
}

impl ActiveLearner {
    fn learner(&self) -> &Learner {
        match self {
            Self::Motion { run, .. } => &run.learner,
            Self::Standard { learner, .. } => learner,
        }
    }

    fn learner_mut(&mut self) -> &mut Learner {
        match self {
            Self::Motion { run, .. } => &mut run.learner,
            Self::Standard { learner, .. } => learner,
        }
    }

    fn seconds(&self) -> f64 {
        match self {
            Self::Motion { run, .. } => run.seconds,
            Self::Standard { seconds, .. } => *seconds,
        }
    }

    fn add_seconds(&mut self, dt: f64) {
        match self {
            Self::Motion { run, .. } => run.seconds += dt,
            Self::Standard { seconds, .. } => *seconds += dt,
        }
    }

    fn save_checkpoint(&self, ckpt_path: &Path) -> Result<()> {
        match self {
            Self::Motion { run, .. } => {
                run.checkpoint().into_writer().write_to_file(ckpt_path)?;
                Ok(())
            }
            Self::Standard { learner, .. } => {
                learner.save(ckpt_path)?;
                Ok(())
            }
        }
    }
}

/// Persistent, reward-free motion probe environment reused across 150-update failure sweeps.
struct PersistentMotionProbeEnv {
    env: ManagerBasedRlEnv<SimEngine>,
    worlds: usize,
}

impl PersistentMotionProbeEnv {
    fn new(
        train_env: &ManagerBasedRlEnv<SimEngine>,
        base_policy: Option<Arc<BeniOnnxBase>>,
        worlds: usize,
    ) -> Result<Self> {
        if worlds == 0 {
            return Err(Error::Invalid(
                "probe environment requires at least 1 world".into(),
            ));
        }
        let (_, motion_cmd) = train_env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand for probe rollout".into()))?;
        let library = motion_cmd.library().clone();
        let mut probe_cfg = train_env.env_cfg().clone().into_play();
        disable_timeout_for_clip_eval(&mut probe_cfg);
        probe_cfg.metrics.terms.clear();
        let options = build_mimic_env_options(
            library,
            train_env.model(),
            train_env.device(),
            base_policy,
            Some(train_env.backend().forest().clone()),
        )?;
        let env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            probe_cfg,
            worlds,
            Mode::Eval,
            0,
            train_env.device(),
            options,
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true)
        .with_skip_rewards(true);
        Ok(Self { env, worlds })
    }

    fn run(&mut self, learner: &Learner, drawn: &[ProbeStart]) -> Result<(Vec<u32>, Vec<bool>)> {
        let n = drawn.len();
        if n == 0 {
            return Err(Error::Invalid("no probe starts provided".into()));
        }
        if n != self.worlds {
            return Err(Error::Invalid(format!(
                "PersistentMotionProbeEnv::run expected {} probe starts, got {n}",
                self.worlds
            )));
        }
        let horizon = drawn
            .iter()
            .map(|p| usize::try_from(p.stop_steps))
            .try_fold(0usize, |acc, res| res.map(|v| acc.max(v)))?;
        if horizon == 0 {
            return Err(Error::Invalid("no probe steps".into()));
        }
        let starts: Vec<u32> = drawn.iter().map(|p| p.start).collect();
        let (_, probe_mc) = self
            .env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand on probe environment".into()))?;
        probe_mc.set_starts(starts)?;
        let mut obs = self.env.reset(None)?;

        let mut live = vec![true; n];
        let mut world_steps = vec![0u32; n];
        let mut world_terminated = vec![false; n];

        for _ in 0..horizon {
            let actions =
                learner.ema_act(required_obs(&obs, "history")?, required_obs(&obs, "goal")?)?;
            let out = self.env.step(&actions)?;
            if out.terminated.dims() != [n] || out.truncated.dims() != [n] {
                return Err(Error::Invalid(format!(
                    "probe VecEnv step output length mismatch for {n} envs"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != n * 2 {
                return Err(Error::Invalid(format!(
                    "probe VecEnv step output length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let term_i = packed[2 * i] > 0.5;
                let trunc_i = packed[2 * i + 1] > 0.5;
                world_steps[i] += 1;
                if term_i {
                    world_terminated[i] = true;
                    live[i] = false;
                } else if trunc_i || world_steps[i] >= drawn[i].stop_steps {
                    live[i] = false;
                }
            }
            obs = out.obs;
            if !live.iter().any(|&v| v) {
                break;
            }
        }
        Ok((world_steps, world_terminated))
    }
}

struct PeriodicEvalReport {
    survived_clips: usize,
    total_clips: usize,
    survival_rate: f64,
    mean_alive_frac: f64,
    mean_episode_return: f64,
    mean_step_reward: f64,
    eval_s: f64,
    metrics: BTreeMap<String, f64>,
}

impl PeriodicEvalReport {
    fn swanlab_metrics(&self) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        out.insert("survival_rate".to_owned(), self.survival_rate);
        out.insert("mean_alive_frac".to_owned(), self.mean_alive_frac);
        out.insert("mean_episode_return".to_owned(), self.mean_episode_return);
        out.insert("mean_step_reward".to_owned(), self.mean_step_reward);
        out.insert("eval_s".to_owned(), self.eval_s);
        for (k, &v) in &self.metrics {
            out.insert(k.clone(), v);
        }
        out
    }
}

/// Persistent full-clip deterministic evaluation environment reused every [`PERIODIC_EVAL_EVERY`]
/// training updates.
struct PeriodicMotionEvalEnv {
    env: ManagerBasedRlEnv<SimEngine>,
    clips: Vec<Clip>,
    horizon: usize,
}

impl PeriodicMotionEvalEnv {
    fn new(
        train_env: &ManagerBasedRlEnv<SimEngine>,
        base_policy: Option<Arc<BeniOnnxBase>>,
    ) -> Result<Self> {
        let (_, motion_cmd) = train_env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand for periodic eval".into()))?;
        let library = motion_cmd.library().clone();
        let clips = library.clips.clone();
        if clips.is_empty() {
            return Err(Error::Invalid(
                "no motion clips available for periodic evaluation".into(),
            ));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let horizon = usize::try_from(
            clips
                .iter()
                .map(|c| c.frames.saturating_sub(1))
                .max()
                .unwrap_or(0),
        )?;
        if horizon == 0 {
            return Err(Error::Invalid(
                "motion clips contain no periodic evaluation steps".into(),
            ));
        }
        let mut eval_cfg = train_env.env_cfg().clone().into_play();
        disable_timeout_for_clip_eval(&mut eval_cfg);
        let options = build_mimic_env_options(
            library,
            train_env.model(),
            train_env.device(),
            base_policy,
            Some(train_env.backend().forest().clone()),
        )?;
        let mut env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            eval_cfg,
            starts.len(),
            Mode::Eval,
            1,
            train_env.device(),
            options,
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true);
        let (_, eval_mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand on periodic eval env".into()))?;
        eval_mc.set_starts(starts)?;
        Ok(Self {
            env,
            clips,
            horizon,
        })
    }

    fn run(&mut self, learner: &Learner) -> Result<PeriodicEvalReport> {
        let started = Instant::now();
        let mut hidden = init_hidden_opt(learner, self.env.num_envs(), self.env.device())?;
        let collector = BpttRolloutCollector::new(self.horizon)?;
        let summary = collector.eval_episode(&mut self.env, |obs| {
            eval_act_step(learner, obs, &mut hidden)
        })?;
        let eval_s = started.elapsed().as_secs_f64();

        let total_clips = self.clips.len();
        let mut survived_clips = 0usize;
        let mut alive_sum = 0.0f64;
        for ((clip, &steps), &terminated) in self
            .clips
            .iter()
            .zip(&summary.world_steps)
            .zip(&summary.world_terminated)
        {
            if !terminated {
                survived_clips += 1;
            }
            let reference_steps = clip.frames.saturating_sub(1).max(1);
            alive_sum += f64::from(steps) / f64::from(reference_steps);
        }
        let denom = total_clips.max(1) as f64;
        Ok(PeriodicEvalReport {
            survived_clips,
            total_clips,
            survival_rate: survived_clips as f64 / denom,
            mean_alive_frac: alive_sum / denom,
            mean_episode_return: summary.mean_episode_return,
            mean_step_reward: summary.mean_step_reward,
            eval_s,
            metrics: summary.metrics,
        })
    }
}

/// Trains or resumes a policy for any registered task in a new output directory.
pub fn train(data: &Path, output_root: &Path, schedule: Schedule<'_>) -> Result<()> {
    let resolved = crate::registry::resolve_task(
        schedule.robot.task,
        schedule.robot.robot_name(),
        false,
        schedule.init_policy.is_some(),
        schedule.until_update,
    )?;
    let default_robot = resolved.default_robot.clone();
    let schedule = Schedule {
        robot: RobotConfig {
            robot: schedule.robot.robot.or(Some(default_robot.as_str())),
            ..schedule.robot
        },
        ..schedule
    };
    train_impl(
        Some(data),
        output_root,
        schedule,
        resolved,
        CustomTerms::default(),
    )
}

/// Trains any non-mocap task on Metal from an already-resolved [`ResolvedTask`] using
/// [`ManagerBasedRlEnv`] and [`BpttRolloutCollector`].
pub fn train_with_resolved(
    output_root: &Path,
    schedule: Schedule<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    train_with_custom_task(output_root, schedule, resolved, CustomTerms::default())
}

/// Trains a task on Metal after attaching user-supplied [`CustomTerms`] (differentiable
/// observations, rewards, terminations, and lifecycle events) to [`ManagerBasedRlEnv`].
pub fn train_with_custom_task(
    output_root: &Path,
    schedule: Schedule<'_>,
    resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    train_impl(None, output_root, schedule, resolved, custom)
}

fn train_impl(
    data: Option<&Path>,
    output_root: &Path,
    schedule: Schedule<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let started = chrono::Local::now();
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    if is_motion {
        if !schedule.robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
    } else {
        schedule
            .robot
            .runner_overrides
            .apply(&mut resolved.runner_cfg);
    }

    let chunk_rows = schedule
        .chunk_rows
        .unwrap_or(resolved.runner_cfg.chunk_rows);
    if !(1..=16384).contains(&chunk_rows) {
        return Err(Error::InvalidSchedule {
            field: "chunk_rows",
            reason: "must be in 1..=16384".into(),
        });
    }

    let default_dims = Dimensions {
        worlds: resolved.runner_cfg.worlds,
        horizon: resolved.runner_cfg.horizon,
        regression_rows: resolved.runner_cfg.regression_rows,
    };
    let dims = if is_motion && let Some(resume_path) = schedule.resume {
        let ckpt = Checkpoint::open(resume_path)?;
        let ckpt_dims = Dimensions {
            worlds: ckpt.scalar("worlds")?,
            horizon: ckpt.scalar("horizon")?,
            regression_rows: ckpt.scalar("regression_rows")?,
        };
        if schedule.dimensions(ckpt_dims)? != ckpt_dims {
            return Err(Error::InvalidSchedule {
                field: "resume",
                reason: "requires the checkpoint window and actor regression dimensions".into(),
            });
        }
        ckpt_dims
    } else {
        schedule.dimensions(default_dims)?
    };
    resolved.env_cfg.scene.num_envs = dims.worlds;

    let (device, mut env, base_policy) = crate::build_env_runtime_with_base(
        data,
        schedule.robot,
        resolved.env_cfg.clone(),
        dims.worlds,
        Mode::Train,
        schedule.seed,
        custom,
    )?;
    let policy_spec = crate::policy_spec_for_env(&env, &resolved.runner_cfg)?;
    let action_layout = crate::action_layout_for_env(&env)?;
    let robot_meta = env.backend().robot_metadata();
    let backend_label = env.backend().backend_label();
    let policy_arch = policy_arch_label(policy_spec.arch());
    let num_actuators = env.model().num_actuators();
    let nominal_z = env.nominal_z();
    let policy_history_len = env
        .obs()
        .group("policy")
        .or_else(|| env.obs().group("history"))
        .map_or(1, |g| g.history_len);

    let mut active = if let Some((_, mc)) = env.commands().first_of_type::<MotionCommand>() {
        let library = mc.library().clone();
        let valid = library.valid_frames();
        let mut run = if let Some(path) = schedule.resume {
            let run =
                TrainingRun::restore_for_robot(path, policy_spec, Some(&robot_meta), &device)?;
            if schedule.dimensions(run.dimensions)? != run.dimensions {
                return Err(Error::InvalidSchedule {
                    field: "resume",
                    reason: "requires the checkpoint window and actor regression dimensions".into(),
                });
            }
            run
        } else {
            let mut learner = Learner::with_spec(schedule.seed, policy_spec, &device)?
                .with_robot_metadata(robot_meta.clone());
            if let Some(policy) = schedule.init_policy {
                learner
                    .load_policy(policy)
                    .map_err(|source| Error::file("loading initial policy", policy, source))?;
            }
            TrainingRun {
                learner,
                sampler: Sampler::new(&valid)?,
                dimensions: dims,
                seconds: 0.0,
            }
        };
        run.learner.set_action_layout(action_layout.clone())?;
        run.learner
            .set_lr_schedule(resolved.runner_cfg.lr_schedule)?;
        let seed = run.learner.seed();
        let probes = ProbeSchedule::new(&library.clips, seed)?;
        let gmax = motion_tracking_gmax(env.env_cfg());
        ActiveLearner::Motion {
            run: Box::new(run),
            probes,
            probe_env: None,
            eval_env: None,
            valid,
            gmax,
            base_policy,
        }
    } else {
        let mut learner = if let Some(path) = schedule.resume {
            Learner::load_for_robot(path, policy_spec, Some(&robot_meta), &device)?
        } else {
            let mut learner = Learner::with_spec(schedule.seed, policy_spec, &device)?
                .with_robot_metadata(robot_meta.clone());
            if let Some(policy) = schedule.init_policy {
                learner
                    .load_policy(policy)
                    .map_err(|source| Error::file("loading initial policy", policy, source))?;
            }
            learner
        };
        learner.set_action_layout(action_layout.clone())?;
        learner.set_lr_schedule(resolved.runner_cfg.lr_schedule)?;
        ActiveLearner::Standard {
            learner: Box::new(learner),
            seconds: 0.0,
        }
    };

    let seed = active.learner().seed();
    let start_update = usize::try_from(active.learner().iteration())?;
    let until = schedule.until_update.unwrap_or(resolved.runner_cfg.updates);
    if until <= start_update || until > UPDATES {
        return Err(Error::InvalidSchedule {
            field: "until_update",
            reason: format!("must follow the checkpoint ({start_update}) and be at most {UPDATES}"),
        });
    }

    let cmds = command_funcs(env.env_cfg());
    let checkpoints = output_root.join("ckpt");
    fs::create_dir_all(&checkpoints)?;
    let out = checkpoints.join(started.format("%Y%m%d_%H%M%S").to_string());
    fs::create_dir(&out).map_err(|source| Error::file("creating training run", &out, source))?;
    eprintln!(
        "Training run: {} (task: {}, commands: {:?}, policy_arch: {}, obs_norm: {}, obs: {}/{}/{}, actions={}/{})",
        out.display(),
        resolved.task_id,
        cmds,
        policy_arch,
        policy_spec.obs_norm,
        policy_spec.history_dim,
        policy_spec.goal_dim,
        policy_spec.critic_dim,
        policy_spec.joints,
        num_actuators,
    );
    let groups_json = action_groups_json(&action_layout);
    if action_layout.groups().len() > 1 {
        let summary = action_layout
            .groups()
            .iter()
            .map(|g| {
                let kind = match g.kind() {
                    ActionKind::Position => "position",
                    ActionKind::Velocity => "velocity",
                    _ => "other",
                };
                format!("{kind}={:?} (delta={:.4})", g.indices(), g.delta())
            })
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!("Action groups: {summary}");
    }
    if matches!(active, ActiveLearner::Motion { .. }) {
        let config = include_str!("../assets/lafan1.toml")
            .replace(
                "hidden = [2048, 1024, 512, 256]",
                &format!("hidden = {:?}", surprise_po::ACTOR_HIDDEN),
            )
            .replace("seed = 0\n", &format!("seed = {seed}\n"))
            .replace(
                "num_envs = 2048\n",
                &format!("num_envs = {}\n", dims.worlds),
            )
            .replace("horizon = 64\n", &format!("horizon = {}\n", dims.horizon))
            .replace(
                "batch = 16384\n",
                &format!("batch = {}\n", dims.regression_rows),
            );
        fs::write(out.join("config.resolved.toml"), config)?;
    }
    put_json(&out.join("env_cfg.resolved.json"), &resolved.env_cfg)?;
    let run_meta = json!({
        "seed": seed,
        "task_id": resolved.task_id,
        "commands": cmds,
        "policy_arch": policy_arch,
        "obs_normalization": policy_spec.obs_norm,
        "actor_hidden": policy_spec.actor_hidden,
        "critic_hidden": policy_spec.critic_hidden,
        "recurrent_hidden": policy_spec.recurrent_hidden,
        "policy_history_len": policy_history_len,
        "robot_id": robot_meta.robot_id,
        "model_hash": robot_meta.model_hash,
        "layout_hash": robot_meta.layout_hash,
        "substeps": robot_meta.substeps,
        "joints": policy_spec.joints,
        "history_dim": policy_spec.history_dim,
        "goal_dim": policy_spec.goal_dim,
        "critic_dim": policy_spec.critic_dim,
        "nominal_z": nominal_z,
        "training_physics": backend_label,
        "learner": "Burn",
        "updates": until,
        "worlds": dims.worlds,
        "horizon": dims.horizon,
        "regression_rows": dims.regression_rows,
        "chunk_rows": chunk_rows,
        "resume_at_update": start_update,
        "linear_frames": cfg!(feature = "linear-frames"),
        "init_policy": schedule.init_policy,
        "lr_schedule": resolved.runner_cfg.lr_schedule,
        "action_groups": groups_json,
    });
    put_json(&out.join("run.json"), &run_meta)?;

    let default_exp_name = output_root
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|name| !name.is_empty() && *name != "logs" && *name != ".")
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            out.file_name()
                .and_then(|s| s.to_str())
                .map(|stamp| format!("{}-{}-{stamp}", robot_meta.robot_id, resolved.task_id))
                .unwrap_or_else(|| format!("{}-{}", robot_meta.robot_id, resolved.task_id))
        });
    let tracker = TrainingTracker::start(
        &SwanLabConfig::default(),
        &default_exp_name,
        &out,
        &run_meta,
    )?;

    let has_curriculum = !env.env_cfg().curriculum.terms.is_empty();
    if let Some(resume_path) = schedule.resume
        && has_curriculum
    {
        let sidecar = curriculum_sidecar_path(resume_path);
        if sidecar.exists() {
            let text = fs::read_to_string(&sidecar)
                .map_err(|source| Error::file("reading curriculum state", &sidecar, source))?;
            let curr_state: CurriculumState = serde_json::from_str(&text)
                .map_err(|source| Error::file("parsing curriculum state", &sidecar, source))?;
            env.load_curriculum_state(&curr_state)?;
        } else if start_update > 0 {
            eprintln!(
                "Warning: curriculum sidecar `{}` not found when resuming at update {start_update}; advancing update-based curriculum schedules from empty metrics",
                sidecar.display(),
            );
            let _ = env.update_curriculum(
                u64::try_from(start_update.saturating_sub(1))?,
                &BTreeMap::new(),
            );
            let _ = env.reset(None)?;
        }
    }

    let kr_init = Key::seed(seed).child(0).child(0).child(1);
    if let ActiveLearner::Motion { run, valid, .. } = &active {
        let starts = run
            .sampler
            .draw(valid, dims.worlds, kr_init.child(0), &device)?;
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand in motion-tracking env".into()))?;
        mc.set_starts(starts)?;
        let _ = env.reset(None)?;
        if let Some((_, mc)) = env.commands_mut().first_of_type_mut::<MotionCommand>() {
            let _ = mc.drain_window_frames();
        }
    }
    env.randomize_episode_lengths(kr_init.child(1))?;
    let mut obs = env.current_obs();
    let mut hidden = init_hidden_opt(active.learner(), dims.worlds, &device)?;
    let scale = env.action_scale();
    let collector = BpttRolloutCollector::new(dims.horizon)?;
    let mut log = File::create(out.join("training.jsonl"))?;

    for it in start_update..until {
        let start = Instant::now();
        let key = active.learner().actor_step_key();
        if let ActiveLearner::Motion { run, valid, .. } = &active {
            let kr = key.child(0);
            let frames = run.sampler.draw(valid, dims.worlds, kr.child(0), &device)?;
            let (_, mc) = env
                .commands_mut()
                .first_of_type_mut::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking env".into())
                })?;
            mc.prepare_reset_frames(&frames)?;
            env.prepare_reset_pool(kr.child(1))?;
        } else {
            env.prepare_reset_pool(key.child(0))?;
        }

        let rollout = collector.collect_bptt(
            &mut env,
            &mut obs,
            active.learner(),
            &mut hidden,
            key.child(1),
        )?;
        let rollout_frames = if matches!(active, ActiveLearner::Motion { .. }) {
            let (_, mc) = env
                .commands_mut()
                .first_of_type_mut::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking env".into())
                })?;
            mc.drain_window_frames()
        } else {
            Vec::new()
        };

        let opt_start = Instant::now();
        let rewards = rollout.batch.reward().clone();
        let update = match rollout.batch {
            RolloutBatch::FeedForward(batch) => active.learner_mut().update_feedforward(
                &batch,
                &scale,
                chunk_rows,
                dims.regression_rows,
            )?,
            RolloutBatch::Recurrent(batch) => active.learner_mut().update_recurrent(
                &batch,
                &scale,
                chunk_rows,
                dims.regression_rows,
            )?,
            RolloutBatch::DualStream(batch) => active.learner_mut().update_with_regression_rows(
                &batch,
                &scale,
                chunk_rows,
                dims.regression_rows,
            )?,
        };
        device.sync()?;
        let optimizer_s = opt_start.elapsed().as_secs_f64();
        let reward = rewards.mean().into_scalar::<f32>();

        for (metric, value) in [
            ("rollout_loss", rollout.loss),
            ("actor_loss", update.actor_loss),
            ("critic_loss", update.critic_loss),
            ("reward", reward),
        ] {
            if !value.is_finite() {
                return Err(Error::NonFiniteMetric { update: it, metric });
            }
        }

        if let ActiveLearner::Motion {
            run,
            probes,
            probe_env,
            valid,
            gmax,
            base_policy,
            ..
        } = &mut active
        {
            let targets = (update.targets / *gmax)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            run.sampler.update(&rollout_frames, &targets, valid)?;

            if it >= 300 && (it - 300).is_multiple_of(150) {
                let probe_worlds = probes.tile_count().min(dims.worlds);
                let drawn = probes.draw_with_stops(probe_worlds);
                let runner = match probe_env {
                    Some(existing) => existing.as_mut(),
                    None => {
                        let created =
                            PersistentMotionProbeEnv::new(&env, base_policy.clone(), probe_worlds)?;
                        probe_env.insert(Box::new(created)).as_mut()
                    }
                };
                let (probe_steps, probe_fell) = runner.run(&run.learner, &drawn)?;
                run.sampler
                    .record_probe_starts(&drawn, &probe_steps, &probe_fell)?;
            }
        }

        let curr_snap = if has_curriculum {
            let mean_lin_err = rollout
                .metrics
                .get("vel/lin_err")
                .copied()
                .unwrap_or_else(|| f64::from(env.last_lin_vel_err()));
            let mut curr_metrics = rollout.metrics.clone();
            curr_metrics
                .entry("vel/lin_err".into())
                .or_insert(mean_lin_err);
            Some(env.update_curriculum(u64::try_from(it)?, &curr_metrics))
        } else {
            None
        };

        let step_s = start.elapsed().as_secs_f64();
        active.add_seconds(step_s);
        let elapsed_s = active.seconds();

        let mut record = json!({
            "update": it,
            "loss": rollout.loss,
            "actor_loss": update.actor_loss,
            "critic_loss": update.critic_loss,
            "reward": reward,
            "done_frac": rollout.done_frac,
            "step_s": step_s,
            "elapsed_s": elapsed_s,
            "forward_s": rollout.forward_s,
            "backward_s": rollout.backward_s,
            "optimizer_s": optimizer_s,
            "env_steps": active.learner().env_steps(),
            "metrics": rollout.metrics,
        });
        if let Some(snap) = curr_snap {
            record["curriculum"] = json!({
                "mean_terrain_level": snap.mean_terrain_level,
                "max_terrain_level": snap.max_terrain_level,
                "command_vel_scale": snap.command_vel_scale,
                "dr_scale": snap.dr_scale,
            });
        }
        writeln!(log, "{record}")?;
        log.flush()?;

        tracker.log_update(&UpdateMetrics {
            update: it,
            reward: f64::from(reward),
            loss: f64::from(rollout.loss),
            actor_loss: f64::from(update.actor_loss),
            critic_loss: f64::from(update.critic_loss),
            done_frac: f64::from(rollout.done_frac),
            env_steps: active.learner().env_steps(),
            step_s,
            elapsed_s,
            forward_s: rollout.forward_s,
            backward_s: rollout.backward_s,
            optimizer_s,
            window_env_steps: dims.worlds * dims.horizon,
            rollout_metrics: &rollout.metrics,
            curriculum: curr_snap.map(|snap| CurriculumMetrics {
                mean_terrain_level: snap.mean_terrain_level,
                max_terrain_level: snap.max_terrain_level as f64,
                command_vel_scale: snap.command_vel_scale,
                dr_scale: snap.dr_scale,
            }),
        });

        if it == start_update || (it + 1).is_multiple_of(10) || it + 1 == until {
            let summary_line = format!(
                "upd {:4}/{:<4} rew={:+.4} loss={:+.4} done={:.3} act_l={:.4} crit_l={:.4} ({:.2}s)",
                it + 1,
                until,
                reward,
                rollout.loss,
                rollout.done_frac,
                update.actor_loss,
                update.critic_loss,
                step_s,
            );
            eprintln!("{summary_line}");
            tracker.log_line(it, &summary_line);
        }
        if it == 0 || (it + 1).is_multiple_of(500) || it + 1 == until {
            let ckpt_path = out.join(format!("model_{it}.bpk"));
            active.save_checkpoint(&ckpt_path)?;
            if has_curriculum && let Some(curr_state) = env.curriculum_state() {
                put_json(&curriculum_sidecar_path(&ckpt_path), &curr_state)?;
            }
        }
        if (it + 1).is_multiple_of(PERIODIC_EVAL_EVERY)
            && let ActiveLearner::Motion {
                run,
                eval_env,
                base_policy,
                ..
            } = &mut active
        {
            let evaluator = match eval_env {
                Some(existing) => existing.as_mut(),
                None => {
                    let created = PeriodicMotionEvalEnv::new(&env, base_policy.clone())?;
                    eval_env.insert(Box::new(created)).as_mut()
                }
            };
            let report = evaluator.run(&run.learner)?;
            let eval_scalars = report.swanlab_metrics();
            tracker.log_eval(it, &eval_scalars);
            let jnt_err = report
                .metrics
                .get("tracking/joint_abs_err")
                .copied()
                .unwrap_or(f64::NAN);
            let eval_line = format!(
                "eval upd {:4}/{:<4} surv={}/{} ({:.1}%) alive={:.3} ret={:.2} rew={:+.4} jnt_err={:.4} ({:.2}s)",
                it + 1,
                until,
                report.survived_clips,
                report.total_clips,
                report.survival_rate * 100.0,
                report.mean_alive_frac,
                report.mean_episode_return,
                report.mean_step_reward,
                jnt_err,
                report.eval_s,
            );
            eprintln!("{eval_line}");
            tracker.log_line(it, &eval_line);
            let mut eval_log = OpenOptions::new()
                .create(true)
                .append(true)
                .open(out.join("eval_history.jsonl"))?;
            writeln!(
                eval_log,
                "{}",
                json!({
                    "update": it,
                    "env_steps": run.learner.env_steps(),
                    "survived_clips": report.survived_clips,
                    "total_clips": report.total_clips,
                    "survival_rate": report.survival_rate,
                    "mean_alive_frac": report.mean_alive_frac,
                    "mean_episode_return": report.mean_episode_return,
                    "mean_step_reward": report.mean_step_reward,
                    "eval_s": report.eval_s,
                    "metrics": report.metrics,
                })
            )?;
            eval_log.flush()?;
        }
    }

    if usize::try_from(active.learner().iteration())? == UPDATES {
        put_json(
            &out.join("complete.json"),
            &json!({"updates": active.learner().iteration(), "training_s": active.seconds()}),
        )?;
    }
    tracker.finish();
    Ok(())
}

fn eval_command_grid(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<(&'static str, [f32; 3])> {
    let Some(params) = velocity_command_params(env_cfg) else {
        return [
            "nominal_0",
            "nominal_1",
            "nominal_2",
            "nominal_3",
            "nominal_4",
            "nominal_5",
            "nominal_6",
            "nominal_7",
        ]
        .into_iter()
        .map(|name| (name, [0.0, 0.0, 0.0]))
        .collect();
    };
    let vx = params.lin_vel_x;
    let vy = params.lin_vel_y;
    let wz = params.ang_vel_z;
    let mut cmds = vec![
        ("stand", [0.0, 0.0, 0.0]),
        ("fwd_slow", [vx[1] * 0.4, 0.0, 0.0]),
        ("fwd_fast", [vx[1] * 0.75, 0.0, 0.0]),
        ("backward", [vx[0] * 0.5, 0.0, 0.0]),
        ("turn_left", [0.0, 0.0, wz[1] * 0.6]),
        ("turn_right", [0.0, 0.0, wz[0] * 0.6]),
        ("arc_left", [vx[1] * 0.5, 0.0, wz[1] * 0.5]),
        ("arc_right", [vx[1] * 0.5, 0.0, wz[0] * 0.5]),
    ];
    if (vy[1] - vy[0]).abs() > 1e-3 {
        cmds.push(("strafe_left", [0.0, vy[1] * 0.6, 0.0]));
        cmds.push(("strafe_right", [0.0, vy[0] * 0.6, 0.0]));
    }
    cmds
}

/// Evaluates a saved policy for the default robot configuration across any registered task.
pub fn evaluate(data: &Path, checkpoint: &Path, output: &Path) -> Result<()> {
    evaluate_with_robot(data, checkpoint, output, RobotConfig::default())
}

/// Evaluates a saved policy for a specific robot and task across any registered task.
pub fn evaluate_with_robot(
    data: &Path,
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
) -> Result<()> {
    let resolved =
        crate::registry::resolve_task(robot.task, robot.robot_name(), true, false, None)?;
    let default_robot = resolved.default_robot.clone();
    let robot = RobotConfig {
        robot: robot.robot.or(Some(default_robot.as_str())),
        ..robot
    };
    evaluate_impl(
        Some(data),
        checkpoint,
        output,
        robot,
        resolved,
        CustomTerms::default(),
    )
}

/// Evaluates a saved non-mocap policy on a deterministic command grid from an already-resolved
/// [`ResolvedTask`] using [`ManagerBasedRlEnv`].
pub fn evaluate_with_resolved(
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    evaluate_with_custom_task(checkpoint, output, robot, resolved, CustomTerms::default())
}

/// Evaluates a saved policy after attaching caller-supplied [`CustomTerms`] to [`ManagerBasedRlEnv`].
pub fn evaluate_with_custom_task(
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    evaluate_impl(None, checkpoint, output, robot, resolved, custom)
}

fn evaluate_impl(
    data: Option<&Path>,
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    if is_motion {
        if !robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
        disable_timeout_for_clip_eval(&mut resolved.env_cfg);
        let (device, mut env, base_policy) = crate::build_env_runtime_with_base(
            data,
            robot,
            resolved.env_cfg.clone(),
            1,
            Mode::Eval,
            1,
            custom.clone(),
        )?;
        let (library, clips) = {
            let (_, mc) = env
                .commands()
                .first_of_type::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking eval env".into())
                })?;
            (mc.library().clone(), mc.library().clips.clone())
        };
        if clips.is_empty() {
            return Err(Error::Invalid(
                "no motion clips available for evaluation".into(),
            ));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid(
                "motion clips contain no evaluation steps".into(),
            ));
        }
        if starts.len() > 1 {
            let mut options = build_mimic_env_options(
                library,
                env.model(),
                &device,
                base_policy,
                Some(env.backend().forest().clone()),
            )?;
            options.custom = custom;
            env = ManagerBasedRlEnv::with_options(
                env.backend().clone(),
                env.model().clone(),
                env.env_cfg().clone(),
                starts.len(),
                Mode::Eval,
                1,
                &device,
                options,
            )?;
        }
        env.set_auto_reset(false);
        env.set_skip_critic_obs(true);
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                Error::Invalid("missing MotionCommand in motion-tracking eval env".into())
            })?;
        mc.set_starts(starts)?;

        let spec = crate::policy_spec_for_env(&env, &resolved.runner_cfg)?;
        let meta = env.backend().robot_metadata();
        let backend_label = env.backend().backend_label();
        let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
        learner.load_policy(checkpoint)?;
        let mut hidden = init_hidden_opt(&learner, env.num_envs(), &device)?;

        let collector = BpttRolloutCollector::new(horizon_usize)?;
        let summary =
            collector.eval_episode(&mut env, |obs| eval_act_step(&learner, obs, &mut hidden))?;

        let per_clip: Vec<_> = clips
            .iter()
            .zip(&summary.world_steps)
            .zip(&summary.world_terminated)
            .zip(&summary.world_returns)
            .map(|(((clip, &steps), &terminated), &ret)| {
                let reference_steps = clip.frames.saturating_sub(1);
                let survived = !terminated;
                let alive_frac = f64::from(steps) / f64::from(reference_steps.max(1));
                json!({
                    "clip": clip.name,
                    "steps": steps,
                    "reference_steps": reference_steps,
                    "alive_frac": alive_frac,
                    "survived": survived,
                    "return": ret,
                })
            })
            .collect();

        return put_json(
            output,
            &json!({
                "backend": backend_label,
                "device": "metal",
                "task_id": env.env_cfg().task_id,
                "commands": command_funcs(env.env_cfg()),
                "policy_arch": policy_arch_label(learner.spec().arch()),
                "robot_id": meta.robot_id,
                "model_hash": meta.model_hash,
                "layout_hash": meta.layout_hash,
                "substeps": meta.substeps,
                "horizon": horizon_usize,
                "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
                "summary": {
                    "clips": clips.len(),
                    "survival_rate": summary.survival_rate,
                    "mean_episode_return": summary.mean_episode_return,
                    "mean_step_reward": summary.mean_step_reward,
                    "terminated_count": summary.terminated_count,
                    "truncated_count": summary.truncated_count,
                },
                "survival_rate": summary.survival_rate,
                "mean_episode_return": summary.mean_episode_return,
                "mean_step_reward": summary.mean_step_reward,
                "terminated_count": summary.terminated_count,
                "truncated_count": summary.truncated_count,
                "metrics": summary.metrics,
                "per_clip": per_clip,
            }),
        );
    }

    robot.runner_overrides.apply(&mut resolved.runner_cfg);
    let grid = eval_command_grid(&resolved.env_cfg);
    let n = grid.len();
    let (device, mut env) = crate::build_env_runtime(
        data,
        robot,
        resolved.env_cfg,
        n,
        Mode::Eval,
        1,
        custom.clone(),
    )?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let spec = crate::policy_spec_for_env(&env, &resolved.runner_cfg)?;
    let meta = env.backend().robot_metadata();
    let backend_label = env.backend().backend_label();
    let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
    learner.load_policy(checkpoint)?;

    let has_vel = env
        .commands()
        .first_of_type::<UniformVelocityCommand>()
        .is_some();
    let has_jump = env.commands().first_of_type::<JumpCommand>().is_some();

    let init_obs = if has_vel {
        let flat: Vec<f32> = grid.iter().flat_map(|(_, c)| *c).collect();
        let cmd_tensor = Tensor::from_data(TensorData::new(flat, [n, 3]), &device);
        env.reset_with_velocity_commands(cmd_tensor, None)?
    } else {
        env.reset(None)?
    };
    let mut hidden = init_hidden_opt(&learner, n, &device)?;

    let horizon = env.env_cfg().sim.resolved_eval_horizon();
    let mut lin_sq_sum = vec![0.0f64; n];
    let mut ang_sq_sum = vec![0.0f64; n];
    let collector = BpttRolloutCollector::new(horizon)?;
    let summary = collector.eval_from_obs_with_hook(
        &mut env,
        init_obs,
        |obs| eval_act_step(&learner, obs, &mut hidden),
        |env_ref, live| {
            let (v_xy, wz) = base_velocity_2d(env_ref.state());
            let vel = Tensor::cat(vec![v_xy, wz.unsqueeze_dim::<2>(1)], 1)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            if vel.len() != n * 3 {
                return Err(Error::Invalid(format!(
                    "velocity eval readback length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let cmd = grid[i].1;
                let dx = f64::from(vel[3 * i] - cmd[0]);
                let dy = f64::from(vel[3 * i + 1] - cmd[1]);
                let dw = f64::from(vel[3 * i + 2] - cmd[2]);
                lin_sq_sum[i] += dx * dx + dy * dy;
                ang_sq_sum[i] += dw * dw;
            }
            Ok(())
        },
    )?;

    let per_command: Vec<_> = (0..n)
        .map(|i| {
            let steps_i = usize::try_from(summary.world_steps[i]).unwrap_or(0);
            let denom = steps_i.max(1) as f64;
            json!({
                "name": grid[i].0,
                "command": grid[i].1,
                "steps": steps_i,
                "fell": summary.world_terminated[i],
                "mean_step_reward": summary.world_returns[i] / denom,
                "lin_vel_rmse": (lin_sq_sum[i] / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum[i] / denom).sqrt(),
            })
        })
        .collect();
    let survived = n.saturating_sub(summary.terminated_count);
    let total_steps: u64 = summary.world_steps.iter().map(|&s| u64::from(s)).sum();
    let denom = total_steps.max(1) as f64;
    let task_id = env.env_cfg().task_id.clone();
    let cmds = command_funcs(env.env_cfg());

    let jump_eval = if has_jump {
        let scenarios: [(&str, [f32; 3], usize, f32, usize); 4] = [
            ("stand_jump_025", [0.0, 0.0, 0.0], 25, 0.25, 120),
            ("stand_jump_038", [0.0, 0.0, 0.0], 25, 0.38, 120),
            ("run_jump_032", [0.70, 0.0, 0.0], 40, 0.32, 140),
            ("back_jump_025", [-0.50, 0.0, 0.0], 40, 0.25, 140),
        ];
        let mut results = Vec::with_capacity(scenarios.len());
        let dur = env
            .commands()
            .first_of_type::<JumpCommand>()
            .map_or(50, |(_, j)| j.cfg().active_steps as usize);
        let nominal_z = env.nominal_z();
        let terrain_sampler = env
            .generated_terrain()
            .map(|t| TerrainSampler::from_generated(t, &device))
            .transpose()?;
        let mut j_env = ManagerBasedRlEnv::with_options(
            env.backend().clone(),
            env.model().clone(),
            env.env_cfg().clone(),
            1,
            Mode::Eval,
            7,
            &device,
            EnvBuildOptions {
                forest: Some(env.backend().forest().clone()),
                custom,
                ..EnvBuildOptions::default()
            },
        )?
        .with_auto_reset(false);
        j_env.set_skip_critic_obs(true);
        for (name, cmd, trigger_step, target_h, total_h) in scenarios {
            let mut j_obs = if has_vel {
                let cmd_t = Tensor::from_data(TensorData::new(cmd.to_vec(), [1, 3]), &device);
                j_env.reset_with_velocity_commands(cmd_t, None)?
            } else {
                j_env.reset(None)?
            };
            let mut j_hidden = init_hidden_opt(&learner, 1, &device)?;
            let mut min_crouch_z = f64::INFINITY;
            let mut peak_z = f64::NEG_INFINITY;
            let mut max_foot_clear = f64::NEG_INFINITY;
            let mut airborne_steps = 0usize;
            let mut post_z_sum = 0.0f64;
            let mut post_z_cnt = 0usize;
            let mut did_fall = false;
            for step in 0..total_h {
                if step == trigger_step {
                    trigger_jump(&mut j_env, target_h)?;
                    j_obs = j_env.refresh_current_obs(Key::seed(step as u64))?;
                }
                let act = eval_act_step(&learner, &j_obs, &mut j_hidden)?;
                let out = j_env.step(&act)?;
                let rel_z = root_height_above_ground(&j_env.state().qpos, terrain_sampler.as_ref());
                let clear_opt = if step >= trigger_step && step < trigger_step + dur {
                    compute_min_foot_clearance(
                        &j_env.state().qpos,
                        j_env.model(),
                        terrain_sampler.as_ref(),
                        &device,
                    )
                } else {
                    None
                };
                let mut parts = vec![rel_z, out.terminated.float()];
                let has_clear = if let Some(clear_t) = clear_opt {
                    parts.push(clear_t);
                    true
                } else {
                    false
                };
                let expected_len = if has_clear { 3 } else { 2 };
                let packed = Tensor::cat(parts, 0)
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                if packed.len() != expected_len {
                    return Err(Error::Invalid(format!(
                        "jump eval step readback length mismatch: expected {expected_len}, got {}",
                        packed.len()
                    )));
                }
                let z = f64::from(packed[0]);
                if step >= trigger_step && step < trigger_step + (dur * 2 / 5) {
                    min_crouch_z = min_crouch_z.min(z);
                }
                if step >= trigger_step && step < trigger_step + dur {
                    peak_z = peak_z.max(z);
                    if has_clear {
                        let c = f64::from(packed[2]);
                        max_foot_clear = max_foot_clear.max(c);
                        if c > 0.015 {
                            airborne_steps += 1;
                        }
                    }
                }
                if step >= trigger_step + dur + 15 {
                    post_z_sum += z;
                    post_z_cnt += 1;
                }
                if packed[1] > 0.5 {
                    did_fall = true;
                    break;
                }
                j_obs = out.obs;
            }
            let target_z = nominal_z + f64::from(target_h);
            results.push(json!({
                "name": name,
                "command": cmd,
                "target_height": target_h,
                "target_z": target_z,
                "pre_crouch_min_z": if min_crouch_z.is_finite() { min_crouch_z } else { 0.0 },
                "peak_z": if peak_z.is_finite() { peak_z } else { 0.0 },
                "max_foot_clearance_m": if max_foot_clear.is_finite() { max_foot_clear } else { 0.0 },
                "airborne_steps": airborne_steps,
                "apex_z_err": if peak_z.is_finite() { (peak_z - target_z).abs() } else { target_z },
                "post_land_z": if post_z_cnt > 0 { post_z_sum / post_z_cnt as f64 } else { 0.0 },
                "fell": did_fall,
            }));
        }
        Some(results)
    } else {
        None
    };

    let mut report = json!({
        "backend": backend_label,
        "device": "metal",
        "task_id": task_id,
        "commands": cmds,
        "policy_arch": policy_arch_label(learner.spec().arch()),
        "robot_id": meta.robot_id,
        "model_hash": meta.model_hash,
        "layout_hash": meta.layout_hash,
        "substeps": meta.substeps,
        "horizon": horizon,
        "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
        "summary": {
            "commands": n,
            "survived": survived,
            "alive_frac": summary.survival_rate,
            "mean_steps": total_steps as f64 / n as f64,
            "mean_episode_return": summary.mean_episode_return,
            "mean_step_reward": summary.mean_step_reward,
            "lin_vel_rmse": (lin_sq_sum.iter().sum::<f64>() / denom).sqrt(),
            "ang_vel_rmse": (ang_sq_sum.iter().sum::<f64>() / denom).sqrt(),
        },
        "per_command": per_command,
        "metrics": summary.metrics,
    });
    if let Some(jumps) = jump_eval {
        report["jump_eval"] = json!(jumps);
    }
    put_json(output, &report)
}

fn jump_showcase_schedule() -> (Vec<[f32; 3]>, Vec<Option<f32>>) {
    let mut cmds = Vec::with_capacity(695);
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 325));
    cmds.extend(std::iter::repeat_n([0.75, 0.0, 0.0], 160));
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 210));
    let mut triggers = vec![None; cmds.len()];
    triggers[75] = Some(0.25);
    triggers[200] = Some(0.38);
    triggers[400] = Some(0.32);
    triggers[550] = Some(0.30);
    (cmds, triggers)
}

fn single_command_clip_schedule(cmd: [f32; 3], total_horizon: usize) -> Vec<[f32; 3]> {
    let total = total_horizon.max(1);
    let active_steps = (total.saturating_mul(3) / 5).clamp(1, total);
    let brake_steps = total.saturating_sub(active_steps);
    let mut cmds = Vec::with_capacity(total);
    cmds.extend(std::iter::repeat_n(cmd, active_steps));
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], brake_steps));
    cmds
}

fn showcase_schedule(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<(&'static str, usize, [f32; 3])> {
    let Some(params) = velocity_command_params(env_cfg) else {
        let horizon = env_cfg.sim.resolved_eval_horizon();
        return vec![("nominal", horizon, [0.0, 0.0, 0.0])];
    };
    let vx = params.lin_vel_x;
    let wz = params.ang_vel_z;
    vec![
        ("stand_init", 100, [0.0, 0.0, 0.0]),
        ("fwd_fast", 175, [vx[1] * 0.75, 0.0, 0.0]),
        ("brake_stand", 100, [0.0, 0.0, 0.0]),
        ("backward", 150, [vx[0] * 0.55, 0.0, 0.0]),
        ("turn_left", 100, [0.0, 0.0, wz[1] * 0.75]),
        ("turn_right", 100, [0.0, 0.0, wz[0] * 0.75]),
        ("arc_left", 175, [vx[1] * 0.60, 0.0, wz[1] * 0.60]),
        ("arc_right", 175, [vx[1] * 0.60, 0.0, wz[0] * 0.60]),
        ("final_brake_tail", 100, [0.0, 0.0, 0.0]),
    ]
}

type RecordSeq = (String, Vec<[f32; 3]>, Option<usize>, Vec<Option<f32>>);

fn expand_rough_columns(
    terrain: &TerrainCfg,
    cmds: Vec<[f32; 3]>,
    triggers: Vec<Option<f32>>,
) -> Vec<RecordSeq> {
    let TerrainCfg::Generator(gen_cfg) = terrain else {
        return vec![("01_flat".into(), cmds, None, triggers)];
    };
    let last_row = gen_cfg.num_rows.saturating_sub(1);
    let total_prop: f32 = gen_cfg.sub_terrains.iter().map(|s| s.proportion).sum();
    (0..gen_cfg.num_cols)
        .map(|col| {
            let frac = (col as f32 + 0.5) / (gen_cfg.num_cols as f32);
            let mut acc = 0.0f32;
            let mut label = gen_cfg.sub_terrains[0].name.as_str();
            for entry in &gen_cfg.sub_terrains {
                acc += entry.proportion / total_prop;
                if frac <= acc + 1e-6 {
                    label = entry.name.as_str();
                    break;
                }
            }
            let tile_idx = last_row * gen_cfg.num_cols + col;
            (
                format!("{:02}_{label}", col + 1),
                cmds.clone(),
                Some(tile_idx),
                triggers.clone(),
            )
        })
        .collect()
}

/// Records reference and policy poses for selected clips using the default robot configuration.
pub fn record(
    data: &Path,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
) -> Result<()> {
    record_with_robot(
        data,
        checkpoint,
        names,
        output,
        follow,
        RobotConfig::default(),
    )
}

/// Records reference and policy poses for selected clips for a specific robot and task.
///
/// With `follow`, recording continues after the first termination so the post-fall behavior
/// stays in the clip.
pub fn record_with_robot(
    data: &Path,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
) -> Result<()> {
    let resolved =
        crate::registry::resolve_task(robot.task, robot.robot_name(), true, false, None)?;
    let default_robot = resolved.default_robot.clone();
    let robot = RobotConfig {
        robot: robot.robot.or(Some(default_robot.as_str())),
        ..robot
    };
    record_impl(
        Some(data),
        checkpoint,
        names,
        output,
        follow,
        robot,
        resolved,
        CustomTerms::default(),
    )
}

/// Records live-physics trajectories for any non-mocap policy from an already-resolved
/// [`ResolvedTask`] using [`ManagerBasedRlEnv`].
pub fn record_with_resolved(
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    record_with_custom_task(
        checkpoint,
        names,
        output,
        follow,
        robot,
        resolved,
        CustomTerms::default(),
    )
}

/// Records live-physics trajectories after attaching caller-supplied [`CustomTerms`] to
/// [`ManagerBasedRlEnv`].
pub fn record_with_custom_task(
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    record_impl(
        None, checkpoint, names, output, follow, robot, resolved, custom,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_impl(
    data: Option<&Path>,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    if is_motion {
        if !robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
        disable_timeout_for_clip_eval(&mut resolved.env_cfg);
        let (device, mut env, base_policy) = crate::build_env_runtime_with_base(
            data,
            robot,
            resolved.env_cfg,
            1,
            Mode::Eval,
            1,
            custom.clone(),
        )?;
        let library = {
            let (_, mc) = env
                .commands()
                .first_of_type::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking record env".into())
                })?;
            mc.library().clone()
        };
        let nq = env.model().qpos();
        let mut clips = Vec::new();
        for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let clip = library
                .clips
                .iter()
                .find(|clip| clip.name == name)
                .ok_or_else(|| Error::Invalid(format!("unknown clip {name}")))?;
            if clips.iter().any(|other: &Clip| other.name == name) {
                return Err(Error::Invalid(format!("duplicate clip {name}")));
            }
            clips.push(clip.clone());
        }
        if clips.is_empty() {
            return Err(Error::Invalid("empty clip list".into()));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let clip_frames: Vec<usize> = clips
            .iter()
            .map(|c| usize::try_from(c.frames))
            .collect::<std::result::Result<_, _>>()?;
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid("empty recording horizon".into()));
        }
        let num_clips = starts.len();
        if num_clips > 1 {
            let mut options = build_mimic_env_options(
                library.clone(),
                env.model(),
                &device,
                base_policy,
                Some(env.backend().forest().clone()),
            )?;
            options.custom = custom;
            env = ManagerBasedRlEnv::with_options(
                env.backend().clone(),
                env.model().clone(),
                env.env_cfg().clone(),
                num_clips,
                Mode::Eval,
                1,
                &device,
                options,
            )?;
        }
        env.set_auto_reset(false);
        env.set_skip_critic_obs(true);
        let spec = crate::policy_spec_for_env(&env, &resolved.runner_cfg)?;
        let meta = env.backend().robot_metadata();
        let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
        learner.load_policy(checkpoint)?;
        let hz = (1.0 / env.env_cfg().sim.control_dt).round().max(1.0) as u64;
        let task_id = env.env_cfg().task_id.clone();
        fs::create_dir_all(output)?;

        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                Error::Invalid("missing MotionCommand in motion-tracking record env".into())
            })?;
        mc.set_starts(starts)?;
        let mut obs = env.reset(None)?;
        let _ = env.drain_metrics();
        let mut hidden = init_hidden_opt(&learner, num_clips, &device)?;

        let mut actual: Vec<Vec<Vec<f32>>> = clip_frames
            .iter()
            .map(|&frames| Vec::with_capacity(frames.max(1)))
            .collect();
        let mut live: Vec<bool> = clips.iter().map(|c| c.frames > 1).collect();
        let mut steps = vec![0u32; num_clips];
        let mut terminated = vec![false; num_clips];
        let mut returns = vec![0.0_f64; num_clips];

        let expected_qpos_len = num_clips
            .checked_mul(nq)
            .ok_or_else(|| Error::Invalid("recording qpos buffer size overflow".into()))?;
        let initial_qpos = env
            .current_qpos()
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if initial_qpos.len() != expected_qpos_len {
            return Err(Error::Invalid(format!(
                "expected {expected_qpos_len} initial qpos entries for {num_clips} clips, got {}",
                initial_qpos.len()
            )));
        }
        for (poses, row) in actual.iter_mut().zip(initial_qpos.chunks_exact(nq)) {
            poses.push(row.to_vec());
        }

        let stride = nq
            .checked_add(3)
            .ok_or_else(|| Error::Invalid("recording step stride overflow".into()))?;
        let expected_packed_len = num_clips
            .checked_mul(stride)
            .ok_or_else(|| Error::Invalid("recording step buffer size overflow".into()))?;

        for _ in 0..horizon_usize {
            let action = eval_act_step(&learner, &obs, &mut hidden)?;
            let out = env.step(&action)?;
            if out.reward.dims() != [num_clips]
                || out.terminated.dims() != [num_clips]
                || out.truncated.dims() != [num_clips]
                || env.current_qpos().dims() != [num_clips, nq]
            {
                return Err(Error::Invalid(format!(
                    "batched ManagerBasedRlEnv step output shape mismatch for {num_clips} clips"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != expected_packed_len {
                return Err(Error::Invalid(format!(
                    "expected {expected_packed_len} packed step entries for {num_clips} clips, got {}",
                    packed.len()
                )));
            }
            for (i, row) in packed.chunks_exact(stride).enumerate() {
                let qpos_row = &row[..nq];
                let rew = row[nq];
                let term = row[nq + 1] > 0.5;
                let trunc = row[nq + 2] > 0.5;
                if (follow && actual[i].len() < clip_frames[i]) || live[i] {
                    actual[i].push(qpos_row.to_vec());
                }
                if live[i] {
                    steps[i] += 1;
                    returns[i] += f64::from(rew);
                    if term {
                        terminated[i] = true;
                        live[i] = false;
                    } else if trunc {
                        live[i] = false;
                    }
                }
            }
            obs = out.obs;
            if !follow && !live.iter().any(|&v| v) {
                break;
            }
        }

        let batch_metrics = env.drain_metrics();
        for (i, clip) in clips.iter().enumerate() {
            let clip_len = clip_frames[i];
            let reference_steps = clip.frames.saturating_sub(1);
            if follow {
                actual[i].truncate(clip_len);
            } else if actual[i].len() != usize::try_from(steps[i])? + 1 {
                return Err(Error::Invalid("missing recorded pose".into()));
            }
            let start = usize::try_from(clip.start)?;
            let ref_len = actual[i].len().min(clip_len);
            let reference = library
                .qpos
                .clone()
                .slice_dim(0, start..start + ref_len)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            let reference: Vec<&[f32]> = reference.chunks_exact(nq).collect();
            let actual_slices: Vec<&[f32]> = actual[i].iter().map(Vec::as_slice).collect();
            let alive_frac = f64::from(steps[i]) / f64::from(reference_steps.max(1));
            put_json(
                &output.join(format!("{}.json", clip.name)),
                &json!({
                    "hz": hz,
                    "task_id": task_id,
                    "robot_id": meta.robot_id,
                    "summary": {
                        "clip": clip.name,
                        "steps": steps[i],
                        "reference_steps": reference_steps,
                        "alive_frac": alive_frac,
                        "survived": !terminated[i],
                        "return": returns[i],
                    },
                    "metrics": &batch_metrics,
                    "reference": reference,
                    "actual": actual_slices,
                }),
            )?;
        }
        return Ok(());
    }

    robot.runner_overrides.apply(&mut resolved.runner_cfg);
    let (device, mut env) =
        crate::build_env_runtime(data, robot, resolved.env_cfg, 1, Mode::Eval, 1, custom)?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let spec = crate::policy_spec_for_env(&env, &resolved.runner_cfg)?;
    let meta = env.backend().robot_metadata();
    let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
    learner.load_policy(checkpoint)?;

    let hz = (1.0 / env.env_cfg().sim.control_dt).round().max(1.0) as u64;
    let task_id = env.env_cfg().task_id.clone();
    let nq = env.model().qpos();
    let frame_len = nq
        .checked_add(6)
        .ok_or_else(|| Error::Invalid("recording frame width overflow".into()))?;
    let step_len = nq
        .checked_add(8)
        .ok_or_else(|| Error::Invalid("recording step width overflow".into()))?;
    let zero_jump: Tensor<2> = Tensor::zeros([1, 3], &device);
    fs::create_dir_all(output)?;

    let grid = eval_command_grid(env.env_cfg());
    let has_vel = env
        .commands()
        .first_of_type::<UniformVelocityCommand>()
        .is_some();
    let has_jump = env.commands().first_of_type::<JumpCommand>().is_some();

    let mut sequences: Vec<RecordSeq> = Vec::new();
    for raw in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("showcase") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(env.env_cfg()) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            sequences.push(("showcase".into(), cmds, Some(13), triggers));
        } else if raw.eq_ignore_ascii_case("jump_showcase") {
            let (cmds, triggers) = jump_showcase_schedule();
            sequences.push(("jump_showcase".into(), cmds, None, triggers));
        } else if raw.eq_ignore_ascii_case("rough_jump_all") {
            let (cmds, triggers) = jump_showcase_schedule();
            sequences.extend(expand_rough_columns(&env.env_cfg().terrain, cmds, triggers));
        } else if raw.eq_ignore_ascii_case("rough_all") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(env.env_cfg()) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            sequences.extend(expand_rough_columns(&env.env_cfg().terrain, cmds, triggers));
        } else if let Some((_, cmd)) = grid.iter().find(|(n, _)| n.eq_ignore_ascii_case(raw)) {
            let total_horizon = env.env_cfg().sim.resolved_eval_horizon();
            let cmds = single_command_clip_schedule(*cmd, total_horizon);
            let triggers = vec![None; cmds.len()];
            sequences.push((raw.to_owned(), cmds, None, triggers));
        } else if raw.eq_ignore_ascii_case("nominal") && !has_vel {
            let total_horizon = env.env_cfg().sim.resolved_eval_horizon();
            let cmds = vec![[0.0, 0.0, 0.0]; total_horizon];
            let triggers = vec![None; cmds.len()];
            sequences.push((raw.to_owned(), cmds, None, triggers));
        } else {
            let available: Vec<&str> = ["showcase", "jump_showcase", "rough_all", "rough_jump_all"]
                .into_iter()
                .chain(grid.iter().map(|(n, _)| *n))
                .collect();
            return Err(Error::Invalid(format!(
                "unknown clip `{raw}`; expected one of {available:?}"
            )));
        }
    }
    if sequences.is_empty() {
        return Err(Error::Invalid("empty clip list".into()));
    }

    if let Some(terrain) = env.generated_terrain() {
        put_json(
            &output.join("terrain.json"),
            &json!({
                "nrow": terrain.nrow,
                "ncol": terrain.ncol,
                "size": terrain.size,
                "pos": terrain.pos,
                "spawns": terrain.spawns,
                "data": terrain.data,
            }),
        )?;
    }

    for (clip_name, cmds, tile_override, triggers) in sequences {
        let horizon = cmds.len();
        let mut obs = if has_vel {
            let init_cmd = Tensor::from_data(TensorData::new(cmds[0].to_vec(), [1, 3]), &device);
            env.reset_with_velocity_commands(init_cmd, tile_override)?
        } else {
            env.reset(None)?
        };
        let _ = env.drain_metrics();
        let mut prev_cmd = cmds[0];
        let mut hidden = init_hidden_opt(&learner, 1, &device)?;
        let mut actual_poses = Vec::with_capacity(horizon + 1);
        let mut recorded_cmds = Vec::with_capacity(horizon + 1);
        let mut recorded_vels = Vec::with_capacity(horizon + 1);
        let mut recorded_jumps = Vec::with_capacity(horizon + 1);

        let push_packed_frame = |packed: &[f32],
                                 cmd: [f32; 3],
                                 poses: &mut Vec<Vec<f32>>,
                                 cs: &mut Vec<[f32; 3]>,
                                 vs: &mut Vec<[f32; 3]>,
                                 js: &mut Vec<[f32; 3]>|
         -> Result<[f32; 3]> {
            if packed.len() < frame_len {
                return Err(Error::Invalid(format!(
                    "expected at least {frame_len} packed frame entries, got {}",
                    packed.len()
                )));
            }
            let vel = [packed[nq], packed[nq + 1], packed[nq + 2]];
            let jump = [packed[nq + 3], packed[nq + 4], packed[nq + 5]];
            poses.push(packed[..nq].to_vec());
            cs.push(cmd);
            vs.push(vel);
            js.push(jump);
            Ok(vel)
        };

        if env.current_qpos().dims() != [1, nq] {
            return Err(Error::Invalid(format!(
                "expected [1, {nq}] qpos for single-env recording, got {:?}",
                env.current_qpos().dims()
            )));
        }
        let (init_v_xy, init_wz) = base_velocity_2d(env.state());
        let init_jump = match env.commands().first_of_type::<JumpCommand>() {
            Some((_, jump)) => jump.jump_state().clone(),
            None => zero_jump.clone(),
        };
        let init_packed = Tensor::cat(
            vec![
                env.current_qpos().clone(),
                init_v_xy,
                init_wz.unsqueeze_dim::<2>(1),
                init_jump,
            ],
            1,
        )
        .try_into_data()?
        .try_into_vec::<f32>()?;
        if init_packed.len() != frame_len {
            return Err(Error::Invalid(format!(
                "expected {frame_len} initial packed frame entries, got {}",
                init_packed.len()
            )));
        }
        let _ = push_packed_frame(
            &init_packed,
            cmds[0],
            &mut actual_poses,
            &mut recorded_cmds,
            &mut recorded_vels,
            &mut recorded_jumps,
        )?;
        let mut fell = false;
        let mut steps_completed = 0usize;
        let mut reward_sum = 0.0f64;
        let mut lin_sq_sum = 0.0f64;
        let mut ang_sq_sum = 0.0f64;

        for (step, &cmd) in cmds.iter().enumerate() {
            let mut mutated = false;
            if has_vel && cmd != prev_cmd {
                env.set_velocity_commands(Tensor::from_data(
                    TensorData::new(cmd.to_vec(), [1, 3]),
                    &device,
                ))?;
                prev_cmd = cmd;
                mutated = true;
            }
            if has_jump && let Some(target_h) = triggers[step] {
                trigger_jump(&mut env, target_h)?;
                mutated = true;
            }
            if mutated {
                obs = env.refresh_current_obs(Key::seed(step as u64))?;
            }
            let action = eval_act_step(&learner, &obs, &mut hidden)?;
            let out = env.step(&action)?;
            if out.reward.dims() != [1]
                || out.terminated.dims() != [1]
                || env.current_qpos().dims() != [1, nq]
            {
                return Err(Error::Invalid(
                    "single-env ManagerBasedRlEnv step output shape mismatch".into(),
                ));
            }
            let (v_xy, wz) = base_velocity_2d(env.state());
            let jump_state = match env.commands().first_of_type::<JumpCommand>() {
                Some((_, jump)) => jump.jump_state().clone(),
                None => zero_jump.clone(),
            };
            let packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    v_xy,
                    wz.unsqueeze_dim::<2>(1),
                    jump_state,
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != step_len {
                return Err(Error::Invalid(format!(
                    "expected {step_len} packed step entries, got {}",
                    packed.len()
                )));
            }
            let v = push_packed_frame(
                &packed,
                cmd,
                &mut actual_poses,
                &mut recorded_cmds,
                &mut recorded_vels,
                &mut recorded_jumps,
            )?;
            let rew = packed[nq + 6];
            let did_fall = packed[nq + 7] > 0.5;
            steps_completed += 1;
            reward_sum += f64::from(rew);
            let dx = f64::from(v[0] - cmd[0]);
            let dy = f64::from(v[1] - cmd[1]);
            let dw = f64::from(v[2] - cmd[2]);
            lin_sq_sum += dx * dx + dy * dy;
            ang_sq_sum += dw * dw;
            obs = out.obs;
            if did_fall {
                fell = true;
                if !follow {
                    break;
                }
            }
        }
        let clip_metrics = env.drain_metrics();
        let denom = steps_completed.max(1) as f64;
        let mut payload = json!({
            "hz": hz,
            "task_id": task_id,
            "robot_id": meta.robot_id,
            "nominal_z": env.nominal_z(),
            "summary": {
                "steps": steps_completed,
                "fell": fell,
                "mean_step_reward": reward_sum / denom,
                "lin_vel_rmse": (lin_sq_sum / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum / denom).sqrt(),
            },
            "metrics": clip_metrics,
            "commands": recorded_cmds,
            "velocity": recorded_vels,
            "actual": actual_poses,
        });
        if has_jump {
            payload["jump_state"] = json!(recorded_jumps);
        }
        put_json(&output.join(format!("{clip_name}.json")), &payload)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{
        RunnerCfg, RunnerOverrides, ensure_plugins_registered, list_tasks, register_runner_cfg,
        resolve_task,
    };
    use surprise_engine::{Domain, PhysicsDr, State as Physics, StepResult};
    use surprise_lab::assets::{FootCapsule, Link, RobotSpec};
    use surprise_lab::envs::mdp as lab_mdp;
    use surprise_lab::envs::{
        ActionSpec, EnvCfgBuilder, EnvView, ObsGroupBuilder, ObsGroupSpec, ObsGroupsSpec,
        StepOutput, TerminationKind,
    };
    use surprise_lab::managers::{
        ActionManagerCfg, CustomObsEntry, CustomObsFn, CustomRewardEntry, CustomTerminationEntry,
        MetricKind, MetricTermCfg, MetricsManager, MetricsManagerCfg, StepMetricSample,
    };
    use surprise_lab::registry::{TASK_VELOCITY_SERIALLEG, list_env_tasks, register_env_task};
    use surprise_mimic::mdp::commands::FUNC_MOTION;
    use surprise_mimic::motion::MotionLibrary;
    use surprise_mimic::tracking_env_cfg::{
        TASK_BENI_STUNTS, TASK_HUMANOID_FLAT, beni_stunts, humanoid_mimic_flat,
        humanoid_mimic_grounded,
    };
    use surprise_po::PolicySpec;

    struct MockVecEnv {
        num_envs: usize,
        step_idx: usize,
        obs_spec: ObsGroupsSpec,
        action_spec: ActionSpec,
        metrics: MetricsManager,
        device: Device,
    }

    impl MockVecEnv {
        fn new(num_envs: usize) -> Result<Self> {
            let mut mcfg = MetricsManagerCfg::default();
            mcfg.upsert(MetricTermCfg {
                name: "velocity".into(),
                kind: MetricKind::VelocityTracking,
            });
            mcfg.upsert(MetricTermCfg {
                name: "energy".into(),
                kind: MetricKind::ActionEnergy,
            });
            Ok(Self {
                num_envs,
                step_idx: 0,
                obs_spec: ObsGroupsSpec {
                    groups: vec![ObsGroupSpec {
                        name: "policy".into(),
                        dim: 3,
                        history_len: 1,
                    }],
                },
                action_spec: ActionSpec { dim: 2 },
                metrics: MetricsManager::new(&mcfg)?,
                device: Device::flex(),
            })
        }

        fn make_obs(&self) -> ObsBatch {
            let mut obs = BTreeMap::new();
            obs.insert(
                "policy".into(),
                Tensor::ones([self.num_envs, 3], &self.device) * (self.step_idx as f64 + 1.0),
            );
            obs
        }
    }

    impl VecEnv for MockVecEnv {
        fn num_envs(&self) -> usize {
            self.num_envs
        }

        fn obs_spec(&self) -> &ObsGroupsSpec {
            &self.obs_spec
        }

        fn action_spec(&self) -> &ActionSpec {
            &self.action_spec
        }

        fn reset(&mut self, _env_mask: Option<&Tensor<1, Bool>>) -> surprise_lab::Result<ObsBatch> {
            self.step_idx = 0;
            Ok(self.make_obs())
        }

        fn step(&mut self, actions: &Tensor<2>) -> surprise_lab::Result<StepOutput> {
            self.step_idx += 1;
            let rewards = vec![1.0f32, 2.0, 3.0];
            let terminated = vec![self.step_idx == 2, false, false];
            let truncated = vec![false, self.step_idx == 3, false];

            let action_vals = actions.clone().try_into_data()?.try_into_vec::<f32>()?;
            let action_sq = action_vals
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / action_vals.len().max(1) as f64;

            self.metrics.record(&StepMetricSample {
                lin_vel_err: Some(0.2 * self.step_idx as f64),
                action_rate_sq: Some(action_sq),
                ..Default::default()
            });

            Ok(StepOutput {
                obs: self.make_obs(),
                pre_reset_obs: BTreeMap::new(),
                reward: Tensor::from_data(TensorData::new(rewards, [self.num_envs]), &self.device),
                terminated: Tensor::from_data(
                    TensorData::new(terminated, [self.num_envs]),
                    &self.device,
                ),
                truncated: Tensor::from_data(
                    TensorData::new(truncated, [self.num_envs]),
                    &self.device,
                ),
                metrics: BTreeMap::new(),
            })
        }

        fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
            self.metrics.drain()
        }
    }

    #[test]
    fn eval_episode_aggregates_rewards_terminations_and_metrics() -> Result<()> {
        let mut env = MockVecEnv::new(3)?;
        let collector = BpttRolloutCollector::new(4)?;
        let summary = collector.eval_episode(&mut env, |obs| {
            let policy_obs = required_obs(obs, "policy")?;
            let [n, _] = policy_obs.dims();
            Ok(Tensor::ones([n, 2], &policy_obs.device()) * 0.5)
        })?;

        assert_eq!(summary.num_envs, 3);
        assert_eq!(summary.steps_executed, 4);
        assert_eq!(summary.terminated_count, 1);
        assert_eq!(summary.truncated_count, 1);
        assert_eq!(summary.world_steps, vec![2, 3, 4]);
        assert_eq!(summary.world_terminated, vec![true, false, false]);
        assert_eq!(summary.world_returns, vec![2.0, 6.0, 12.0]);
        assert!((summary.survival_rate - (2.0 / 3.0)).abs() < 1e-12);
        assert!((summary.mean_episode_return - (20.0 / 3.0)).abs() < 1e-12);
        assert!((summary.mean_step_reward - (20.0 / 9.0)).abs() < 1e-12);
        assert!((summary.metrics.get("vel/lin_err").copied().unwrap_or(0.0) - 0.5).abs() < 1e-12);
        assert!(
            (summary
                .metrics
                .get("energy/action_rate_sq")
                .copied()
                .unwrap_or(0.0)
                - 0.25)
                .abs()
                < 1e-12
        );
        assert!(env.drain_metrics().is_empty());
        Ok(())
    }

    #[derive(Clone)]
    struct LinearTestTape {
        w_ctrl: Tensor<2>,
        a_qv: Tensor<2>,
        motor_scale: Option<Tensor<2>>,
    }

    #[derive(Clone, Copy)]
    struct LinearTestPhysics {
        dt: f32,
        vel_decay: f32,
    }

    impl Default for LinearTestPhysics {
        fn default() -> Self {
            Self {
                dt: 0.02,
                vel_decay: 0.95,
            }
        }
    }

    impl LinearTestPhysics {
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
            let nj = nv.saturating_sub(6).min(nq.saturating_sub(7));
            for j in 0..nj {
                a[(6 + j) * nq + 7 + j] = dt;
            }
            (
                Tensor::from_data(TensorData::new(w, [nu, nv]), device),
                Tensor::from_data(TensorData::new(a, [nv, nq]), device),
            )
        }
    }

    impl PhysicsBackend for LinearTestPhysics {
        type Tape = LinearTestTape;

        fn forward_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> surprise_lab::Result<StepResult> {
            let (res, _) = self.step_with_dr(state, ctrl, domain, dr)?;
            Ok(res)
        }

        fn step_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            _domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> surprise_lab::Result<(StepResult, Self::Tape)> {
            let [n, nq] = state.qpos.dims();
            let [_, nv] = state.qvel.dims();
            let [_, nu] = ctrl.dims();
            let device = ctrl.device();
            let (w_ctrl, a_qv) = Self::build_mats(nq, nv, nu, self.dt, &device);
            let motor_scale = dr.map(|d| d.params.clone().narrow(1, 3, 1));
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
                    contact_forces: Tensor::zeros([n, 11], &device),
                },
                LinearTestTape {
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
        ) -> surprise_lab::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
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

    fn synthetic_serialleg_model() -> Result<Model> {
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
                offset: [0.0, 0.0, -0.1],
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
        let mut velocity_joints = vec![false; 10];
        velocity_joints[2] = true;
        velocity_joints[7] = true;
        let spec = RobotSpec {
            id: "test_serialleg".into(),
            name: "Test SerialLeg".into(),
            joints: 10,
            qpos: 17,
            qvel: 16,
            links,
            feet: vec![
                FootCapsule {
                    body: 3,
                    points: [[0.0; 3]; 2],
                    radius: 0.05,
                },
                FootCapsule {
                    body: 8,
                    points: [[0.0; 3]; 2],
                    radius: 0.05,
                },
            ],
            tracked: vec![0],
            tracked_bodies: vec!["base_link".into()],
            joint_names: (1..=10).map(|i| format!("j_{i}")).collect(),
            joint_limits: vec![[-2.0, 2.0]; 10],
            torso: 0,
            default_pose,
            velocity_joints,
            action_scales: Some(vec![
                0.25, 0.25, 15.0, 0.25, 0.25, 0.25, 0.25, 15.0, 0.25, 0.25,
            ]),
            position_step_delta: None,
            velocity_step_delta: None,
            clearance_boxes: Vec::new(),
            actuated_joint_indices: vec![0, 2, 3, 5, 7, 8],
            actuator_slots: vec![0, 1, 2, 3, 4, 5],
            num_actuators: 8,
            init_root_z: Some(0.22),
            has_closed_chain: true,
        };
        Ok(Model::from_spec(&spec)?)
    }

    #[test]
    fn bptt_collector_rma_locomotion_end_to_end_update() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let mut env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            model,
            ManagerBasedRlEnvCfg::locomotion_serialleg_rma(),
            4,
            Mode::Train,
            7,
            &device,
        )?;

        let spec = crate::policy_spec_for_env(&env, &RunnerCfg::locomotion_serialleg_rma())?;
        assert!(spec.obs_norm);
        assert_eq!(spec.history_dim, 5 * 29);
        assert_eq!(spec.actor_hidden, [512, 256, 128]);
        assert_eq!(spec.critic_hidden, [512, 256, 128]);

        let mut learner = Learner::with_spec(42, spec, &device)?;
        let collector = BpttRolloutCollector::new(4)?;
        let mut obs = env.current_obs();
        let mut hidden = init_hidden_opt(&learner, 4, &device)?;
        env.prepare_reset_pool(Key::seed(99))?;
        let rollout =
            collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(100))?;
        assert!(rollout.loss.is_finite());

        let RolloutBatch::FeedForward(batch) = rollout.batch else {
            return Err(Error::Invalid("expected FeedForward batch".into()));
        };
        let update = learner.update_feedforward(&batch, &env.action_scale(), 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert!(learner.obs_normalization_enabled());
        for metric_key in [
            "reward/feet_air_time",
            "reward/torque_l2",
            "reward/action_l2",
            "reward/joint_acc_l2",
        ] {
            assert!(
                rollout.metrics.contains_key(metric_key),
                "missing metric `{metric_key}` in rollout.metrics: {:?}",
                rollout.metrics.keys().collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn bptt_collector_manager_based_standup_and_recurrent_update() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let cfg = ManagerBasedRlEnvCfg::standup_serialleg();
        assert!(cfg.commands.has_func(lab_mdp::commands::FUNC_NULL));
        let mut env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            model,
            cfg,
            4,
            Mode::Train,
            11,
            &device,
        )?;

        let policy_dim = env
            .obs()
            .group("policy")
            .ok_or_else(|| Error::Invalid("missing policy group".into()))?
            .total_dim;
        let critic_dim = env
            .obs()
            .group("critic")
            .ok_or_else(|| Error::Invalid("missing critic group".into()))?
            .total_dim;
        let spec = PolicySpec::recurrent(policy_dim, critic_dim, env.action_spec().dim, 32)
            .with_actor_hidden([64, 32, 0])
            .with_obs_norm(true);
        let mut learner = Learner::with_spec(42, spec, &device)?;
        let mut obs = env.current_obs();
        let mut hidden = init_hidden_opt(&learner, 4, &device)?;

        let collector = BpttRolloutCollector::new(4)?;
        let rollout =
            collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(200))?;
        assert!(rollout.loss.is_finite());

        let RolloutBatch::Recurrent(batch) = rollout.batch else {
            return Err(Error::Invalid("expected Recurrent batch".into()));
        };
        let update = learner.update_recurrent(&batch, &env.action_scale(), 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert_eq!(
            env.obs_spec()
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy spec".into()))?
                .dim,
            policy_dim
        );
        Ok(())
    }

    #[test]
    fn task_registry_lists_all_builtin_tasks_with_runner_cfgs() {
        let tasks = list_tasks();
        assert!(
            tasks.len() >= 13,
            "expected at least 13 tasks (9 lab + 4 mimic), got {}",
            tasks.len()
        );
        let builtins = list_env_tasks();
        for entry in builtins {
            assert!(
                tasks.iter().any(|t| t.id == entry.id),
                "missing builtin task `{}` from crate::registry::list_tasks()",
                entry.id
            );
            let resolved = resolve_task(Some(entry.id), entry.default_robot, false, false, None)
                .unwrap_or_else(|e| panic!("failed to resolve builtin task `{}`: {e}", entry.id));
            assert_eq!(resolved.task_id, entry.id);
        }

        // Verify default task resolution preserves backwards-compatible robot defaults.
        assert_eq!(
            resolve_task(None, "g1", false, false, None)
                .expect("default g1")
                .task_id,
            TASK_HUMANOID_FLAT
        );
        assert_eq!(
            resolve_task(None, "beni", false, false, None)
                .expect("default beni")
                .task_id,
            TASK_BENI_STUNTS
        );
        assert_eq!(
            resolve_task(None, "serialleg", false, false, None)
                .expect("default serialleg")
                .task_id,
            TASK_VELOCITY_SERIALLEG
        );

        let standup = tasks
            .iter()
            .find(|t| t.id == "Surprise-StandUp-SerialLeg-v0")
            .expect("missing Surprise-StandUp-SerialLeg-v0");
        assert!(
            standup
                .commands
                .iter()
                .any(|c| c == lab_mdp::commands::FUNC_NULL)
        );
        assert!(standup.runner.obs_normalization);

        let rma = tasks
            .iter()
            .find(|t| t.id == "Surprise-Locomotion-SerialLeg-Rma-v0")
            .expect("missing Surprise-Locomotion-SerialLeg-Rma-v0");
        assert!(
            rma.commands
                .iter()
                .any(|c| c == lab_mdp::commands::FUNC_VELOCITY_2D)
        );
        assert!(rma.runner.obs_normalization);

        let grounded = tasks
            .iter()
            .find(|t| t.id == "Surprise-Mimic-Humanoid-Grounded-v0")
            .expect("missing Surprise-Mimic-Humanoid-Grounded-v0");
        assert!(grounded.commands.iter().any(|c| c == FUNC_MOTION));
        for reward_name in ["pelvis_ori", "foot_pos", "foot_ori", "foot_landing_impact"] {
            assert!(
                grounded.extra_rewards.iter().any(|r| r == reward_name),
                "missing `{reward_name}` in grounded extra_rewards: {:?}",
                grounded.extra_rewards
            );
        }
    }

    #[test]
    fn motion_tracking_gmax_scales_with_positive_reward_weights() {
        ensure_plugins_registered();
        let discount_sum = (1.0 - GAMMA.powi(500)) / (1.0 - GAMMA);

        let flat_gmax = motion_tracking_gmax(&humanoid_mimic_flat());
        let expected_flat = 0.1 * discount_sum;
        assert!(
            (flat_gmax - expected_flat).abs() < 1e-12,
            "flat gmax={flat_gmax} expected={expected_flat}"
        );

        let grounded_gmax = motion_tracking_gmax(&humanoid_mimic_grounded());
        let expected_grounded = 0.134 * discount_sum;
        assert!(
            (grounded_gmax - expected_grounded).abs() < 1e-12,
            "grounded gmax={grounded_gmax} expected={expected_grounded}"
        );

        let beni_gmax = motion_tracking_gmax(&beni_stunts());
        let expected_beni = 0.16 * discount_sum;
        assert!(
            (beni_gmax - expected_beni).abs() < 1e-12,
            "beni gmax={beni_gmax} expected={expected_beni}"
        );
    }

    #[test]
    fn dynamic_registration_and_runner_overrides_work_end_to_end() -> Result<()> {
        let custom_id = "Surprise-Custom-DynamicBalance-v0";
        let fallback_id = "Surprise-Custom-DefaultRunner-v0";
        fn build_custom(
            id: &'static str,
            play: bool,
        ) -> surprise_lab::Result<ManagerBasedRlEnvCfg> {
            let cfg = EnvCfgBuilder::new(id)
                .command(lab_mdp::commands::null("null"))
                .obs_corruption(true)
                .obs_group(
                    ObsGroupBuilder::new("policy")
                        .history_len(1)
                        .corruption(true)
                        .noisy_term(lab_mdp::observations::projected_gravity("gravity"), 0.02)
                        .build(),
                )
                .obs_group(
                    ObsGroupBuilder::new("critic")
                        .history_len(1)
                        .corruption(false)
                        .term(lab_mdp::observations::projected_gravity("gravity"))
                        .build(),
                )
                .reward(lab_mdp::rewards::alive_bonus("alive", 1.0))
                .termination(lab_mdp::terminations::non_finite_state("non_finite"))
                .build()?;
            Ok(if play { cfg.into_play() } else { cfg })
        }

        register_env_task(
            custom_id,
            "Dynamic balance task with registered recurrent runner",
            "serialleg",
            move |play| build_custom(custom_id, play),
        )?;
        let mut custom_runner = RunnerCfg::manager_based();
        custom_runner.worlds = 64;
        custom_runner.horizon = 16;
        custom_runner.recurrent_hidden = Some(48);
        register_runner_cfg(custom_id, custom_runner.clone());

        let listed = list_tasks();
        let entry = listed
            .iter()
            .find(|t| t.id == custom_id)
            .expect("dynamically registered task must appear in list_tasks()");
        assert_eq!(
            entry.commands,
            vec![lab_mdp::commands::FUNC_NULL.to_owned()]
        );
        assert_eq!(entry.runner.worlds, 64);
        assert_eq!(entry.runner.recurrent_hidden, Some(48));

        let mut resolved = resolve_task(Some(custom_id), "serialleg", false, false, None)?;
        assert_eq!(resolved.task_id, custom_id);
        assert_eq!(resolved.runner_cfg, custom_runner);

        let overrides = RunnerOverrides {
            recurrent_hidden: Some(96),
            obs_normalization: Some(true),
            actor_hidden: Some([128, 64, 0]),
            critic_hidden: Some([256, 128, 0]),
        };
        overrides.apply(&mut resolved.runner_cfg);
        assert_eq!(resolved.runner_cfg.recurrent_hidden, Some(96));
        assert!(resolved.runner_cfg.obs_normalization);
        assert_eq!(resolved.runner_cfg.actor_hidden, Some([128, 64, 0]));
        assert_eq!(resolved.runner_cfg.critic_hidden, Some([256, 128, 0]));
        let rec_spec = resolved.runner_cfg.policy_spec(12, 16, 6);
        assert_eq!(rec_spec.arch(), PolicyArch::Recurrent);
        assert_eq!(rec_spec.recurrent_hidden, 96);
        assert!(rec_spec.obs_norm);

        let disable_rec = RunnerOverrides {
            recurrent_hidden: Some(0),
            obs_normalization: Some(false),
            actor_hidden: None,
            critic_hidden: None,
        };
        disable_rec.apply(&mut resolved.runner_cfg);
        assert_eq!(resolved.runner_cfg.recurrent_hidden, None);
        assert!(!resolved.runner_cfg.obs_normalization);
        let ff_spec = resolved.runner_cfg.policy_spec(12, 16, 6);
        assert_eq!(ff_spec.arch(), PolicyArch::FeedForward);
        assert!(!ff_spec.obs_norm);

        register_env_task(
            fallback_id,
            "Dynamic task without explicit runner registration",
            "serialleg",
            move |play| build_custom(fallback_id, play),
        )?;
        let fallback_resolved = resolve_task(Some(fallback_id), "serialleg", false, false, None)?;
        assert_eq!(fallback_resolved.runner_cfg, RunnerCfg::manager_based());
        Ok(())
    }

    #[test]
    fn custom_terms_with_recurrent_gru_and_obs_norm_update_end_to_end() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let cfg = ManagerBasedRlEnvCfg::standup_serialleg();
        let base_env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            model.clone(),
            cfg.clone(),
            4,
            Mode::Train,
            17,
            &device,
        )?;
        let base_policy_grp = base_env
            .obs()
            .group("policy")
            .ok_or_else(|| Error::Invalid("missing policy group".into()))?;
        let base_policy_dim = base_policy_grp.total_dim;
        let base_policy_history_len = base_policy_grp.history_len;
        let base_critic_dim = base_env
            .obs()
            .group("critic")
            .ok_or_else(|| Error::Invalid("missing critic group".into()))?
            .total_dim;

        let root_z_obs: CustomObsFn =
            Arc::new(|view: &EnvView<'_>| Ok(view.next.qpos.clone().narrow(1, 2, 1)));
        let custom = CustomTerms {
            obs: vec![
                CustomObsEntry {
                    name: "root_z_feature".into(),
                    group: "policy".into(),
                    dim: 1,
                    func: root_z_obs.clone(),
                },
                CustomObsEntry {
                    name: "root_z_feature".into(),
                    group: "critic".into(),
                    dim: 1,
                    func: root_z_obs,
                },
            ],
            rewards: vec![CustomRewardEntry {
                name: "upright_bonus".into(),
                weight: 0.5,
                scale_by_dt: true,
                func: Arc::new(|view: &EnvView<'_>| {
                    Ok(view.next.qpos.clone().narrow(1, 2, 1).squeeze_dim::<1>(1))
                }),
            }],
            terminations: vec![CustomTerminationEntry {
                name: "height_floor".into(),
                kind: TerminationKind::Failure,
                func: Arc::new(|view: &EnvView<'_>| {
                    Ok(view
                        .next
                        .qpos
                        .clone()
                        .narrow(1, 2, 1)
                        .squeeze_dim::<1>(1)
                        .lower_elem(-10.0))
                }),
            }],
            events: Vec::new(),
        };

        let mut env = ManagerBasedRlEnv::with_options(
            LinearTestPhysics::default(),
            model,
            cfg,
            4,
            Mode::Train,
            17,
            &device,
            EnvBuildOptions {
                custom,
                ..EnvBuildOptions::default()
            },
        )?;

        let policy_dim = env
            .obs()
            .group("policy")
            .ok_or_else(|| Error::Invalid("missing policy group".into()))?
            .total_dim;
        let critic_dim = env
            .obs()
            .group("critic")
            .ok_or_else(|| Error::Invalid("missing critic group".into()))?
            .total_dim;
        assert_eq!(policy_dim, base_policy_dim + base_policy_history_len);
        assert_eq!(critic_dim, base_critic_dim + 1);

        let mut runner_cfg = RunnerCfg::manager_based();
        RunnerOverrides {
            recurrent_hidden: Some(32),
            obs_normalization: Some(true),
            actor_hidden: Some([64, 32, 0]),
            critic_hidden: Some([64, 32, 0]),
        }
        .apply(&mut runner_cfg);
        let spec = crate::policy_spec_for_env(&env, &runner_cfg)?;
        assert_eq!(spec.arch(), PolicyArch::Recurrent);
        assert!(spec.obs_norm);

        let mut learner = Learner::with_spec(42, spec, &device)?;
        let mut obs = env.current_obs();
        let mut hidden = init_hidden_opt(&learner, 4, &device)?;
        let collector = BpttRolloutCollector::new(4)?;
        let rollout =
            collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(300))?;
        assert!(rollout.loss.is_finite());
        assert!(
            rollout.metrics.contains_key("reward/upright_bonus"),
            "missing custom reward metric in {:?}",
            rollout.metrics.keys().collect::<Vec<_>>()
        );

        let RolloutBatch::Recurrent(batch) = rollout.batch else {
            return Err(Error::Invalid("expected Recurrent batch".into()));
        };
        let update = learner.update_recurrent(&batch, &env.action_scale(), 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert!(learner.obs_normalization_enabled());
        Ok(())
    }

    #[test]
    fn legacy_nabla_standup_alias_resolves_to_canonical_surprise_task() -> Result<()> {
        let resolved = resolve_task(
            Some("Nabla-StandUp-SerialLeg-v0"),
            "serialleg",
            false,
            false,
            None,
        )?;
        assert_eq!(resolved.task_id, "Surprise-StandUp-SerialLeg-v0");
        assert_eq!(resolved.default_robot, "serialleg");
        assert_eq!(resolved.env_cfg.task_id, "Surprise-StandUp-SerialLeg-v0");
        assert!(
            resolved
                .env_cfg
                .commands
                .has_func(lab_mdp::commands::FUNC_NULL)
        );
        assert!(resolved.runner_cfg.obs_normalization);
        assert_eq!(resolved.runner_cfg.actor_hidden, Some([256, 128, 64]));

        // Registering a runner override under a legacy Nabla-* alias must resolve cleanly
        // when queried by canonical Surprise-* ID.
        let alias_id = "Surprise-LegacyAliasRunnerTest-v0";
        register_env_task(
            alias_id,
            "Legacy alias runner normalization test",
            "serialleg",
            |play| {
                let mut cfg = ManagerBasedRlEnvCfg::standup_serialleg();
                cfg.task_id = alias_id.into();
                Ok(if play { cfg.into_play() } else { cfg })
            },
        )?;
        let mut custom_runner = RunnerCfg::manager_based();
        custom_runner.recurrent_hidden = Some(48);
        register_runner_cfg("Nabla-LegacyAliasRunnerTest-v0", custom_runner);
        let resolved_alias = resolve_task(Some(alias_id), "g1", false, false, None)?;
        assert_eq!(resolved_alias.default_robot, "serialleg");
        assert_eq!(resolved_alias.runner_cfg.recurrent_hidden, Some(48));
        Ok(())
    }

    #[test]
    fn custom_reordered_action_manager_builds_matching_layout_and_updates() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let cfg = EnvCfgBuilder::from_cfg(ManagerBasedRlEnvCfg::locomotion_serialleg_rma())
            .actions(ActionManagerCfg::wheel_legged())
            .build()?;
        let mut env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            model,
            cfg,
            4,
            Mode::Train,
            19,
            &device,
        )?;

        assert_eq!(env.action_spec().dim, 6);
        let action_layout = crate::action_layout_for_env(&env)?;
        assert_eq!(action_layout.joints(), 6);
        let groups = action_layout.groups();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].kind(), ActionKind::Position);
        assert_eq!(groups[0].indices(), &[0, 1, 2, 3]);
        assert_eq!(groups[1].kind(), ActionKind::Velocity);
        assert_eq!(groups[1].indices(), &[4, 5]);

        let spec = crate::policy_spec_for_env(&env, &RunnerCfg::locomotion_serialleg_rma())?;
        let mut learner = Learner::with_spec(42, spec, &device)?;
        learner.set_action_layout(action_layout)?;

        let collector = BpttRolloutCollector::new(4)?;
        let mut obs = env.current_obs();
        let mut hidden = init_hidden_opt(&learner, 4, &device)?;
        env.prepare_reset_pool(Key::seed(77))?;
        let rollout =
            collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(78))?;
        assert!(rollout.loss.is_finite());

        let RolloutBatch::FeedForward(batch) = rollout.batch else {
            return Err(Error::Invalid("expected FeedForward batch".into()));
        };
        let update = learner.update_feedforward(&batch, &env.action_scale(), 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        Ok(())
    }

    #[test]
    fn curriculum_state_sidecar_round_trip_restores_levels_and_scales() -> Result<()> {
        assert_eq!(
            curriculum_sidecar_path(Path::new("/tmp/model_200")),
            PathBuf::from("/tmp/model_200.curriculum.json")
        );

        let device = Device::flex();
        let cfg = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        let mut env1 = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            synthetic_serialleg_model()?,
            cfg.clone(),
            4,
            Mode::Train,
            7,
            &device,
        )?;

        let init_dr = env1.curriculum().dr_scale();
        env1.curriculum_mut().reset_world_levels(vec![0, 1, 2, 3])?;
        let metrics = BTreeMap::from([("vel/lin_err".into(), 0.12)]);
        let snap = env1.update_curriculum(200, &metrics);
        let expected_dr = env1.curriculum().dr_scale();
        assert!((f64::from(expected_dr) - snap.dr_scale).abs() < 1e-6);
        assert!(expected_dr > init_dr);

        let saved = env1
            .curriculum_state()
            .ok_or_else(|| Error::Invalid("expected curriculum state from env1".into()))?;
        let dir = tempfile::tempdir()?;
        let ckpt_path = dir.path().join("model_200.bpk");
        let sidecar = curriculum_sidecar_path(&ckpt_path);
        assert_eq!(
            sidecar.file_name().and_then(|n| n.to_str()),
            Some("model_200.curriculum.json")
        );

        put_json(&sidecar, &saved)?;
        let direct_round_trip: CurriculumState =
            serde_json::from_str(&fs::read_to_string(&sidecar)?)?;
        assert_eq!(direct_round_trip, saved);

        let mut json_val = serde_json::to_value(&saved)?;
        json_val["command_vel_scale"] = json!(0.65);
        put_json(&sidecar, &json_val)?;
        let loaded: CurriculumState = serde_json::from_str(&fs::read_to_string(&sidecar)?)?;

        let mut env2 = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            synthetic_serialleg_model()?,
            cfg,
            4,
            Mode::Train,
            99,
            &device,
        )?;
        assert_eq!(env2.curriculum().terrain_levels(), &[0, 0, 0, 0]);
        assert_eq!(env2.curriculum().last_update(), 0);
        assert_eq!(env2.curriculum().dr_scale(), init_dr);

        env2.load_curriculum_state(&loaded)?;
        let restored = env2
            .curriculum_state()
            .ok_or_else(|| Error::Invalid("expected curriculum state from env2".into()))?;
        assert_eq!(restored, loaded);
        assert_eq!(restored.terrain_levels, vec![0, 1, 2, 3]);
        assert_eq!(restored.command_vel_scale, loaded.command_vel_scale);
        assert_eq!(restored.dr_scale, loaded.dr_scale);
        assert_eq!(restored.last_update, 200);
        assert_eq!(env2.curriculum().terrain_levels(), &[0, 1, 2, 3]);
        assert!((env2.curriculum().command_vel_scale() - 0.65).abs() < 1e-6);
        assert!((env2.curriculum().dr_scale() - expected_dr).abs() < 1e-6);
        assert_eq!(env2.curriculum().last_update(), 200);
        Ok(())
    }

    #[test]
    fn standup_eval_reset_preserves_perturbed_pose() -> Result<()> {
        let device = Device::flex();
        let cfg = ManagerBasedRlEnvCfg::standup_serialleg().into_play();
        let mut env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            synthetic_serialleg_model()?,
            cfg,
            8,
            Mode::Eval,
            13,
            &device,
        )?;
        let nominal_z = env.nominal_z() as f32;

        let assert_perturbed =
            |env_ref: &ManagerBasedRlEnv<LinearTestPhysics>, phase: &str| -> Result<()> {
                let qpos = env_ref
                    .state()
                    .qpos
                    .clone()
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                let nq = env_ref.model().qpos();
                let mut any_pos_perturbed = false;
                let mut any_ori_perturbed = false;
                for w in 0..8 {
                    let row = &qpos[w * nq..(w + 1) * nq];
                    let pos_err = row[0].abs() + row[1].abs() + (row[2] - nominal_z).abs();
                    if pos_err > 1e-4 {
                        any_pos_perturbed = true;
                    }
                    if (1.0 - row[3].abs()) > 1e-4 {
                        any_ori_perturbed = true;
                    }
                }
                assert!(
                    any_pos_perturbed,
                    "{phase}: standup eval reset must preserve root position perturbation"
                );
                assert!(
                    any_ori_perturbed,
                    "{phase}: standup eval reset must preserve root orientation perturbation"
                );
                Ok(())
            };

        assert_perturbed(&env, "initial eval state")?;
        let _ = env.reset(None)?;
        assert_perturbed(&env, "post-reset eval state")?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn build_env_runtime_applies_into_play() -> Result<()> {
        let train_cfg = ManagerBasedRlEnvCfg::velocity_flat();
        assert!(train_cfg.observations.enable_corruption);
        assert!(!train_cfg.events.interval_pushes().is_empty());

        let (_device, env) = crate::build_env_runtime(
            None,
            RobotConfig::default(),
            train_cfg,
            2,
            Mode::Eval,
            1,
            CustomTerms::default(),
        )?;
        assert!(!env.env_cfg().observations.enable_corruption);
        assert!(
            env.env_cfg()
                .observations
                .groups
                .iter()
                .all(|group| !group.enable_corruption)
        );
        assert!(env.env_cfg().events.interval_pushes().is_empty());
        assert!(env.events().interval_pushes().is_empty());
        Ok(())
    }

    #[test]
    fn standup_eval_runs_multi_world_grid_and_respects_eval_horizon() -> Result<()> {
        let device = Device::flex();
        let mut cfg = ManagerBasedRlEnvCfg::standup_serialleg().into_play();
        cfg.sim.eval_horizon = Some(120);

        let grid = eval_command_grid(&cfg);
        assert!(
            grid.len() > 1,
            "StandUp eval grid must run across multiple worlds, got {}",
            grid.len()
        );
        assert_eq!(grid.len(), 8);
        assert_eq!(grid[0].0, "nominal_0");
        assert_eq!(grid[7].0, "nominal_7");
        assert!(grid.iter().all(|(_, cmd)| *cmd == [0.0, 0.0, 0.0]));

        let showcase = showcase_schedule(&cfg);
        assert_eq!(showcase, vec![("nominal", 120, [0.0, 0.0, 0.0])]);

        let clip_120 = single_command_clip_schedule([0.5, 0.0, 0.0], 120);
        assert_eq!(clip_120.len(), 120);
        assert_eq!(
            clip_120.iter().filter(|&&c| c == [0.5, 0.0, 0.0]).count(),
            72
        );
        assert_eq!(
            clip_120.iter().filter(|&&c| c == [0.0, 0.0, 0.0]).count(),
            48
        );
        assert_eq!(single_command_clip_schedule([0.5, 0.0, 0.0], 1).len(), 1);

        let n = grid.len();
        let mut env = ManagerBasedRlEnv::new(
            LinearTestPhysics::default(),
            synthetic_serialleg_model()?,
            cfg,
            n,
            Mode::Eval,
            1,
            &device,
        )?
        .with_auto_reset(false);
        let _ = env.reset(None)?;
        assert_eq!(env.num_envs(), n);

        let qpos = env
            .state()
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let nq = env.model().qpos();
        let mut distinct_z = false;
        let first_z = qpos[2];
        for w in 1..n {
            if (qpos[w * nq + 2] - first_z).abs() > 1e-4 {
                distinct_z = true;
                break;
            }
        }
        assert!(
            distinct_z,
            "multi-world StandUp eval reset must sample distinct perturbed initial poses across worlds"
        );
        Ok(())
    }

    fn synthetic_g1_clip_poses(model: &Model, n_frames: usize) -> Vec<Vec<f64>> {
        let mut clip_poses = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            let mut q = vec![0.0_f64; model.qpos()];
            q[0] = i as f64 / 200.0;
            q[2] = 0.8;
            q[3] = 1.0;
            for j in 0..model.joints() {
                q[j + 7] = model.offset[j] + 0.03 * (i as f64 * 0.1 + j as f64).sin();
            }
            clip_poses.push(q);
        }
        clip_poses
    }

    #[test]
    fn bptt_collector_motion_tracking_dual_stream_with_metrics_manager_end_to_end() -> Result<()> {
        ensure_plugins_registered();
        let device = Device::flex();
        let model = Model::new()?;
        let poses = synthetic_g1_clip_poses(&model, 24);
        let library = Arc::new(MotionLibrary::from_poses(
            &[("test_clip", poses)],
            &model,
            &device,
        )?);
        let cfg = humanoid_mimic_grounded();
        assert!(is_motion_tracking_cfg(&cfg));

        let starts = [0u32, 2, 4, 6];
        let options = build_mimic_env_options(library.clone(), &model, &device, None, None)?;
        let mut env = ManagerBasedRlEnv::with_options(
            LinearTestPhysics::default(),
            model.clone(),
            cfg,
            starts.len(),
            Mode::Train,
            17,
            &device,
            options,
        )?;
        env.commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .set_starts(starts.to_vec())?;
        let _ = env.reset(None)?;
        env.commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .prepare_reset_frames(&[1, 3, 5, 7])?;
        env.prepare_reset_pool(Key::seed(31))?;
        env.randomize_episode_lengths(Key::seed(29))?;

        let spec = crate::policy_spec_for_env(&env, &RunnerCfg::humanoid_default())?;
        assert_eq!(spec.arch(), PolicyArch::MimicDualStream);
        let action_layout = crate::action_layout_for_env(&env)?;
        let scale = env.action_scale();

        let mut learner =
            Learner::with_spec(42, spec, &device)?.with_action_layout(action_layout)?;
        let collector = BpttRolloutCollector::new(4)?;
        let mut obs = env.current_obs();
        let mut hidden = init_hidden_opt(&learner, starts.len(), &device)?;
        assert!(hidden.is_none());

        let rollout =
            collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(101))?;
        assert!(rollout.loss.is_finite());
        let drained_frames = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .drain_window_frames();
        assert_eq!(drained_frames.len(), starts.len() * collector.horizon());

        let expected_metrics = [
            "reward/body_pos",
            "reward/pelvis_ori",
            "reward/foot_pos",
            "reward/foot_ori",
            "reward/foot_landing_impact",
            "tracking/joint_abs_err",
        ];
        for metric_key in expected_metrics {
            let val = rollout.metrics.get(metric_key).copied().ok_or_else(|| {
                Error::Invalid(format!(
                    "missing `{metric_key}` in rollout.metrics: {:?}",
                    rollout.metrics.keys().collect::<Vec<_>>()
                ))
            })?;
            assert!(val.is_finite(), "non-finite metric `{metric_key}`: {val}");
        }

        let RolloutBatch::DualStream(batch) = rollout.batch else {
            return Err(Error::Invalid("expected DualStream rollout batch".into()));
        };
        let update = learner.update_with_regression_rows(&batch, &scale, 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);

        let eval_cfg = humanoid_mimic_grounded().into_play();
        let eval_options = build_mimic_env_options(library, &model, &device, None, None)?;
        let mut eval_env = ManagerBasedRlEnv::with_options(
            LinearTestPhysics::default(),
            model,
            eval_cfg,
            2,
            Mode::Eval,
            1,
            &device,
            eval_options,
        )?
        .with_auto_reset(false);
        eval_env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .set_starts(vec![0u32, 4])?;
        let eval_collector = BpttRolloutCollector::new(4)?;
        let eval_summary = eval_collector.eval_episode(&mut eval_env, |obs| {
            Ok(learner.eval_act(required_obs(obs, "history")?, required_obs(obs, "goal")?)?)
        })?;
        assert_eq!(eval_summary.num_envs, 2);
        assert_eq!(eval_summary.world_steps.len(), 2);
        assert_eq!(eval_summary.world_terminated.len(), 2);
        assert_eq!(eval_summary.world_returns.len(), 2);
        assert!(eval_summary.mean_episode_return.is_finite());
        assert!(eval_summary.mean_step_reward.is_finite());
        for metric_key in expected_metrics {
            assert!(
                eval_summary.metrics.contains_key(metric_key),
                "missing `{metric_key}` in eval_summary.metrics: {:?}",
                eval_summary.metrics.keys().collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "Apple Metal G1 mimic BPTT throughput benchmark; run with --release -- --ignored --nocapture"]
    fn bench_metal_g1_mimic_bptt_throughput() -> Result<()> {
        ensure_plugins_registered();
        let device = surprise_engine::ForestEngine::default_device()?;
        let env_cfg = humanoid_mimic_grounded();
        let engine_model: surprise_model::EngineModel = serde_json::from_str(include_str!(
            "../../surprise-layout/tests/fixtures/g1_model.json"
        ))
        .map_err(|e| Error::Invalid(e.to_string()))?;
        let layout = surprise_layout::Layout::from_model(&engine_model, "torso_link")
            .map_err(|e| Error::Invalid(e.to_string()))?;
        let forest = Arc::new(surprise_engine::ForestEngine::from_model(
            &device,
            &engine_model,
            &layout,
        )?);
        let engine = SimEngine::new(forest.clone());
        let model = Model::new()?;
        let mut poses = Vec::with_capacity(200);
        for step in 0..200 {
            let mut q = vec![0.0; model.qpos()];
            q[0] = step as f64 * 0.01;
            q[2] = 0.78;
            q[3] = 1.0;
            poses.push(q);
        }
        let lib = Arc::new(MotionLibrary::from_poses(
            &[("bench_clip", poses)],
            &model,
            &device,
        )?);
        let options = build_mimic_env_options(lib, &model, &device, None, Some(forest))?;

        let worlds = 512usize;
        let horizon = 32usize;
        let starts: Vec<u32> = (0..worlds).map(|i| (i % 100) as u32).collect();
        let mut env = ManagerBasedRlEnv::with_options(
            engine,
            model,
            env_cfg,
            worlds,
            Mode::Train,
            42,
            &device,
            options,
        )?;
        env.commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .set_starts(starts.clone())?;
        let _ = env.reset(None)?;
        env.randomize_episode_lengths(Key::seed(42).child(1))?;

        let spec = crate::policy_spec_for_env(&env, &RunnerCfg::humanoid_default())?;
        let layout_act = crate::action_layout_for_env(&env)?;
        let mut learner = Learner::with_spec(42, spec, &device)?;
        learner.set_action_layout(layout_act)?;

        let mut obs = env.current_obs();
        let mut hidden = None;
        let collector = BpttRolloutCollector::new(horizon)?;

        // Warmup CubeCL Metal pipelines.
        env.commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
            .1
            .prepare_reset_frames(&starts)?;
        env.prepare_reset_pool(Key::seed(98))?;
        let _ = collector.collect_bptt(&mut env, &mut obs, &learner, &mut hidden, Key::seed(1))?;
        device.sync()?;

        let runs = 3usize;
        let mut fwd_sum = 0.0f64;
        let mut bwd_sum = 0.0f64;
        for r in 0..runs {
            env.commands_mut()
                .first_of_type_mut::<MotionCommand>()
                .ok_or_else(|| Error::Invalid("missing MotionCommand".into()))?
                .1
                .prepare_reset_frames(&starts)?;
            env.prepare_reset_pool(Key::seed(99 + r as u64))?;
            let rollout = collector.collect_bptt(
                &mut env,
                &mut obs,
                &learner,
                &mut hidden,
                Key::seed(10 + r as u64),
            )?;
            device.sync()?;
            fwd_sum += rollout.forward_s;
            bwd_sum += rollout.backward_s;
            assert!(rollout.loss.is_finite());
            assert!(rollout.metrics.contains_key("reward/pelvis_ori"));
        }
        let fwd_ms = (fwd_sum / runs as f64) * 1e3;
        let bwd_ms = (bwd_sum / runs as f64) * 1e3;
        let tot_ms = fwd_ms + bwd_ms;
        let steps_per_s = (worlds * horizon) as f64 / (tot_ms * 1e-3);
        eprintln!(
            "[BENCH G1 grounded {worlds}w x {horizon}h] forward={fwd_ms:.1} ms  backward={bwd_ms:.1} ms  total={tot_ms:.1} ms  throughput={steps_per_s:.0} env-steps/s"
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn forest_torso_pose_matches_burn_kinematics_on_g1() -> Result<()> {
        let device = surprise_engine::ForestEngine::default_device()?;
        let engine_model: surprise_model::EngineModel =
            serde_json::from_str(crate::G1_ENGINE_MODEL_JSON)?;
        let layout = surprise_layout::Layout::from_model(&engine_model, "torso_link")?;
        let forest = surprise_engine::ForestEngine::from_model(&device, &engine_model, &layout)?;
        let spec = surprise_lab::assets::RobotSpec::g1()?;
        let model = Model::from_spec(&spec)?;
        let kin = Kinematics::new(&model, &device)?;

        let n = 4usize;
        let nq = model.qpos();
        let nv = model.qvel();
        let mut qpos_vec = vec![0.0f32; n * nq];
        for w in 0..n {
            let base = w * nq;
            qpos_vec[base] = 0.2 * w as f32;
            qpos_vec[base + 1] = -0.15 * w as f32;
            qpos_vec[base + 2] = 0.78 + 0.02 * w as f32;
            // Non-trivial unit root quaternion
            let angle = 0.3 * (w as f32 + 1.0);
            let axis = [0.2f32, -0.4, 0.8944272];
            qpos_vec[base + 3] = (0.5 * angle).cos();
            qpos_vec[base + 4] = axis[0] * (0.5 * angle).sin();
            qpos_vec[base + 5] = axis[1] * (0.5 * angle).sin();
            qpos_vec[base + 6] = axis[2] * (0.5 * angle).sin();
            // Non-trivial waist + leg + arm joint angles
            for j in 0..model.joints() {
                qpos_vec[base + 7 + j] = 0.25 * ((w * 7 + j) as f32 * 0.37).sin();
            }
        }
        let qpos = Tensor::<2>::from_data(TensorData::new(qpos_vec, [n, nq]), &device);
        let qvel = Tensor::<2>::zeros([n, nv], &device);
        let warm = Tensor::<2>::zeros([n, nv], &device);
        let phys = surprise_engine::State {
            qpos: qpos.clone().inner(),
            qvel: qvel.clone().inner(),
            warm: warm.inner(),
        };
        let domain = surprise_engine::Domain {
            friction: Tensor::<1>::ones([n], &device).inner(),
            com: Tensor::<2>::zeros([n, 3], &device).inner(),
        };
        let fk = forest.kinematics(&phys, &domain)?;
        let idx = model.torso + 1;
        let fk_pos = fk
            .xpos
            .slice_dim(1, idx..idx + 1)
            .squeeze_dim::<2>(1)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let fk_ori = fk
            .xquat
            .slice_dim(1, idx..idx + 1)
            .squeeze_dim::<2>(1)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let (burn_pos_t, burn_ori_t) = kin.torso_pose(&qpos);
        let burn_pos = burn_pos_t.try_into_data()?.try_into_vec::<f32>()?;
        let burn_ori = burn_ori_t.try_into_data()?.try_into_vec::<f32>()?;

        let max_pos_diff = fk_pos
            .iter()
            .zip(&burn_pos)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ori_diff = (0..n)
            .map(|w| {
                let d_same = (0..4)
                    .map(|k| (fk_ori[4 * w + k] - burn_ori[4 * w + k]).abs())
                    .fold(0.0f32, f32::max);
                let d_neg = (0..4)
                    .map(|k| (fk_ori[4 * w + k] + burn_ori[4 * w + k]).abs())
                    .fold(0.0f32, f32::max);
                d_same.min(d_neg)
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_pos_diff < 1e-5,
            "torso pos mismatch: max_pos_diff={max_pos_diff}"
        );
        assert!(
            max_ori_diff < 1e-5,
            "torso ori mismatch: max_ori_diff={max_ori_diff}"
        );
        Ok(())
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn persistent_probe_and_periodic_eval_envs_reuse_cleanly() -> Result<()> {
        ensure_plugins_registered();
        let device = surprise_engine::ForestEngine::default_device()?;
        let env_cfg = humanoid_mimic_grounded();
        let engine_model: surprise_model::EngineModel = serde_json::from_str(include_str!(
            "../../surprise-layout/tests/fixtures/g1_model.json"
        ))
        .map_err(|e| Error::Invalid(e.to_string()))?;
        let layout = surprise_layout::Layout::from_model(&engine_model, "torso_link")
            .map_err(|e| Error::Invalid(e.to_string()))?;
        let forest = Arc::new(surprise_engine::ForestEngine::from_model(
            &device,
            &engine_model,
            &layout,
        )?);
        let engine = SimEngine::new(forest.clone());
        let model = Model::new()?;
        let make_clip = |len: usize| -> Vec<Vec<f64>> {
            (0..len)
                .map(|step| {
                    let mut q = vec![0.0; model.qpos()];
                    q[0] = step as f64 * 0.005;
                    q[2] = 0.78;
                    q[3] = 1.0;
                    q
                })
                .collect()
        };
        let lib = Arc::new(MotionLibrary::from_poses(
            &[("clip_a", make_clip(40)), ("clip_b", make_clip(30))],
            &model,
            &device,
        )?);
        let options = build_mimic_env_options(lib.clone(), &model, &device, None, Some(forest))?;
        let train_env = ManagerBasedRlEnv::with_options(
            engine,
            model,
            env_cfg,
            4,
            Mode::Train,
            0,
            &device,
            options,
        )?;
        let runner_cfg = crate::registry::resolve_task(
            Some("Surprise-Mimic-Humanoid-Grounded-v0"),
            "g1",
            false,
            false,
            None,
        )?
        .runner_cfg;
        let spec = crate::policy_spec_for_env(&train_env, &runner_cfg)?;
        let learner = Learner::with_spec(0, spec, &device)?;

        let mut probes = ProbeSchedule::new(&lib.clips, 0)?;
        assert_eq!(probes.tile_count(), 2);
        let mut probe_env = PersistentMotionProbeEnv::new(&train_env, None, probes.tile_count())?;

        // Run twice with different starts/horizons to verify full reuse without rebuilding.
        let draw_1 = vec![
            ProbeStart {
                start: 0,
                clip_start: 0,
                stop_steps: 10,
            },
            ProbeStart {
                start: 40,
                clip_start: 40,
                stop_steps: 8,
            },
        ];
        let (steps_1, fell_1) = probe_env.run(&learner, &draw_1)?;
        assert_eq!(steps_1.len(), 2);
        assert_eq!(fell_1.len(), 2);
        assert!(steps_1[0] <= 10);
        assert!(steps_1[1] <= 8);

        let draw_2 = probes.draw_with_stops(probes.tile_count());
        let (steps_2, fell_2) = probe_env.run(&learner, &draw_2)?;
        assert_eq!(steps_2.len(), 2);
        assert_eq!(fell_2.len(), 2);
        assert!(steps_2[0] <= draw_2[0].stop_steps);
        assert!(steps_2[1] <= draw_2[1].stop_steps);

        // Verify PersistentMotionProbeEnv matches full non-lean eval on identical starts.
        let mut eval_env = PeriodicMotionEvalEnv::new(&train_env, None)?;
        let rep_1 = eval_env.run(&learner)?;
        let rep_2 = eval_env.run(&learner)?;
        assert_eq!(rep_1.total_clips, 2);
        assert_eq!(rep_1.survived_clips, rep_2.survived_clips);
        assert!((rep_1.mean_episode_return - rep_2.mean_episode_return).abs() < 1e-5);
        assert!((rep_1.mean_step_reward - rep_2.mean_step_reward).abs() < 1e-5);
        let sl = rep_1.swanlab_metrics();
        assert!(sl.contains_key("survival_rate"));
        assert!(sl.contains_key("mean_alive_frac"));
        assert!(sl.contains_key("mean_step_reward"));
        assert!(sl.contains_key("eval_s"));
        assert!(sl.contains_key("tracking/joint_abs_err"));
        Ok(())
    }
}
