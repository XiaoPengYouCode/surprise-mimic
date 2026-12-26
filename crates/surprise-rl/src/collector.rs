//! Algorithm- and task-agnostic differentiable BPTT rollout collector and vectorized
//! episode evaluator built directly on [`VecEnv`] and [`DiffVecEnv`].

use crate::{
    Error, FeedForwardBatch, Learner, PolicyArch, RecurrentBatch, Result, WindowBatch,
    clip_cotangents_grouped,
};
use burn::tensor::{Bool, Device, FloatDType, Tensor, TensorData};
use std::collections::BTreeMap;
use std::time::Instant;
use surprise_kernel::random::{Key, Keys};
use surprise_lab::envs::{DiffVecEnv, ObsBatch, StepGrads, VecEnv};

const GAMMA: f64 = 0.99;

fn noise(shape: [usize; 2], d: &Device, key: Key) -> Result<Tensor<2>> {
    Ok(Keys::root(key, d).split(shape[0])?.normal(shape[1])? * 0.05)
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.0)
}

/// Initializes the optional recurrent hidden state (`Some` only for [`PolicyArch::Recurrent`]).
pub fn init_hidden_opt(
    learner: &Learner,
    batch: usize,
    device: &Device,
) -> Result<Option<Tensor<2>>> {
    if learner.spec().arch() == PolicyArch::Recurrent {
        Ok(Some(learner.init_hidden(batch, device)?))
    } else {
        Ok(None)
    }
}

/// Zeros out recurrent hidden state rows for environments that terminated or truncated.
#[must_use]
pub fn mask_done_hidden(hidden: Option<Tensor<2>>, done: &Tensor<1, Bool>) -> Option<Tensor<2>> {
    hidden.map(|h| {
        let mask = done.clone().unsqueeze_dim::<2>(1).expand(h.dims());
        h.mask_fill(mask, 0.0)
    })
}

/// Evaluates one deterministic policy action step across any supported [`PolicyArch`].
pub fn eval_act_step(
    learner: &Learner,
    obs: &ObsBatch,
    hidden: &mut Option<Tensor<2>>,
) -> Result<Tensor<2>> {
    match learner.spec().arch() {
        PolicyArch::FeedForward => learner.eval_act_obs(required_obs(obs, "policy")?),
        PolicyArch::Recurrent => {
            let h = hidden
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
            let (action, next_h) = learner.eval_act_recurrent(required_obs(obs, "policy")?, h)?;
            *hidden = Some(next_h);
            Ok(action)
        }
        PolicyArch::MimicDualStream => {
            learner.eval_act(required_obs(obs, "history")?, required_obs(obs, "goal")?)
        }
    }
}

/// Looks up a required observation group tensor from an [`ObsBatch`].
pub fn required_obs<'a>(obs: &'a ObsBatch, group: &str) -> Result<&'a Tensor<2>> {
    obs.get(group)
        .ok_or_else(|| Error::Invalid(format!("missing `{group}` observation group")))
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
    decoder_prods: Option<Vec<(Tensor<2>, Option<Tensor<2>>)>>,
}

struct RecurrentStepObs {
    obs: Tensor<2>,
    visual_latent: Option<Tensor<2>>,
}

enum StepActorObs {
    Single(Box<Tensor<2>>),
    Recurrent(Box<RecurrentStepObs>),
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
/// [`Learner::actor_vjp_from_latent_compact_cached`] / [`Learner::actor_vjp_obs`] /
/// [`Learner::actor_vjp_recurrent_from_visual`], and [`DiffVecEnv::obs_vjp`].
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
        self.eval_from_obs(env, initial_obs, policy)
    }

    /// Evaluates a policy closure starting from an already-reset `initial_obs` batch.
    ///
    /// Keeps per-world survival and return accumulators GPU-resident to avoid per-step Metal→CPU
    /// sync stalls, checking all-done early exit only every 64 steps and reading back once at the
    /// end.
    pub fn eval_from_obs<E, F>(
        &self,
        env: &mut E,
        mut obs: ObsBatch,
        mut policy: F,
    ) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        struct GpuEvalState {
            live: Tensor<1, Bool>,
            steps: Tensor<1>,
            returns: Tensor<1>,
            terminated: Tensor<1, Bool>,
            truncated: Tensor<1, Bool>,
        }

        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "VecEnv must have at least 1 environment".into(),
            ));
        }
        let _ = u32::try_from(self.horizon)?;
        let _ = env.drain_metrics();

        let mut state: Option<GpuEvalState> = None;
        let mut steps_executed = 0usize;

        for step in 0..self.horizon {
            crate::signal::check_interrupted()?;
            let actions = policy(&obs)?;
            let out = env.step(&actions)?;
            steps_executed += 1;
            if out.reward.dims() != [n]
                || out.terminated.dims() != [n]
                || out.truncated.dims() != [n]
            {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            let cur = state.take().unwrap_or_else(|| {
                let device = out.reward.device();
                GpuEvalState {
                    live: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![true; n], [n]),
                        &device,
                    ),
                    steps: Tensor::<1>::zeros([n], &device),
                    returns: Tensor::<1>::zeros([n], &device),
                    terminated: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; n], [n]),
                        &device,
                    ),
                    truncated: Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; n], [n]),
                        &device,
                    ),
                }
            });

            let not_live = cur.live.clone().bool_not();
            let steps = cur.steps + cur.live.clone().float();
            let returns = cur.returns + out.reward.mask_fill(not_live, 0.0);
            let newly_term = cur.live.clone().bool_and(out.terminated.clone());
            let newly_trunc = cur
                .live
                .clone()
                .bool_and(out.terminated.clone().bool_not())
                .bool_and(out.truncated.clone());
            let terminated = cur.terminated.bool_or(newly_term);
            let truncated = cur.truncated.bool_or(newly_trunc);
            let done_step = out.terminated.bool_or(out.truncated);
            let live = cur.live.bool_and(done_step.bool_not());

            let should_break = (step + 1).is_multiple_of(64)
                && step + 1 < self.horizon
                && !live.clone().any().into_scalar::<bool>();

            state = Some(GpuEvalState {
                live,
                steps,
                returns,
                terminated,
                truncated,
            });
            obs = out.obs;

            if should_break {
                break;
            }
        }

        let final_state = state
            .ok_or_else(|| Error::Invalid("eval horizon must execute at least one step".into()))?;
        let packed = Tensor::cat(
            vec![
                final_state.steps.unsqueeze_dim::<2>(1),
                final_state.returns.unsqueeze_dim::<2>(1),
                final_state.terminated.float().unsqueeze_dim::<2>(1),
                final_state.truncated.float().unsqueeze_dim::<2>(1),
            ],
            1,
        )
        .try_into_data()?
        .try_into_vec::<f32>()?;
        if packed.len() != n * 4 {
            return Err(Error::Invalid(format!(
                "VecEnv step output length mismatch for {n} envs"
            )));
        }

        let mut world_steps = Vec::with_capacity(n);
        let mut world_returns = Vec::with_capacity(n);
        let mut terminated_flags = Vec::with_capacity(n);
        let mut truncated_flags = Vec::with_capacity(n);
        for i in 0..n {
            world_steps.push(packed[4 * i].round() as u32);
            world_returns.push(f64::from(packed[4 * i + 1]));
            terminated_flags.push(packed[4 * i + 2] > 0.5);
            truncated_flags.push(packed[4 * i + 3] > 0.5);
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

    /// Evaluates a policy closure starting from `initial_obs`, invoking `on_step` after every
    /// environment step with the per-world `live` mask.
    pub fn eval_from_obs_with_hook<E, F, H>(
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
            crate::signal::check_interrupted()?;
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

    /// Runs one differentiable SHAC / NablaPO rollout window over any [`DiffVecEnv`], updating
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
            crate::signal::check_interrupted()?;
            let key = window_key.child(u32::try_from(t)?);
            let critic_obs = required_obs(obs, "critic")?.clone();
            let prev_hidden = hidden.clone();

            let (action, next_hidden, actor_obs) = match arch {
                PolicyArch::MimicDualStream => {
                    let history = required_obs(obs, "history")?;
                    let goal = required_obs(obs, "goal")?;
                    let step_out =
                        learner.act_with_latent_compact_with_cache(history, goal, t > 0)?;
                    history_seq.push(step_out.history_frames.clone().cast(storage));
                    goal_seq.push(step_out.goal_compact.cast(storage));
                    (
                        step_out.action.inner(),
                        None,
                        StepActorObs::DualStream(Box::new(DualStreamStepObs {
                            history_frames: step_out.history_frames,
                            dynamic_goal: step_out.dynamic_goal,
                            latent: step_out.latent.inner(),
                            decoder_prods: step_out.decoder_prods,
                        })),
                    )
                }
                PolicyArch::Recurrent => {
                    let policy_obs = required_obs(obs, "policy")?.clone();
                    let h = hidden
                        .as_ref()
                        .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
                    let step_out = learner.act_recurrent_with_visual_cache(&policy_obs, h)?;
                    policy_obs_seq.push(policy_obs.clone().cast(storage));
                    (
                        step_out.action.inner(),
                        Some(step_out.next_hidden.inner()),
                        StepActorObs::Recurrent(Box::new(RecurrentStepObs {
                            obs: policy_obs,
                            visual_latent: step_out.visual_latent,
                        })),
                    )
                }
                PolicyArch::FeedForward => {
                    let policy_obs = required_obs(obs, "policy")?.clone();
                    let action = learner.act_obs(&policy_obs)?.inner();
                    policy_obs_seq.push(policy_obs.clone().cast(storage));
                    (action, None, StepActorObs::Single(Box::new(policy_obs)))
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
        let loss_t = (returns + tail_term).mean().neg();
        let trunc_t: Tensor<2, Bool> =
            Tensor::stack(steps.iter().map(|s| s.truncated.clone()).collect(), 0);
        let any_trunc_f32: Tensor<1> = trunc_t.any_dim(1).squeeze_dim::<1>(1).float();
        let fwd_summary = Tensor::cat(vec![loss_t, any_trunc_f32], 0)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if fwd_summary.len() != horizon + 1 {
            return Err(Error::Invalid(format!(
                "forward summary readback length mismatch: expected {}, got {}",
                horizon + 1,
                fwd_summary.len()
            )));
        }
        let loss = fwd_summary[0];
        let any_trunc_per_step: Vec<bool> = fwd_summary[1..].iter().map(|&v| v > 0.5).collect();
        let forward_s = timer.elapsed().as_secs_f64();

        // Exact reverse-mode multi-step BPTT through `DiffVecEnv`.
        let timer = Instant::now();
        let inv_n = -1.0 / (n as f64);
        let mut raw = Vec::with_capacity(horizon);
        let mut carry: Option<E::StateCotangent> = None;
        let mut d_hidden: Option<Tensor<2>> = None;
        let d_static_zeros = is_dual_stream.then(|| Tensor::<2>::zeros([n, static_dim], &d));
        let hist_gap_zeros = is_dual_stream.then(|| learner.history_gap_zeros(n, &d));

        for (t, step) in steps.into_iter().enumerate().rev() {
            crate::signal::check_interrupted()?;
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
                        let (d_hist, d_dyn_goal) = learner.actor_vjp_from_latent_compact_cached(
                            &dual.history_frames,
                            &dual.latent,
                            &dual.dynamic_goal,
                            dual.decoder_prods.as_deref(),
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
                    (PolicyArch::Recurrent, StepActorObs::Recurrent(rec)) => {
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
                        let (d_policy_obs, prev_d_hidden) = learner
                            .actor_vjp_recurrent_from_visual(
                                &rec.obs,
                                rec.visual_latent.as_ref(),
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
        let done_frac_t = done_t.clone().float().mean();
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
        };
        let metrics = env.drain_metrics();
        let done_frac = done_frac_t.into_scalar::<f32>();
        Ok(BpttRollout {
            loss,
            forward_s,
            backward_s: timer.elapsed().as_secs_f64(),
            batch,
            done_frac,
            metrics,
        })
    }
}
