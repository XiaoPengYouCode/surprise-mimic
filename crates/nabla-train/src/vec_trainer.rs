//! Unified manager-based RL training driver built on [`nabla_env::DiffVecEnv`] and
//! [`nabla_mimic::PhysicsBackend`].

use crate::rollout::flags;
use crate::{Error, Result, SimEngine, SimTape};
use burn::tensor::{Bool, Tensor};
use nabla_engine::{Domain, PhysicsDr, State as Physics, StepResult};
use nabla_env::{DiffVecEnv, ObsBatch, StepGrads, VecEnv};
use nabla_mimic::PhysicsBackend;
use std::collections::BTreeMap;

impl PhysicsBackend for SimEngine {
    type Tape = SimTape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> nabla_mimic::Result<StepResult> {
        self.forward_with_dr(state, ctrl, domain, dr)
            .map_err(|e| nabla_mimic::Error::Invalid(e.to_string()))
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> nabla_mimic::Result<(StepResult, Self::Tape)> {
        self.step_with_dr(state, ctrl, domain, dr)
            .map_err(|e| nabla_mimic::Error::Invalid(e.to_string()))
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> nabla_mimic::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        self.vjp_with_dr(tape, domain, dr, dq_out, dv_out)
            .map_err(|e| nabla_mimic::Error::Invalid(e.to_string()))
    }
}

/// Summary returned by [`run_vec_eval_episode`] for any [`VecEnv`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VecEvalSummary {
    pub num_envs: usize,
    pub steps_executed: usize,
    pub mean_episode_return: f64,
    pub mean_step_reward: f64,
    pub survival_rate: f64,
    pub terminated_count: usize,
    pub truncated_count: usize,
    pub metrics: BTreeMap<String, f64>,
}

/// Captured step record from a differentiable [`DiffVecEnv`] rollout.
#[allow(dead_code)]
pub(crate) struct VecDiffStep<T> {
    pub obs: ObsBatch,
    pub action: Tensor<2>,
    pub reward: Tensor<1>,
    pub terminated: Tensor<1, Bool>,
    pub truncated: Tensor<1, Bool>,
    pub tape: T,
}

/// Differentiable rollout window and drained diagnostic metrics from a [`DiffVecEnv`].
#[allow(dead_code)]
pub(crate) struct VecDiffRollout<T> {
    pub steps: Vec<VecDiffStep<T>>,
    pub final_obs: ObsBatch,
    pub metrics: BTreeMap<String, f64>,
}

/// Reusable algorithm-agnostic rollout collector operating over [`VecEnv`] and [`DiffVecEnv`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct VecRolloutCollector {
    horizon: usize,
}

#[allow(dead_code)]
impl VecRolloutCollector {
    pub(crate) fn new(horizon: usize) -> Result<Self> {
        if horizon == 0 {
            return Err(Error::Invalid("rollout horizon must be > 0".into()));
        }
        Ok(Self { horizon })
    }

    pub(crate) fn horizon(&self) -> usize {
        self.horizon
    }

    /// Evaluates a policy closure over an arbitrary [`VecEnv`] and returns survival and
    /// drained `MetricsManager` diagnostics.
    pub(crate) fn eval_episode<E, F>(&self, env: &mut E, mut policy: F) -> Result<VecEvalSummary>
    where
        E: VecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        let n = env.num_envs();
        if n == 0 {
            return Err(Error::Invalid(
                "VecEnv must have at least 1 environment".into(),
            ));
        }
        let mut obs = env.reset(None)?;
        let mut live = vec![true; n];
        let mut terminated_flags = vec![false; n];
        let mut truncated_flags = vec![false; n];
        let mut world_returns = vec![0.0f64; n];
        let mut world_steps = vec![0usize; n];
        let mut steps_executed = 0usize;

        for _ in 0..self.horizon {
            let actions = policy(&obs)?;
            let out = env.step(&actions)?;
            steps_executed += 1;
            let rew = out.reward.try_into_data()?.try_into_vec::<f32>()?;
            let term = flags(&out.terminated)?;
            let trunc = flags(&out.truncated)?;
            if rew.len() != n || term.len() != n || trunc.len() != n {
                return Err(Error::Invalid(format!(
                    "VecEnv step output length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                world_steps[i] += 1;
                world_returns[i] += f64::from(rew[i]);
                if term[i] {
                    terminated_flags[i] = true;
                    live[i] = false;
                } else if trunc[i] {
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
        let total_steps: usize = world_steps.iter().sum();

        Ok(VecEvalSummary {
            num_envs: n,
            steps_executed,
            mean_episode_return: total_return / n as f64,
            mean_step_reward: total_return / total_steps.max(1) as f64,
            survival_rate: survived as f64 / n as f64,
            terminated_count,
            truncated_count,
            metrics: env.drain_metrics(),
        })
    }

    /// Collects a taped rollout window over any [`DiffVecEnv`] and drains window metrics.
    pub(crate) fn collect_diff<E, F>(
        &self,
        env: &mut E,
        mut policy: F,
    ) -> Result<VecDiffRollout<E::Tape>>
    where
        E: DiffVecEnv,
        F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
    {
        let mut obs = env.reset(None)?;
        let mut steps = Vec::with_capacity(self.horizon);
        for _ in 0..self.horizon {
            let action = policy(&obs)?;
            let (out, tape) = env.step_diff(&action)?;
            let next_obs = out.obs;
            steps.push(VecDiffStep {
                obs,
                action,
                reward: out.reward,
                terminated: out.terminated,
                truncated: out.truncated,
                tape,
            });
            obs = next_obs;
        }
        Ok(VecDiffRollout {
            steps,
            final_obs: obs,
            metrics: env.drain_metrics(),
        })
    }

    /// Backpropagates per-step adjoint sensitivities through a [`DiffVecEnv`] window.
    pub(crate) fn backprop_diff<E: DiffVecEnv>(
        &self,
        env: &E,
        steps: &[VecDiffStep<E::Tape>],
        grads: &[StepGrads],
    ) -> Result<Vec<Tensor<2>>> {
        if steps.len() != grads.len() {
            return Err(Error::Invalid(format!(
                "step/grad count mismatch: {} vs {}",
                steps.len(),
                grads.len()
            )));
        }
        let mut action_grads = Vec::with_capacity(steps.len());
        for (step, grad) in steps.iter().zip(grads).rev() {
            action_grads.push(env.step_vjp(&step.tape, grad)?);
        }
        action_grads.reverse();
        Ok(action_grads)
    }
}

/// Runs a zero-gradient evaluation rollout over any [`VecEnv`] and returns survival rate
/// together with drained `MetricsManager` diagnostics.
#[allow(dead_code)]
pub(crate) fn run_vec_eval_episode<E, F>(
    env: &mut E,
    horizon: usize,
    policy: F,
) -> Result<VecEvalSummary>
where
    E: VecEnv,
    F: FnMut(&ObsBatch) -> Result<Tensor<2>>,
{
    VecRolloutCollector::new(horizon)?.eval_episode(env, policy)
}

/// Placeholder helper ensuring `vec_trainer` links cleanly in Phase 0.
pub(crate) fn _verify_backend_bound<B: PhysicsBackend>(_b: &B) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    use nabla_env::{
        ActionSpec, MetricKind, MetricTermCfg, MetricsManagerCfg, ObsGroupSpec, ObsGroupsSpec,
        StepOutput,
    };
    use nabla_mimic::{MetricsManager, StepMetricSample};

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

        fn reset(&mut self, _env_mask: Option<&Tensor<1, Bool>>) -> nabla_env::Result<ObsBatch> {
            self.step_idx = 0;
            Ok(self.make_obs())
        }

        fn step(&mut self, actions: &Tensor<2>) -> nabla_env::Result<StepOutput> {
            self.step_idx += 1;
            // Env 0 gets 1.0 reward/step and terminates at step 2.
            // Env 1 gets 2.0 reward/step and truncates at step 3.
            // Env 2 gets 3.0 reward/step and survives the full horizon.
            let rewards = vec![1.0f32, 2.0, 3.0];
            let terminated = vec![self.step_idx == 2, false, false];
            let truncated = vec![false, self.step_idx == 3, false];

            let action_vals = actions
                .clone()
                .try_into_data()
                .map_err(|e| nabla_env::Error::Runtime(format!("{e:?}")))?
                .try_into_vec::<f32>()
                .map_err(|e| nabla_env::Error::Runtime(format!("{e:?}")))?;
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

    impl DiffVecEnv for MockVecEnv {
        type Tape = Tensor<2>;

        fn step_diff(
            &mut self,
            actions: &Tensor<2>,
        ) -> nabla_env::Result<(StepOutput, Self::Tape)> {
            let out = self.step(actions)?;
            Ok((out, actions.clone()))
        }

        fn step_vjp(&self, tape: &Self::Tape, _grads: &StepGrads) -> nabla_env::Result<Tensor<2>> {
            Ok(tape.clone() * 2.0)
        }
    }

    #[test]
    fn run_vec_eval_episode_aggregates_rewards_terminations_and_metrics() -> Result<()> {
        let mut env = MockVecEnv::new(3)?;
        let summary = run_vec_eval_episode(&mut env, 4, |obs| {
            let policy_obs = obs
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy obs".into()))?;
            let [n, _] = policy_obs.dims();
            Ok(Tensor::ones([n, 2], &policy_obs.device()) * 0.5)
        })?;

        assert_eq!(summary.num_envs, 3);
        assert_eq!(summary.steps_executed, 4);
        assert_eq!(summary.terminated_count, 1);
        assert_eq!(summary.truncated_count, 1);
        assert!((summary.survival_rate - (2.0 / 3.0)).abs() < 1e-12);
        // Env 0: 2 * 1.0 = 2.0; Env 1: 3 * 2.0 = 6.0; Env 2: 4 * 3.0 = 12.0 -> total 20.0.
        assert!((summary.mean_episode_return - (20.0 / 3.0)).abs() < 1e-12);
        // Total active env-steps = 2 + 3 + 4 = 9 -> mean step reward = 20 / 9.
        assert!((summary.mean_step_reward - (20.0 / 9.0)).abs() < 1e-12);
        // Mean of [0.2, 0.4, 0.6, 0.8] = 0.5; action_rate_sq = 0.25.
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
        // Metrics were drained.
        assert!(env.drain_metrics().is_empty());

        // Also verify DiffVecEnv decoupling on the same mock environment.
        let collector = VecRolloutCollector::new(2)?;
        let diff = collector.collect_diff(&mut env, |obs| {
            let p = obs
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy obs".into()))?;
            let [n, _] = p.dims();
            Ok(Tensor::ones([n, 2], &p.device()))
        })?;
        assert_eq!(diff.steps.len(), 2);
        assert!(!diff.metrics.is_empty());
        let grads = vec![
            StepGrads {
                d_obs: BTreeMap::new(),
                d_reward: Tensor::zeros([3], &env.device),
            },
            StepGrads {
                d_obs: BTreeMap::new(),
                d_reward: Tensor::zeros([3], &env.device),
            },
        ];
        let action_grads = collector.backprop_diff(&env, &diff.steps, &grads)?;
        assert_eq!(action_grads.len(), 2);
        Ok(())
    }
}
