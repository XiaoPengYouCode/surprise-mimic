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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::RunnerCfg;
    use burn::tensor::{Device, TensorData};
    use nabla_env::{
        ActionSpec, CommandTerm, ManagerBasedRlEnvCfg, MetricKind, MetricTermCfg,
        MetricsManagerCfg, ObsGroupSpec, ObsGroupsSpec, StepOutput, TaskFamily,
    };
    use nabla_mimic::{
        FootCapsule, Link, MetricsManager, Mode, Model, RobotSpec, StepMetricSample, VelocityEnv,
        VelocityEnvTape, VelocityTask,
    };
    use nabla_po::{FeedForwardBatch, Learner, PolicySpec, RecurrentBatch};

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
                // Couple actuator torques subtly into planar root velocities without disturbing z.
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
        ) -> nabla_mimic::Result<StepResult> {
            let (res, _) = self.step_with_dr(state, ctrl, domain, dr)?;
            Ok(res)
        }

        fn step_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            _domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> nabla_mimic::Result<(StepResult, Self::Tape)> {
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
        ) -> nabla_mimic::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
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

    struct AssembledRollout {
        obs: Tensor<3>,
        action: Tensor<3>,
        raw_loss_action_grad: Tensor<3>,
        critic_pre: Tensor<3>,
        critic_post: Tensor<3>,
        reward: Tensor<2>,
        terminal: Tensor<2, Bool>,
        done: Tensor<2, Bool>,
        next_value: Tensor<2>,
    }

    fn assemble_rollout(
        env: &VelocityEnv<LinearTestPhysics>,
        collector: &VecRolloutCollector,
        diff: &VecDiffRollout<VelocityEnvTape<LinearTestTape>>,
        learner: &Learner,
        device: &Device,
    ) -> Result<AssembledRollout> {
        let num_envs = env.num_envs();
        let pol_dim = env.task.policy_dim();
        let horizon = diff.steps.len();
        let mut grads = Vec::with_capacity(horizon);
        for _ in 0..horizon {
            let mut d_obs = BTreeMap::new();
            d_obs.insert(
                "policy".to_owned(),
                Tensor::ones([num_envs, pol_dim], device) * 0.01,
            );
            grads.push(StepGrads {
                d_obs,
                d_reward: Tensor::ones([num_envs], device) * (-1.0 / num_envs as f64),
            });
        }
        let action_grads = collector.backprop_diff(env, &diff.steps, &grads)?;

        let mut obs_seq = Vec::with_capacity(horizon);
        let mut actions = Vec::with_capacity(horizon);
        let mut critic_pre = Vec::with_capacity(horizon);
        let mut critic_post = Vec::with_capacity(horizon);
        let mut rewards = Vec::with_capacity(horizon);
        let mut terminals = Vec::with_capacity(horizon);
        let mut dones = Vec::with_capacity(horizon);
        let mut next_values = Vec::with_capacity(horizon);

        for (t, step) in diff.steps.iter().enumerate() {
            let pol = step
                .obs
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy obs".into()))?
                .clone();
            let c_pre = step
                .obs
                .get("critic")
                .ok_or_else(|| Error::Invalid("missing critic obs".into()))?
                .clone();
            let next_obs = if t + 1 < horizon {
                &diff.steps[t + 1].obs
            } else {
                &diff.final_obs
            };
            let c_post = next_obs
                .get("critic")
                .ok_or_else(|| Error::Invalid("missing next critic obs".into()))?
                .clone();
            let next_val = learner.value(&c_post)?.inner();
            let done = step.terminated.clone().bool_or(step.truncated.clone());

            obs_seq.push(pol);
            actions.push(step.action.clone());
            critic_pre.push(c_pre);
            critic_post.push(c_post);
            rewards.push(step.reward.clone());
            terminals.push(step.terminated.clone());
            dones.push(done);
            next_values.push(next_val);
        }

        Ok(AssembledRollout {
            obs: Tensor::stack(obs_seq, 0),
            action: Tensor::stack(actions, 0),
            raw_loss_action_grad: Tensor::stack(action_grads, 0),
            critic_pre: Tensor::stack(critic_pre, 0),
            critic_post: Tensor::stack(critic_post, 0),
            reward: Tensor::stack(rewards, 0),
            terminal: Tensor::stack(terminals, 0),
            done: Tensor::stack(dones, 0),
            next_value: Tensor::stack(next_values, 0),
        })
    }

    #[test]
    fn diff_vec_env_rma_locomotion_end_to_end_update() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let task = VelocityTask::from_model_with_cfg(
            model,
            ManagerBasedRlEnvCfg::locomotion_serialleg_rma(),
            &device,
        )?;
        let mut env = VelocityEnv::new(LinearTestPhysics::default(), task, 4, Mode::Train, 7)?;

        let spec = RunnerCfg::locomotion_serialleg_rma().policy_spec(
            env.task.policy_dim(),
            env.task.critic_dim(),
            env.task.action_spec().dim,
        );
        assert!(spec.obs_norm);
        assert_eq!(spec.history_dim, 5 * 29);
        assert_eq!(spec.actor_hidden, [512, 256, 128]);
        assert_eq!(spec.critic_hidden, [512, 256, 128]);

        let mut learner = Learner::with_spec(42, spec, &device)?;
        let collector = VecRolloutCollector::new(4)?;
        let diff = collector.collect_diff(&mut env, |obs| {
            let policy_obs = obs
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy obs".into()))?;
            Ok(learner.act_obs(policy_obs)?.inner())
        })?;

        let assembled = assemble_rollout(&env, &collector, &diff, &learner, &device)?;
        let batch = FeedForwardBatch {
            obs: assembled.obs,
            action: assembled.action,
            raw_loss_action_grad: assembled.raw_loss_action_grad,
            critic_pre: assembled.critic_pre,
            critic_post: assembled.critic_post,
            reward: assembled.reward,
            terminal: assembled.terminal,
            done: assembled.done,
            next_value: assembled.next_value,
        };

        let update = learner.update_feedforward(&batch, &env.task.action_scale(), 4, 8)?;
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
                diff.metrics.contains_key(metric_key),
                "missing metric `{metric_key}` in diff.metrics: {:?}",
                diff.metrics.keys().collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn diff_vec_env_manager_based_standup_and_recurrent_update() -> Result<()> {
        let device = Device::flex();
        let model = synthetic_serialleg_model()?;
        let cfg = ManagerBasedRlEnvCfg::standup_serialleg();
        assert_eq!(cfg.family, TaskFamily::ManagerBased);
        assert!(
            cfg.commands
                .terms
                .iter()
                .any(|t| matches!(t.term, CommandTerm::Null))
        );
        let task = VelocityTask::from_model_with_cfg(model, cfg, &device)?;
        let mut env = VelocityEnv::new(LinearTestPhysics::default(), task, 4, Mode::Train, 11)?;

        let spec = PolicySpec::recurrent(
            env.task.policy_dim(),
            env.task.critic_dim(),
            env.task.action_spec().dim,
            32,
        )
        .with_actor_hidden([64, 32, 0])
        .with_obs_norm(true);
        let mut learner = Learner::with_spec(42, spec, &device)?;
        let initial_hidden = learner.init_hidden(4, &device)?;
        let mut hidden = initial_hidden.clone();

        let collector = VecRolloutCollector::new(4)?;
        let diff = collector.collect_diff(&mut env, |obs| {
            let policy_obs = obs
                .get("policy")
                .ok_or_else(|| Error::Invalid("missing policy obs".into()))?;
            let (action, next_hidden) = learner.act_recurrent(policy_obs, &hidden)?;
            hidden = next_hidden.inner();
            Ok(action.inner())
        })?;

        let assembled = assemble_rollout(&env, &collector, &diff, &learner, &device)?;
        let batch = RecurrentBatch {
            obs: assembled.obs,
            initial_hidden,
            action: assembled.action,
            raw_loss_action_grad: assembled.raw_loss_action_grad,
            critic_pre: assembled.critic_pre,
            critic_post: assembled.critic_post,
            reward: assembled.reward,
            terminal: assembled.terminal,
            done: assembled.done,
            next_value: assembled.next_value,
        };

        let update = learner.update_recurrent(&batch, &env.task.action_scale(), 4, 8)?;
        assert!(update.actor_loss.is_finite());
        assert!(update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert_eq!(
            env.obs_spec().get("policy").unwrap().dim,
            env.task.policy_dim()
        );
        Ok(())
    }

    #[test]
    fn task_registry_lists_all_twelve_builtin_tasks_with_runner_cfgs() {
        let tasks = crate::list_tasks();
        assert_eq!(tasks.len(), 12);

        let standup = tasks
            .iter()
            .find(|t| t.id == "Nabla-StandUp-SerialLeg-v0")
            .expect("missing Nabla-StandUp-SerialLeg-v0");
        assert_eq!(standup.family, TaskFamily::ManagerBased);
        assert!(standup.runner.obs_normalization);

        let rma = tasks
            .iter()
            .find(|t| t.id == "Nabla-Locomotion-SerialLeg-Rma-v0")
            .expect("missing Nabla-Locomotion-SerialLeg-Rma-v0");
        assert_eq!(rma.family, TaskFamily::VelocityLocomotion);
        assert!(rma.runner.obs_normalization);
    }
}
