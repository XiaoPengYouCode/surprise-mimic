use crate::fixture::fixture;
use crate::mdp::commands::MotionCommand;
use crate::motion::MotionLibrary;
use crate::tracking_env_cfg::{
    TASK_BENI_STUNTS, TASK_HUMANOID_FLAT, TASK_HUMANOID_GROUNDED, TASK_HUMANOID_PUSH, beni_stunts,
    build_mimic_env_options, humanoid_mimic_flat, humanoid_mimic_grounded, humanoid_mimic_push,
    register_plugin,
};
use burn::tensor::{Device, Tensor, TensorData};
use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use surprise_lab::assets::{ClearanceBox, Model, RobotSpec};
use surprise_lab::envs::{
    DiffVecEnv, Domain, EventMode, EventTerm, EventTermCfg, ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg, Mode, Physics, PhysicsBackend, PhysicsDr, PushGate, StepGrads,
    StepResult, VecEnv,
};
use surprise_lab::registry::{find_registered_task, load_env_cfg};
use surprise_lab::utils::geometry::part;
use surprise_random::Key;

type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn floats<const D: usize>(t: Tensor<D>) -> TestResult<Vec<f32>> {
    Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
}

fn deterministic_weights(shape: [usize; 2], scale: f32, device: &Device) -> Tensor<2> {
    let count = shape[0] * shape[1];
    let vals: Vec<f32> = (0..count)
        .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1 * scale)
        .collect();
    Tensor::from_data(TensorData::new(vals, shape), device)
}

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

#[derive(Clone)]
struct CorruptWorld0Backend {
    inner: MockPhysicsBackend,
    mode: Arc<AtomicU8>,
}

impl CorruptWorld0Backend {
    const HEALTHY: u8 = 0;
    const NAN_WORLD0: u8 = 1;
    const GARBAGE_WORLD0: u8 = 2;

    fn new(mode: Arc<AtomicU8>) -> Self {
        Self {
            inner: MockPhysicsBackend {
                dt: 0.02,
                vel_decay: 0.95,
            },
            mode,
        }
    }
}

impl PhysicsBackend for CorruptWorld0Backend {
    type Tape = MockLinearTape;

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
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<(StepResult, Self::Tape)> {
        let (mut res, tape) = self.inner.step_with_dr(state, ctrl, domain, dr)?;
        let mode = self.mode.load(Ordering::Relaxed);
        if mode != Self::HEALTHY {
            let [n, nq] = res.state.qpos.dims();
            let [_, nv] = res.state.qvel.dims();
            let device = res.state.qpos.device();
            let mut qpos = res
                .state
                .qpos
                .clone()
                .try_into_data()?
                .try_into_vec_as::<f32>()?;
            let mut qvel = res
                .state
                .qvel
                .clone()
                .try_into_data()?
                .try_into_vec_as::<f32>()?;
            if mode == Self::NAN_WORLD0 {
                for v in &mut qpos[..nq] {
                    *v = f32::NAN;
                }
                for v in &mut qvel[..nv] {
                    *v = f32::NAN;
                }
            } else if mode == Self::GARBAGE_WORLD0 {
                for v in &mut qpos[..nq] {
                    *v = 0.0;
                }
                qpos[2] = 5.0;
                qpos[3] = 1.0;
                for v in &mut qpos[7..nq] {
                    *v = 50.0;
                }
                for v in &mut qvel[..nv] {
                    *v = 0.0;
                }
            }
            res.state.qpos = Tensor::from_data(TensorData::new(qpos, [n, nq]), &device);
            res.state.qvel = Tensor::from_data(TensorData::new(qvel, [n, nv]), &device);
        }
        Ok((res, tape))
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> surprise_lab::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        self.inner.vjp_with_dr(tape, domain, dr, dq_out, dv_out)
    }
}

#[derive(Clone, Copy)]
struct IdentityPhysicsBackend;

impl PhysicsBackend for IdentityPhysicsBackend {
    type Tape = ();

    fn forward_with_dr(
        &self,
        state: &Physics,
        _ctrl: &Tensor<2>,
        _domain: &Domain,
        _dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<StepResult> {
        let [n, _] = state.qpos.dims();
        Ok(StepResult {
            state: state.clone(),
            contact_forces: Tensor::zeros([n, 2], &state.qpos.device()),
        })
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<(StepResult, Self::Tape)> {
        Ok((self.forward_with_dr(state, ctrl, domain, dr)?, ()))
    }

    fn vjp_with_dr(
        &self,
        _tape: &Self::Tape,
        _domain: &Domain,
        _dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> surprise_lab::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let [n, nq] = dq_out.dims();
        let nu = nq.saturating_sub(7);
        Ok((
            dq_out.clone(),
            dv_out.clone(),
            Tensor::zeros([n, nu], &dq_out.device()),
        ))
    }
}

fn build_mimic_env<B: PhysicsBackend>(
    backend: B,
    cfg: ManagerBasedRlEnvCfg,
    starts: &[u32],
    mode: Mode,
    seed: u64,
    device: &Device,
) -> TestResult<ManagerBasedRlEnv<B>> {
    let model = Model::new()?;
    let library = Arc::new(fixture(device)?);
    let options = build_mimic_env_options(library, &model, device, None, None)?;
    let mut env = ManagerBasedRlEnv::with_options(
        backend,
        model,
        cfg,
        starts.len(),
        mode,
        seed,
        device,
        options,
    )?;
    env.commands_mut()
        .get_mut::<MotionCommand>("motion")?
        .set_starts(starts.to_vec())?;
    let _ = env.reset(None)?;
    Ok(env)
}

#[test]
fn plugin_registration_and_all_four_mimic_presets_validate_and_roundtrip_json() -> TestResult<()> {
    register_plugin();
    // Second call must be idempotent.
    register_plugin();

    let expected = [
        (TASK_HUMANOID_FLAT, "g1", humanoid_mimic_flat()),
        (TASK_HUMANOID_GROUNDED, "g1", humanoid_mimic_grounded()),
        (TASK_HUMANOID_PUSH, "g1", humanoid_mimic_push()),
        (TASK_BENI_STUNTS, "beni", beni_stunts()),
    ];

    for (id, robot, direct_cfg) in &expected {
        let entry = find_registered_task(id).ok_or_else(|| format!("missing task `{id}`"))?;
        assert_eq!(entry.id, *id);
        assert_eq!(entry.default_robot, *robot);

        // Legacy Nabla-Mimic-* alias must resolve to canonical Surprise-Mimic-* task.
        let legacy = id.replacen("Surprise-", "Nabla-", 1);
        let alias = find_registered_task(&legacy)
            .ok_or_else(|| format!("missing legacy alias `{legacy}`"))?;
        assert_eq!(alias.id, *id);

        for play in [false, true] {
            let loaded = load_env_cfg(id, play)?;
            loaded.validate()?;
            let expected_cfg = if play {
                direct_cfg.clone().into_play()
            } else {
                direct_cfg.clone()
            };
            assert_eq!(loaded, expected_cfg);

            let json = serde_json::to_string(&loaded)?;
            let decoded: ManagerBasedRlEnvCfg = serde_json::from_str(&json)?;
            assert_eq!(
                decoded, loaded,
                "JSON roundtrip mismatch for `{id}` (play={play})"
            );
            decoded.validate()?;

            if play {
                assert!(!decoded.observations.enable_corruption);
                assert!(decoded.events.interval_pushes().is_empty());
            } else {
                assert!(decoded.observations.enable_corruption);
            }
        }
    }

    let flat = humanoid_mimic_flat();
    assert_eq!(
        flat.observations.group("history").map(|g| g.history_len),
        Some(10)
    );
    assert_eq!(
        flat.observations.group("goal").map(|g| g.history_len),
        Some(1)
    );
    assert_eq!(
        flat.observations.group("critic").map(|g| g.history_len),
        Some(1)
    );
    assert!(!flat.uses_torso_clearance());
    assert_eq!(humanoid_mimic_push().events.interval_pushes().len(), 1);
    assert!(beni_stunts().uses_torso_clearance());
    Ok(())
}

#[test]
fn motion_tracking_env_reset_step_metrics_and_multistep_bptt_match_fd() -> TestResult<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let starts = [2u32, 5];
    let mut env = build_mimic_env(
        backend,
        humanoid_mimic_flat().into_play(),
        &starts,
        Mode::Eval,
        13,
        &d,
    )?;

    let hist_dim = env
        .obs_spec()
        .get("history")
        .ok_or("missing history obs spec")?
        .dim;
    let goal_dim = env
        .obs_spec()
        .get("goal")
        .ok_or("missing goal obs spec")?
        .dim;
    let crit_dim = env
        .obs_spec()
        .get("critic")
        .ok_or("missing critic obs spec")?
        .dim;
    let act_dim = env.action_spec().dim;
    assert_eq!(hist_dim, 930);
    assert_eq!(goal_dim, 686);
    assert_eq!(crit_dim, 825);
    assert_eq!(act_dim, 29);

    let init_obs = env.current_obs();
    assert_eq!(init_obs["history"].dims(), [2, hist_dim]);
    assert_eq!(init_obs["goal"].dims(), [2, goal_dim]);
    assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);
    assert_eq!(env.current_qpos().dims(), [2, 36]);

    // Step forward and check drained metrics.
    let zero_act = Tensor::zeros([2, act_dim], &d);
    let step_out = env.step(&zero_act)?;
    assert_eq!(step_out.reward.dims(), [2]);
    assert_eq!(step_out.pre_reset_obs["critic"].dims(), [2, crit_dim]);
    assert_eq!(env.state().steps_vec()?, vec![1, 1]);
    assert_eq!(
        env.commands()
            .get::<MotionCommand>("motion")?
            .frames_vec()?,
        vec![3, 6]
    );
    assert_eq!(
        env.commands_mut()
            .get_mut::<MotionCommand>("motion")?
            .drain_window_frames(),
        vec![2, 5]
    );

    let expected_reward_keys: Vec<String> = env
        .env_cfg()
        .rewards
        .terms
        .iter()
        .map(|entry| format!("reward/{}", entry.name))
        .collect();
    let drained = env.drain_metrics();
    for key in &expected_reward_keys {
        let val = drained
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing metric `{key}`"))?;
        assert!(val.is_finite(), "non-finite metric `{key}`: {val}");
    }
    assert!(
        drained
            .get("tracking/joint_abs_err")
            .is_some_and(|v| v.is_finite() && *v >= 0.0)
    );
    assert!(
        drained
            .get("tracking/joint_signed_err")
            .is_some_and(|v| v.is_finite())
    );
    assert!(
        drained
            .get("energy/action_rate_sq")
            .is_some_and(|v| v.is_finite() && *v >= 0.0)
    );
    assert!(env.drain_metrics().is_empty());

    // Masked reset resets only world 1.
    let mask = Tensor::from_data(TensorData::new(vec![false, true], [2]), &d);
    let _ = env.reset(Some(&mask))?;
    assert_eq!(env.state().steps_vec()?, vec![1, 0]);
    assert_eq!(
        env.commands()
            .get::<MotionCommand>("motion")?
            .frames_vec()?,
        vec![3, 5]
    );

    let make_probe = || -> TestResult<ManagerBasedRlEnv<MockPhysicsBackend>> {
        build_mimic_env(
            backend,
            humanoid_mimic_flat().into_play(),
            &starts,
            Mode::Eval,
            13,
            &d,
        )
    };

    let actions_vec: Vec<f32> = (0..2 * act_dim)
        .map(|i| ((i as f32) * 0.29).cos() * 0.08)
        .collect();
    let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);
    let w_hist = deterministic_weights([2, hist_dim], 0.05, &d);
    let w_goal = deterministic_weights([2, goal_dim], 0.05, &d);
    let w_crit = deterministic_weights([2, crit_dim], 0.05, &d);
    let w_rew = Tensor::from_data(TensorData::new(vec![1.0f32, 0.6], [2]), &d);

    // 1. Single-step `step_diff` + `step_vjp` vs central finite differences.
    let mut env1 = make_probe()?;
    let (diff_out, tape) = env1.step_diff(&actions)?;
    assert_eq!(floats(diff_out.terminated.float())?, vec![0.0, 0.0]);
    assert_eq!(floats(diff_out.truncated.float())?, vec![0.0, 0.0]);

    let mut d_obs = BTreeMap::new();
    d_obs.insert("history".into(), w_hist.clone());
    d_obs.insert("goal".into(), w_goal.clone());
    d_obs.insert("critic".into(), w_crit.clone());
    let grads = StepGrads {
        d_obs,
        d_reward: w_rew.clone(),
    };
    let (da, _sg) = env1.step_vjp(&tape, &grads, None)?;
    let analytic = floats(da)?;
    assert!(analytic.iter().all(|v| v.is_finite()));

    let eval_1step = |a_vec: Vec<f32>| -> TestResult<f32> {
        let mut probe = make_probe()?;
        let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
        let out = probe.step(&a_t)?;
        let scalar = (out.obs["history"].clone() * w_hist.clone()).sum()
            + (out.obs["goal"].clone() * w_goal.clone()).sum()
            + (out.obs["critic"].clone() * w_crit.clone()).sum()
            + (out.reward * w_rew.clone()).sum();
        Ok(scalar.into_scalar::<f32>())
    };

    let eps = 1e-3f32;
    for idx in [0usize, 4, 14, act_dim + 3, act_dim + 18] {
        let mut ap = actions_vec.clone();
        let mut am = actions_vec.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let fd = (eval_1step(ap)? - eval_1step(am)?) / (2.0 * eps);
        assert!(
            (analytic[idx] - fd).abs() < 5e-3,
            "1-step step_vjp[{idx}] analytic={} fd={fd}",
            analytic[idx]
        );
    }

    // 2. Closed-loop 2-step `step_vjp` + `obs_vjp` across 10-frame ObsHistory `"history"`,
    //    `"goal"`, and `"critic"` vs central finite differences.
    let p_hist = deterministic_weights([hist_dim, act_dim], 0.004, &d);
    let p_goal = deterministic_weights([goal_dim, act_dim], 0.002, &d);
    let p_crit = deterministic_weights([crit_dim, act_dim], 0.002, &d);

    let mut env2 = make_probe()?;
    let (out0, tape0) = env2.step_diff(&actions)?;
    let a1 = out0.obs["history"].clone().matmul(p_hist.clone())
        + out0.obs["goal"].clone().matmul(p_goal.clone())
        + out0.obs["critic"].clone().matmul(p_crit.clone());
    let (out1, tape1) = env2.step_diff(&a1)?;
    assert_eq!(floats(out1.terminated.float())?, vec![0.0, 0.0]);
    assert_eq!(floats(out1.truncated.float())?, vec![0.0, 0.0]);

    let mut d_obs1_post = BTreeMap::new();
    d_obs1_post.insert("history".into(), w_hist.clone());
    d_obs1_post.insert("critic".into(), w_crit.clone());
    let grads1 = StepGrads {
        d_obs: d_obs1_post,
        d_reward: w_rew.clone(),
    };
    let (da1, sg1) = env2.step_vjp(&tape1, &grads1, None)?;

    let mut d_obs1_policy = BTreeMap::new();
    d_obs1_policy.insert(
        "history".into(),
        da1.clone().matmul(p_hist.clone().transpose()),
    );
    d_obs1_policy.insert(
        "goal".into(),
        da1.clone().matmul(p_goal.clone().transpose()),
    );
    d_obs1_policy.insert("critic".into(), da1.matmul(p_crit.clone().transpose()));
    let sg1_total = env2.obs_vjp(&tape1, &d_obs1_policy, sg1)?;

    let grads0 = StepGrads {
        d_obs: BTreeMap::new(),
        d_reward: Tensor::zeros([2], &d),
    };
    let (da0_2step, _) = env2.step_vjp(&tape0, &grads0, Some(&sg1_total))?;
    let analytic_2step = floats(da0_2step)?;
    assert!(analytic_2step.iter().all(|v| v.is_finite()));

    let eval_2step = |a0_vec: Vec<f32>| -> TestResult<f32> {
        let mut probe = make_probe()?;
        let a0_t = Tensor::from_data(TensorData::new(a0_vec, [2, act_dim]), &d);
        let o0 = probe.step(&a0_t)?;
        let a1_t = o0.obs["history"].clone().matmul(p_hist.clone())
            + o0.obs["goal"].clone().matmul(p_goal.clone())
            + o0.obs["critic"].clone().matmul(p_crit.clone());
        let o1 = probe.step(&a1_t)?;
        let scalar = (o1.obs["history"].clone() * w_hist.clone()).sum()
            + (o1.obs["critic"].clone() * w_crit.clone()).sum()
            + (o1.reward * w_rew.clone()).sum();
        Ok(scalar.into_scalar::<f32>())
    };

    for idx in [0usize, 5, 13, act_dim + 2, act_dim + 17] {
        let mut ap = actions_vec.clone();
        let mut am = actions_vec.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let fd = (eval_2step(ap)? - eval_2step(am)?) / (2.0 * eps);
        assert!(
            (analytic_2step[idx] - fd).abs() < 5e-3,
            "2-step obs_vjp+step_vjp[{idx}] analytic={} fd={fd}",
            analytic_2step[idx]
        );
    }

    Ok(())
}

#[test]
fn humanoid_mimic_grounded_emits_named_breakdown_in_metrics_manager() -> TestResult<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let mut env = build_mimic_env(
        backend,
        humanoid_mimic_grounded().into_play(),
        &[2, 5],
        Mode::Eval,
        7,
        &d,
    )?;

    let act = Tensor::zeros([2, env.action_spec().dim], &d);
    let _ = env.step(&act)?;
    let drained = env.drain_metrics();

    for key in [
        "reward/body_pos",
        "reward/body_ori",
        "reward/body_lin_vel",
        "reward/body_ang_vel",
        "reward/root_pos",
        "reward/root_ori",
        "reward/action_rate",
        "reward/joint_limit",
        "reward/term_barrier",
        "reward/pelvis_ori",
        "reward/foot_pos",
        "reward/foot_ori",
        "reward/foot_landing_impact",
        "tracking/joint_abs_err",
        "tracking/joint_signed_err",
        "energy/action_rate_sq",
    ] {
        let val = drained
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing grounded metric `{key}`: {:?}", drained.keys()))?;
        assert!(val.is_finite(), "non-finite metric `{key}`: {val}");
    }
    Ok(())
}

#[test]
fn auto_reset_false_masks_dead_and_nan_worlds_in_mimic_env() -> TestResult<()> {
    let d = Device::flex();
    let mode = Arc::new(AtomicU8::new(CorruptWorld0Backend::NAN_WORLD0));

    let mut env = build_mimic_env(
        CorruptWorld0Backend::new(Arc::clone(&mode)),
        humanoid_mimic_flat().into_play(),
        &[2, 5],
        Mode::Eval,
        13,
        &d,
    )?
    .with_auto_reset(false);
    let mut healthy_ref = build_mimic_env(
        MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        },
        humanoid_mimic_flat().into_play(),
        &[5],
        Mode::Eval,
        13,
        &d,
    )?
    .with_auto_reset(false);

    let act_dim = env.action_spec().dim;
    let act2 = Tensor::zeros([2, act_dim], &d);
    let act1 = Tensor::zeros([1, act_dim], &d);

    // Step 1: world 0 terminates & goes NaN while world 1 stays healthy.
    let out1 = env.step(&act2)?;
    let _ = healthy_ref.step(&act1)?;
    assert_eq!(floats(out1.terminated.float())?, vec![1.0, 0.0]);
    let step1_metrics = env.drain_metrics();
    assert!(
        step1_metrics.values().all(|v| v.is_finite()),
        "step 1 metrics contained non-finite values: {step1_metrics:?}"
    );
    let _ = healthy_ref.drain_metrics();

    // Step 2: world 0 is already dead and emits finite +50.0 garbage.
    mode.store(CorruptWorld0Backend::GARBAGE_WORLD0, Ordering::Relaxed);
    let _ = env.step(&act2)?;
    let _ = healthy_ref.step(&act1)?;

    // Step 3: world 0 is dead and emits NaN across all coordinates.
    mode.store(CorruptWorld0Backend::NAN_WORLD0, Ordering::Relaxed);
    let _ = env.step(&act2)?;
    let _ = healthy_ref.step(&act1)?;

    let drained = env.drain_metrics();
    let ref_drained = healthy_ref.drain_metrics();
    assert!(!drained.is_empty());
    assert_eq!(drained.len(), ref_drained.len());
    for (key, &expected) in &ref_drained {
        let actual = drained
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing metric `{key}`"))?;
        assert!(actual.is_finite(), "non-finite metric `{key}`: {actual}");
        assert!(
            (actual - expected).abs() < 1e-5,
            "metric `{key}` mismatch: masked={actual} vs active-only={expected}"
        );
    }

    // Full reset clears queued metrics and restores active_mask for both worlds.
    mode.store(CorruptWorld0Backend::HEALTHY, Ordering::Relaxed);
    let _ = env.step(&act2)?;
    let _ = env.reset(None)?;
    assert!(env.drain_metrics().is_empty());
    let _ = env.step(&act2)?;
    let post_reset = env.drain_metrics();
    assert!(!post_reset.is_empty());
    assert!(post_reset.values().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn beni_stunts_torso_clearance_and_push_robot_gating() -> TestResult<()> {
    let device = Device::flex();
    let mut spec = RobotSpec::g1()?;
    // Synthetic upper-body clearance sphere at torso origin guaranteeing negative clearance at z=0.78 m.
    spec.clearance_boxes.push(ClearanceBox {
        body: spec.torso,
        center: [0.0, 0.0, 0.0],
        axes: [[0.0; 3]; 3],
        radius: 0.90,
    });

    let model_for_lib = Model::from_spec(&spec)?;
    let mut poses = Vec::new();
    for step in 0..12 {
        let mut q = vec![0.0; model_for_lib.qpos()];
        q[0] = step as f64 * 0.01;
        q[2] = 0.78;
        q[3] = 1.0;
        poses.push(q);
    }
    let lib = Arc::new(MotionLibrary::from_poses(
        &[("stand", poses)],
        &model_for_lib,
        &device,
    )?);

    // 1. humanoid_mimic_flat MUST NOT trigger torso_clearance termination.
    let model_flat = Model::from_spec(&spec)?;
    let opts_flat = build_mimic_env_options(Arc::clone(&lib), &model_flat, &device, None, None)?;
    let mut env_flat = ManagerBasedRlEnv::with_options(
        IdentityPhysicsBackend,
        model_flat,
        humanoid_mimic_flat().into_play(),
        1,
        Mode::Eval,
        1,
        &device,
        opts_flat,
    )?
    .with_auto_reset(false);
    let act1 = Tensor::zeros([1, env_flat.action_spec().dim], &device);
    let out_flat = env_flat.step(&act1)?;
    assert_eq!(floats(out_flat.terminated.float())?, vec![0.0]);

    // 2. beni_stunts MUST enforce torso_clearance termination and emit torso_clearance + soft_landing rewards.
    let model_beni = Model::from_spec(&spec)?;
    let opts_beni = build_mimic_env_options(Arc::clone(&lib), &model_beni, &device, None, None)?;
    let mut env_beni = ManagerBasedRlEnv::with_options(
        IdentityPhysicsBackend,
        model_beni,
        beni_stunts().into_play(),
        1,
        Mode::Eval,
        1,
        &device,
        opts_beni,
    )?
    .with_auto_reset(false);
    let out_beni = env_beni.step(&act1)?;
    assert_eq!(floats(out_beni.terminated.float())?, vec![1.0]);
    let beni_metrics = env_beni.drain_metrics();
    assert!(
        beni_metrics
            .get("reward/torso_clearance")
            .is_some_and(|v| v.is_finite() && *v < 0.0)
    );
    assert!(
        beni_metrics
            .get("reward/soft_landing")
            .is_some_and(|v| v.is_finite())
    );

    // 3. humanoid_mimic_push perturbs upright grounded worlds and skips inverted worlds.
    let mut push_cfg = humanoid_mimic_push();
    // Keep reset clean and disable tilt_error so only the UprightGrounded push gate distinguishes worlds.
    push_cfg.events.terms.retain(|e| e.name == "push_robot");
    push_cfg.events.upsert(EventTermCfg::new(
        "push_robot",
        EventMode::Interval { prob_per_step: 1.0 },
        EventTerm::PushRobot {
            lin_vel: [0.45, 0.45, 0.10],
            ang_vel: [0.40, 0.40, 0.50],
            gate: PushGate::UprightGrounded {
                min_up_z: 0.85,
                min_z: 0.58,
                max_z: 0.92,
            },
        },
    ));
    push_cfg.terminations.remove("tilt_error");

    let model_push = Model::new()?;
    let opts_push = build_mimic_env_options(Arc::clone(&lib), &model_push, &device, None, None)?;
    let mut env_push = ManagerBasedRlEnv::with_options(
        IdentityPhysicsBackend,
        model_push,
        push_cfg,
        2,
        Mode::Train,
        2,
        &device,
        opts_push,
    )?
    .with_auto_reset(false);

    // Invert world 1 (180-deg roll: qw=0, qx=1) so UprightGrounded must NOT push world 1.
    let nq = env_push.model().qpos();
    let nv = env_push.model().qvel();
    let mut q_vec = floats(env_push.state().qpos.clone())?;
    q_vec[nq + 3] = 0.0;
    q_vec[nq + 4] = 1.0;
    env_push.state_mut().qpos = Tensor::from_data(TensorData::new(q_vec, [2, nq]), &device);
    let v_before = floats(env_push.state().qvel.clone())?;

    let act2 = Tensor::zeros([2, env_push.action_spec().dim], &device);
    let _ = env_push.step(&act2)?;
    let v_after = floats(env_push.state().qvel.clone())?;
    let delta_w0: f32 = (0..6).map(|i| (v_after[i] - v_before[i]).abs()).sum();
    let delta_w1: f32 = (0..6)
        .map(|i| (v_after[nv + i] - v_before[nv + i]).abs())
        .sum();
    assert!(delta_w0 > 1e-4, "upright world 0 should be pushed");
    assert!(delta_w1 == 0.0, "inverted world 1 must NOT be pushed");

    // Verify `prepare_reset_pool` works cleanly with `MotionCommand::prepare_reset_frames`.
    env_push
        .commands_mut()
        .get_mut::<MotionCommand>("motion")?
        .prepare_reset_frames(&[1, 3])?;
    env_push.prepare_reset_pool(Key::seed(99))?;
    Ok(())
}

#[test]
fn motion_command_gpu_splice_and_reset_pool_parity() -> TestResult<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let library = Arc::new(fixture(&d)?);
    let starts = [2u32, 5];

    let build_env = || -> TestResult<ManagerBasedRlEnv<MockPhysicsBackend>> {
        let model = Model::new()?;
        let mut options = build_mimic_env_options(Arc::clone(&library), &model, &d, None, None)?;
        // Omit base_controller so `ManagerBasedRlEnv::can_use_gpu_reset_pool()` takes the
        // zero-sync GPU `apply_masked_reset_pool_gpu` + `MotionCommand::splice_from_snapshot` path.
        options.base_controller = None;
        let mut env = ManagerBasedRlEnv::with_options(
            backend,
            model,
            humanoid_mimic_flat().into_play(),
            starts.len(),
            Mode::Eval,
            42,
            &d,
            options,
        )?;
        env.commands_mut()
            .get_mut::<MotionCommand>("motion")?
            .set_starts(starts.to_vec())?;
        let _ = env.reset(None)?;
        Ok(env)
    };

    let mut env_pooled = build_env()?;
    let mut env_direct = build_env()?;

    // Verify `MotionCommand::supports_gpu_splice() == true`.
    assert!(env_pooled.commands().supports_gpu_splice());
    assert!(surprise_lab::managers::CommandTerm::supports_gpu_splice(
        env_pooled.commands().get::<MotionCommand>("motion")?
    ));

    let act_dim = env_pooled.action_spec().dim;
    let actions = deterministic_weights([2, act_dim], 0.08, &d);
    let _ = env_pooled.step(&actions)?;
    let _ = env_direct.step(&actions)?;
    assert_eq!(
        env_pooled
            .commands()
            .get::<MotionCommand>("motion")?
            .frames_vec()?,
        vec![3, 6]
    );
    let qpos_before_reset = floats(env_pooled.state().qpos.clone())?;
    let qvel_before_reset = floats(env_pooled.state().qvel.clone())?;

    // Stage pool reset frames [1, 4]; only env_pooled calls `prepare_reset_pool`.
    env_pooled
        .commands_mut()
        .get_mut::<MotionCommand>("motion")?
        .prepare_reset_frames(&[1, 4])?;
    env_pooled.prepare_reset_pool(Key::seed(99))?;
    env_direct
        .commands_mut()
        .get_mut::<MotionCommand>("motion")?
        .prepare_reset_frames(&[1, 4])?;

    // Reset only world 0; world 1 must stay untouched at frame 6.
    let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
    let obs_pooled = env_pooled.reset(Some(&mask))?;
    let obs_direct = env_direct.reset(Some(&mask))?;

    assert_eq!(env_pooled.state().steps_vec()?, vec![0, 1]);
    assert_eq!(env_direct.state().steps_vec()?, vec![0, 1]);
    assert_eq!(
        env_pooled
            .commands()
            .get::<MotionCommand>("motion")?
            .frames_vec()?,
        vec![1, 6]
    );
    assert_eq!(
        env_direct
            .commands()
            .get::<MotionCommand>("motion")?
            .frames_vec()?,
        vec![1, 6]
    );

    let nq = env_pooled.model().qpos();
    let nv = env_pooled.model().qvel();
    let pooled_qpos = floats(env_pooled.state().qpos.clone())?;
    let direct_qpos = floats(env_direct.state().qpos.clone())?;
    let pooled_qvel = floats(env_pooled.state().qvel.clone())?;
    let direct_qvel = floats(env_direct.state().qvel.clone())?;
    let ref_qpos_f1 = floats(
        env_pooled
            .commands()
            .get::<MotionCommand>("motion")?
            .reference_qpos_at(&[1], &d)?,
    )?;
    let ref_qvel_f1 = floats(
        env_pooled
            .commands()
            .get::<MotionCommand>("motion")?
            .reference_qvel_at(&[1], &d)?,
    )?;

    // World 0 matches reference frame 1; world 1 matches pre-reset state; pooled == direct.
    for i in 0..nq {
        assert!(
            (pooled_qpos[i] - ref_qpos_f1[i]).abs() < 1e-6,
            "world 0 qpos[{i}] mismatch: {} vs {}",
            pooled_qpos[i],
            ref_qpos_f1[i]
        );
        assert!(
            (pooled_qpos[nq + i] - qpos_before_reset[nq + i]).abs() < 1e-6,
            "world 1 qpos[{i}] unexpectedly changed"
        );
        assert!(
            (pooled_qpos[i] - direct_qpos[i]).abs() < 1e-6
                && (pooled_qpos[nq + i] - direct_qpos[nq + i]).abs() < 1e-6,
            "pooled vs direct qpos mismatch at col {i}"
        );
    }
    for i in 0..nv {
        assert!(
            (pooled_qvel[i] - ref_qvel_f1[i]).abs() < 1e-6,
            "world 0 qvel[{i}] mismatch: {} vs {}",
            pooled_qvel[i],
            ref_qvel_f1[i]
        );
        assert!(
            (pooled_qvel[nv + i] - qvel_before_reset[nv + i]).abs() < 1e-6,
            "world 1 qvel[{i}] unexpectedly changed"
        );
        assert!(
            (pooled_qvel[i] - direct_qvel[i]).abs() < 1e-6
                && (pooled_qvel[nv + i] - direct_qvel[nv + i]).abs() < 1e-6,
            "pooled vs direct qvel mismatch at col {i}"
        );
    }
    for group in ["history", "goal", "critic"] {
        let p = floats(obs_pooled[group].clone())?;
        let dir = floats(obs_direct[group].clone())?;
        assert_eq!(p.len(), dir.len());
        for (idx, (&a, &b)) in p.iter().zip(dir.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "obs[{group}][{idx}] pooled={a} vs direct={b}"
            );
        }
    }

    // Step again and confirm batched GPU `drain_window_frames` returns pre-step frames across steps.
    let _ = env_pooled.step(&actions)?;
    let drained = env_pooled
        .commands_mut()
        .get_mut::<MotionCommand>("motion")?
        .drain_window_frames();
    assert_eq!(drained, vec![2, 5, 1, 6]);
    assert!(
        env_pooled
            .commands_mut()
            .get_mut::<MotionCommand>("motion")?
            .drain_window_frames()
            .is_empty()
    );
    Ok(())
}

#[test]
fn motion_goal_vjp_dot_matches_full_autodiff() -> TestResult<()> {
    let d = Device::flex();
    let backend = MockPhysicsBackend {
        dt: 0.02,
        vel_decay: 0.95,
    };
    let starts = [2u32, 5];

    for mode in [Mode::Eval, Mode::Train] {
        let fast_cfg = match mode {
            Mode::Eval => humanoid_mimic_flat().into_play(),
            Mode::Train => humanoid_mimic_flat(),
        };
        let mut ref_cfg = fast_cfg.clone();
        // Adding a non-binding wide clip forces `ObsManager::compute_group_vjp_dot` to skip
        // the `vjp_dot` fast path and differentiate the full 686-dim `motion_goal` output.
        let goal_group = ref_cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "goal")
            .ok_or("missing goal observation group")?;
        for term in &mut goal_group.terms {
            term.clip = Some((-1e6, 1e6));
        }

        let mut env_fast = build_mimic_env(backend, fast_cfg, &starts, mode, 19, &d)?;
        let mut env_ref = build_mimic_env(backend, ref_cfg, &starts, mode, 19, &d)?;

        let act_dim = env_fast.action_spec().dim;
        let goal_dim = env_fast
            .obs_spec()
            .get("goal")
            .ok_or("missing goal obs spec")?
            .dim;
        let actions = deterministic_weights([2, act_dim], 0.08, &d);

        // Advance one step first so the robot state deviates from the reference pose.
        let _ = env_fast.step(&actions)?;
        let _ = env_ref.step(&actions)?;

        let (_, tape_fast) = env_fast.step_diff(&actions)?;
        let (_, tape_ref) = env_ref.step_diff(&actions)?;

        let zero_grads = StepGrads {
            d_obs: BTreeMap::new(),
            d_reward: Tensor::zeros([2], &d),
        };
        let (_, sg_fast_init) = env_fast.step_vjp(&tape_fast, &zero_grads, None)?;
        let (_, sg_ref_init) = env_ref.step_vjp(&tape_ref, &zero_grads, None)?;

        let mut d_obs = BTreeMap::new();
        d_obs.insert(
            "goal".into(),
            deterministic_weights([2, goal_dim], 0.25, &d),
        );

        let sg_fast = env_fast.obs_vjp(&tape_fast, &d_obs, sg_fast_init)?;
        let sg_ref = env_ref.obs_vjp(&tape_ref, &d_obs, sg_ref_init)?;

        let fast_dq = floats(sg_fast.qpos)?;
        let ref_dq = floats(sg_ref.qpos)?;
        let fast_dv = floats(sg_fast.qvel)?;
        let ref_dv = floats(sg_ref.qvel)?;

        let max_dq_signal = fast_dq.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_dq_signal > 1e-4,
            "expected non-zero motion_goal qpos gradient in mode {mode:?}, got {max_dq_signal}"
        );

        let max_dq_diff = fast_dq
            .iter()
            .zip(ref_dq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_dv_diff = fast_dv
            .iter()
            .zip(ref_dv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dq_diff < 1e-6,
            "motion_goal vjp_dot qpos grad mismatch in {mode:?}: max_diff={max_dq_diff}"
        );
        assert!(
            max_dv_diff < 1e-6,
            "motion_goal vjp_dot qvel grad mismatch in {mode:?}: max_diff={max_dv_diff}"
        );
    }
    Ok(())
}
