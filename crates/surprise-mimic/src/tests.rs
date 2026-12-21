use crate::fixture::fixture;
use crate::mdp::commands::MotionCommand;
use crate::motion::MotionLibrary;
use crate::tracking_env_cfg::{
    TASK_BENI_STUNTS, TASK_ROBO_PARTY_RP1_GROUNDED, TASK_UNITREE_G1_GROUNDED, TrackingEnvCfg,
    beni_stunts, build_mimic_env_options, register_plugin, robo_party_rp1_mimic_grounded,
    unitree_g1_mimic_grounded,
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
        (TASK_UNITREE_G1_GROUNDED, "g1", unitree_g1_mimic_grounded()),
        (
            TASK_ROBO_PARTY_RP1_GROUNDED,
            "rp1",
            robo_party_rp1_mimic_grounded(),
        ),
        (TASK_BENI_STUNTS, "beni", beni_stunts()),
    ];

    for removed in [
        "Surprise-Mimic-Humanoid-Flat-v0",
        "Surprise-Mimic-Humanoid-Push-v0",
    ] {
        assert!(
            find_registered_task(removed).is_none(),
            "removed preset `{removed}` must not be registered"
        );
    }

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
        TrackingEnvCfg::flat().into_play(),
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
    assert_eq!(goal_dim, 278);
    assert_eq!(crit_dim, 417);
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
            TrackingEnvCfg::flat().into_play(),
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
    let cfg = unitree_g1_mimic_grounded().into_play();
    let mut expected_keys: Vec<String> = cfg
        .rewards
        .terms
        .iter()
        .map(|t| format!("reward/{}", t.name))
        .collect();
    expected_keys.extend([
        "tracking/joint_abs_err".to_owned(),
        "tracking/joint_signed_err".to_owned(),
        "energy/action_rate_sq".to_owned(),
    ]);
    let mut env = build_mimic_env(backend, cfg, &[2, 5], Mode::Eval, 7, &d)?;

    let act = Tensor::zeros([2, env.action_spec().dim], &d);
    let _ = env.step(&act)?;
    let drained = env.drain_metrics();

    for key in &expected_keys {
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
        TrackingEnvCfg::flat().into_play(),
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
        TrackingEnvCfg::flat().into_play(),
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
fn torso_clearance_and_push_robot_gating() -> TestResult<()> {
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

    // 1. Config without torso_clearance MUST NOT trigger torso_clearance termination.
    let mut no_clearance = crate::tracking_env_cfg::TrackingEnvCfg::flat();
    no_clearance.rewards.torso_clearance = None;
    no_clearance.terminations.torso_clearance = None;
    let model_flat = Model::from_spec(&spec)?;
    let opts_flat = build_mimic_env_options(Arc::clone(&lib), &model_flat, &device, None, None)?;
    let mut env_flat = ManagerBasedRlEnv::with_options(
        IdentityPhysicsBackend,
        model_flat,
        no_clearance.into_play(),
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

    // 2. Explicit torso_clearance + soft_landing config MUST enforce termination and emit rewards.
    let mut with_clearance = crate::tracking_env_cfg::TrackingEnvCfg::flat();
    with_clearance.motion.compute_settle_mask = true;
    with_clearance.rewards.torso_clearance = Some(surprise_lab::envs::WeightedTerm::new(
        -1.0,
        surprise_lab::envs::mdp::rewards::TorsoClearanceParams {
            margin: 0.014,
            linear: 0.08,
            quadratic: 0.16,
        },
    ));
    with_clearance.rewards.soft_landing = Some(surprise_lab::envs::WeightedTerm::new(
        1.0,
        crate::mdp::rewards::SoftLandingAbsorptionParams::default(),
    ));
    with_clearance.terminations.torso_clearance = Some(0.002);
    let model_beni = Model::from_spec(&spec)?;
    let opts_beni = build_mimic_env_options(Arc::clone(&lib), &model_beni, &device, None, None)?;
    let mut env_beni = ManagerBasedRlEnv::with_options(
        IdentityPhysicsBackend,
        model_beni,
        with_clearance.into_play(),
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

    // 3. enable_upright_push perturbs upright grounded worlds and skips inverted worlds.
    let mut push_typed = TrackingEnvCfg::flat();
    push_typed.enable_upright_push();
    let mut push_cfg = push_typed.into_env_cfg();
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
            TrackingEnvCfg::flat().into_play(),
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
            Mode::Eval => TrackingEnvCfg::flat().into_play(),
            Mode::Train => TrackingEnvCfg::flat().into_env_cfg(),
        };
        let mut ref_cfg = fast_cfg.clone();
        // Adding a non-binding wide clip forces `ObsManager::compute_group_vjp_dot` to skip
        // the `vjp_dot` fast path and differentiate the full 278-dim `motion_goal` output.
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

#[cfg(target_os = "macos")]
#[test]
fn fused_metal_tracking_reward_matches_burn_forward_and_autodiff_vjp() -> TestResult<()> {
    verify_fused_metal_tracking_reward(None)
}

#[cfg(target_os = "macos")]
#[test]
fn fused_metal_tracking_reward_mirrored_matches_burn_forward_and_autodiff_vjp() -> TestResult<()> {
    verify_fused_metal_tracking_reward(Some(&[false, true, true, false, true, false, false, true]))
}

#[cfg(target_os = "macos")]
fn verify_fused_metal_tracking_reward(mirrored_flags: Option<&[bool]>) -> TestResult<()> {
    use crate::mdp::commands::{EXTRA_MOTION_LIBRARY, MotionCommandParams};
    use surprise_lab::envs::{EnvState, EnvView, KinematicsLeaves};
    use surprise_lab::managers::{
        ActionManager, CommandManager, CompileContext, CompiledRewardTerm, RewardManager,
        compile_command_term, compile_fused_reward, compile_reward_term,
    };
    use surprise_lab::sensors::SensorManager;
    use surprise_lab::utils::geometry::Kinematics;

    register_plugin();
    let d = surprise_engine::ForestEngine::default_device()?;
    let model = Model::new()?;
    let mut cfg = unitree_g1_mimic_grounded();
    if mirrored_flags.is_some() {
        for term in &mut cfg.commands.terms {
            if term.func == crate::mdp::commands::FUNC_MOTION {
                let mut p: MotionCommandParams =
                    serde_json::from_value(term.params.clone()).unwrap_or_default();
                p.mirror_prob = 0.5;
                term.params = serde_json::to_value(&p)?;
            }
        }
    }
    let lib = Arc::new(fixture(&d)?);
    let actions = ActionManager::compile(&cfg.actions, &model, &d)?;
    let sensors = SensorManager::compile(&cfg.sensors, &model, None, cfg.sim.control_dt, &d)?;
    let kin = Kinematics::new(&model, &d)?;

    let mut extras: BTreeMap<String, Arc<dyn std::any::Any + Send + Sync>> = BTreeMap::new();
    extras.insert(EXTRA_MOTION_LIBRARY.to_owned(), lib);
    let mut commands = CommandManager::new();
    {
        let empty_cmds = CommandManager::new();
        let ctx_cmd = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &empty_cmds,
            dt: cfg.sim.control_dt,
            extras: &extras,
        };
        for entry in &cfg.commands.terms {
            let term = compile_command_term(&ctx_cmd, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), term);
        }
    }

    let n = 8usize;
    let starts: Vec<u32> = (0..n).map(|i| (i * 2 + 1) as u32).collect();
    if let Some(flags) = mirrored_flags {
        commands
            .get_mut::<MotionCommand>("motion")?
            .set_starts_with_mirror(starts, flags.to_vec())?;
    } else {
        commands
            .get_mut::<MotionCommand>("motion")?
            .set_starts(starts)?;
    }
    let _ = commands.reset_all(n, &model, Mode::Eval, 1.0, Key::seed(7), &d)?;

    let ctx = CompileContext {
        model: &model,
        device: &d,
        active_entity_name: "robot",
        actions: &actions,
        sensors: &sensors,
        terrain: None,
        commands: &commands,
        dt: cfg.sim.control_dt,
        extras: &extras,
    };
    let mut compiled = Vec::new();
    for entry in &cfg.rewards.terms {
        let (func, scale_by_dt, _) = compile_reward_term(&ctx, &entry.func, &entry.params)?;
        compiled.push(CompiledRewardTerm {
            name: entry.name.clone(),
            weight: entry.weight,
            scale_by_dt,
            func,
        });
    }
    let ref_mgr = RewardManager::new(compiled.clone())?;
    let mut fused_mgr = RewardManager::new(compiled)?;
    let fused_eval = compile_fused_reward(&ctx, &cfg.rewards.terms)?
        .ok_or("expected fused tracking reward evaluator for unitree_g1_mimic_grounded")?;
    fused_mgr.set_fused_evaluator(fused_eval);

    let nb = model.links.len() + 1;
    let nq = model.qpos();
    let nv = model.qvel();
    let nj = model.joints();
    let na = actions.action_dim();

    // Synthesize rich non-trivial kinematics spanning all 4 yaw quadrants, near-ground feet with
    // downward speeds, soft joint limit violations (both lo & hi), and term_barrier margins.
    let mut xpos_v = vec![0.0f32; n * nb * 3];
    let mut xquat_v = vec![0.0f32; n * nb * 4];
    let mut cvel_v = vec![0.0f32; n * nb * 6];
    let mut sub_v = vec![0.0f32; n * nb * 3];
    let mut qpos_v = vec![0.0f32; n * nq];
    let mut act_v = vec![0.0f32; n * na];
    let mut prev_act_v = vec![0.0f32; n * na];

    for w in 0..n {
        let wf = w as f32;
        for b in 0..nb {
            let bf = b as f32;
            let p_off = (w * nb + b) * 3;
            xpos_v[p_off] = 0.25 * (wf * 0.7 + bf * 0.3).sin();
            xpos_v[p_off + 1] = 0.25 * (wf * 0.5 - bf * 0.4).cos();
            // Keep some worlds low so foot_landing_impact proximity sigmoid is strongly active.
            xpos_v[p_off + 2] = if w % 2 == 0 {
                0.04 + 0.03 * (bf * 0.2).sin().abs()
            } else {
                0.45 + 0.15 * (bf * 0.3).cos()
            };

            sub_v[p_off] = 0.1 * (wf * 0.4 + bf * 0.1).cos();
            sub_v[p_off + 1] = -0.1 * (wf * 0.6 + bf * 0.2).sin();
            sub_v[p_off + 2] = 0.65 + 0.05 * (wf * 0.3).sin();

            // Span all 4 yaw quadrants across worlds + arbitrary roll/pitch per body.
            let yaw_ang = wf * 0.95 + bf * 0.17;
            let pitch_ang = 0.25 * (wf * 0.8 + bf * 0.31).sin();
            let roll_ang = 0.20 * (wf * 0.6 - bf * 0.23).cos();
            let (cy, sy) = ((yaw_ang * 0.5).cos(), (yaw_ang * 0.5).sin());
            let (cp, sp) = ((pitch_ang * 0.5).cos(), (pitch_ang * 0.5).sin());
            let (cr, sr) = ((roll_ang * 0.5).cos(), (roll_ang * 0.5).sin());
            let qw = cr * cp * cy + sr * sp * sy;
            let qx = sr * cp * cy - cr * sp * sy;
            let qy = cr * sp * cy + sr * cp * sy;
            let qz = cr * cp * sy - sr * sp * cy;
            let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
            let q_off = (w * nb + b) * 4;
            xquat_v[q_off] = qw / norm;
            xquat_v[q_off + 1] = qx / norm;
            xquat_v[q_off + 2] = qy / norm;
            xquat_v[q_off + 3] = qz / norm;

            let c_off = (w * nb + b) * 6;
            cvel_v[c_off] = 0.6 * (wf * 0.9 + bf * 0.2).sin();
            cvel_v[c_off + 1] = -0.5 * (wf * 0.7 - bf * 0.3).cos();
            cvel_v[c_off + 2] = 0.4 * (wf * 0.3 + bf * 0.5).sin();
            cvel_v[c_off + 3] = 0.3 * (wf * 0.5 + bf * 0.4).cos();
            cvel_v[c_off + 4] = -0.2 * (wf * 0.8 - bf * 0.1).sin();
            // Strong downward vertical velocity on even worlds to trigger foot_landing_impact relu.
            cvel_v[c_off + 5] = if w % 2 == 0 { -1.4 - 0.1 * wf } else { 0.3 };
        }

        let qb = w * nq;
        qpos_v[qb] = 0.1 * wf;
        qpos_v[qb + 1] = -0.05 * wf;
        // Alternate above/below ref height to exercise both + and - term_barrier height signs.
        qpos_v[qb + 2] = match w % 4 {
            0 => 0.35,
            1 => 1.25,
            2 => 0.76,
            _ => 0.20,
        };
        // Alternate tilted / upright root orientations for term_barrier tilt.
        let tilt = match w % 3 {
            0 => 0.95f32,
            1 => -0.85f32,
            _ => 0.05f32,
        };
        let (ct, st) = ((tilt * 0.5).cos(), (tilt * 0.5).sin());
        qpos_v[qb + 3] = ct;
        qpos_v[qb + 4] = st * 0.8;
        qpos_v[qb + 5] = st * 0.6;
        qpos_v[qb + 6] = 0.0;

        for j in 0..nj {
            let lo = model.soft[0][j] as f32;
            let hi = model.soft[1][j] as f32;
            qpos_v[qb + 7 + j] = match (w + j) % 3 {
                0 => hi + 0.15,
                1 => lo - 0.12,
                _ => 0.5 * (lo + hi),
            };
        }
        for j in 0..na {
            act_v[w * na + j] = 0.3 * ((wf * 0.7 + j as f32 * 0.2).sin());
            prev_act_v[w * na + j] = -0.2 * ((wf * 0.5 - j as f32 * 0.3).cos());
        }
    }

    let xpos = Tensor::from_data(TensorData::new(xpos_v.clone(), [n, nb, 3]), &d);
    let xquat = Tensor::from_data(TensorData::new(xquat_v, [n, nb, 4]), &d);
    let cvel = Tensor::from_data(TensorData::new(cvel_v, [n, nb, 6]), &d);
    let subtree_com = Tensor::from_data(TensorData::new(sub_v, [n, nb, 3]), &d);
    let qpos = Tensor::from_data(TensorData::new(qpos_v, [n, nq]), &d);
    let qvel = Tensor::zeros([n, nv], &d);
    let action = Tensor::from_data(TensorData::new(act_v, [n, na]), &d);
    let prev_action = Tensor::from_data(TensorData::new(prev_act_v, [n, na]), &d);
    let ctrl = Tensor::zeros([n, actions.num_actuators()], &d);
    let d_reward = Tensor::from_data(
        TensorData::new(vec![1.3f32, -0.7, 0.5, 2.1, -1.1, 0.0, 0.9, -0.4], [n]),
        &d,
    );

    let make_state = |q: Tensor<2>, prev_a: Tensor<2>| EnvState {
        qpos: q,
        qvel: qvel.clone(),
        warm: Tensor::zeros([n, nv], &d),
        previous: prev_a,
        friction: Tensor::ones([n], &d),
        com: Tensor::zeros([n, 3], &d),
        bias: Tensor::zeros([n, nj], &d),
        terrain_tiles: vec![0; n],
        steps: Tensor::zeros([n], &d),
    };

    let assert_close = |label: &str, got: &[f32], want: &[f32], tol: f32| -> TestResult<()> {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        let mut worst = (0usize, 0.0f32, 0.0f32);
        for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "{label}[{i}] non-finite: got={a}, want={b}"
            );
            let err = (a - b).abs();
            if err > max_err {
                max_err = err;
                worst = (i, a, b);
            }
        }
        assert!(
            max_err <= tol,
            "{label}: max abs diff {max_err} > {tol} at idx {} (got={}, want={})",
            worst.0,
            worst.1,
            worst.2
        );
        Ok(())
    };

    let mut scales = BTreeMap::new();
    scales.insert(cfg.rewards.terms[0].name.clone(), 2.5);
    scales.insert(cfg.rewards.terms[1].name.clone(), 0.0);

    for (is_post_step, cur_scales) in [(true, None), (false, Some(&scales))] {
        let prev_state = make_state(qpos.clone(), prev_action.clone());
        let next_state = make_state(qpos.clone(), action.clone());
        let fk_raw = KinematicsLeaves {
            xpos: xpos.clone(),
            xquat: xquat.clone(),
            cvel: cvel.clone(),
            subtree_com: subtree_com.clone(),
        };
        let raw_view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            cfg.sim.control_dt,
            100,
            &prev_state,
            &next_state,
            &action,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(1),
            &[],
            None,
            Some(&fk_raw),
            &kin,
        )
        .with_post_step(is_post_step);

        // 1. Forward + breakdown parity
        let fused_fwd = fused_mgr.compute(&raw_view, cur_scales, true)?;
        let ref_fwd = ref_mgr.compute(&raw_view, cur_scales, true)?;
        assert_close(
            "fwd.total",
            &floats(fused_fwd.total)?,
            &floats(ref_fwd.total)?,
            1e-5,
        )?;
        assert_eq!(fused_fwd.breakdown.len(), ref_fwd.breakdown.len());
        for ((fnm, ft), (rnm, rt)) in fused_fwd.breakdown.iter().zip(ref_fwd.breakdown.iter()) {
            assert_eq!(fnm, rnm);
            assert_close(
                &format!("breakdown.{fnm}"),
                &floats(ft.clone())?,
                &floats(rt.clone())?,
                1e-5,
            )?;
        }

        // 2. Analytical VJP vs Burn autodiff parity across ALL 7 gradient tensors
        let fused_vjp = fused_mgr
            .compute_vjp(&raw_view, cur_scales, &d_reward)?
            .ok_or("expected fused Metal VJP")?;

        let leaf_xpos = xpos.clone().inner().autodiff().require_grad();
        let leaf_xquat = xquat.clone().inner().autodiff().require_grad();
        let leaf_cvel = cvel.clone().inner().autodiff().require_grad();
        let leaf_sub = subtree_com.clone().inner().autodiff().require_grad();
        let leaf_qpos = qpos.clone().inner().autodiff().require_grad();
        let leaf_act = action.clone().inner().autodiff().require_grad();
        let leaf_prev = prev_action.clone().inner().autodiff().require_grad();

        let prev_diff = make_state(qpos.clone(), leaf_prev.clone());
        let next_diff = make_state(leaf_qpos.clone(), leaf_act.clone());
        let fk_diff = KinematicsLeaves {
            xpos: leaf_xpos.clone(),
            xquat: leaf_xquat.clone(),
            cvel: leaf_cvel.clone(),
            subtree_com: leaf_sub.clone(),
        };
        let diff_view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            cfg.sim.control_dt,
            100,
            &prev_diff,
            &next_diff,
            &leaf_act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(1),
            &[],
            None,
            Some(&fk_diff),
            &kin,
        )
        .with_post_step(is_post_step);

        let ref_diff = ref_mgr.compute(&diff_view, cur_scales, false)?;
        let loss = (ref_diff.total * d_reward.clone().inner()).sum();
        let grads = loss.backward();

        let ref_d_xpos = leaf_xpos
            .grad(&grads)
            .unwrap_or_else(|| xpos.zeros_like().inner());
        let ref_d_xquat = leaf_xquat
            .grad(&grads)
            .unwrap_or_else(|| xquat.zeros_like().inner());
        let ref_d_cvel = leaf_cvel
            .grad(&grads)
            .unwrap_or_else(|| cvel.zeros_like().inner());
        let ref_d_sub = leaf_sub
            .grad(&grads)
            .unwrap_or_else(|| subtree_com.zeros_like().inner());
        let ref_d_qpos = leaf_qpos
            .grad(&grads)
            .unwrap_or_else(|| qpos.zeros_like().inner());
        let ref_d_act = leaf_act
            .grad(&grads)
            .unwrap_or_else(|| action.zeros_like().inner());
        let ref_d_prev = leaf_prev
            .grad(&grads)
            .unwrap_or_else(|| prev_action.zeros_like().inner());

        assert_close(
            "vjp.d_xpos",
            &floats(fused_vjp.d_xpos)?,
            &floats(ref_d_xpos)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_xquat",
            &floats(fused_vjp.d_xquat)?,
            &floats(ref_d_xquat)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_cvel",
            &floats(fused_vjp.d_cvel)?,
            &floats(ref_d_cvel)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_subtree_com",
            &floats(fused_vjp.d_subtree_com)?,
            &floats(ref_d_sub)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_qpos",
            &floats(fused_vjp.d_qpos)?,
            &floats(ref_d_qpos)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_action",
            &floats(fused_vjp.d_action)?,
            &floats(ref_d_act)?,
            2e-4,
        )?;
        assert_close(
            "vjp.d_prev_action",
            &floats(fused_vjp.d_prev_action)?,
            &floats(ref_d_prev)?,
            2e-4,
        )?;
    }

    // 3. Non-finite `sanitize` parity: NaN in world 3 zeroes world 3 gradients without affecting others.
    let mut xpos_nan_v = xpos_v;
    let torso_id = model.torso + 1;
    xpos_nan_v[(3 * nb + torso_id) * 3] = f32::NAN;
    let xpos_nan = Tensor::from_data(TensorData::new(xpos_nan_v, [n, nb, 3]), &d);
    let prev_state = make_state(qpos.clone(), prev_action.clone());
    let next_state = make_state(qpos.clone(), action.clone());
    let fk_nan = KinematicsLeaves {
        xpos: xpos_nan,
        xquat: xquat.clone(),
        cvel: cvel.clone(),
        subtree_com: subtree_com.clone(),
    };
    let nan_view = EnvView::new(
        &model,
        &d,
        Mode::Eval,
        cfg.sim.control_dt,
        100,
        &prev_state,
        &next_state,
        &action,
        &ctrl,
        &actions,
        &commands,
        None,
        None,
        Key::seed(1),
        &[],
        None,
        Some(&fk_nan),
        &kin,
    )
    .with_post_step(true);
    let nan_vjp = fused_mgr
        .compute_vjp(&nan_view, None, &d_reward)?
        .ok_or("expected fused VJP for NaN sanitize check")?;
    let w3_xpos = floats(nan_vjp.d_xpos.slice_dim(0, 3..4))?;
    let w3_act = floats(nan_vjp.d_action.clone().slice_dim(0, 3..4))?;
    assert!(
        w3_xpos.iter().all(|&v| v == 0.0),
        "expected world 3 d_xpos to be zeroed on NaN total"
    );
    assert!(
        w3_act.iter().all(|&v| v == 0.0),
        "expected world 3 d_action to be zeroed on NaN total"
    );
    let w0_act = floats(nan_vjp.d_action.slice_dim(0, 0..1))?;
    assert!(
        w0_act.iter().any(|&v| v.abs() > 1e-4),
        "expected world 0 gradients to remain non-zero"
    );

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn fused_metal_tracking_obs_matches_burn_forward_and_autodiff_vjp() -> TestResult<()> {
    verify_fused_metal_tracking_obs(None)
}

#[cfg(target_os = "macos")]
#[test]
fn fused_metal_tracking_obs_mirrored_matches_burn_forward_and_autodiff_vjp() -> TestResult<()> {
    verify_fused_metal_tracking_obs(Some(&[false, true, true, false, true, false, false, true]))
}

#[cfg(target_os = "macos")]
fn verify_fused_metal_tracking_obs(mirrored_flags: Option<&[bool]>) -> TestResult<()> {
    use crate::mdp::commands::{EXTRA_MOTION_LIBRARY, MotionCommandParams};
    use burn::tensor::Bool;
    use surprise_lab::envs::{EnvState, EnvView, KinematicsLeaves};
    use surprise_lab::managers::{
        ActionManager, CommandManager, CompileContext, ObsHistory, ObsManager,
        compile_command_term, compile_fused_obs,
    };
    use surprise_lab::sensors::SensorManager;
    use surprise_lab::utils::geometry::Kinematics;

    register_plugin();
    let d = surprise_engine::ForestEngine::default_device()?;
    let mut model = Model::new()?;
    // Deliberately break default_pose symmetry on one joint when mirrored to exercise `goal_bias`.
    if mirrored_flags.is_some() {
        model.offset[0] += 0.07;
    }
    let mut cfg = unitree_g1_mimic_grounded();
    if mirrored_flags.is_some() {
        for term in &mut cfg.commands.terms {
            if term.func == crate::mdp::commands::FUNC_MOTION {
                let mut p: MotionCommandParams =
                    serde_json::from_value(term.params.clone()).unwrap_or_default();
                p.mirror_prob = 0.5;
                term.params = serde_json::to_value(&p)?;
            }
        }
    }
    let lib = Arc::new(fixture(&d)?);
    let actions = ActionManager::compile(&cfg.actions, &model, &d)?;
    let sensors = SensorManager::compile(&cfg.sensors, &model, None, cfg.sim.control_dt, &d)?;
    let kin = Kinematics::new(&model, &d)?;

    let mut extras: BTreeMap<String, Arc<dyn std::any::Any + Send + Sync>> = BTreeMap::new();
    extras.insert(EXTRA_MOTION_LIBRARY.to_owned(), lib);
    let mut commands = CommandManager::new();
    {
        let empty_cmds = CommandManager::new();
        let ctx_cmd = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &empty_cmds,
            dt: cfg.sim.control_dt,
            extras: &extras,
        };
        for entry in &cfg.commands.terms {
            let term = compile_command_term(&ctx_cmd, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), term);
        }
    }

    let n = 8usize;
    let starts: Vec<u32> = (0..n).map(|i| (i * 2 + 1) as u32).collect();
    if let Some(flags) = mirrored_flags {
        commands
            .get_mut::<MotionCommand>("motion")?
            .set_starts_with_mirror(starts, flags.to_vec())?;
    } else {
        commands
            .get_mut::<MotionCommand>("motion")?
            .set_starts(starts)?;
    }
    let _ = commands.reset_all(n, &model, Mode::Train, 1.0, Key::seed(19), &d)?;

    let ctx = CompileContext {
        model: &model,
        device: &d,
        active_entity_name: "robot",
        actions: &actions,
        sensors: &sensors,
        terrain: None,
        commands: &commands,
        dt: cfg.sim.control_dt,
        extras: &extras,
    };
    let ref_mgr = ObsManager::compile(&cfg.observations, &ctx)?;
    let mut fused_mgr = ObsManager::compile(&cfg.observations, &ctx)?;
    let fused_eval = compile_fused_obs(&ctx, &cfg.observations)?
        .ok_or("expected fused tracking obs evaluator for unitree_g1_mimic_grounded")?;
    fused_mgr.set_fused_evaluator(fused_eval);

    let nb = model.links.len() + 1;
    let nq = model.qpos();
    let nv = model.qvel();
    let nj = model.joints();
    let na = actions.action_dim();

    let mut xpos_v = vec![0.0f32; n * nb * 3];
    let mut xquat_v = vec![0.0f32; n * nb * 4];
    let mut qpos_v = vec![0.0f32; n * nq];
    let mut qvel_v = vec![0.0f32; n * nv];
    let mut prev_v = vec![0.0f32; n * na];
    let mut bias_v = vec![0.0f32; n * nj];
    let mut com_v = vec![0.0f32; n * 3];
    let mut fric_v = vec![0.0f32; n];

    for w in 0..n {
        let wf = w as f32;
        fric_v[w] = 0.45 + 0.1 * wf;
        for c in 0..3 {
            com_v[w * 3 + c] = 0.02 * ((wf * 0.7 + c as f32).sin());
        }
        for b in 0..nb {
            let bf = b as f32;
            let p_off = (w * nb + b) * 3;
            xpos_v[p_off] = 0.2 * (wf * 0.6 + bf * 0.2).sin();
            xpos_v[p_off + 1] = -0.15 * (wf * 0.4 - bf * 0.3).cos();
            xpos_v[p_off + 2] = 0.55 + 0.1 * (wf * 0.5 + bf * 0.1).sin();

            let yaw_ang = wf * 1.05 + bf * 0.19;
            let pitch_ang = 0.22 * (wf * 0.7 + bf * 0.27).sin();
            let roll_ang = 0.18 * (wf * 0.5 - bf * 0.21).cos();
            let (cy, sy) = ((yaw_ang * 0.5).cos(), (yaw_ang * 0.5).sin());
            let (cp, sp) = ((pitch_ang * 0.5).cos(), (pitch_ang * 0.5).sin());
            let (cr, sr) = ((roll_ang * 0.5).cos(), (roll_ang * 0.5).sin());
            let qw = cr * cp * cy + sr * sp * sy;
            let qx = sr * cp * cy - cr * sp * sy;
            let qy = cr * sp * cy + sr * cp * sy;
            let qz = cr * cp * sy - sr * sp * cy;
            let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
            let q_off = (w * nb + b) * 4;
            xquat_v[q_off] = qw / norm;
            xquat_v[q_off + 1] = qx / norm;
            xquat_v[q_off + 2] = qy / norm;
            xquat_v[q_off + 3] = qz / norm;
        }
        let qb = w * nq;
        qpos_v[qb] = 0.12 * wf;
        qpos_v[qb + 1] = -0.08 * wf;
        qpos_v[qb + 2] = 0.74 + 0.03 * wf.sin();
        let yaw_r = wf * 1.1 - 1.7;
        let tilt_r = 0.35 * (wf * 0.8).cos();
        let (cy, sy) = ((yaw_r * 0.5).cos(), (yaw_r * 0.5).sin());
        let (ct, st) = ((tilt_r * 0.5).cos(), (tilt_r * 0.5).sin());
        let qw = ct * cy;
        let qx = st * 0.6 * cy;
        let qy = st * 0.8 * cy;
        let qz = ct * sy;
        let rn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        qpos_v[qb + 3] = qw / rn;
        qpos_v[qb + 4] = qx / rn;
        qpos_v[qb + 5] = qy / rn;
        qpos_v[qb + 6] = qz / rn;
        for j in 0..nj {
            qpos_v[qb + 7 + j] = 0.25 * ((wf * 0.4 + j as f32 * 0.3).sin());
            bias_v[w * nj + j] = 0.005 * ((wf * 0.9 - j as f32 * 0.2).cos());
        }
        for v in 0..nv {
            qvel_v[w * nv + v] = 0.8 * ((wf * 0.5 + v as f32 * 0.25).cos());
        }
        for j in 0..na {
            prev_v[w * na + j] = -0.3 * ((wf * 0.6 + j as f32 * 0.17).sin());
        }
    }

    let xpos = Tensor::from_data(TensorData::new(xpos_v, [n, nb, 3]), &d);
    let xquat = Tensor::from_data(TensorData::new(xquat_v, [n, nb, 4]), &d);
    let cvel = Tensor::zeros([n, nb, 6], &d);
    let subtree_com = Tensor::zeros([n, nb, 3], &d);
    let qpos = Tensor::from_data(TensorData::new(qpos_v, [n, nq]), &d);
    let qvel = Tensor::from_data(TensorData::new(qvel_v, [n, nv]), &d);
    let prev = Tensor::from_data(TensorData::new(prev_v, [n, na]), &d);
    let bias = Tensor::from_data(TensorData::new(bias_v, [n, nj]), &d);
    let com = Tensor::from_data(TensorData::new(com_v, [n, 3]), &d);
    let friction = Tensor::from_data(TensorData::new(fric_v, [n]), &d);
    let zero_act = Tensor::zeros([n, na], &d);
    let zero_ctrl = Tensor::zeros([n, actions.num_actuators()], &d);

    let make_state = |q: Tensor<2>, v: Tensor<2>, p: Tensor<2>| EnvState {
        qpos: q,
        qvel: v,
        warm: Tensor::zeros([n, nv], &d),
        previous: p,
        friction: friction.clone(),
        com: com.clone(),
        bias: bias.clone(),
        terrain_tiles: vec![0; n],
        steps: Tensor::zeros([n], &d),
    };

    let raw_state = make_state(qpos.clone(), qvel.clone(), prev.clone());
    let raw_fk = KinematicsLeaves {
        xpos: xpos.clone(),
        xquat: xquat.clone(),
        cvel: cvel.clone(),
        subtree_com: subtree_com.clone(),
    };

    // 1. Forward parity in both Mode::Eval and Mode::Train (including exact Threefry noise) + skip_critic.
    let obs_key = Key::seed(777);
    for (mode, skip_group) in [
        (Mode::Eval, None),
        (Mode::Train, None),
        (Mode::Train, Some("critic")),
    ] {
        let view = EnvView::new(
            &model,
            &d,
            mode,
            cfg.sim.control_dt,
            100,
            &raw_state,
            &raw_state,
            &zero_act,
            &zero_ctrl,
            &actions,
            &commands,
            None,
            None,
            obs_key,
            &[],
            None,
            Some(&raw_fk),
            &kin,
        );
        let ref_out = ref_mgr.compute_filtered(&view, obs_key, skip_group)?;
        let fused_out = fused_mgr.compute_filtered(&view, obs_key, skip_group)?;
        assert_eq!(ref_out.len(), fused_out.len());
        for (name, ref_t) in &ref_out {
            let fused_t = fused_out
                .get(name)
                .ok_or_else(|| format!("missing fused group `{name}`"))?;
            assert_eq!(ref_t.dims(), fused_t.dims());
            let rv = floats(ref_t.clone())?;
            let fv = floats(fused_t.clone())?;
            let max_diff = rv
                .iter()
                .zip(fv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "fused obs forward mismatch for `{name}` ({mode:?}, skip={skip_group:?}): max_diff={max_diff}"
            );
        }
    }

    // 2. Analytical VJP parity for ("history", "goal") vs full Burn autodiff.
    let hist_dim = ref_mgr.group("history").map_or(0, |g| g.step_dim);
    let goal_dim = ref_mgr.group("goal").map_or(0, |g| g.step_dim);
    let d_hist_v: Vec<f32> = (0..n * hist_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 0.7)
        .collect();
    let d_goal_v: Vec<f32> = (0..n * goal_dim)
        .map(|i| ((i as f32) * 0.17).cos() * 0.5)
        .collect();
    let d_hist = Tensor::from_data(TensorData::new(d_hist_v, [n, hist_dim]), &d);
    let d_goal = Tensor::from_data(TensorData::new(d_goal_v, [n, goal_dim]), &d);

    let mut d_frames = BTreeMap::new();
    d_frames.insert("history".to_owned(), d_hist.clone());
    d_frames.insert("goal".to_owned(), d_goal.clone());

    let raw_view = EnvView::new(
        &model,
        &d,
        Mode::Train,
        cfg.sim.control_dt,
        100,
        &raw_state,
        &raw_state,
        &zero_act,
        &zero_ctrl,
        &actions,
        &commands,
        None,
        None,
        obs_key,
        &[],
        None,
        Some(&raw_fk),
        &kin,
    );
    let fused_vjp = fused_mgr
        .compute_vjp(&raw_view, &d_frames)?
        .ok_or("expected fused obs VJP")?;

    let q_leaf = qpos.clone().inner().autodiff().require_grad();
    let v_leaf = qvel.clone().inner().autodiff().require_grad();
    let p_leaf = prev.clone().inner().autodiff().require_grad();
    let xq_leaf = xquat.clone().inner().autodiff().require_grad();
    let diff_state = make_state(q_leaf.clone(), v_leaf.clone(), p_leaf.clone());
    let diff_fk = KinematicsLeaves {
        xpos: xpos.clone().inner().autodiff().require_grad(),
        xquat: xq_leaf.clone(),
        cvel: cvel.clone().inner().autodiff().require_grad(),
        subtree_com: subtree_com.clone().inner().autodiff().require_grad(),
    };
    let diff_view = EnvView::new(
        &model,
        &d,
        Mode::Train,
        cfg.sim.control_dt,
        100,
        &diff_state,
        &diff_state,
        &zero_act,
        &zero_ctrl,
        &actions,
        &commands,
        None,
        None,
        obs_key,
        &[],
        None,
        Some(&diff_fk),
        &kin,
    );
    let dot_hist =
        ref_mgr.compute_group_vjp_dot("history", &diff_view, obs_key.child(0), d_hist.inner())?;
    let dot_goal =
        ref_mgr.compute_group_vjp_dot("goal", &diff_view, obs_key.child(1), d_goal.inner())?;
    let grads = (dot_hist + dot_goal).backward();

    let check_close = |label: &str, got: Tensor<2>, exp: Tensor<2>| -> TestResult<()> {
        let gv = floats(got)?;
        let ev = floats(exp)?;
        let max_diff = gv
            .iter()
            .zip(ev.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "fused obs VJP `{label}` mismatch: max_diff={max_diff}"
        );
        Ok(())
    };
    check_close(
        "d_qpos",
        fused_vjp.d_qpos,
        q_leaf.grad(&grads).ok_or("missing ref d_qpos")?,
    )?;
    check_close(
        "d_qvel",
        fused_vjp.d_qvel,
        v_leaf.grad(&grads).ok_or("missing ref d_qvel")?,
    )?;
    check_close(
        "d_previous",
        fused_vjp.d_previous,
        p_leaf.grad(&grads).ok_or("missing ref d_previous")?,
    )?;
    let got_dxq = floats(
        fused_vjp
            .d_xquat
            .ok_or("expected d_xquat when d_goal is present")?
            .reshape([n * nb, 4]),
    )?;
    let exp_dxq = floats(
        xq_leaf
            .grad(&grads)
            .ok_or("missing ref d_xquat")?
            .reshape([n * nb, 4]),
    )?;
    let dxq_diff = got_dxq
        .iter()
        .zip(exp_dxq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        dxq_diff < 1e-4,
        "fused obs VJP `d_xquat` mismatch: max_diff={dxq_diff}"
    );

    // 3. Fused ObsHistory push & fold_history_grad_metal parity (mixed reset & non-reset worlds).
    let l = 10usize;
    let fd = 12usize;
    let f0 = Tensor::from_data(
        TensorData::new((0..n * fd).map(|i| (i as f32) * 0.1).collect(), [n, fd]),
        &d,
    );
    let mut h = ObsHistory::reset(f0, l)?;
    let f1 = Tensor::from_data(
        TensorData::new(
            (0..n * fd).map(|i| (i as f32) * -0.05 + 1.0).collect(),
            [n, fd],
        ),
        &d,
    );
    h = h.push(f1.clone());
    let flat = floats(h.flatten())?;
    let f1_v = floats(f1)?;
    for w in 0..n {
        for c in 0..fd {
            let got = flat[w * l * fd + (l - 1) * fd + c];
            let exp = f1_v[w * fd + c];
            assert!((got - exp).abs() < 1e-6, "ObsHistory::push tail mismatch");
        }
    }

    let inc_v: Vec<f32> = (0..n * l * fd).map(|i| ((i as f32) * 0.23).sin()).collect();
    let pend_v: Vec<f32> = (0..n * (l - 1) * fd)
        .map(|i| ((i as f32) * 0.31).cos())
        .collect();
    let reset_b: Vec<bool> = (0..n).map(|w| w % 3 == 0).collect();
    let inc = Tensor::from_data(TensorData::new(inc_v.clone(), [n, l * fd]), &d);
    let pend = Tensor::from_data(TensorData::new(pend_v.clone(), [n, (l - 1) * fd]), &d);
    let was_reset = Tensor::<1, Bool>::from_bool(TensorData::new(reset_b.clone(), [n]), &d);

    let (df_t, np_t) = surprise_engine::fold_history_grad_metal(
        Some(&inc),
        Some(&pend),
        Some(&was_reset),
        l,
        fd,
        n,
    )
    .ok_or("expected Metal fold_history_grad")?;
    let df_got = floats(df_t)?;
    let np_got = floats(np_t)?;
    for w in 0..n {
        for c in 0..fd {
            if reset_b[w] {
                let mut exp = 0.0f32;
                for k in 0..l {
                    exp += inc_v[w * l * fd + k * fd + c];
                }
                for k in 0..(l - 1) {
                    exp += pend_v[w * (l - 1) * fd + k * fd + c];
                }
                assert!(
                    (df_got[w * fd + c] - exp).abs() < 1e-5,
                    "fold_history_grad reset d_frame mismatch"
                );
                for k in 0..(l - 1) {
                    assert_eq!(np_got[w * (l - 1) * fd + k * fd + c], 0.0);
                }
            } else {
                let exp_df = inc_v[w * l * fd + (l - 1) * fd + c]
                    + pend_v[w * (l - 1) * fd + (l - 2) * fd + c];
                assert!(
                    (df_got[w * fd + c] - exp_df).abs() < 1e-5,
                    "fold_history_grad non-reset d_frame mismatch"
                );
                for k in 0..(l - 1) {
                    let exp_np = inc_v[w * l * fd + k * fd + c]
                        + if k > 0 {
                            pend_v[w * (l - 1) * fd + (k - 1) * fd + c]
                        } else {
                            0.0
                        };
                    assert!(
                        (np_got[w * (l - 1) * fd + k * fd + c] - exp_np).abs() < 1e-5,
                        "fold_history_grad non-reset pending mismatch"
                    );
                }
            }
        }
    }

    Ok(())
}

#[test]
fn motion_command_mirror_snapshot_splice_and_drain_preserve_flags() -> TestResult<()> {
    use crate::mdp::commands::MotionCommandParams;
    use burn::tensor::Bool;
    use surprise_lab::managers::CommandTerm;

    let d = Device::default();
    let model = Model::new()?;
    let lib = Arc::new(fixture(&d)?);
    let params = MotionCommandParams {
        mirror_prob: 0.5,
        ..MotionCommandParams::default()
    };
    let mut cmd = MotionCommand::new(lib, &model, &params, &d)?;
    assert!(cmd.mirror_enabled());

    cmd.set_starts_with_mirror(vec![0, 2, 4, 6], vec![false, true, false, true])?;
    let _ = cmd.reset_all(4, &model, Mode::Train, 1.0, Key::seed(1), &d)?;
    assert_eq!(cmd.mirrored_vec()?, vec![false, true, false, true]);

    // Step once and verify window sample readback preserves per-world mirror flags.
    let no_done: Tensor<1, Bool> = Tensor::from_data(TensorData::new(vec![false; 4], [4]), &d);
    cmd.step(&no_done, Mode::Train, 1.0, Key::seed(2), &d)?;
    let (frames, mirrored) = cmd.drain_window_samples();
    assert_eq!(frames, vec![0, 2, 4, 6]);
    assert_eq!(mirrored, vec![false, true, false, true]);

    // Snapshot a fresh pool with inverted mirror flags and splice worlds 0 & 3 only.
    let mut pool = MotionCommand::new(cmd.library().clone(), &model, &params, &d)?;
    pool.prepare_reset_samples(&[8, 10, 12, 14], &[true, false, true, false])?;
    let _ = pool.reset_all(4, &model, Mode::Train, 1.0, Key::seed(3), &d)?;
    let snap = pool.snapshot();
    let splice_mask: Tensor<1, Bool> =
        Tensor::from_data(TensorData::new(vec![true, false, false, true], [4]), &d);
    assert!(cmd.splice_from_snapshot(&splice_mask, &snap, &d)?);
    assert_eq!(cmd.frames_vec()?, vec![8, 3, 5, 14]);
    assert_eq!(cmd.mirrored_vec()?, vec![true, true, false, false]);
    Ok(())
}

#[test]
fn motion_sampling_groups_resolve_exact_prior_and_reject_unmatched() -> TestResult<()> {
    use crate::mdp::commands::{IntraGroupBalance, MotionSamplingCfg, MotionSamplingGroup};
    use crate::motion::MotionLibrary;

    let d = Device::default();
    let model = Model::new()?;
    let pose = {
        let mut q = vec![0.0_f64; model.qpos()];
        q[2] = 0.78;
        q[3] = 1.0;
        q
    };
    let lib = MotionLibrary::from_poses(
        &[
            ("lafan1/walk1", vec![pose.clone(); 400]),         // 8 bins
            ("omnixtreme/flip_short", vec![pose.clone(); 50]), // 1 bin
            ("omnixtreme/flip_long", vec![pose.clone(); 150]), // 3 bins
            ("stand_balance/idle", vec![pose; 50]),            // 1 bin
        ],
        &model,
        &d,
    )?;

    // 70% lafan1, 20% omnixtreme (uniform per clip -> 10% each), 10% stand_balance.
    let cfg = MotionSamplingCfg::weighted_groups([
        MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
        MotionSamplingGroup::new("omnixtreme", ["omnixtreme/*"], 0.20)
            .with_intra_group(IntraGroupBalance::UniformClips),
        MotionSamplingGroup::new("stand_balance", ["stand_balance/*"], 0.10),
    ]);
    let prior = cfg
        .resolve_bin_prior(&lib, 50)?
        .ok_or("expected non-uniform bin prior")?;
    assert_eq!(prior.len(), 13);
    let sum: f32 = prior.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    let lafan_mass: f32 = prior[0..8].iter().sum();
    let flip_short_mass: f32 = prior[8];
    let flip_long_mass: f32 = prior[9..12].iter().sum();
    let stand_mass: f32 = prior[12];
    assert!((lafan_mass - 0.70).abs() < 1e-4, "lafan={lafan_mass}");
    assert!(
        (flip_short_mass - 0.10).abs() < 1e-4,
        "flip_short={flip_short_mass}"
    );
    assert!(
        (flip_long_mass - 0.10).abs() < 1e-4,
        "flip_long={flip_long_mass}"
    );
    assert!((stand_mass - 0.10).abs() < 1e-4, "stand={stand_mass}");

    // Typo in group pattern must fail fast when unmatched_weight is None.
    let typo = MotionSamplingCfg::weighted_groups([
        MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
        MotionSamplingGroup::new("typo", ["omniextreme/*"], 0.20),
        MotionSamplingGroup::new("stand", ["stand_balance/*"], 0.10),
    ]);
    assert!(typo.resolve_bin_prior(&lib, 50).is_err());

    // Providing unmatched_weight allows unmatched clips cleanly.
    let with_fallback = typo.with_unmatched_weight(0.20);
    let fb_prior = with_fallback
        .resolve_bin_prior(&lib, 50)?
        .ok_or("expected fallback prior")?;
    assert!((fb_prior.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn motion_library_load_for_model_discovers_nested_subdirs_and_loads_50hz_npz() -> TestResult<()> {
    use crate::motion::MotionLibrary;
    use crate::npz::encode_test_npz;

    let d = Device::default();
    let model = Model::new()?;
    let root = std::env::temp_dir().join(format!(
        "surprise_mimic_nested_npz_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("lafan1"))?;
    std::fs::create_dir_all(root.join("stand_balance"))?;
    std::fs::create_dir_all(root.join(".hidden"))?;

    let mut p0 = vec![0.0_f64; model.qpos()];
    p0[2] = 0.78;
    p0[3] = 1.0;
    let mut p1 = p0.clone();
    p1[0] = 0.02;
    let npz_bytes = encode_test_npz(&[p0, p1], Some(50.0));

    std::fs::write(root.join("lafan1/walk1.npz"), &npz_bytes)?;
    std::fs::write(root.join("stand_balance/idle.npz"), &npz_bytes)?;
    std::fs::write(root.join(".hidden/skip.npz"), &npz_bytes)?;
    // Legacy CSV files must be ignored now that MotionLibrary only loads preprocessed 50 Hz NPZ.
    std::fs::write(root.join("legacy_ignored.csv"), "0,0,0\n")?;

    let loaded = MotionLibrary::load_for_model(&root, &model, &d);
    let _ = std::fs::remove_dir_all(&root);
    let lib = loaded?;
    let names: Vec<&str> = lib.clips.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, vec!["lafan1/walk1", "stand_balance/idle"]);
    assert_eq!(lib.frames, 4);
    Ok(())
}

#[test]
fn python_convert_csv_to_npz_roundtrips_into_motion_library() -> TestResult<()> {
    use crate::motion::MotionLibrary;
    use std::fmt::Write as _;
    use std::path::Path;
    use std::process::Command;

    let d = Device::default();
    let model = Model::new()?;
    let base = std::env::temp_dir().join(format!(
        "surprise_mimic_py_conv_test_{}",
        std::process::id()
    ));
    let csv_dir = base.join("csv");
    let npz_dir = base.join("npz");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(csv_dir.join("lafan1"))?;

    // Write a 30 Hz xyzw CSV clip (4 frames -> 0.1s -> 5 frames at 50 Hz).
    let mut csv = String::new();
    for f in 0..4 {
        let _ = write!(csv, "{:.4},0.0,0.78,0.0,0.0,0.0,1.0", f as f64 * 0.03);
        for _ in 0..model.joints() {
            csv.push_str(",0.0");
        }
        csv.push('\n');
    }
    std::fs::write(csv_dir.join("lafan1/sample.csv"), &csv)?;

    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/convert_csv_to_npz.py");
    let status = Command::new("python3")
        .arg(&script)
        .arg(&csv_dir)
        .arg(&npz_dir)
        .status()?;
    assert!(status.success(), "tools/convert_csv_to_npz.py failed");

    let loaded = MotionLibrary::load_for_model(&npz_dir, &model, &d);
    let _ = std::fs::remove_dir_all(&base);
    let lib = loaded?;
    assert_eq!(lib.clips.len(), 1);
    assert_eq!(lib.clips[0].name, "lafan1/sample");
    // 4 frames @ 30 Hz spans 0.10 s -> 6 inclusive 50 Hz samples [0.00..=0.10] (mjlab convention).
    assert_eq!(lib.clips[0].frames, 6);
    Ok(())
}
