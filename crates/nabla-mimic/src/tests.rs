use crate::{Mode, MotionLibrary, State, TrackingTask, fixture::fixture};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
use burn::tensor::{Device, Tensor, TensorData};
use nabla_random::{Key, Keys};

fn small_task(device: &Device) -> Result<TrackingTask> {
    Ok(TrackingTask::new(fixture(device)?, device)?)
}

fn floats<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    Ok(tensor.try_into_data()?.try_into_vec::<f32>()?)
}

#[test]
fn static_actor_goal_keeps_channel_frame_and_batch_order() -> Result<()> {
    let task = small_task(&Device::flex())?;
    let frames = [13, 1, 15, 13];
    let goals = floats(task.static_actor_goal(&frames)?)?;
    for (row, frame) in goals.as_chunks::<680>().0.iter().zip(frames) {
        let expected = (0..10)
            .flat_map(|t| {
                (0..68).map(move |channel| (frame + t).min(15) as f32 + channel as f32 / 128.)
            })
            .collect::<Vec<_>>();
        assert_eq!(row.as_slice(), expected);
    }
    assert!(task.static_actor_goal(&[16]).is_err());
    Ok(())
}

#[test]
fn sensor_noise_replays_from_reset_and_follows_each_world() -> Result<()> {
    let task = small_task(&Device::flex())?;
    let key = Key::seed(45);
    let reset = task.reset(&[3, 3], Mode::Train, key)?;
    let step = |s: &State| {
        task.advance(
            s,
            &s.previous,
            (s.qpos.clone(), s.qvel.clone(), s.warm.clone()),
            Mode::Train,
        )
    };
    let last = |s: &State| floats(s.history.clone().slice_dim(1, 9..10));
    let first = step(&reset)?;
    let second = step(&first)?;
    let replay = step(&step(&reset)?)?;
    assert_eq!(second.noise_keys.words()?, replay.noise_keys.words()?);
    assert_eq!(last(&second)?, last(&replay)?);
    assert_ne!(last(&first)?, last(&second)?);
    let reset = task.reset(&[3, 3], Mode::Eval, key)?;
    let values = last(&step(&reset)?)?;
    assert_ne!(values[..93], values[93..]);
    let mut swapped = reset;
    let mut keys = swapped.noise_keys.words()?;
    keys.swap(0, 1);
    swapped.noise_keys = Keys::from_words(&keys, &swapped.qpos.device());
    let swapped = last(&step(&swapped)?)?;
    assert_eq!(values[..93], swapped[93..]);
    assert_eq!(values[93..], swapped[..93]);
    Ok(())
}

#[test]
fn tracking_observations_and_rewards() -> Result<()> {
    let device = Device::flex();
    check_tracking(small_task(&device)?, &device)
}

fn check_tracking(task: TrackingTask, device: &Device) -> Result<()> {
    let key = Key::seed(239);
    let state = task.reset(&[0, 13], Mode::Eval, key)?;
    let obs = task.observe(&state, Mode::Eval, key)?;
    assert_eq!(obs.history.dims(), [2, 930]);
    assert_eq!(obs.goal.dims(), [2, 686]);
    assert_eq!(obs.critic.dims(), [2, 825]);
    let goal = floats(obs.goal)?;
    assert_eq!(goal[612], 9.);
    assert_eq!(goal[686 + 612], 15.);
    let reference = task.reset(&[1, 14], Mode::Eval, key)?;
    let action = Tensor::zeros([2, 29], device);
    let next = task.advance(
        &state,
        &action,
        (reference.qpos, reference.qvel, state.warm.clone()),
        Mode::Eval,
    )?;
    let reward = floats(task.reward(&state, &next, &action)?.values)?;
    for row in reward.as_chunks::<8>().0 {
        for (i, value) in row.iter().take(6).enumerate() {
            let expected = if i < 4 { 0.02 } else { 0.01 };
            assert!((value - expected).abs() < 1e-6);
        }
    }
    let frames = Tensor::from_data([1i32, 14], device);
    let expected = task.library().bodies.clone().select(0, frames);
    let error = (task.bodies(&next)? - expected)
        .abs()
        .max()
        .into_scalar::<f32>();
    assert!(error < 2e-6, "body error {error}");
    let noise =
        || -> Result<Vec<f32>> { floats(task.observe(&state, Mode::Train, Key::seed(599))?.goal) };
    assert_eq!(noise()?, noise()?);
    let (terminated, truncated) = task.ends(&next)?;
    assert_eq!(
        terminated.try_into_data()?.try_into_vec_as::<bool>()?,
        [false; 2]
    );
    assert_eq!(
        truncated.try_into_data()?.try_into_vec_as::<bool>()?,
        [false; 2]
    );
    let (error, fall) = task.eval_errors(&next)?;
    assert_eq!(error.abs().max().into_scalar::<f32>(), 0.);
    assert!(fall.iter().all(Option::is_none));
    Ok(())
}

#[test]
#[ignore = "requires all 40 official G1 LAFAN1 motion files (LAFAN1_G1_DIR)"]
fn full_corpus_matches_mujoco_reference() -> Result<()> {
    let dir = std::env::var("LAFAN1_G1_DIR")?;
    let device = Device::flex();
    let lib = MotionLibrary::load(std::path::Path::new(&dir), &device)?;
    assert_eq!(lib.frames, 441_120);
    assert_eq!(lib.clips.len(), 40);
    assert_eq!(lib.clips[0].name, "dance1_subject1");
    assert_eq!(lib.clips[0].frames, 6574);
    assert_eq!(lib.valid_frames().iter().filter(|&&b| b).count(), 441080);
    let qp = floats(lib.qpos.clone().slice_dim(0, 123..124))?;
    assert!((qp[2] - 0.8008058).abs() < 1e-6);
    let body = floats(lib.bodies.clone().slice_dim(0, 123..124).slice_dim(1, 3..4))?;
    let expected = [
        -0.05396311,
        0.130_522_9,
        0.05133731,
        0.992_957_23,
        0.00307092,
        0.03461895,
        0.11326099,
        0.0000268267,
        -0.000_424_243,
        -0.000559456,
        0.0011708621,
        -0.0041372625,
        -0.0002606084,
    ];
    for (a, b) in body.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    let task = TrackingTask::new(lib, &device)?;
    for clip in &task.library().clips {
        let end = clip.start + clip.frames - 1;
        let frames = [clip.start, end - 2, end];
        let actual = floats(task.static_actor_goal(&frames)?)?;
        for (row, frame) in actual.as_chunks::<680>().0.iter().zip(frames) {
            let count = 10.min(end - frame + 1) as usize;
            let start = frame as usize;
            let reference = floats(
                task.library()
                    .goal
                    .clone()
                    .slice_dim(0, start..start + count),
            )?;
            for (step, features) in row.as_chunks::<68>().0.iter().enumerate() {
                let offset = step.min(count - 1) * 68;
                assert_eq!(features, &reference[offset..offset + 68], "{}", clip.name);
            }
        }
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct JaxOracle {
    value: f64,
    terms: [f32; 8],
    penalty: f64,
    anchor: [f32; 6],
    critic_root_anchor: [f32; 13],
    dq: Vec<f32>,
    dv: Vec<f32>,
    da: Vec<f32>,
}

fn official_gradients(task: TrackingTask, device: &Device) -> Result<()> {
    let oracle: JaxOracle = serde_json::from_str(include_str!("../tests/golden/tracking.json"))?;
    let cmp = |actual: Vec<f32>, expected: &[f32], tol: f32| {
        assert_eq!(actual.len(), expected.len());
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < tol, "maximum error {error}, expected {tol}");
    };
    let key = Key::seed(7);
    let state = task.reset(&[4], Mode::Eval, key)?;
    let mut qp = floats(task.library().qpos.clone().slice_dim(0, 5..6))?;
    for (i, x) in [(0, 0.13), (2, 0.11), (10, 0.27), (24, -0.09)] {
        qp[i] += x;
    }
    let mut qv = floats(task.library().qvel.clone().slice_dim(0, 5..6))?;
    for (i, v) in qv.iter_mut().enumerate() {
        *v += 0.07 * (i as f32).cos();
    }
    let q = Tensor::from_data(TensorData::new(qp, [1, 36]), device).require_grad();
    let v = Tensor::from_data(TensorData::new(qv, [1, 35]), device).require_grad();
    let actions: Vec<_> = (0..29).map(|i| -0.12f32 + i as f32 * 0.31 / 28.).collect();
    let a = Tensor::from_data(TensorData::new(actions, [1, 29]), device).require_grad();
    let next = task.advance(
        &state,
        &a,
        (q.clone(), v.clone(), state.warm.clone()),
        Mode::Eval,
    )?;
    let terms = task.reward(&state, &next, &a)?;
    cmp(floats(terms.values.clone())?, &oracle.terms, 1e-6);
    let penalty = task.penalty(&next)?;
    assert!((f64::from(penalty.clone().into_scalar::<f32>()) - oracle.penalty).abs() < 1e-6);
    let obs = task.observe(&next, Mode::Eval, key)?;
    cmp(
        floats(obs.goal.slice_dim(1, 680..686))?,
        &oracle.anchor,
        3e-6,
    );
    cmp(
        floats(obs.critic.slice_dim(1, 779..792))?,
        &oracle.critic_root_anchor,
        3e-6,
    );
    let value = (terms.total()? + penalty).sum();
    assert!((f64::from(value.clone().into_scalar::<f32>()) - oracle.value).abs() < 1e-6);
    let grads = value.backward();
    for (var, expected) in [(&q, oracle.dq), (&v, oracle.dv), (&a, oracle.da)] {
        cmp(
            floats(var.grad(&grads).ok_or("missing tracking gradient")?)?,
            &expected,
            7e-6,
        );
    }
    Ok(())
}

#[test]
fn official_mjx_tracking_vjp_cpu() -> Result<()> {
    let device = Device::flex().autodiff();
    official_gradients(small_task(&device)?, &device)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn official_mjx_tracking_vjp_metal() -> Result<()> {
    let device = nabla_engine::ForestEngine::default_device()?.autodiff();
    official_gradients(small_task(&device)?, &device)
}

#[test]
fn scored_evaluation_reuses_actor_inputs_and_fall_flags() -> Result<()> {
    let device = &Device::flex();
    let task = small_task(device)?;
    let key = Key::seed(19);
    let frames = (0..40).map(|i| (i * 7) % 16).collect::<Vec<u32>>();
    let mut state = task.reset(&frames, Mode::Eval, key)?;
    let obs = task.observe(&state, Mode::Eval, key)?;
    let (history, goal) = task.eval_actor_inputs(&state)?;
    assert_eq!(floats(history)?, floats(obs.history)?);
    assert_eq!(floats(goal)?, floats(obs.goal)?);

    let mut q = floats(state.qpos)?;
    let mut v = floats(state.qvel)?;
    for (i, (q, v)) in q
        .as_chunks_mut::<36>()
        .0
        .iter_mut()
        .zip(v.as_chunks_mut::<35>().0)
        .enumerate()
    {
        match i % 6 {
            1 => q[2] += 0.5,
            2 => q[3..7].copy_from_slice(&[0., 1., 0., 0.]),
            3 => {
                q[2] += 0.5;
                q[3..7].copy_from_slice(&[0., 1., 0., 0.]);
            }
            4 => v[0] = f32::NAN,
            5 => v[0] = f32::INFINITY,
            _ => {}
        }
    }
    state.qpos = Tensor::from_data(TensorData::new(q, [40, 36]), device);
    state.qvel = Tensor::from_data(TensorData::new(v, [40, 35]), device);
    let (term, trunc) = task.ends(&state)?;
    let (_, causes) = task.eval_errors(&state)?;
    let term = term.try_into_data()?.try_into_vec_as::<bool>()?;
    let trunc = trunc.try_into_data()?.try_into_vec_as::<bool>()?;
    for (i, &f) in frames.iter().enumerate() {
        assert_eq!(term[i], causes[i].is_some());
        assert_eq!(trunc[i], f >= task.library().clip_end(f)?);
    }
    Ok(())
}

#[test]
fn task_state_and_action_gradients_match_finite_difference() -> Result<()> {
    let device = Device::flex().autodiff();
    check_gradients(small_task(&device)?, &device)
}

fn check_gradients(task: TrackingTask, d: &Device) -> Result<()> {
    let key = Key::seed(29);
    let state = task.reset(&[2], Mode::Eval, key)?;
    let objective = |qpos: Tensor<2>, action: &Tensor<2>| -> Result<Tensor<1>> {
        let next = task.advance(
            &state,
            action,
            (qpos, state.qvel.clone(), state.warm.clone()),
            Mode::Eval,
        )?;
        let (history, goal) = task.eval_actor_inputs(&next)?;
        Ok(task.reward(&state, &next, action)?.total()?
            + task.penalty(&next)?
            + (history.sum() + goal.slice_dim(1, 680..686).sum()) * 0.001)
    };
    let direction = |size, index| {
        let mut values = vec![0f32; size];
        values[index] = 1.;
        Tensor::from_data(TensorData::new(values, [1, size]), d)
    };
    let qdir = direction(36, 10);
    let adir = direction(29, 12);
    let qp = state.qpos.clone() + qdir.clone() * 0.11;
    let action = Tensor::full([1, 29], 0.14, d);
    let qvar = qp.clone().require_grad();
    let avar = action.clone().require_grad();
    let grads = objective(qvar.clone(), &avar)?.backward();
    let qgrad = qvar
        .grad(&grads)
        .ok_or("missing pose gradient")?
        .into_data()
        .try_into_vec::<f32>()?[10];
    let agrad = avar
        .grad(&grads)
        .ok_or("missing action gradient")?
        .into_data()
        .try_into_vec::<f32>()?[12];
    let scalar = |qp, a| -> Result<f32> { Ok(objective(qp, &a)?.into_scalar()) };
    let h = 0.001;
    let qfd = (scalar(qp.clone() + qdir.clone() * h, action.clone())?
        - scalar(qp.clone() - qdir * h, action.clone())?)
        / (2. * h);
    let afd = (scalar(qp.clone(), action.clone() + adir.clone() * h)?
        - scalar(qp, action - adir * h)?)
        / (2. * h);
    assert!(
        (qgrad - qfd).abs() < 4e-5,
        "pose derivative {qgrad} versus {qfd}"
    );
    assert!(
        (agrad - afd).abs() < 4e-5,
        "action derivative {agrad} versus {afd}"
    );
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn g1_forest_engine(device: &Device) -> Result<nabla_engine::ForestEngine> {
    let model: nabla_model::EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))?;
    let layout = nabla_layout::Layout::from_model(&model, "torso_link")
        .map_err(|e| crate::Error::Invalid(e.to_string()))?;
    Ok(nabla_engine::ForestEngine::from_model(
        device, &model, &layout,
    )?)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn tracking_and_gradients_on_cubecl_metal() -> Result<()> {
    use nabla_engine::ForestEngine;
    use std::sync::Arc;

    let device = ForestEngine::default_device()?;
    let engine = Arc::new(g1_forest_engine(&device)?);
    check_tracking(small_task(&device)?, &device)?;
    check_tracking(
        small_task(&device)?.with_forest_engine(engine.clone()),
        &device,
    )?;
    let autodiff = device.autodiff();
    check_gradients(small_task(&autodiff)?.with_forest_engine(engine), &autodiff)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn tracked_body_adjoints_match_tensor_kinematics() -> Result<()> {
    use nabla_engine::{Domain, ForestEngine, Kinematics, State};

    let device = ForestEngine::default_device()?;
    let engine = g1_forest_engine(&device)?;
    let task = small_task(&device)?;
    let mut state = task.reset(&[2, 9], Mode::Train, Key::seed(31))?;
    let physical = State {
        qpos: state.qpos.clone(),
        qvel: state.qvel.clone(),
        warm: state.warm.clone(),
    };
    let domain = Domain {
        friction: state.friction.clone(),
        com: state.com.clone(),
    };
    let weights = (0..2 * 14 * 13).map(|i| (i as f32 * 0.13).sin()).collect();
    let weights = Tensor::from_data(TensorData::new(weights, [2, 14, 13]), &device);
    state.qpos = state.qpos.autodiff().require_grad();
    state.qvel = state.qvel.autodiff().require_grad();
    let reference = (task.bodies(&state)? * weights.clone()).sum().backward();

    let k = engine.kinematics(&physical, &domain)?;
    let pos = k.xpos.autodiff().require_grad();
    let rot = k.xquat.autodiff().require_grad();
    let vel = k.cvel.autodiff().require_grad();
    let com = k.subtree_com.autodiff().require_grad();
    let bodies = task.tracked_bodies(pos.clone(), rot.clone(), vel.clone(), com.clone());
    let grads = (bodies * weights).sum().backward();
    let (dq, dv) = engine.kinematics_vjp(
        &physical,
        &domain,
        &Kinematics {
            qpos: k.qpos.zeros_like(),
            xpos: pos.grad(&grads).ok_or("body positions")?,
            xquat: rot.grad(&grads).ok_or("body orientations")?,
            cvel: vel.grad(&grads).ok_or("body velocities")?,
            subtree_com: com.grad(&grads).ok_or("subtree centers of mass")?,
        },
    )?;
    for (actual, expected) in [
        (
            dq,
            state.qpos.grad(&reference).ok_or("generalized positions")?,
        ),
        (
            dv,
            state
                .qvel
                .grad(&reference)
                .ok_or("generalized velocities")?,
        ),
    ] {
        let error = (actual - expected).abs().max().into_scalar::<f32>();
        assert!(error < 5e-5, "maximum absolute error {error}");
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn fused_rotation_matches_tensor_vjp() -> Result<()> {
    use crate::geometry::angle_squared;
    use nabla_engine::ForestEngine;

    let device = ForestEngine::default_device()?;
    let engine = g1_forest_engine(&device)?;
    let d = &device.autodiff();

    let lhs = Tensor::from_data(
        TensorData::new(
            (0..84)
                .map(|i| ((i + 1) as f32 * 0.51).sin())
                .collect::<Vec<_>>(),
            [21, 4],
        ),
        d,
    )
    .require_grad();
    let rhs = Tensor::from_data(
        TensorData::new(
            (0..84)
                .map(|i| ((i + 9) as f32 * 0.83).cos())
                .collect::<Vec<_>>(),
            [21, 4],
        ),
        d,
    )
    .require_grad();
    let expected = angle_squared(&lhs, &rhs).squeeze_dim::<1>(1);
    let actual = engine.rotation_error(&lhs.clone().inner(), &rhs.clone().inner())?;
    assert!((expected.clone() - actual).abs().max().into_scalar::<f32>() < 1e-5);
    let weights = Tensor::from_data(
        TensorData::new(
            (0..21).map(|i| (i as f32 * 0.7).cos()).collect::<Vec<_>>(),
            [21],
        ),
        d,
    );
    let baseline = (expected * weights.clone()).sum().backward();
    let (dl, dr) =
        engine.rotation_error_vjp(&lhs.clone().inner(), &rhs.clone().inner(), &weights.inner())?;
    for (actual, input) in [(dl, lhs), (dr, rhs)] {
        let expected = input.grad(&baseline).ok_or("rotation error gradient")?;
        assert!((expected - actual).abs().max().into_scalar::<f32>() < 3e-5);
    }
    Ok(())
}

// Reference samples from JAX partitionable Threefry with the upstream key tree.
// World 17 and step 12 exercise both the world-major and flat action counters.
#[cfg(feature = "metal")]
#[test]
fn metal_tracking_noise_matches_jax() -> Result<()> {
    let d = nabla_engine::ForestEngine::default_device()?;
    let task = small_task(&d)?;
    let kr = Key::seed(42).child(0).child(0).child(1);
    let key = Key::seed(42)
        .child(0)
        .child(0)
        .child(0)
        .child(1)
        .child(1)
        .child(12);
    let frames = [0; 18];
    let state = task.reset(&frames, Mode::Train, kr.child(1))?;
    let clean = task.reset(&frames, Mode::Eval, kr.child(1))?;
    let near = |got: &[f32], expected: &[f32]| {
        assert_eq!(got.len(), expected.len());
        for (&a, &b) in got.iter().zip(expected) {
            assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        }
    };
    let dq = floats(state.qpos.clone() - clean.qpos.clone())?;
    near(
        &dq[17 * 36..17 * 36 + 3],
        &[-0.01303583, -0.03114141, 0.0052464],
    );
    let dv = floats(state.qvel.clone() - clean.qvel.clone())?;
    near(
        &dv[17 * 35..17 * 35 + 6],
        &[
            -0.07460845,
            -0.2034111,
            0.11133609,
            -0.24019964,
            0.09190836,
            -0.43195942,
        ],
    );
    near(&floats(state.friction.clone())?[17..], &[0.9430646]);
    near(
        &floats(state.com.clone())?[17 * 3..],
        &[-0.00555486, -0.00539262, -0.02103402],
    );
    let bias = floats(state.bias.clone())?;
    near(
        &[bias[17 * 29], bias[17 * 29 + 14], bias[17 * 29 + 28]],
        &[-0.00695347, -0.00148238, 0.0021126],
    );
    assert_eq!(state.noise_keys.words()?[17], [1442348146, 262038237]);
    let held = || (state.qpos.clone(), state.qvel.clone(), state.warm.clone());
    let noiseless = task.advance(&state, &state.previous, held(), Mode::Eval)?;
    let next = task.advance(&state, &state.previous, held(), Mode::Train)?;
    let last = |s: &State| s.history.clone().slice_dim(1, 9..10);
    let readings = |s: &State| -> Result<Vec<f32>> {
        let delta = floats(last(s) - last(&noiseless))?;
        Ok([0, 29, 61, 92].map(|i| delta[17 * 93 + i]).to_vec())
    };
    near(
        &readings(&state)?,
        &[-0.00156993, -0.00743847, -0.04607251, 0.],
    );
    near(
        &readings(&next)?,
        &[-0.00907363, 0.08091249, -0.01068416, 0.],
    );
    let orient = floats(
        task.actor_orientation(&state, Mode::Train, key)?
            - task.actor_orientation(&state, Mode::Eval, key)?,
    )?;
    near(
        &orient[17 * 6..],
        &[
            0.01560591,
            0.03162303,
            0.04267285,
            0.02273699,
            0.02458824,
            -0.02471191,
        ],
    );
    let actions = floats(Keys::root(key.child(7), &d).normal(2048 * 29)?)?;
    near(
        &[0, 1, 28, 29, 59391].map(|i| actions[i]),
        &[2.2839322, -0.69453204, -1.0170974, -0.64346075, 0.24881126],
    );
    // XLA and Metal round the inverse-erf tail differently.
    for (i, expected) in [(18202, -4.218282), (580, 4.797158), (34973, -3.7464755)] {
        assert!((actions[i] - expected).abs() <= 6e-6 * expected.abs());
    }
    let obs_keys = Keys::root(kr.child(1), &d).split(2048)?.child(4)?;
    let uniforms = floats(obs_keys.uniform(93)?)?;
    let digest = uniforms
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .fold(0xcbf29ce484222325u64, |acc, b| {
            (acc ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
    assert_eq!(digest, 0xf2317ac5e4ed070e);
    assert_eq!(kr.child(1).randints(18, 500).last(), Some(382));
    Ok(())
}

#[test]
fn non_29dof_robot_spec_drives_tracking_task_end_to_end() -> Result<()> {
    use crate::{Model, RobotSpec};

    // Build a synthetic 28-DoF robot by dropping the last link from G1's spec.
    let mut spec = RobotSpec::g1()?;
    spec.id = "synthetic_28dof".into();
    spec.name = "Synthetic 28-DoF".into();
    let dropped_idx = spec.links.len() - 1;
    let dropped_link = spec.links.pop().ok_or("missing link")?;
    spec.joints = 28;
    spec.qpos = 35;
    spec.qvel = 34;
    spec.joint_names.pop();
    spec.joint_limits.pop();
    spec.default_pose.pop();
    spec.velocity_joints.pop();
    spec.actuated_joint_indices.pop();
    spec.actuator_slots.pop();
    spec.num_actuators = 28;
    spec.tracked.retain(|&idx| idx != dropped_idx);
    spec.tracked_bodies
        .retain(|name| name != &dropped_link.name);
    assert_eq!(spec.joints, 28);
    assert_eq!(spec.qpos, 35);
    assert_eq!(spec.qvel, 34);

    let model = Model::from_spec(&spec)?;
    assert_eq!(model.joints(), 28);
    assert_eq!(model.history_dim(), 900);
    assert_eq!(model.goal_dim(), 666);
    assert_eq!(model.critic_dim(), 801);

    let device = Device::flex();
    let n = 12usize;
    let mut poses = Vec::with_capacity(n);
    for i in 0..n {
        let mut q = vec![0.0f64; model.qpos()];
        q[0] = i as f64 * 0.01;
        q[2] = 0.8;
        q[3] = 1.0;
        for j in 0..28 {
            q[7 + j] = model.offset[j] + 0.03 * (i as f64 * 0.1 + j as f64).sin();
        }
        poses.push(q);
    }
    let lib = MotionLibrary::from_poses(&[("synth_28", poses)], &model, &device)?;
    let task = TrackingTask::from_model(lib, model, &device)?;

    let key = Key::seed(77);
    let state = task.reset(&[0, 5], Mode::Eval, key)?;
    let obs = task.observe(&state, Mode::Eval, key)?;
    assert_eq!(obs.history.dims(), [2, 900]);
    assert_eq!(obs.goal.dims(), [2, 666]);
    assert_eq!(obs.critic.dims(), [2, 801]);

    let next_ref = task.reset(&[1, 6], Mode::Eval, key)?;
    let action = Tensor::zeros([2, 28], &device);
    let next = task.advance(
        &state,
        &action,
        (next_ref.qpos, next_ref.qvel, state.warm.clone()),
        Mode::Eval,
    )?;
    let reward = task.reward(&state, &next, &action)?;
    assert!(
        reward
            .total()?
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    let penalty = task.penalty(&next)?;
    assert!(
        penalty
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    let (term, trunc) = task.ends(&next)?;
    assert_eq!(term.dims(), [2]);
    assert_eq!(trunc.dims(), [2]);
    Ok(())
}

#[test]
fn env_cfg_isolates_torso_clearance_and_gates_upright_pushes() -> Result<()> {
    let device = Device::flex();
    let mut spec = crate::RobotSpec::g1()?;
    // Populate a synthetic upper-body clearance sphere directly at torso origin.
    spec.clearance_boxes.push(crate::ClearanceBox {
        body: spec.torso,
        center: [0.0, 0.0, 0.0],
        axes: [[0.0; 3]; 3],
        radius: 0.90, // guarantees negative floor clearance when standing at z ~ 0.78 m
    });
    let model_flat = crate::Model::from_spec(&spec)?;
    let model_beni = crate::Model::from_spec(&spec)?;

    let mut poses = Vec::new();
    for step in 0..12 {
        let mut q = vec![0.0; model_flat.qpos()];
        q[0] = step as f64 * 0.01;
        q[2] = 0.78;
        q[3] = 1.0;
        poses.push(q);
    }
    let lib_flat = MotionLibrary::from_poses(&[("stand", poses.clone())], &model_flat, &device)?;
    let lib_beni = MotionLibrary::from_poses(&[("stand", poses)], &model_beni, &device)?;

    // 1. Humanoid flat config MUST NOT enable torso_clearance even if the robot has clearance boxes.
    let task_flat = TrackingTask::from_model_with_cfg(
        lib_flat,
        model_flat,
        crate::ManagerBasedRlEnvCfg::humanoid_mimic_flat(),
        &device,
    )?;
    let state_flat = task_flat.reset(&[0], Mode::Eval, Key::seed(1))?;
    assert!(task_flat.torso_clearance(&state_flat).is_none());
    let (term_flat, _) = task_flat.ends(&state_flat)?;
    assert!(!term_flat.into_data().try_into_vec_as::<bool>().unwrap()[0]);

    // 2. Beni stunts config MUST enforce torso_clearance termination and penalty.
    let task_beni = TrackingTask::from_model_with_cfg(
        lib_beni,
        model_beni,
        crate::ManagerBasedRlEnvCfg::beni_stunts(),
        &device,
    )?;
    let state_beni = task_beni.reset(&[0], Mode::Eval, Key::seed(1))?;
    assert!(task_beni.torso_clearance(&state_beni).is_some());
    let (term_beni, _) = task_beni.ends(&state_beni)?;
    assert!(term_beni.into_data().try_into_vec_as::<bool>().unwrap()[0]);

    // 3. Push config perturbs upright grounded worlds and skips inverted worlds.
    let mut push_cfg = crate::ManagerBasedRlEnvCfg::humanoid_mimic_push();
    push_cfg.events.upsert(nabla_env::EventTermCfg {
        name: "push_robot".into(),
        mode: nabla_env::EventMode::Interval { prob_per_step: 1.0 },
        term: nabla_env::EventTerm::PushRobot {
            lin_vel: [0.45, 0.45, 0.10],
            ang_vel: [0.40, 0.40, 0.50],
            gate: nabla_env::PushGate::UprightGrounded {
                min_up_z: 0.85,
                min_z: 0.58,
                max_z: 0.92,
            },
        },
    });
    let model_push = crate::Model::from_spec(&crate::RobotSpec::g1()?)?;
    let mut two_poses = Vec::new();
    for step in 0..12 {
        let mut q = vec![0.0; model_push.qpos()];
        q[0] = step as f64 * 0.01;
        q[2] = 0.78;
        q[3] = 1.0;
        two_poses.push(q);
    }
    let lib_push = MotionLibrary::from_poses(&[("stand", two_poses)], &model_push, &device)?;
    let task_push = TrackingTask::from_model_with_cfg(lib_push, model_push, push_cfg, &device)?;
    let mut st = task_push.reset(&[0, 0], Mode::Eval, Key::seed(2))?;
    // Invert world 1 (180-deg roll: qw=0, qx=1) so UprightGrounded must NOT push world 1.
    let mut q_vec = st.qpos.clone().into_data().try_into_vec::<f32>().unwrap();
    let nq = task_push.model().qpos();
    q_vec[nq + 3] = 0.0;
    q_vec[nq + 4] = 1.0;
    st.qpos = Tensor::from_data(TensorData::new(q_vec, [2, nq]), &device);
    let v_before = st.qvel.clone().into_data().try_into_vec::<f32>().unwrap();
    let done = Tensor::from_data(TensorData::new(vec![false, false], [2]), &device);
    let pushed = task_push.apply_interval_events(st, &done, Key::seed(99))?;
    let v_after = pushed.qvel.into_data().try_into_vec::<f32>().unwrap();
    let nv = task_push.model().qvel();
    let delta_w0: f32 = (0..6).map(|i| (v_after[i] - v_before[i]).abs()).sum();
    let delta_w1: f32 = (0..6)
        .map(|i| (v_after[nv + i] - v_before[nv + i]).abs())
        .sum();
    assert!(delta_w0 > 1e-4, "upright world 0 should be pushed");
    assert!(delta_w1 == 0.0, "inverted world 1 must NOT be pushed");
    Ok(())
}
