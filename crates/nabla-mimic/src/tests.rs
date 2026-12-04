use super::*;
use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};
use rand::{SeedableRng, rngs::StdRng};

fn small_task(d: &Device) -> Result<TrackingTask> {
    let n = 16usize;
    let model = model::Model::new()?;
    let mut qs = vec![];
    let mut vs = vec![];
    let mut bs = vec![];
    let mut feature = vec![];
    for i in 0..n {
        let mut q = [0.; 36];
        q[0] = i as f64 / 200.;
        q[2] = 0.8;
        q[3] = 1.;
        for j in 0..29 {
            q[j + 7] = model.offset[j] + 0.05 * (i as f64 * 0.1 + j as f64).sin();
        }
        let v = std::array::from_fn(|j| (j as f64 * 0.25 + i as f64 * 0.15).sin() * 0.04);
        qs.extend(q.map(|x| x as f32));
        vs.extend(v.map(|x| x as f32));
        let bodies = model.bodies(&q, &v);
        for &j in &model.tracked {
            let b = bodies[j];
            bs.extend(
                b.p.to_array()
                    .into_iter()
                    .chain(model::wxyz(b.q))
                    .chain(b.v.to_array())
                    .chain(b.w.to_array())
                    .map(|x| x as f32),
            );
        }
        feature.extend((0..68).map(|channel| i as f32 + channel as f32 / 128.));
    }
    let lib = MotionLibrary {
        clips: vec![Clip {
            name: "fixture".into(),
            start: 0,
            frames: n as u32,
        }],
        frames: n as u32,
        last: vec![n as u32 - 1; n],
        qpos: Tensor::from_vec(qs, (n, 36), d)?,
        qvel: Tensor::from_vec(vs, (n, 35), d)?,
        bodies: Tensor::from_vec(bs, (n, 14, 13), d)?,
        goal: Tensor::from_vec(feature, (n, 68), d)?,
    };
    TrackingTask::new(lib, d)
}

#[test]
fn static_actor_goal_keeps_channel_frame_and_batch_order() -> Result<()> {
    let task = small_task(&Device::Cpu)?;
    let frames = [13, 1, 15, 13];
    let goals = task.static_actor_goal(&frames)?.to_vec2::<f32>()?;
    for (row, frame) in goals.iter().zip(frames) {
        let expected = (0..10)
            .flat_map(|t| {
                (0..68).map(move |channel| (frame + t).min(15) as f32 + channel as f32 / 128.)
            })
            .collect::<Vec<_>>();
        assert_eq!(row, &expected);
    }
    assert!(task.static_actor_goal(&[16]).is_err());
    Ok(())
}

#[test]
fn sensor_noise_replays_from_reset_and_follows_each_world() -> Result<()> {
    let task = small_task(&Device::Cpu)?;
    let mut rng = StdRng::seed_from_u64(45);
    let reset = task.reset(&[3, 3], Mode::Train, &mut rng)?;
    let step = |s: &State| {
        task.advance(
            s,
            &s.previous,
            (s.qpos.clone(), s.qvel.clone(), s.warm.clone()),
            Mode::Train,
        )
    };
    let last = |s: &State| s.history.narrow(1, 9, 1)?.squeeze(1)?.to_vec2::<f32>();
    let first = step(&reset)?;
    let second = step(&first)?;
    let replay = step(&step(&reset)?)?;
    assert_eq!(second.noise_keys, replay.noise_keys);
    assert_eq!(last(&second)?, last(&replay)?);
    assert_ne!(last(&first)?, last(&second)?);
    let reset = task.reset(&[3, 3], Mode::Eval, &mut rng)?;
    let values = last(&step(&reset)?)?;
    let clean = last(&task.advance(
        &reset,
        &reset.previous,
        (reset.qpos.clone(), reset.qvel.clone(), reset.warm.clone()),
        Mode::Eval,
    )?)?;
    for (i, (&y, &x)) in values[0].iter().zip(&clean[0]).enumerate() {
        let limit = match i {
            0..29 => 0.01,
            29..61 => 0.1,
            61..64 => 0.05,
            _ => 0.,
        };
        assert!((y - x).abs() <= limit + f32::EPSILON);
    }
    assert_ne!(values[0], values[1]);
    let mut swapped = reset.clone();
    swapped.noise_keys.swap(0, 1);
    let swapped = last(&step(&swapped)?)?;
    assert_eq!(values[0], swapped[1]);
    assert_eq!(values[1], swapped[0]);
    Ok(())
}

fn verify(d: &Device) -> Result<()> {
    let task = small_task(d)?;
    let mut rng = StdRng::seed_from_u64(239);
    let s = task.reset(&[0, 13], Mode::Eval, &mut rng)?;
    let obs = task.observe(&s, Mode::Eval, &mut rng)?;
    assert_eq!(obs.history.dims(), [2, 930]);
    assert_eq!(obs.goal.dims(), [2, 686]);
    assert_eq!(obs.critic.dims(), [2, 825]);
    let goal = obs.goal.to_vec2::<f32>()?;
    assert_eq!(goal[0][612], 9.);
    assert_eq!(goal[1][612], 15.);
    let id = Tensor::new(&[1u32, 14], d)?;
    let q = task.library().qpos.index_select(&id, 0)?;
    let v = task.library().qvel.index_select(&id, 0)?;
    let a = Tensor::zeros((2, 29), DType::F32, d)?;
    let next = task.advance(&s, &a, (q.clone(), v.clone(), s.warm.clone()), Mode::Eval)?;
    let reward = task.reward(&s, &next, &a)?.values.to_vec2::<f32>()?;
    for row in &reward {
        for (i, value) in row.iter().take(6).enumerate() {
            let expected = if i < 4 { 0.02 } else { 0.01 };
            assert!((value - expected).abs() < 1e-6);
        }
    }
    let b = task.bodies(&next)?;
    let reference = task.library().bodies.index_select(&id, 0)?;
    let error = (b - reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(error < 2e-6, "body error {error}");
    let noise1 = task
        .observe(&s, Mode::Train, &mut StdRng::seed_from_u64(599))?
        .goal;
    let noise2 = task
        .observe(&s, Mode::Train, &mut StdRng::seed_from_u64(599))?
        .goal;
    assert_eq!((noise1 - noise2)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    let qn = q.to_vec2::<f32>()?;
    let objective = |q: Tensor| -> Result<Tensor> {
        let mut next = next.clone();
        next.qpos = q;
        Ok(task.reward(&s, &next, &a)?.total()?.sum_all()?)
    };
    let direction = |x: f32| -> Result<Tensor> {
        let mut qs = qn.clone();
        qs[0][10] += x;
        Ok(Tensor::from_vec(
            qs.into_iter().flatten().collect(),
            (2, 36),
            d,
        )?)
    };
    let var = Var::from_tensor(&direction(0.11)?)?;
    let gradients = objective(var.as_tensor().clone())?.backward()?;
    let gradient = gradients.get(&var).unwrap().to_vec2::<f32>()?[0][10];
    let finite = (objective(direction(0.111)?)?.to_scalar::<f32>()?
        - objective(direction(0.109)?)?.to_scalar::<f32>()?)
        / 0.002;
    assert!(
        gradient.abs() > 1e-5 && (finite - gradient).abs() < 3e-5,
        "gradient {gradient}, finite difference {finite}"
    );
    let (term, trunc) = task.ends(&next)?;
    assert_eq!(term.to_vec1::<u8>()?, [0, 0]);
    assert_eq!(trunc.to_vec1::<u8>()?, [0, 0]);
    let (error, fall) = task.eval_errors(&next)?;
    assert_eq!(error.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    assert!(fall.iter().all(Option::is_none));
    Ok(())
}
#[test]
fn cpu_tracking_reward_and_gradients() -> Result<()> {
    verify(&Device::Cpu)
}
#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_tracking_reward_and_gradients() -> Result<()> {
    verify(&Device::new_metal(0)?)
}
#[test]
#[ignore = "requires all 40 official G1 LAFAN1 motion files (LAFAN1_G1_DIR)"]
fn full_corpus_matches_mujoco_reference() -> Result<()> {
    let dir = std::env::var("LAFAN1_G1_DIR")?;
    let lib = MotionLibrary::load(std::path::Path::new(&dir))?;
    assert_eq!(lib.frames, 441_120);
    assert_eq!(lib.clips.len(), 40);
    assert_eq!(lib.clips[0].name, "dance1_subject1");
    assert_eq!(lib.clips[0].frames, 6574);
    assert_eq!(lib.valid_frames().iter().filter(|&&b| b).count(), 441080);
    let qp = lib.qpos.get(123)?.to_vec1::<f32>()?;
    assert!((qp[2] - 0.8008058).abs() < 1e-6);
    let body = lib.bodies.get(123)?.get(3)?.to_vec1::<f32>()?;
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
    let task = TrackingTask::new(lib, &Device::Cpu)?;
    for clip in &task.library().clips {
        let end = clip.start + clip.frames - 1;
        let frames = [clip.start, end - 2, end];
        let actual = task.static_actor_goal(&frames)?.to_vec2::<f32>()?;
        for (row, frame) in actual.iter().zip(frames) {
            let count = 10.min(end - frame + 1) as usize;
            let reference = task
                .library()
                .goal
                .narrow(0, frame as usize, count)?
                .to_vec2::<f32>()?;
            assert_eq!(row.len(), 680);
            for (step, features) in row.chunks_exact(68).enumerate() {
                assert_eq!(features, &reference[step.min(count - 1)], "{}", clip.name);
            }
        }
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn native_g1_body_origins_and_full_vjp_match_tensor_tree() -> Result<()> {
    let d = Device::new_metal(0)?;
    let task = small_task(&d)?;
    let s = task.reset(&[4, 7, 11], Mode::Train, &mut StdRng::seed_from_u64(6677))?;
    let q = Var::from_tensor(&s.qpos)?;
    let v = Var::from_tensor(&s.qvel)?;
    let s = State {
        qpos: q.as_tensor().clone(),
        qvel: v.as_tensor().clone(),
        ..s
    };
    let g: Vec<f32> = (0..3 * 14 * 13)
        .map(|i| ((i * 371 % 3991) as f32 * 0.79).sin())
        .collect();
    let g = Tensor::from_vec(g, (3, 14, 13), &d)?;
    let tensor = task.bodies(&s)?;
    let baseline = (&g * &tensor)?.sum_all()?.backward()?;
    let evaluator = task.with_engine(std::sync::Arc::new(nabla_engine::Engine::new(&d)?));
    let engine = evaluator.bodies(&s)?;
    let native = (&g * &engine)?.sum_all()?.backward()?;
    let error = (&tensor - engine)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(error < 1.5e-5, "native body maximum forward error {error}");
    for v in [&q, &v] {
        let a = baseline.get(v).unwrap();
        let b = native.get(v).unwrap();
        let error = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(error < 1.5e-4, "native full VJP maximum error {error}");
    }
    let mut rng = StdRng::seed_from_u64(532);
    let mut end = evaluator.reset(&[5, 8, 12], Mode::Train, &mut rng)?;
    end.qpos = s.qpos.clone();
    end.qvel = s.qvel.clone();
    let a = s.previous.zeros_like()?.affine(0., 0.14)?;
    let full = evaluator.reward(&s, &end, &a)?.total()?.sum_all()?;
    let vg = full.backward()?;
    assert!(vg.get(&q).unwrap().abs()?.max_all()?.to_scalar::<f32>()? > 1e-3);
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

fn official_gradients(task: TrackingTask, d: &Device) -> Result<()> {
    let ref_data: JaxOracle = serde_json::from_str(include_str!("../tests/golden/tracking.json"))?;
    let cmp = |actual: Vec<f32>, expected: &[f32], tol: f32| {
        assert_eq!(actual.len(), expected.len());
        let e = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(e < tol, "maximum error {e}, expected {tol}");
    };
    let mut rng = StdRng::seed_from_u64(7);
    let s = task.reset(&[4], Mode::Eval, &mut rng)?;
    let mut qp = task.library().qpos.get(5)?.to_vec1::<f32>()?;
    for (i, x) in [(0, 0.13), (2, 0.11), (10, 0.27), (24, -0.09)] {
        qp[i] += x;
    }
    let mut qv = task.library().qvel.get(5)?.to_vec1::<f32>()?;
    for (i, v) in qv.iter_mut().enumerate() {
        *v += 0.07 * (i as f32).cos();
    }
    let q = Var::from_slice(&qp, (1, 36), d)?;
    let v = Var::from_slice(&qv, (1, 35), d)?;
    let actions: Vec<f32> = (0..29).map(|i| -0.12f32 + i as f32 * 0.31 / 28.).collect();
    let a = Var::from_slice(&actions, (1, 29), d)?;
    let next = task.advance(
        &s,
        &a,
        (q.as_tensor().clone(), v.as_tensor().clone(), s.warm.clone()),
        Mode::Eval,
    )?;
    let terms = task.reward(&s, &next, &a)?;
    cmp(
        terms.values.flatten_all()?.to_vec1()?,
        &ref_data.terms,
        1e-6,
    );
    let p = task.penalty(&next)?;
    assert!((f64::from(p.to_vec1::<f32>()?[0]) - ref_data.penalty).abs() < 1e-6);
    let o = task.observe(&next, Mode::Eval, &mut rng)?;
    cmp(
        o.goal.narrow(1, 680, 6)?.flatten_all()?.to_vec1()?,
        &ref_data.anchor,
        3e-6,
    );
    cmp(
        o.critic.narrow(1, 825 - 46, 13)?.flatten_all()?.to_vec1()?,
        &ref_data.critic_root_anchor,
        3e-6,
    );
    let value = (terms.total()? + p)?.sum_all()?;
    assert!((f64::from(value.to_scalar::<f32>()?) - ref_data.value).abs() < 1e-6);
    let grads = value.backward()?;
    for (var, goal) in [(&q, ref_data.dq), (&v, ref_data.dv), (&a, ref_data.da)] {
        cmp(
            grads.get(var).unwrap().flatten_all()?.to_vec1()?,
            &goal,
            7e-6,
        );
    }
    Ok(())
}
#[test]
fn official_mjx_tracking_vjp_cpu() -> Result<()> {
    let d = Device::Cpu;
    official_gradients(small_task(&d)?, &d)
}
#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn official_mjx_tracking_vjp_native_metal() -> Result<()> {
    let d = Device::new_metal(0)?;
    official_gradients(
        small_task(&d)?.with_engine(std::sync::Arc::new(nabla_engine::Engine::new(&d)?)),
        &d,
    )
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn fused_anchor_and_rotation_match_tensor_vjps() -> Result<()> {
    let d = Device::new_metal(0)?;
    let task = small_task(&d)?;
    let mut rng = StdRng::seed_from_u64(124);
    let mut state = task.reset(&[4, 6, 11], Mode::Train, &mut rng)?;
    let q = Var::from_tensor(&state.qpos)?;
    state.qpos = q.as_tensor().clone();
    let expected = task.critic_obs(&state)?;
    let weights: Vec<_> = (0..expected.elem_count())
        .map(|i| (i as f32 * 0.577).sin())
        .collect();
    let weights = Tensor::from_vec(weights, expected.shape(), &d)?;
    let baseline = (&expected * &weights)?.sum_all()?.backward()?;
    let engine = std::sync::Arc::new(nabla_engine::Engine::new(&d)?);
    let got = task.with_engine(engine.clone()).critic_obs(&state)?;
    let actual = (&got * &weights)?.sum_all()?.backward()?;
    let maxerr = |a: &Tensor, b: &Tensor| (a - b)?.abs()?.max_all()?.to_scalar::<f32>();
    assert!(maxerr(&expected, &got)? < 3e-6);
    assert!(maxerr(baseline.get(&q).unwrap(), actual.get(&q).unwrap())? < 3e-5);
    let lhs = Var::from_tensor(&Tensor::from_vec(
        (0..84).map(|i| ((i + 1) as f32 * 0.51).sin()).collect(),
        (3, 7, 4),
        &d,
    )?)?;
    let rhs = Var::from_tensor(&Tensor::from_vec(
        (0..84).map(|i| ((i + 9) as f32 * 0.83).cos()).collect(),
        (3, 7, 4),
        &d,
    )?)?;
    let expected = geometry::angle_squared(&lhs, &rhs)?;
    let actual = crate::native::rotation_error(&engine, &lhs, &rhs)?;
    assert!(maxerr(&expected, &actual)? < 1e-5);
    let weights = Tensor::from_vec(
        (0..21).map(|i| (i as f32 * 0.7).cos()).collect(),
        (3, 7),
        &d,
    )?;
    let baseline = (&expected * &weights)?.sum_all()?.backward()?;
    let actual = (&actual * &weights)?.sum_all()?.backward()?;
    for input in [&lhs, &rhs] {
        assert!(maxerr(baseline.get(input).unwrap(), actual.get(input).unwrap())? < 3e-5);
    }
    Ok(())
}

#[test]
fn scored_evaluation_reuses_actor_inputs_and_fall_flags() -> Result<()> {
    let d = &Device::Cpu;
    let task = small_task(d)?;
    let mut rng = StdRng::seed_from_u64(19);
    let frames = (0..40).map(|i| (i * 7) % 16).collect::<Vec<u32>>();
    let mut s = task.reset(&frames, Mode::Eval, &mut rng)?;
    let obs = task.observe(&s, Mode::Eval, &mut rng)?;
    let (history, goal) = task.eval_actor_inputs(&s)?;
    assert_eq!(history.to_vec2::<f32>()?, obs.history.to_vec2::<f32>()?);
    assert_eq!(goal.to_vec2::<f32>()?, obs.goal.to_vec2::<f32>()?);

    let mut q = s.qpos.to_vec2::<f32>()?;
    let mut v = s.qvel.to_vec2::<f32>()?;
    for (i, (q, v)) in q.iter_mut().zip(&mut v).enumerate() {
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
    s.qpos = Tensor::from_vec(q.into_iter().flatten().collect::<Vec<_>>(), (40, 36), d)?;
    s.qvel = Tensor::from_vec(v.into_iter().flatten().collect::<Vec<_>>(), (40, 35), d)?;
    let (term, trunc) = task.ends(&s)?;
    let (_, causes) = task.eval_errors(&s)?;
    let term = term.to_vec1::<u8>()?;
    let trunc = trunc.to_vec1::<u8>()?;
    for (i, &f) in frames.iter().enumerate() {
        assert_eq!(term[i] != 0, causes[i].is_some());
        assert_eq!(trunc[i] != 0, f >= task.library().clip_end(f)?);
    }
    Ok(())
}
