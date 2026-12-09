#![cfg(target_os = "macos")]

use burn::tensor::{Tensor, TensorData};
use nabla_engine::{Domain, Engine, ForestEngine, Kinematics, State};
use nabla_layout::Layout;
use nabla_model::EngineModel;
use nabla_sim::{DomainParams, SimState, compute_body_invweight0, step_control, step_control_vjp};

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.to_data().try_into_vec::<f32>().unwrap()
}

fn rel_l2_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|&y| y * y).sum::<f64>().sqrt().max(1.0);
    num / den
}

fn rel_l2_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt();
    let den: f32 = b.iter().map(|&y| y * y).sum::<f32>().sqrt().max(1.0);
    num / den
}

fn dot_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * y).sum()
}

#[test]
fn forest_g1_kinematics_matches_legacy_g1_engine_on_metal() {
    let device = ForestEngine::default_device().unwrap();
    let legacy = Engine::new(&device).unwrap();

    let model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    let n = 4usize;
    let mut q_data = Vec::with_capacity(n * 36);
    let mut v_data = Vec::with_capacity(n * 35);
    let mut com_data = Vec::with_capacity(n * 3);
    for w in 0..n {
        for (i, &init) in model.init_qpos.iter().enumerate().take(36) {
            let base = init as f32;
            let perturb = if i >= 7 {
                0.15 * ((w as f32 + 1.0) * (i as f32) * 0.37).sin()
            } else {
                0.0
            };
            q_data.push(base + perturb);
        }
        for i in 0..35 {
            v_data.push(0.2 * ((w as f32 + 1.0) * (i as f32) * 0.53).cos());
        }
        com_data.extend_from_slice(&[0.01 * w as f32, -0.005 * w as f32, 0.002 * w as f32]);
    }
    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_data, [n, 36]), &device),
        qvel: Tensor::from_data(TensorData::new(v_data, [n, 35]), &device),
        warm: Tensor::zeros([n, 35], &device),
    };
    let domain = Domain {
        friction: Tensor::ones([n], &device),
        com: Tensor::from_data(TensorData::new(com_data, [n, 3]), &device),
    };

    let kl = legacy.kinematics(&state, &domain).unwrap();
    let kf = forest.kinematics(&state, &domain).unwrap();

    assert!(rel_l2_f32(&values(kf.qpos.clone()), &values(kl.qpos.clone())) < 1e-6);
    assert!(rel_l2_f32(&values(kf.xpos.clone()), &values(kl.xpos.clone())) < 1e-5);
    assert!(rel_l2_f32(&values(kf.xquat.clone()), &values(kl.xquat.clone())) < 1e-5);
    assert!(rel_l2_f32(&values(kf.cvel.clone()), &values(kl.cvel.clone())) < 1e-5);
    assert!(
        rel_l2_f32(
            &values(kf.subtree_com.clone()),
            &values(kl.subtree_com.clone())
        ) < 1e-5
    );

    // Check kinematics VJP parity too!
    let mk_bar = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| ((i as f32) * 0.31 + seed).sin()).collect()
    };
    let grad = Kinematics {
        qpos: Tensor::from_data(TensorData::new(mk_bar(n * 36, 0.1), [n, 36]), &device),
        xpos: Tensor::from_data(
            TensorData::new(mk_bar(n * 31 * 3, 0.2), [n, 31, 3]),
            &device,
        ),
        xquat: Tensor::from_data(
            TensorData::new(mk_bar(n * 31 * 4, 0.3), [n, 31, 4]),
            &device,
        ),
        cvel: Tensor::from_data(
            TensorData::new(mk_bar(n * 31 * 6, 0.4), [n, 31, 6]),
            &device,
        ),
        subtree_com: Tensor::from_data(
            TensorData::new(mk_bar(n * 31 * 3, 0.5), [n, 31, 3]),
            &device,
        ),
    };
    let (glq, glv) = legacy.kinematics_vjp(&state, &domain, &grad).unwrap();
    let (gfq, gfv) = forest.kinematics_vjp(&state, &domain, &grad).unwrap();
    assert!(rel_l2_f32(&values(gfq), &values(glq)) < 1e-5);
    assert!(rel_l2_f32(&values(gfv), &values(glv)) < 1e-5);
}

#[test]
fn forest_g1_step_and_vjp_match_cpu_reference_on_metal() {
    let device = ForestEngine::default_device().unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 2;
    model.options.iterations = 20;
    model.options.ls_iterations = 12;

    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let body_invw = compute_body_invweight0(&model, &layout);
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    // World 0: contact-free in air; World 1: active foot-floor contact.
    let mut q_air = model.init_qpos.clone();
    q_air[2] = 1.4;
    let mut q_con = model.init_qpos.clone();
    q_con[2] -= 0.02;

    let v0: Vec<f64> = (0..model.nv())
        .map(|i| 0.12 * ((i as f64) * 0.6).sin())
        .collect();
    let u0: Vec<f64> = (0..model.nu())
        .map(|i| 0.05 * ((i as f64) * 0.3).cos())
        .collect();
    let bar_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.43 + 0.1).sin())
        .collect();
    let bar_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.37 - 0.2).cos())
        .collect();

    let n = 2usize;
    let q_all: Vec<f32> = q_air
        .iter()
        .chain(q_con.iter())
        .map(|&x| x as f32)
        .collect();
    let v_all: Vec<f32> = v0.iter().chain(v0.iter()).map(|&x| x as f32).collect();
    let u_all: Vec<f32> = u0.iter().chain(u0.iter()).map(|&x| x as f32).collect();
    let bq_all: Vec<f32> = bar_q
        .iter()
        .chain(bar_q.iter())
        .map(|&x| x as f32)
        .collect();
    let bv_all: Vec<f32> = bar_v
        .iter()
        .chain(bar_v.iter())
        .map(|&x| x as f32)
        .collect();

    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_all, [n, model.nq()]), &device),
        qvel: Tensor::from_data(TensorData::new(v_all, [n, model.nv()]), &device),
        warm: Tensor::zeros([n, model.nv()], &device),
    };
    let ctrl = Tensor::from_data(TensorData::new(u_all, [n, model.nu()]), &device);
    let domain = Domain {
        friction: Tensor::ones([n], &device),
        com: Tensor::zeros([n, 3], &device),
    };

    let (out, tape) = forest.step(&state, &ctrl, &domain).unwrap();
    let plain = forest.forward(&state, &ctrl, &domain).unwrap();
    let out_q = values(out.qpos);
    let out_v = values(out.qvel);
    assert_eq!(out_q, values(plain.qpos));
    assert_eq!(out_v, values(plain.qvel));

    let (dq, dv, du) = forest
        .vjp(
            &tape,
            &domain,
            &Tensor::from_data(TensorData::new(bq_all, [n, model.nq()]), &device),
            &Tensor::from_data(TensorData::new(bv_all, [n, model.nv()]), &device),
        )
        .unwrap();
    let dq = values(dq);
    let dv = values(dv);
    let du = values(du);

    let dir_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.71 + 0.3).cos())
        .collect();
    let dir_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.59 - 0.5).sin())
        .collect();
    let dir_u: Vec<f64> = (0..model.nu())
        .map(|i| ((i as f64) * 0.83 + 0.2).sin())
        .collect();

    for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
        let cpu_in = SimState {
            qpos: q_init.clone(),
            qvel: v0.clone(),
            warm: vec![0.0; model.nv()],
        };
        let (cpu_out, cpu_tapes) = step_control(
            &model,
            &layout,
            &body_invw,
            &cpu_in,
            &u0,
            DomainParams::default(),
            model.substeps_per_control_step,
        );
        let cpu_grad = step_control_vjp(
            &model,
            &layout,
            &body_invw,
            &cpu_tapes,
            DomainParams::default(),
            &bar_q,
            &bar_v,
        );

        let gpu_q = &out_q[w * model.nq()..(w + 1) * model.nq()];
        let gpu_v = &out_v[w * model.nv()..(w + 1) * model.nv()];
        let q_err = rel_l2_f32_f64(gpu_q, &cpu_out.qpos);
        let v_err = rel_l2_f32_f64(gpu_v, &cpu_out.qvel);
        assert!(q_err < 1e-4, "world {w} forward qpos err={q_err}");
        assert!(v_err < 5e-4, "world {w} forward qvel err={v_err}");

        let gpu_dq = &dq[w * model.nq()..(w + 1) * model.nq()];
        let gpu_dv = &dv[w * model.nv()..(w + 1) * model.nv()];
        let gpu_du = &du[w * model.nu()..(w + 1) * model.nu()];

        let du_err = rel_l2_f32_f64(gpu_du, &cpu_grad.dctrl);
        let dv_err = rel_l2_f32_f64(gpu_dv, &cpu_grad.dqvel);
        let dq_err = rel_l2_f32_f64(gpu_dq, &cpu_grad.dqpos);

        let an_u = dot_f32_f64(gpu_du, &dir_u);
        let ref_u: f64 = cpu_grad.dctrl.iter().zip(&dir_u).map(|(a, b)| a * b).sum();
        let an_v = dot_f32_f64(gpu_dv, &dir_v);
        let ref_v: f64 = cpu_grad.dqvel.iter().zip(&dir_v).map(|(a, b)| a * b).sum();
        let an_q = dot_f32_f64(gpu_dq, &dir_q);
        let ref_q: f64 = cpu_grad.dqpos.iter().zip(&dir_q).map(|(a, b)| a * b).sum();

        let tol_grad = if w == 0 { 1e-3 } else { 2e-2 };
        assert!(
            du_err < tol_grad,
            "world {w} dctrl rel_l2={du_err} (dir {an_u} vs {ref_u})"
        );
        assert!(
            dv_err < tol_grad,
            "world {w} dqvel rel_l2={dv_err} (dir {an_v} vs {ref_v})"
        );
        assert!(
            dq_err < tol_grad,
            "world {w} dqpos rel_l2={dq_err} (dir {an_q} vs {ref_q})"
        );
    }
}

#[test]
fn forest_multi_robot_corpus_step_and_vjp_match_cpu_reference_on_metal() {
    let Ok(export_dir) = std::env::var("NABLA_EXPORT_DIR") else {
        return;
    };
    let device = ForestEngine::default_device().unwrap();
    let dir = std::path::Path::new(&export_dir);
    let specs = [
        ("rp1", "waist_yaw_link", 28usize, 0.72f64),
        ("rpo", "torso_link", 23usize, 0.73f64),
        ("dr02_std", "body", 21usize, 0.89f64),
        ("dr02_pro", "body", 31usize, 0.89f64),
        ("a3", "torso_Link", 31usize, 0.96f64),
        ("pm01", "LINK_TORSO_YAW", 24usize, 0.80f64),
    ];

    for (name, com_body, expected_nu, z_con) in specs {
        let path = dir.join(format!("{name}.json"));
        if !path.exists() {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read exported robot json");
        let mut model: EngineModel = serde_json::from_str(&text).expect("parse robot json");
        assert_eq!(model.nu(), expected_nu);
        model.substeps_per_control_step = 2;
        model.options.iterations = 15;
        model.options.ls_iterations = 10;

        let layout = Layout::from_model(&model, com_body).expect("layout from model");
        let body_invw = compute_body_invweight0(&model, &layout);
        let forest = ForestEngine::from_model(&device, &model, &layout).expect("ForestEngine");

        // World 0: free flight; World 1: active foot-floor contact.
        let mut q_air = model.init_qpos.clone();
        q_air[2] = q_air[2].max(0.9) + 0.6;
        let mut q_con = model.init_qpos.clone();
        q_con[2] = z_con;
        // Nudge any joint sitting strictly on a limit boundary (e.g. knee range [0, 2.5] at 0.0)
        // slightly interior so f32/f64 active-set comparison is well-defined.
        for j in &model.joints {
            if j.limited && j.qposadr >= 7 && j.qposadr < q_con.len() {
                let lo = j.range[0] + 0.02;
                let hi = j.range[1] - 0.02;
                if lo < hi {
                    q_con[j.qposadr] = q_con[j.qposadr].clamp(lo, hi);
                }
            }
        }
        let v0: Vec<f64> = (0..model.nv())
            .map(|i| 0.08 * ((i as f64) * 0.5).sin())
            .collect();
        let u0: Vec<f64> = (0..model.nu())
            .map(|i| 0.04 * ((i as f64) * 0.3).cos())
            .collect();
        let bar_q: Vec<f64> = (0..model.nq())
            .map(|i| ((i as f64) * 0.41 + 0.1).sin())
            .collect();
        let bar_v: Vec<f64> = (0..model.nv())
            .map(|i| ((i as f64) * 0.33 - 0.2).cos())
            .collect();

        let q_all: Vec<f32> = q_air
            .iter()
            .chain(q_con.iter())
            .map(|&x| x as f32)
            .collect();
        let v_all: Vec<f32> = v0.iter().chain(v0.iter()).map(|&x| x as f32).collect();
        let u_all: Vec<f32> = u0.iter().chain(u0.iter()).map(|&x| x as f32).collect();
        let bq_all: Vec<f32> = bar_q
            .iter()
            .chain(bar_q.iter())
            .map(|&x| x as f32)
            .collect();
        let bv_all: Vec<f32> = bar_v
            .iter()
            .chain(bar_v.iter())
            .map(|&x| x as f32)
            .collect();

        let state = State {
            qpos: Tensor::from_data(TensorData::new(q_all, [2, model.nq()]), &device),
            qvel: Tensor::from_data(TensorData::new(v_all, [2, model.nv()]), &device),
            warm: Tensor::zeros([2, model.nv()], &device),
        };
        let ctrl = Tensor::from_data(TensorData::new(u_all, [2, model.nu()]), &device);
        let domain = Domain {
            friction: Tensor::ones([2], &device),
            com: Tensor::zeros([2, 3], &device),
        };

        let (out, tape) = forest.step(&state, &ctrl, &domain).unwrap();
        let (dq, dv, du) = forest
            .vjp(
                &tape,
                &domain,
                &Tensor::from_data(TensorData::new(bq_all, [2, model.nq()]), &device),
                &Tensor::from_data(TensorData::new(bv_all, [2, model.nv()]), &device),
            )
            .unwrap();
        let kin = forest.kinematics(&out, &domain).unwrap();
        assert_eq!(kin.xpos.dims(), [2, model.nbody(), 3]);
        let out_q = values(out.qpos);
        let out_v = values(out.qvel);
        let dq_all = values(dq);
        let dv_all = values(dv);
        let du_all = values(du);

        for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
            let cpu_in = SimState {
                qpos: q_init.clone(),
                qvel: v0.clone(),
                warm: vec![0.0; model.nv()],
            };
            let (cpu_out, cpu_tapes) = step_control(
                &model,
                &layout,
                &body_invw,
                &cpu_in,
                &u0,
                DomainParams::default(),
                model.substeps_per_control_step,
            );
            let cpu_grad = step_control_vjp(
                &model,
                &layout,
                &body_invw,
                &cpu_tapes,
                DomainParams::default(),
                &bar_q,
                &bar_v,
            );

            let q_err = rel_l2_f32_f64(&out_q[w * model.nq()..(w + 1) * model.nq()], &cpu_out.qpos);
            let v_err = rel_l2_f32_f64(&out_v[w * model.nv()..(w + 1) * model.nv()], &cpu_out.qvel);
            let du_err = rel_l2_f32_f64(
                &du_all[w * model.nu()..(w + 1) * model.nu()],
                &cpu_grad.dctrl,
            );
            let dv_err = rel_l2_f32_f64(
                &dv_all[w * model.nv()..(w + 1) * model.nv()],
                &cpu_grad.dqvel,
            );
            let dq_err = rel_l2_f32_f64(
                &dq_all[w * model.nq()..(w + 1) * model.nq()],
                &cpu_grad.dqpos,
            );
            let tag = if w == 0 { "air" } else { "contact" };
            eprintln!(
                "  [{name} ({expected_nu} DoF, {tag})] Metal vs CPU f64: q={q_err:.2e} v={v_err:.2e} du={du_err:.2e} dv={dv_err:.2e} dq={dq_err:.2e}"
            );
            let tol_v = if w == 0 { 5e-4 } else { 5e-3 };
            let tol_du_dv = if w == 0 { 2e-3 } else { 5e-3 };
            let tol_dq = if w == 0 { 2e-3 } else { 1e-1 };
            assert!(q_err < 5e-4, "{name} ({tag}) q_err={q_err}");
            assert!(v_err < tol_v, "{name} ({tag}) v_err={v_err}");
            assert!(du_err < tol_du_dv, "{name} ({tag}) du_err={du_err}");
            assert!(dv_err < tol_du_dv, "{name} ({tag}) dv_err={dv_err}");
            assert!(dq_err < tol_dq, "{name} ({tag}) dq_err={dq_err}");
        }
    }
}

#[test]
#[ignore = "Metal GPU throughput benchmark (run with --ignored --nocapture)"]
fn bench_forest_vs_legacy_g1_2048_worlds_metal() {
    use std::time::Instant;
    let device = ForestEngine::default_device().unwrap();
    let legacy = Engine::new(&device).unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 4;
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    let n = 2048usize;
    let mut q_data = Vec::with_capacity(n * 36);
    for w in 0..n {
        for (i, &v) in model.init_qpos.iter().enumerate().take(36) {
            let mut val = v as f32;
            if i == 2 {
                val -= 0.01;
            } else if i >= 7 {
                val += 0.05 * ((w as f32 * 0.13 + i as f32 * 0.37).sin());
            }
            q_data.push(val);
        }
    }
    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_data, [n, 36]), &device),
        qvel: Tensor::zeros([n, 35], &device),
        warm: Tensor::zeros([n, 35], &device),
    };
    let ctrl = Tensor::zeros([n, 29], &device);
    let domain = Domain {
        friction: Tensor::ones([n], &device),
        com: Tensor::zeros([n, 3], &device),
    };
    let dq = Tensor::ones([n, 36], &device);
    let dv = Tensor::ones([n, 35], &device);

    let (s_l, t_l) = legacy.step(&state, &ctrl, &domain).unwrap();
    let _ = legacy.vjp(&t_l, &domain, &dq, &dv).unwrap();
    let _ = values(s_l.qpos);
    let (s_f, t_f) = forest.step(&state, &ctrl, &domain).unwrap();
    let _ = forest.vjp(&t_f, &domain, &dq, &dv).unwrap();
    let _ = values(s_f.qpos);

    let steps = 20usize;
    let t0 = Instant::now();
    let mut cur = state.clone();
    for _ in 0..steps {
        let (next, tape) = legacy.step(&cur, &ctrl, &domain).unwrap();
        let _ = legacy.vjp(&tape, &domain, &dq, &dv).unwrap();
        cur = next;
    }
    let _ = values(cur.qpos);
    let legacy_ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;

    let t1 = Instant::now();
    let mut cur = state.clone();
    for _ in 0..steps {
        cur = forest.forward(&cur, &ctrl, &domain).unwrap();
    }
    let _ = values(cur.qpos);
    let forest_fwd_ms = t1.elapsed().as_secs_f64() * 1000.0 / steps as f64;

    let t2 = Instant::now();
    let mut cur = state;
    for _ in 0..steps {
        let (next, tape) = forest.step(&cur, &ctrl, &domain).unwrap();
        let _ = forest.vjp(&tape, &domain, &dq, &dv).unwrap();
        cur = next;
    }
    let _ = values(cur.qpos);
    let forest_ms = t2.elapsed().as_secs_f64() * 1000.0 / steps as f64;

    eprintln!(
        "2048w G1 (4 substeps): legacy_fwd+vjp={legacy_ms:.2} ms | forest_32lane_sparse: fwd={forest_fwd_ms:.2} ms, vjp={:.2} ms, total={forest_ms:.2} ms (ratio={:.2}x)",
        forest_ms - forest_fwd_ms,
        forest_ms / legacy_ms
    );
}
