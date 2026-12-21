#![cfg(target_os = "macos")]

use burn::tensor::{Device, Tensor, TensorData};
use surprise_engine::{Domain, ForestEngine, Kinematics, State};
use surprise_layout::Layout;
use surprise_model::EngineModel;
use surprise_sim::{
    DomainParams, SimState, compute_body_invweight0, forward as cpu_forward, step_control,
    step_control_vjp,
};

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_into_vec::<f32>().unwrap()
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

fn bar<const D: usize>(tensor: &Tensor<D>, index: &mut u16, device: &Device) -> Tensor<D> {
    let shape = tensor.dims();
    let width = shape[1..].iter().product::<usize>();
    let row = (0..width)
        .map(|_| {
            let value = (f32::from(*index) * 0.345 + 0.2).sin();
            *index += 1;
            value
        })
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(row.repeat(shape[0]), shape), device)
}

fn kin_projection(k: &Kinematics, kb: &Kinematics) -> Vec<f32> {
    let n = k.qpos.dims()[0];
    let nb = k.xpos.dims()[1];
    let p = (k.qpos.clone() * kb.qpos.clone()).sum_dim(1)
        + (k.xpos.clone() * kb.xpos.clone())
            .reshape([n, nb * 3])
            .sum_dim(1)
        + (k.xquat.clone() * kb.xquat.clone())
            .reshape([n, nb * 4])
            .sum_dim(1)
        + (k.cvel.clone() * kb.cvel.clone())
            .reshape([n, nb * 6])
            .sum_dim(1)
        + (k.subtree_com.clone() * kb.subtree_com.clone())
            .reshape([n, nb * 3])
            .sum_dim(1);
    values(p)
}

#[test]
fn g1_kinematics_vjp_and_domain_offsets_match_cpu_and_fd() {
    let device = ForestEngine::default_device().unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 2;
    model.options.iterations = 20;
    model.options.ls_iterations = 12;

    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let engine = ForestEngine::from_model(&device, &model, &layout).unwrap();
    let nq = model.nq();
    let nv = model.nv();
    let nu = model.nu();
    let nb = model.nbody();

    // World 0: nominal domain (for exact CPU FK comparison).
    // World 1: non-zero CoM offset and non-unit friction in ground contact.
    let n = 2usize;
    let mut q_rows = Vec::with_capacity(n * nq);
    let mut v_rows = Vec::with_capacity(n * nv);
    let mut u_rows = Vec::with_capacity(n * nu);
    for w in 0..n {
        let mut q = model.init_qpos.clone();
        q[2] = if w == 0 { 1.15 } else { q[2] - 0.015 };
        for i in 7..nq {
            q[i] += if w == 0 {
                0.12 * ((i as f64) * 0.41).sin()
            } else {
                0.03 * ((i as f64) * 0.41 + 0.7).sin()
            };
        }
        q_rows.extend(q.iter().map(|&x| x as f32));
        for i in 0..nv {
            v_rows.push((0.35 * ((i as f64) * 0.37 + (w as f64) * 1.1).cos()) as f32);
        }
        for i in 0..nu {
            u_rows.push((0.15 * ((i as f64) * 0.29 - (w as f64) * 0.5).sin()) as f32);
        }
    }

    let frictions = [1.0f32, 0.55f32];
    let coms = [[0.0f32, 0.0, 0.0], [0.035f32, -0.025, 0.04]];
    let domain = Domain {
        friction: Tensor::from_data(TensorData::new(frictions.to_vec(), [n]), &device),
        com: Tensor::from_data(
            TensorData::new(coms.into_iter().flatten().collect::<Vec<_>>(), [n, 3]),
            &device,
        ),
    };
    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_rows.clone(), [n, nq]), &device),
        qvel: Tensor::from_data(TensorData::new(v_rows.clone(), [n, nv]), &device),
        warm: Tensor::zeros([n, nv], &device),
    };
    let ctrl = Tensor::from_data(TensorData::new(u_rows.clone(), [n, nu]), &device);

    // 1. Nominal kinematics outputs (including non-zero cvel) match CPU `surprise_sim::forward`.
    let k = engine.kinematics(&state, &domain).unwrap();
    let q0_f64: Vec<f64> = q_rows[..nq].iter().map(|&x| f64::from(x)).collect();
    let v0_f64: Vec<f64> = v_rows[..nv].iter().map(|&x| f64::from(x)).collect();
    let cpu_k = cpu_forward(&model, &layout, &q0_f64, &v0_f64);
    let gpu_xpos = values(k.xpos.clone());
    let gpu_xquat = values(k.xquat.clone());
    let gpu_cvel = values(k.cvel.clone());
    let gpu_com = values(k.subtree_com.clone());
    let cpu_xpos: Vec<f64> = cpu_k.xpos.iter().flatten().copied().collect();
    let cpu_xquat: Vec<f64> = cpu_k.xquat.iter().flatten().copied().collect();
    let cpu_cvel: Vec<f64> = cpu_k.cvel.iter().flatten().copied().collect();
    let cpu_com: Vec<f64> = cpu_k.subtree_com.iter().flatten().copied().collect();
    assert!(
        cpu_cvel.iter().map(|x| x.abs()).fold(0.0, f64::max) > 0.1,
        "cvel must be non-trivial"
    );
    assert!(rel_l2_f32_f64(&gpu_xpos[..nb * 3], &cpu_xpos) < 1e-5);
    assert!(rel_l2_f32_f64(&gpu_xquat[..nb * 4], &cpu_xquat) < 1e-5);
    assert!(rel_l2_f32_f64(&gpu_cvel[..nb * 6], &cpu_cvel) < 1e-4);
    assert!(rel_l2_f32_f64(&gpu_com[..nb * 3], &cpu_com) < 1e-5);

    // 2. `kinematics_vjp` matches directional central finite differences for both worlds
    //    (including world 1 with non-zero `domain.com`).
    let mut index = 0;
    let kb = Kinematics {
        qpos: bar(&k.qpos, &mut index, &device),
        xpos: bar(&k.xpos, &mut index, &device),
        xquat: bar(&k.xquat, &mut index, &device),
        cvel: bar(&k.cvel, &mut index, &device),
        subtree_com: bar(&k.subtree_com, &mut index, &device),
    };
    let (gkq, gkv) = engine.kinematics_vjp(&state, &domain, &kb).unwrap();
    let gkq_v = values(gkq);
    let gkv_v = values(gkv);

    let dir_q: Vec<f32> = (0..nq)
        .map(|i| ((i as f32) * 0.53 + 0.1).sin() * if (3..7).contains(&i) { 0.2 } else { 1.0 })
        .collect();
    let dir_v: Vec<f32> = (0..nv).map(|i| ((i as f32) * 0.47 - 0.3).cos()).collect();
    let eps = 1e-3f32;

    let make_shifted = |dq_scale: f32, dv_scale: f32| {
        let mut q_s = q_rows.clone();
        let mut v_s = v_rows.clone();
        for w in 0..n {
            for i in 0..nq {
                q_s[w * nq + i] += dq_scale * dir_q[i];
            }
            for i in 0..nv {
                v_s[w * nv + i] += dv_scale * dir_v[i];
            }
        }
        State {
            qpos: Tensor::from_data(TensorData::new(q_s, [n, nq]), &device),
            qvel: Tensor::from_data(TensorData::new(v_s, [n, nv]), &device),
            warm: Tensor::zeros([n, nv], &device),
        }
    };

    let qp = kin_projection(
        &engine.kinematics(&make_shifted(eps, 0.0), &domain).unwrap(),
        &kb,
    );
    let qm = kin_projection(
        &engine
            .kinematics(&make_shifted(-eps, 0.0), &domain)
            .unwrap(),
        &kb,
    );
    let vp = kin_projection(
        &engine.kinematics(&make_shifted(0.0, eps), &domain).unwrap(),
        &kb,
    );
    let vm = kin_projection(
        &engine
            .kinematics(&make_shifted(0.0, -eps), &domain)
            .unwrap(),
        &kb,
    );
    for w in 0..n {
        let an_q: f32 = gkq_v[w * nq..(w + 1) * nq]
            .iter()
            .zip(&dir_q)
            .map(|(a, b)| a * b)
            .sum();
        let fd_q = (qp[w] - qm[w]) / (2.0 * eps);
        let rel_q = (an_q - fd_q).abs() / fd_q.abs().max(1.0);
        assert!(rel_q < 2e-3, "world {w} kin dq: an={an_q} fd={fd_q}");

        let an_v: f32 = gkv_v[w * nv..(w + 1) * nv]
            .iter()
            .zip(&dir_v)
            .map(|(a, b)| a * b)
            .sum();
        let fd_v = (vp[w] - vm[w]) / (2.0 * eps);
        let rel_v = (an_v - fd_v).abs() / fd_v.abs().max(1.0);
        assert!(rel_v < 2e-3, "world {w} kin dv: an={an_v} fd={fd_v}");
    }

    // 3. Step + VJP parity with CPU reference under non-zero `domain.com` and `domain.friction`.
    let (out, tape) = engine.step(&state, &ctrl, &domain).unwrap();
    let bar_q: Vec<f64> = (0..nq).map(|i| ((i as f64) * 0.23 + 0.1).sin()).collect();
    let bar_v: Vec<f64> = (0..nv).map(|i| ((i as f64) * 0.19 - 0.3).cos()).collect();
    let bar_q_t = Tensor::from_data(
        TensorData::new(
            bar_q
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
                .repeat(n),
            [n, nq],
        ),
        &device,
    );
    let bar_v_t = Tensor::from_data(
        TensorData::new(
            bar_v
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
                .repeat(n),
            [n, nv],
        ),
        &device,
    );
    let (dq_g, dv_g, du_g) = engine.vjp(&tape, &domain, &bar_q_t, &bar_v_t).unwrap();
    let out_q = values(out.qpos);
    let out_v = values(out.qvel);
    let dq_v = values(dq_g);
    let dv_v = values(dv_g);
    let du_v = values(du_g);

    let invw = compute_body_invweight0(&model, &layout);
    let w = 1usize;
    let dp = DomainParams {
        friction_scale: f64::from(frictions[w]),
        com_offset: [
            f64::from(coms[w][0]),
            f64::from(coms[w][1]),
            f64::from(coms[w][2]),
        ],
    };
    let (cpu_out, cpu_tapes) = step_control(
        &model,
        &layout,
        &invw,
        &SimState {
            qpos: q_rows[w * nq..(w + 1) * nq]
                .iter()
                .map(|&x| f64::from(x))
                .collect(),
            qvel: v_rows[w * nv..(w + 1) * nv]
                .iter()
                .map(|&x| f64::from(x))
                .collect(),
            warm: vec![0.0; nv],
        },
        &u_rows[w * nu..(w + 1) * nu]
            .iter()
            .map(|&x| f64::from(x))
            .collect::<Vec<_>>(),
        dp,
        2,
    );
    let cpu_grad = step_control_vjp(&model, &layout, &invw, &cpu_tapes, dp, &bar_q, &bar_v);
    assert!(rel_l2_f32_f64(&out_q[w * nq..(w + 1) * nq], &cpu_out.qpos) < 5e-4);
    assert!(rel_l2_f32_f64(&out_v[w * nv..(w + 1) * nv], &cpu_out.qvel) < 2e-3);
    assert!(rel_l2_f32_f64(&du_v[w * nu..(w + 1) * nu], &cpu_grad.dctrl) < 2e-2);
    assert!(rel_l2_f32_f64(&dv_v[w * nv..(w + 1) * nv], &cpu_grad.dqvel) < 2e-2);
    let dq_err = rel_l2_f32_f64(&dq_v[w * nq..(w + 1) * nq], &cpu_grad.dqpos);
    assert!(dq_err < 2e-2, "domain-offset dqpos rel_l2={dq_err}");
}
