#![cfg(target_os = "macos")]

use candle_core::{DType, Device, Tensor};
use nabla_engine::{Domain, Engine, Kinematics, State};
use serde::Deserialize;

#[derive(Deserialize)]
struct World {
    q: Vec<f32>,
    v: Vec<f32>,
    u: Vec<f32>,
    friction: f32,
    com: Vec<f32>,
    qv_ref: Vec<f32>,
    cot: Vec<f32>,
    directions: Vec<Vec<f32>>,
    physics_fd: Vec<f32>,
    kin_projection: f32,
    kin_fd: Vec<f32>,
    contacts: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn close(value: f32, reference: f32, tol: f32) {
    let rel = (value - reference).abs() / reference.abs().max(1.);
    assert!(rel < tol, "{value} vs {reference}, relative {rel}");
}

#[test]
fn mujoco_forward_and_directional_adjoints() {
    let device = Device::new_metal(0).unwrap();
    let engine = Engine::new(&device).unwrap();
    let worlds: Vec<World> = serde_json::from_str(include_str!("mujoco-g1.json")).unwrap();
    let n = worlds.len();
    let rows = |f: fn(&World) -> &[f32]| {
        let a = worlds.iter().flat_map(f).copied().collect::<Vec<_>>();
        Tensor::from_vec(a, (n, f(&worlds[0]).len()), &device).unwrap()
    };
    let domain = Domain {
        friction: Tensor::new(
            worlds.iter().map(|w| w.friction).collect::<Vec<_>>(),
            &device,
        )
        .unwrap(),
        com: rows(|w| &w.com),
    };
    let state = State {
        qpos: rows(|w| &w.q),
        qvel: rows(|w| &w.v),
        warm: Tensor::zeros((n, 35), DType::F32, &device).unwrap(),
    };
    let ctrl = rows(|w| &w.u);
    let cot = rows(|w| &w.cot);
    let (out, tape) = engine.step(&state, &ctrl, &domain).unwrap();
    let plain = engine.forward(&state, &ctrl, &domain).unwrap();
    let (dq, dv, du) = engine
        .vjp(
            &tape,
            &domain,
            &cot.narrow(1, 0, 36).unwrap(),
            &cot.narrow(1, 36, 35).unwrap(),
        )
        .unwrap();
    let k = engine.kinematics(&state, &domain).unwrap();
    let mut idx = 0u16;
    let mut make_bar = |t: &Tensor| {
        let size = t.elem_count() / n;
        let values = (0..size)
            .map(|_| {
                let a = (f32::from(idx) * 0.345 + 0.2).sin();
                idx += 1;
                a
            })
            .collect::<Vec<_>>()
            .repeat(n);
        Tensor::from_vec(values, t.shape(), &device).unwrap()
    };
    let kb = Kinematics {
        qpos: make_bar(&k.qpos),
        xpos: make_bar(&k.xpos),
        xquat: make_bar(&k.xquat),
        cvel: make_bar(&k.cvel),
        subtree_com: make_bar(&k.subtree_com),
    };
    let (gkq, gkv) = engine.kinematics_vjp(&state, &domain, &kb).unwrap();
    let kv = [&k.qpos, &k.xpos, &k.xquat, &k.cvel, &k.subtree_com];
    let bv = [&kb.qpos, &kb.xpos, &kb.xquat, &kb.cvel, &kb.subtree_com];
    let mut kp = vec![0.; n];
    for (v, b) in kv.into_iter().zip(bv) {
        let prod = (v * b)
            .unwrap()
            .reshape((n, ()))
            .unwrap()
            .sum(1)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        kp.iter_mut().zip(prod).for_each(|(k, p)| *k += p);
    }
    let qv = Tensor::cat(&[&out.qpos, &out.qvel], 1)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    assert_eq!(
        out.qvel.to_vec2::<f32>().unwrap(),
        plain.qvel.to_vec2::<f32>().unwrap()
    );
    assert!(worlds.iter().any(|w| w.contacts > 0));
    assert!(worlds.iter().any(|w| w.contacts == 0));
    for (i, w) in worlds.iter().enumerate() {
        let diff = qv[i]
            .iter()
            .zip(&w.qv_ref)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        let rel = diff / dot(&w.qv_ref, &w.qv_ref).sqrt().max(1.);
        assert!(rel < 0.00025, "q/v world {i}: {rel}");
        for (j, g) in [&dq, &dv, &du].iter().enumerate() {
            let values = g.to_vec2::<f32>().unwrap();
            close(dot(&values[i], &w.directions[j]), w.physics_fd[j], 0.002);
        }
        close(kp[i], w.kin_projection, 0.0002);
        for (j, g) in [&gkq, &gkv].iter().enumerate() {
            close(
                dot(&g.to_vec2::<f32>().unwrap()[i], &w.directions[j]),
                w.kin_fd[j],
                0.0002,
            );
        }
    }
}
