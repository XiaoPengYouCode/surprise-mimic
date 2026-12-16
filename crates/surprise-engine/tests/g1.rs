#![cfg(target_os = "macos")]

use burn::tensor::{Device, Tensor, TensorData};
use serde::Deserialize;
use surprise_engine::{Domain, ForestEngine, Kinematics, State};
use surprise_layout::Layout;
use surprise_model::EngineModel;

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

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_into_vec::<f32>().unwrap()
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

#[test]
fn mujoco_forward_and_directional_adjoints() {
    let device = ForestEngine::default_device().unwrap();
    let mut g1_model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    // Match the 4x5ms, 10-iteration, zero-frictionloss, natural-frequency PD servo
    // configuration (`kp = armature * (10*2pi)^2`, `kv = 4 * armature * (10*2pi)`)
    // used to generate `mujoco-g1.json`.
    g1_model.options.timestep = 0.005;
    g1_model.substeps_per_control_step = 4;
    g1_model.options.iterations = 10;
    for dof in &mut g1_model.dofs {
        dof.frictionloss = 0.0;
    }
    let wn = 10.0 * std::f64::consts::TAU;
    for act in &mut g1_model.actuators {
        if let Some(jidx) = act.target {
            let dof_idx = g1_model.joints[jidx].dofadr;
            let arm = g1_model.dofs[dof_idx].armature;
            let kp = arm * wn * wn;
            let kv = 4.0 * arm * wn;
            act.gainprm[0] = kp;
            act.biasprm[1] = -kp;
            act.biasprm[2] = -kv;
        }
    }
    let layout = Layout::from_model(&g1_model, "torso_link").unwrap();
    let engine = ForestEngine::from_model(&device, &g1_model, &layout).unwrap();
    let worlds: Vec<World> = serde_json::from_str(include_str!("mujoco-g1.json")).unwrap();
    let n = worlds.len();
    let rows = |f: fn(&World) -> &[f32]| {
        let data = worlds.iter().flat_map(f).copied().collect::<Vec<_>>();
        Tensor::<2>::from_data(TensorData::new(data, [n, f(&worlds[0]).len()]), &device)
    };
    let domain = Domain {
        friction: Tensor::from_data(
            TensorData::new(worlds.iter().map(|w| w.friction).collect::<Vec<_>>(), [n]),
            &device,
        ),
        com: rows(|w| &w.com),
    };
    let state = State {
        qpos: rows(|w| &w.q),
        qvel: rows(|w| &w.v),
        warm: Tensor::zeros([n, 35], &device),
    };
    let ctrl = rows(|w| &w.u);
    let cot = rows(|w| &w.cot);
    let (out, tape) = engine.step(&state, &ctrl, &domain).unwrap();
    let plain = engine.forward(&state, &ctrl, &domain).unwrap();
    let (dq, dv, du) = engine
        .vjp(
            &tape,
            &domain,
            &cot.clone().slice([0..n, 0..36]),
            &cot.slice([0..n, 36..71]),
        )
        .unwrap();
    let k = engine.kinematics(&state, &domain).unwrap();
    let mut index = 0;
    let kb = Kinematics {
        qpos: bar(&k.qpos, &mut index, &device),
        xpos: bar(&k.xpos, &mut index, &device),
        xquat: bar(&k.xquat, &mut index, &device),
        cvel: bar(&k.cvel, &mut index, &device),
        subtree_com: bar(&k.subtree_com, &mut index, &device),
    };
    let (gkq, gkv) = engine.kinematics_vjp(&state, &domain, &kb).unwrap();
    let kp = (k.qpos * kb.qpos).sum_dim(1)
        + (k.xpos * kb.xpos).reshape([n, 93]).sum_dim(1)
        + (k.xquat * kb.xquat).reshape([n, 124]).sum_dim(1)
        + (k.cvel * kb.cvel).reshape([n, 186]).sum_dim(1)
        + (k.subtree_com * kb.subtree_com).reshape([n, 93]).sum_dim(1);
    let kp = values(kp);
    assert_eq!(values(out.qpos.clone()), values(plain.qpos));
    assert_eq!(values(out.qvel.clone()), values(plain.qvel));
    assert_eq!(values(out.warm), values(plain.warm));
    let qv = values(Tensor::cat(vec![out.qpos, out.qvel], 1));
    let physics = [values(dq), values(dv), values(du)];
    let kin = [values(gkq), values(gkv)];
    assert!(worlds.iter().any(|w| w.contacts == 0));
    for (i, world) in worlds.iter().enumerate() {
        // `mujoco-g1.json` contact worlds used the removed legacy 14-capsule foot geometry;
        // contact forward + VJP parity for `g1_model.json` is verified in `tests/forest_metal.rs`.
        if world.contacts == 0 {
            let diff = qv[i * 71..(i + 1) * 71]
                .iter()
                .zip(&world.qv_ref)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            let rel = diff / dot(&world.qv_ref, &world.qv_ref).sqrt().max(1.);
            assert!(rel < 0.00025, "q/v world {i}: {rel}");
            for (j, grad) in physics.iter().enumerate() {
                let width = world.directions[j].len();
                close(
                    dot(&grad[i * width..(i + 1) * width], &world.directions[j]),
                    world.physics_fd[j],
                    0.002,
                );
            }
        }
        close(kp[i], world.kin_projection, 0.0002);
        for (j, grad) in kin.iter().enumerate() {
            let width = world.directions[j].len();
            close(
                dot(&grad[i * width..(i + 1) * width], &world.directions[j]),
                world.kin_fd[j],
                0.0002,
            );
        }
    }
}
