#![allow(dead_code)]

use burn::tensor::{Device, Tensor, TensorData};
use surprise_engine::layout::Layout;
use surprise_engine::{Domain, ForestEngine, ForestTape, State};
use surprise_model::EngineModel;

pub fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.to_data().try_into_vec::<f32>().unwrap()
}

pub fn rel_l2_f32_f64(a: &[f32], b: &[f64]) -> f64 {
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

pub fn dot_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * y).sum()
}

pub fn tensor_1x(vals: &[f64], device: &Device) -> Tensor<2> {
    let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
    Tensor::from_data(TensorData::new(f32s, [1, vals.len()]), device)
}

pub fn read_vec(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

pub fn run_gpu_step(
    device: &Device,
    model: &EngineModel,
    com_body: &str,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
) -> (Vec<f32>, Vec<f32>, ForestEngine, ForestTape) {
    let layout = Layout::from_model(model, com_body).unwrap();
    let engine = ForestEngine::from_model(device, model, &layout).unwrap();
    let state = State {
        qpos: tensor_1x(qpos, device),
        qvel: tensor_1x(qvel, device),
        warm: Tensor::zeros([1, model.nv()], device),
    };
    let ctrl_t = if ctrl.is_empty() {
        Tensor::zeros([1, 0], device)
    } else {
        tensor_1x(ctrl, device)
    };
    let domain = Domain {
        friction: Tensor::ones([1], device),
        com: Tensor::zeros([1, 3], device),
    };
    let (next, tape) = engine.step(&state, &ctrl_t, &domain).unwrap();
    (read_vec(next.qpos), read_vec(next.qvel), engine, tape)
}

/// Evaluate scalar projection `bar_q · q_next + bar_v · v_next` of `engine.forward(...)`
/// at shifted `(qpos + dq_s * dir_q, qvel + dv_s * dir_v, ctrl + du_s * dir_u)` for a single world.
pub fn gpu_forward_proj_1w(
    device: &Device,
    engine: &ForestEngine,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    friction_scale: f32,
    com_offset: [f32; 3],
    bar_q: &[f64],
    bar_v: &[f64],
) -> f64 {
    let state = State {
        qpos: tensor_1x(qpos, device),
        qvel: tensor_1x(qvel, device),
        warm: Tensor::zeros([1, qvel.len()], device),
    };
    let ctrl_t = if ctrl.is_empty() {
        Tensor::zeros([1, 0], device)
    } else {
        tensor_1x(ctrl, device)
    };
    let domain = Domain {
        friction: Tensor::from_data(TensorData::new(vec![friction_scale], [1]), device),
        com: Tensor::from_data(TensorData::new(com_offset.to_vec(), [1, 3]), device),
    };
    let out = engine.forward(&state, &ctrl_t, &domain).unwrap();
    let oq = read_vec(out.qpos);
    let ov = read_vec(out.qvel);
    dot_f32_f64(&oq, bar_q) + dot_f32_f64(&ov, bar_v)
}

/// Central directional finite-difference derivative of `bar_q · q_next + bar_v · v_next`
/// along `(dir_q, dir_v, dir_u)` using `engine.forward`.
pub fn gpu_step_directional_fd(
    device: &Device,
    engine: &ForestEngine,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    friction_scale: f32,
    com_offset: [f32; 3],
    bar_q: &[f64],
    bar_v: &[f64],
    dir_q: Option<&[f64]>,
    dir_v: Option<&[f64]>,
    dir_u: Option<&[f64]>,
    eps: f64,
) -> f64 {
    let mut qp = qpos.to_vec();
    let mut qm = qpos.to_vec();
    if let Some(dq) = dir_q {
        for i in 0..qp.len() {
            qp[i] += eps * dq[i];
            qm[i] -= eps * dq[i];
        }
    }
    let mut vp = qvel.to_vec();
    let mut vm = qvel.to_vec();
    if let Some(dv) = dir_v {
        for i in 0..vp.len() {
            vp[i] += eps * dv[i];
            vm[i] -= eps * dv[i];
        }
    }
    let mut up = ctrl.to_vec();
    let mut um = ctrl.to_vec();
    if let Some(du) = dir_u {
        for i in 0..up.len() {
            up[i] += eps * du[i];
            um[i] -= eps * du[i];
        }
    }
    let lp = gpu_forward_proj_1w(
        device,
        engine,
        &qp,
        &vp,
        &up,
        friction_scale,
        com_offset,
        bar_q,
        bar_v,
    );
    let lm = gpu_forward_proj_1w(
        device,
        engine,
        &qm,
        &vm,
        &um,
        friction_scale,
        com_offset,
        bar_q,
        bar_v,
    );
    (lp - lm) / (2.0 * eps)
}

#[cfg(feature = "mujoco")]
pub mod mujoco_ref {
    use mujoco_rs::wrappers::mj_data::MjData;
    use mujoco_rs::wrappers::mj_model::MjModel;
    use surprise_engine::layout::Layout;
    use surprise_model::EngineModel;

    pub struct MjStepOut {
        pub qpos: Vec<f64>,
        pub qvel: Vec<f64>,
        pub ncon: usize,
    }

    pub struct MjKinematicsOut {
        pub xpos: Vec<f64>,
        pub xquat: Vec<f64>,
        pub cvel: Vec<f64>,
        pub subtree_com: Vec<f64>,
    }

    fn compile_mj_model(
        model: &EngineModel,
        com_body: &str,
        friction_scale: f64,
        com_offset: [f64; 3],
    ) -> MjModel {
        let mut owned = model.clone();
        if friction_scale != 1.0 {
            for p in &mut owned.pairs {
                p.friction[0] *= friction_scale;
                p.friction[1] *= friction_scale;
            }
        }
        if com_offset != [0.0, 0.0, 0.0] {
            let layout = Layout::from_model(&owned, com_body).unwrap();
            let b = &mut owned.bodies[layout.torso];
            b.ipos[0] += com_offset[0];
            b.ipos[1] += com_offset[1];
            b.ipos[2] += com_offset[2];
        }
        let xml = owned.to_mjcf_xml();
        let mut mj_model = MjModel::from_xml_string(&xml).unwrap_or_else(|e| {
            panic!(
                "MuJoCo failed to compile MJCF for {}: {e}\n{xml}",
                owned.robot
            )
        });
        if !owned.hfields.is_empty() {
            let mut flat: Vec<f32> = Vec::new();
            for hf in &owned.hfields {
                flat.extend(hf.data.iter().map(|&v| v as f32));
            }
            let dst = mj_model.hfield_data_mut();
            assert_eq!(dst.len(), flat.len(), "hfield_data length mismatch");
            dst.copy_from_slice(&flat);
        }
        mj_model
    }

    pub fn step(
        model: &EngineModel,
        com_body: &str,
        qpos: &[f64],
        qvel: &[f64],
        ctrl: &[f64],
        substeps: usize,
        friction_scale: f64,
        com_offset: [f64; 3],
    ) -> MjStepOut {
        let mj_model = compile_mj_model(model, com_body, friction_scale, com_offset);
        let mut mj_data = MjData::new(&mj_model);
        mj_data.qpos_mut().copy_from_slice(qpos);
        mj_data.qvel_mut().copy_from_slice(qvel);
        if !ctrl.is_empty() {
            mj_data.ctrl_mut().copy_from_slice(ctrl);
        }
        let mut ncon = 0usize;
        for _ in 0..substeps.max(1) {
            mj_data.step();
            ncon = mj_data.ncon() as usize;
        }
        MjStepOut {
            qpos: mj_data.qpos().to_vec(),
            qvel: mj_data.qvel().to_vec(),
            ncon,
        }
    }

    pub fn kinematics(
        model: &EngineModel,
        com_body: &str,
        qpos: &[f64],
        qvel: &[f64],
        com_offset: [f64; 3],
    ) -> MjKinematicsOut {
        let mj_model = compile_mj_model(model, com_body, 1.0, com_offset);
        let mut mj_data = MjData::new(&mj_model);
        mj_data.qpos_mut().copy_from_slice(qpos);
        mj_data.qvel_mut().copy_from_slice(qvel);
        mj_data.forward();
        MjKinematicsOut {
            xpos: mj_data.xpos().iter().flatten().copied().collect(),
            xquat: mj_data.xquat().iter().flatten().copied().collect(),
            cvel: mj_data.cvel().iter().flatten().copied().collect(),
            subtree_com: mj_data.subtree_com().iter().flatten().copied().collect(),
        }
    }
}
