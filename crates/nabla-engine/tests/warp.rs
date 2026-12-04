#![cfg(feature = "warp-oracle")]

use candle_core::{DType, Device, Tensor};
use nabla_engine::{State, WarpOracle};
use std::path::Path;

#[test]
#[ignore = "requires the pinned MuJoCo Warp Python environment and G1 fixture"]
fn nominal_cpu_warp_steps() {
    let location = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../upstream/NablaEngine/fixtures/mjlab/g1_train.mjb");
    let mut engine = WarpOracle::new(&location, 1).unwrap();
    let q: [f32; 36] = [
        0., 0., 0.755, 1., 0., 0., 0., -0.312, 0., 0., 0.669, -0.363, 0., -0.312, 0., 0., 0.669,
        -0.363, 0., 0., 0., 0.073, 0.2, 0.22, 0., 1., 0., 0., 0., 0.2, -0.22, 0., 1., 0., 0., 0.,
    ];
    let d = Device::Cpu;
    let mut state = State {
        qpos: Tensor::from_slice(&q, (1, 36), &d).unwrap(),
        qvel: Tensor::zeros((1, 35), DType::F32, &d).unwrap(),
        warm: Tensor::zeros((1, 35), DType::F32, &d).unwrap(),
    };
    let ctrl = state.qpos.narrow(1, 7, 29).unwrap();
    for (z, v) in [(0.7539574, -0.07725155), (0.75191325, -0.11310316)] {
        state = engine.forward(&state, &ctrl).unwrap();
        assert!((state.qpos.to_vec2::<f32>().unwrap()[0][2] - z).abs() < 1e-5);
        assert!((state.qvel.to_vec2::<f32>().unwrap()[0][2] - v).abs() < 2e-5);
    }
}
