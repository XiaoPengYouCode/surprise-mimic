#![cfg(feature = "warp-oracle")]

use burn::tensor::{Device, Tensor};
use nabla_engine::{State, WarpOracle};
use std::path::Path;

#[test]
#[ignore = "requires the pinned MuJoCo Warp Python environment and G1 fixture"]
fn nominal_cpu_warp_steps() {
    let directory = std::env::var_os("LAFAN1_G1_DIR").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
        std::path::PathBuf::from,
    );
    let location = directory.join("g1_train.mjb");
    let mut engine = WarpOracle::new(&location, 1).unwrap();
    let q: [f32; 36] = [
        0., 0., 0.755, 1., 0., 0., 0., -0.312, 0., 0., 0.669, -0.363, 0., -0.312, 0., 0., 0.669,
        -0.363, 0., 0., 0., 0.073, 0.2, 0.22, 0., 1., 0., 0., 0., 0.2, -0.22, 0., 1., 0., 0., 0.,
    ];
    let d = Device::flex();
    let mut state = State {
        qpos: Tensor::from_data([q], &d),
        qvel: Tensor::zeros([1, 35], &d),
        warm: Tensor::zeros([1, 35], &d),
    };
    let ctrl = state.qpos.clone().slice_dim(1, 7..36);
    for (z, v) in [(0.7539574, -0.07725155), (0.75191325, -0.11310316)] {
        state = engine.forward(&state, &ctrl).unwrap();
        assert!((state.qpos.to_data().as_slice::<f32>().unwrap()[2] - z).abs() < 1e-5);
        assert!((state.qvel.to_data().as_slice::<f32>().unwrap()[2] - v).abs() < 2e-5);
    }
}
