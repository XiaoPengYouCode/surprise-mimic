use serde::Deserialize;
use surprise_layout::Layout;
use surprise_model::EngineModel;
use surprise_sim::dynamics;

#[derive(Deserialize)]
struct DynamicsFixture {
    qpos: Vec<f64>,
    mass: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let scale = 1.0 + expected.abs();
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{label}: actual={actual}, expected={expected}, diff={}",
        (actual - expected).abs()
    );
}

#[test]
fn g1_mass_matrix_and_bias_match_mujoco_fixture() {
    let model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let fixture: DynamicsFixture =
        serde_json::from_str(include_str!("fixtures/g1_dynamics.json")).unwrap();
    let qvel = vec![0.0; model.nv()];
    let out = dynamics(&model, &layout, &fixture.qpos, &qvel);

    assert_eq!(out.mass.len(), fixture.mass.len());
    for i in 0..fixture.mass.len() {
        for j in 0..fixture.mass[i].len() {
            assert_close(
                &format!("M[{i}][{j}]"),
                out.mass[i][j],
                fixture.mass[i][j],
                1e-9,
            );
        }
    }
    assert_eq!(out.bias.len(), fixture.bias.len());
    for i in 0..fixture.bias.len() {
        assert_close(&format!("bias[{i}]"), out.bias[i], fixture.bias[i], 1e-9);
    }
}
