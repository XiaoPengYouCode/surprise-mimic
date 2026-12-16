use serde::Deserialize;
use surprise_layout::Layout;
use surprise_model::EngineModel;
use surprise_sim::forward;

#[derive(Deserialize)]
struct Fixture {
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    xpos: Vec<[f64; 3]>,
    xquat: Vec<[f64; 4]>,
    cvel: Vec<[f64; 6]>,
    subtree_com: Vec<[f64; 3]>,
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn g1_forward_kinematics_matches_mujoco() {
    let model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/g1_kinematics.json")).unwrap();
    let out = forward(&model, &layout, &fixture.qpos, &fixture.qvel);

    assert_eq!(out.xpos.len(), fixture.xpos.len());
    for body in 0..fixture.xpos.len() {
        for k in 0..3 {
            assert!(
                close(out.xpos[body][k], fixture.xpos[body][k]),
                "xpos[{body}][{k}]"
            );
            assert!(
                close(out.subtree_com[body][k], fixture.subtree_com[body][k]),
                "subtree_com[{body}][{k}]"
            );
        }
        for k in 0..4 {
            assert!(
                close(out.xquat[body][k], fixture.xquat[body][k]),
                "xquat[{body}][{k}]"
            );
        }
        for k in 0..6 {
            assert!(
                close(out.cvel[body][k], fixture.cvel[body][k]),
                "cvel[{body}][{k}]"
            );
        }
    }
}
