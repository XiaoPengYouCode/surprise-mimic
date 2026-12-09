#![cfg(feature = "mujoco")]

use nabla_model::{ExportOptions, export_mjcf};

fn g1_options() -> ExportOptions {
    ExportOptions {
        robot: "g1".into(),
        foot_geoms: [
            "left_foot1_collision",
            "left_foot2_collision",
            "left_foot3_collision",
            "right_foot1_collision",
            "right_foot2_collision",
            "right_foot3_collision",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        com_body: "torso_link".into(),
        substeps: 10,
        key: Some("knees_bent".into()),
        feet_only: true,
        locomotion: true,
        ..Default::default()
    }
}

#[test]
fn g1_metadata_matches_the_upstream_export() {
    let options = g1_options();
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/g1_mjx_feet.xml"
    );
    let model = export_mjcf(fixture, &options).expect("the exported G1 model must load");

    assert_eq!(model.nq(), 36);
    assert_eq!(model.nv(), 35);
    assert_eq!(model.nu(), 29);
    assert_eq!(model.nbody(), 31);
    assert_eq!(model.npair(), 49);
    assert_eq!(model.geoms.len(), 28, "visual meshes must be dropped");

    let actual = serde_json::to_value(model.meta(&options)).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/g1_mjx_feet.json")).unwrap();

    // The source path is machine-specific; every other field must match.
    let mut actual = actual;
    actual["source"] = expected["source"].clone();
    assert_eq!(actual, expected);
}
