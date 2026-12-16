#![cfg(feature = "mujoco")]

use surprise_model::{ExportOptions, export_mjcf};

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

    // Round-trip OUT.xml back through MuJoCo to verify structural equivalence.
    let xml = model.to_mjcf_xml();
    let recompiled = mujoco_rs::wrappers::mj_model::MjModel::from_xml_string(&xml)
        .expect("exported G1 OUT.xml must compile cleanly in MuJoCo");
    assert_eq!(recompiled.nbody() as usize, model.nbody());
    assert_eq!(recompiled.nq() as usize, model.nq());
    assert_eq!(recompiled.nv() as usize, model.nv());
    assert_eq!(recompiled.nu() as usize, model.nu());
    assert_eq!(recompiled.npair() as usize, model.npair());
}

#[test]
fn rp1_raw_scene_exports_to_valid_28dof_engine_model() {
    let rp1_scene = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/robots/rp1/mjcf/rp1_flat.xml");
    if !rp1_scene.exists() {
        return;
    }
    let options = ExportOptions {
        robot: "rp1".into(),
        foot_geoms: [
            "left_foot_toe_neg_collision",
            "left_foot_outer_neg_collision",
            "left_foot_inner_neg_collision",
            "left_foot_center_collision",
            "left_foot_inner_pos_collision",
            "left_foot_outer_pos_collision",
            "left_foot_toe_pos_collision",
            "right_foot_toe_neg_collision",
            "right_foot_outer_neg_collision",
            "right_foot_inner_neg_collision",
            "right_foot_center_collision",
            "right_foot_inner_pos_collision",
            "right_foot_outer_pos_collision",
            "right_foot_toe_pos_collision",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        com_body: "base_link".into(),
        substeps: 4,
        feet_only: true,
        locomotion: true,
        servo: Some([75.0, 2.0]),
        fusestatic: true,
        timestep: Some(0.004),
        ..Default::default()
    };
    let model = export_mjcf(&rp1_scene, &options).expect("RP1 scene must export cleanly");
    assert_eq!(model.nu(), 28);
    assert_eq!(model.nv(), 34);
    assert_eq!(model.nq(), 35);
    assert_eq!(model.nbody(), 30);
    assert_eq!(model.foot_pairs.len(), 14);
    assert!(model.joints.iter().skip(1).all(|j| j.actfrclimited));

    let xml = model.to_mjcf_xml();
    let recompiled = mujoco_rs::wrappers::mj_model::MjModel::from_xml_string(&xml)
        .expect("exported RP1 OUT.xml must compile cleanly in MuJoCo");
    assert_eq!(recompiled.nq() as usize, 35);
    assert_eq!(recompiled.nv() as usize, 34);
    assert_eq!(recompiled.nu() as usize, 28);
    assert_eq!(recompiled.npair() as usize, model.npair());
}
