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
fn g1_export_roundtrips_through_mujoco() {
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
