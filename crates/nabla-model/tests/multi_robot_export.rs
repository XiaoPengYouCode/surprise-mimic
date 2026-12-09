#![cfg(feature = "mujoco")]

use mujoco_rs::wrappers::mj_model::MjModel;
use nabla_model::{
    EngineModel, ExportOptions, Scope, Status, check, ensure_floor_plane, export_mjcf_str,
    preprocess_mjcf_strip_visual_meshes, preprocess_urdf_for_mujoco,
};
use std::path::{Path, PathBuf};

fn robots_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/robots")
}

fn export_and_validate(
    robot_id: &str,
    xml: &str,
    expected_nu: usize,
    options: &ExportOptions,
) -> EngineModel {
    let model = export_mjcf_str(xml, robot_id, options)
        .unwrap_or_else(|e| panic!("export_mjcf_str failed for {robot_id}: {e}"));

    let report = check(&model, Scope::Forest);
    let blockers: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.status == Status::Error)
        .collect();
    assert!(
        blockers.is_empty(),
        "{robot_id} had capability blockers: {blockers:#?}"
    );
    assert_eq!(
        model.nu(),
        expected_nu,
        "{robot_id} actuator count mismatch"
    );
    assert_eq!(model.nq(), expected_nu + 7, "{robot_id} nq mismatch");
    assert_eq!(model.nv(), expected_nu + 6, "{robot_id} nv mismatch");

    // Verify JSON round-trip and OUT.xml MuJoCo recompile round-trip.
    let json_text = serde_json::to_string_pretty(&model).expect("serialize EngineModel JSON");
    let reloaded: EngineModel = serde_json::from_str(&json_text).expect("parse EngineModel JSON");
    assert_eq!(reloaded.nbody(), model.nbody());
    assert_eq!(reloaded.nv(), model.nv());
    assert_eq!(reloaded.npair(), model.npair());

    let out_xml = model.to_mjcf_xml();
    let recompiled = MjModel::from_xml_string(&out_xml)
        .unwrap_or_else(|e| panic!("OUT.xml recompile failed for {robot_id}: {e}"));
    assert_eq!(recompiled.nbody() as usize, model.nbody());
    assert_eq!(recompiled.nq() as usize, model.nq());
    assert_eq!(recompiled.nv() as usize, model.nv());
    assert_eq!(recompiled.nu() as usize, model.nu());
    assert_eq!(recompiled.npair() as usize, model.npair());

    if let Ok(export_dir) = std::env::var("NABLA_EXPORT_DIR") {
        let dir = PathBuf::from(export_dir);
        std::fs::create_dir_all(&dir).expect("create NABLA_EXPORT_DIR");
        std::fs::write(dir.join(format!("{robot_id}.json")), &json_text)
            .expect("write exported robot json");
        std::fs::write(dir.join(format!("{robot_id}.xml")), &out_xml)
            .expect("write exported robot xml");
    }

    eprintln!(
        "  [{robot_id}] OK: nb={} nq={} nv={} nu={} ngeom={} npair={} foot_pairs={}",
        model.nbody(),
        model.nq(),
        model.nv(),
        model.nu(),
        model.geoms.len(),
        model.npair(),
        model.foot_pairs.len(),
    );
    model
}

#[test]
fn vendor_humanoid_corpus_exports_and_passes_capability_checks() {
    let root = robots_root();
    if !root.exists() {
        eprintln!(
            "skipping vendor corpus export: {} not present",
            root.display()
        );
        return;
    }

    let make_opts = |robot: &str, com_body: &str, foot_geoms: &[&str]| ExportOptions {
        robot: robot.into(),
        com_body: com_body.into(),
        foot_geoms: foot_geoms.iter().map(|s| (*s).to_owned()).collect(),
        servo: Some([75.0, 2.0]),
        fusestatic: true,
        feet_only: true,
        locomotion: true,
        timestep: Some(0.005),
        substeps: 4,
        ..Default::default()
    };

    // 1. RP1 (28 DoF native, no padding)
    let rp1_path = root.join("rp1/mjcf/rp1_flat.xml");
    if rp1_path.exists() {
        let xml = preprocess_mjcf_strip_visual_meshes(&rp1_path).expect("preprocess rp1");
        let xml = ensure_floor_plane(&xml);
        let opts = make_opts(
            "rp1",
            "waist_yaw_link",
            &[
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
            ],
        );
        let rp1 = export_and_validate("rp1", &xml, 28, &opts);
        assert_eq!(rp1.foot_pairs.len(), 14);
    }

    // 2. DR02 Standard (21 DoF)
    let dr02_std_path = root.join("dr02/mjcf/DR02_std.xml");
    if dr02_std_path.exists() {
        let xml = preprocess_mjcf_strip_visual_meshes(&dr02_std_path).expect("preprocess dr02_std");
        let xml = ensure_floor_plane(&xml);
        let opts = make_opts("dr02_std", "body", &[]);
        let dr02 = export_and_validate("dr02_std", &xml, 21, &opts);
        assert!(!dr02.pairs.is_empty(), "expected DR02_std contact pairs");
    }

    // 3. DR02 Pro (31 DoF)
    let dr02_pro_path = root.join("dr02/mjcf/DR02_pro.xml");
    if dr02_pro_path.exists() {
        let xml = preprocess_mjcf_strip_visual_meshes(&dr02_pro_path).expect("preprocess dr02_pro");
        let xml = ensure_floor_plane(&xml);
        let opts = make_opts("dr02_pro", "body", &[]);
        let dr02p = export_and_validate("dr02_pro", &xml, 31, &opts);
        assert!(!dr02p.pairs.is_empty(), "expected DR02_pro contact pairs");
    }

    // 4. A3 T2.5 (31 DoF)
    let a3_path = root.join("a3/mjcf/a3_t2d5.xml");
    if a3_path.exists() {
        let xml = preprocess_mjcf_strip_visual_meshes(&a3_path).expect("preprocess a3");
        let xml = ensure_floor_plane(&xml);
        let opts = make_opts("a3", "torso_Link", &[]);
        let a3 = export_and_validate("a3", &xml, 31, &opts);
        assert!(!a3.pairs.is_empty(), "expected A3 contact pairs");
    }

    // 5. RPO (23 DoF)
    let rpo_path = root.join("rpo/mjcf/rpo.xml");
    if rpo_path.exists() {
        let xml = preprocess_mjcf_strip_visual_meshes(&rpo_path).expect("preprocess rpo");
        let xml = ensure_floor_plane(&xml);
        let opts = make_opts("rpo", "torso_link", &[]);
        let _rpo = export_and_validate("rpo", &xml, 23, &opts);
    }

    // 6. PM01 (24 DoF URDF)
    let pm01_path = root.join("pm01/serial_pm01_edu.urdf");
    if pm01_path.exists() {
        let urdf = preprocess_urdf_for_mujoco(&pm01_path).expect("preprocess pm01 urdf");
        let mj = MjModel::from_xml_string(&urdf).expect("MuJoCo compile pm01 URDF");
        let raw_opts = ExportOptions {
            robot: "pm01".into(),
            com_body: "LINK_BASE".into(),
            servo: None,
            fusestatic: false,
            locomotion: false,
            timestep: Some(0.005),
            substeps: 4,
            ..Default::default()
        };
        let pm01 = EngineModel::from_mujoco(&mj, "pm01", &raw_opts)
            .expect("EngineModel::from_mujoco for pm01 URDF");
        assert!(
            pm01.joints.len() >= 24,
            "expected >= 24 PM01 joints, got {}",
            pm01.joints.len()
        );
        eprintln!(
            "  [pm01 (URDF)] OK: nb={} nq={} nv={} njnt={} ngeom={}",
            pm01.nbody(),
            pm01.nq(),
            pm01.nv(),
            pm01.joints.len(),
            pm01.geoms.len(),
        );
    }
}
