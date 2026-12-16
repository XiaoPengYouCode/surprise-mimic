#![cfg(feature = "mujoco")]

use mujoco_rs::wrappers::mj_model::MjModel;
use std::path::{Path, PathBuf};
use surprise_model::{EngineModel, KNOWN_ROBOTS, Scope, Status, check, export_known_robot, preset};

fn robots_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/robots")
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

    for &robot_id in KNOWN_ROBOTS {
        let p = preset(robot_id).expect("known preset");
        if robot_id != "g1" && !root.join(p.relative_asset).exists() {
            continue;
        }
        let model = export_known_robot(robot_id, &root)
            .unwrap_or_else(|e| panic!("export_known_robot failed for {robot_id}: {e}"));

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
            p.expected_dof,
            "{robot_id} actuator count mismatch"
        );
        assert_eq!(model.nq(), p.expected_dof + 7, "{robot_id} nq mismatch");
        assert_eq!(model.nv(), p.expected_dof + 6, "{robot_id} nv mismatch");
        assert!(
            model.foot_pairs.len() >= 2,
            "{robot_id} must have >= 2 foot-floor contact pairs, got {}",
            model.foot_pairs.len()
        );

        let json_text = serde_json::to_string_pretty(&model).expect("serialize EngineModel JSON");
        let reloaded: EngineModel =
            serde_json::from_str(&json_text).expect("parse EngineModel JSON");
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
            "  [{robot_id} ({} DoF)] OK: nb={} nq={} nv={} nu={} ngeom={} npair={} foot_pairs={}",
            p.expected_dof,
            model.nbody(),
            model.nq(),
            model.nv(),
            model.nu(),
            model.geoms.len(),
            model.npair(),
            model.foot_pairs.len(),
        );
    }
}
