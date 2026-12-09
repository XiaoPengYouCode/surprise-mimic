#![cfg(feature = "mujoco")]

use mujoco_rs::wrappers::mj_data::MjData;
use mujoco_rs::wrappers::mj_model::MjModel;
use nabla_layout::Layout;
use nabla_model::{ExportOptions, export_mjcf};
use nabla_sim::{DomainParams, SimState, compute_body_invweight0, dynamics, step_substep};

fn rel_l2(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1.0);
    num / den
}

fn check_mujoco_step_parity(
    model: &nabla_model::EngineModel,
    com_body: &str,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    expect_contacts: bool,
    tol_qpos: f64,
    tol_qvel: f64,
) {
    let layout = Layout::from_model(model, com_body).unwrap();
    let xml = model.to_mjcf_xml();
    let mj_model = MjModel::from_xml_string(&xml).expect("OUT.xml must compile in MuJoCo");
    let mut mj_data = MjData::new(&mj_model);
    mj_data.qpos_mut().copy_from_slice(qpos);
    mj_data.qvel_mut().copy_from_slice(qvel);
    mj_data.ctrl_mut().copy_from_slice(ctrl);

    // Check forward kinematics & bias with non-zero velocity first.
    mj_data.forward();
    let dyn_out = dynamics(model, &layout, qpos, qvel);
    let bias_err = rel_l2(&dyn_out.bias, mj_data.qfrc_bias());
    assert!(
        bias_err < 1e-6,
        "{} qfrc_bias relative error too large: {bias_err}",
        model.robot
    );

    // Step both MuJoCo and nabla-sim.
    let ncon_mj = mj_data.ncon() as usize;
    mj_data.step();

    let body_invw = compute_body_invweight0(model, &layout);
    let state = SimState {
        qpos: qpos.to_vec(),
        qvel: qvel.to_vec(),
        warm: vec![0.0; model.nv()],
    };
    let (next, tape) = step_substep(
        model,
        &layout,
        &body_invw,
        &state,
        ctrl,
        DomainParams::default(),
    );

    if expect_contacts {
        assert!(
            ncon_mj > 0 && !tape.contacts.is_empty(),
            "{}: expected active contacts (mj={ncon_mj}, sim={})",
            model.robot,
            tape.contacts.len()
        );
    } else {
        assert_eq!(ncon_mj, 0);
        assert!(tape.contacts.is_empty());
    }

    let q_err = rel_l2(&next.qpos, mj_data.qpos());
    let v_err = rel_l2(&next.qvel, mj_data.qvel());
    if q_err >= tol_qpos || v_err >= tol_qvel {
        eprintln!(
            "DIAG {} contacts={expect_contacts}: ncon_mj={ncon_mj} sim_con={} active_rows={} q_err={q_err} v_err={v_err}",
            model.robot,
            tape.contacts.len(),
            tape.active_rows.len()
        );
        for (i, c) in tape.contacts.iter().take(4).enumerate() {
            eprintln!(
                "  sim_con[{i}]: b1={} b2={} dist={:.6} pos={:?} n={:?} mu={:.4}",
                c.body1, c.body2, c.dist, c.pos, c.frame[0], c.friction[0]
            );
        }
        eprintln!("  mj qacc[0..6]={:?}", &mj_data.qacc()[0..6]);
        eprintln!("  sim qacc[0..6]={:?}", &tape.qacc[0..6]);
        eprintln!("  mj qvel[0..6]={:?}", &mj_data.qvel()[0..6]);
        eprintln!("  sim qvel[0..6]={:?}", &next.qvel[0..6]);
        eprintln!("  mj efc_R[0..4]={:?}", unsafe {
            &mj_data.efc_r()[..mj_data.nefc().min(4) as usize]
        });
        eprintln!("  mj efc_aref[0..4]={:?}", unsafe {
            &mj_data.efc_aref()[..mj_data.nefc().min(4) as usize]
        });
        eprintln!(
            "  sim R[0..4]={:?}",
            tape.active_rows
                .iter()
                .take(4)
                .map(|r| 1.0 / r.d_weight)
                .collect::<Vec<_>>()
        );
        eprintln!(
            "  sim aref[0..4]={:?}",
            tape.active_rows
                .iter()
                .take(4)
                .map(|r| r.aref)
                .collect::<Vec<_>>()
        );
    }
    assert!(
        q_err < tol_qpos,
        "{} (contacts={expect_contacts}): qpos rel_l2={q_err} (tol {tol_qpos})",
        model.robot
    );
    assert!(
        v_err < tol_qvel,
        "{} (contacts={expect_contacts}): qvel rel_l2={v_err} (tol {tol_qvel})",
        model.robot
    );
}

#[test]
fn g1_step_matches_mujoco_free_and_contact() {
    let options = ExportOptions {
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
        substeps: 4,
        key: Some("knees_bent".into()),
        feet_only: true,
        locomotion: true,
        ..Default::default()
    };
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nabla-model/tests/fixtures/g1_mjx_feet.xml"
    );
    let model = export_mjcf(fixture, &options).unwrap();

    let mut qpos_air = model.init_qpos.clone();
    qpos_air[2] = 1.5; // high above floor -> no contacts
    let qvel: Vec<f64> = (0..model.nv())
        .map(|i| 0.2 * ((i as f64) * 0.7).sin())
        .collect();
    let ctrl: Vec<f64> = (0..model.nu())
        .map(|i| 0.1 * ((i as f64) * 0.4).cos())
        .collect();
    check_mujoco_step_parity(
        &model,
        "torso_link",
        &qpos_air,
        &qvel,
        &ctrl,
        false,
        1e-6,
        1e-5,
    );

    // Lower torso into floor contact!
    let mut qpos_ground = model.init_qpos.clone();
    qpos_ground[2] -= 0.02;
    check_mujoco_step_parity(
        &model,
        "torso_link",
        &qpos_ground,
        &qvel,
        &ctrl,
        true,
        1e-5,
        1e-4,
    );
}

#[test]
fn rp1_28dof_step_matches_mujoco_free_and_contact() {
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
    let model = export_mjcf(&rp1_scene, &options).unwrap();

    let mut qpos_air = model.init_qpos.clone();
    qpos_air[2] = 1.6;
    let qvel: Vec<f64> = (0..model.nv())
        .map(|i| 0.15 * ((i as f64) * 0.5).cos())
        .collect();
    let ctrl: Vec<f64> = (0..model.nu())
        .map(|i| 0.08 * ((i as f64) * 0.3).sin())
        .collect();
    check_mujoco_step_parity(
        &model,
        "base_link",
        &qpos_air,
        &qvel,
        &ctrl,
        false,
        1e-6,
        1e-5,
    );

    // Lower RP1 into active foot-floor contact.
    let mut qpos_ground = model.init_qpos.clone();
    qpos_ground[2] = 0.72;
    check_mujoco_step_parity(
        &model,
        "base_link",
        &qpos_ground,
        &qvel,
        &ctrl,
        true,
        1e-6,
        1e-5,
    );
}

#[test]
fn vendor_humanoids_dr02_a3_rpo_match_mujoco_on_cpu() {
    use nabla_model::{ensure_floor_plane, export_mjcf_str, preprocess_mjcf_strip_visual_meshes};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/robots");
    if !root.exists() {
        return;
    }

    let cases = [
        ("dr02_std", "dr02/mjcf/DR02_std.xml", "body", 21usize, 1.8),
        ("dr02_pro", "dr02/mjcf/DR02_pro.xml", "body", 31usize, 1.8),
        ("a3", "a3/mjcf/a3_t2d5.xml", "torso_Link", 31usize, 1.8),
        ("rpo", "rpo/mjcf/rpo.xml", "torso_link", 23usize, 1.8),
    ];

    for (name, rel_path, com_body, expected_nu, z_air) in cases {
        let path = root.join(rel_path);
        if !path.exists() {
            continue;
        }
        let xml = preprocess_mjcf_strip_visual_meshes(&path).expect("preprocess xml");
        let xml = ensure_floor_plane(&xml);
        let opts = ExportOptions {
            robot: name.into(),
            com_body: com_body.into(),
            servo: Some([75.0, 2.0]),
            fusestatic: true,
            feet_only: true,
            locomotion: true,
            timestep: Some(0.005),
            substeps: 4,
            ..Default::default()
        };
        let model = export_mjcf_str(&xml, name, &opts).expect("export vendor robot");
        assert_eq!(model.nu(), expected_nu);

        let mut qpos_air = model.init_qpos.clone();
        qpos_air[2] = z_air;
        let qvel: Vec<f64> = (0..model.nv())
            .map(|i| 0.1 * ((i as f64) * 0.5).cos())
            .collect();
        let ctrl: Vec<f64> = (0..model.nu())
            .map(|i| 0.05 * ((i as f64) * 0.3).sin())
            .collect();
        check_mujoco_step_parity(&model, com_body, &qpos_air, &qvel, &ctrl, false, 1e-6, 1e-5);
        eprintln!(
            "  [{name} ({expected_nu} DoF)] nabla-sim CPU == MuJoCo 3.17 (<1e-6 qpos, <1e-5 qvel)"
        );
    }
}
