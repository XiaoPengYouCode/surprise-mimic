#![cfg(target_os = "macos")]

use burn::tensor::{Tensor, TensorData};
use surprise_engine::{Domain, ForestEngine, State};
use surprise_layout::Layout;
use surprise_model::EngineModel;
use surprise_sim::{
    DomainParams, SimState, compute_body_invweight0, step_control, step_control_vjp,
};

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.to_data().try_into_vec::<f32>().unwrap()
}

fn rel_l2_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|&y| y * y).sum::<f64>().sqrt().max(1.0);
    num / den
}

fn dot_f32_f64(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * y).sum()
}

#[test]
fn forest_g1_step_and_vjp_match_cpu_reference_on_metal() {
    let device = ForestEngine::default_device().unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 2;
    model.options.iterations = 20;
    model.options.ls_iterations = 12;

    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let body_invw = compute_body_invweight0(&model, &layout);
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    // World 0: contact-free in air; World 1: active foot-floor contact.
    let mut q_air = model.init_qpos.clone();
    q_air[2] = 1.4;
    let mut q_con = model.init_qpos.clone();
    q_con[2] -= 0.02;

    let v0: Vec<f64> = (0..model.nv())
        .map(|i| 0.12 * ((i as f64) * 0.6).sin())
        .collect();
    let u0: Vec<f64> = (0..model.nu())
        .map(|i| 0.05 * ((i as f64) * 0.3).cos())
        .collect();
    let bar_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.43 + 0.1).sin())
        .collect();
    let bar_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.37 - 0.2).cos())
        .collect();

    let n = 2usize;
    let q_all: Vec<f32> = q_air
        .iter()
        .chain(q_con.iter())
        .map(|&x| x as f32)
        .collect();
    let v_all: Vec<f32> = v0.iter().chain(v0.iter()).map(|&x| x as f32).collect();
    let u_all: Vec<f32> = u0.iter().chain(u0.iter()).map(|&x| x as f32).collect();
    let bq_all: Vec<f32> = bar_q
        .iter()
        .chain(bar_q.iter())
        .map(|&x| x as f32)
        .collect();
    let bv_all: Vec<f32> = bar_v
        .iter()
        .chain(bar_v.iter())
        .map(|&x| x as f32)
        .collect();

    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_all, [n, model.nq()]), &device),
        qvel: Tensor::from_data(TensorData::new(v_all, [n, model.nv()]), &device),
        warm: Tensor::zeros([n, model.nv()], &device),
    };
    let ctrl = Tensor::from_data(TensorData::new(u_all, [n, model.nu()]), &device);
    let domain = Domain {
        friction: Tensor::ones([n], &device),
        com: Tensor::zeros([n, 3], &device),
    };

    let (out, tape) = forest.step(&state, &ctrl, &domain).unwrap();
    let plain = forest.forward(&state, &ctrl, &domain).unwrap();
    let out_q = values(out.qpos);
    let out_v = values(out.qvel);
    assert_eq!(out_q, values(plain.qpos));
    assert_eq!(out_v, values(plain.qvel));

    let (dq, dv, du) = forest
        .vjp(
            &tape,
            &domain,
            &Tensor::from_data(TensorData::new(bq_all, [n, model.nq()]), &device),
            &Tensor::from_data(TensorData::new(bv_all, [n, model.nv()]), &device),
        )
        .unwrap();
    let dq = values(dq);
    let dv = values(dv);
    let du = values(du);

    let dir_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.71 + 0.3).cos())
        .collect();
    let dir_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.59 - 0.5).sin())
        .collect();
    let dir_u: Vec<f64> = (0..model.nu())
        .map(|i| ((i as f64) * 0.83 + 0.2).sin())
        .collect();

    for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
        let cpu_in = SimState {
            qpos: q_init.clone(),
            qvel: v0.clone(),
            warm: vec![0.0; model.nv()],
        };
        let (cpu_out, cpu_tapes) = step_control(
            &model,
            &layout,
            &body_invw,
            &cpu_in,
            &u0,
            DomainParams::default(),
            model.substeps_per_control_step,
        );
        let cpu_grad = step_control_vjp(
            &model,
            &layout,
            &body_invw,
            &cpu_tapes,
            DomainParams::default(),
            &bar_q,
            &bar_v,
        );

        let gpu_q = &out_q[w * model.nq()..(w + 1) * model.nq()];
        let gpu_v = &out_v[w * model.nv()..(w + 1) * model.nv()];
        let q_err = rel_l2_f32_f64(gpu_q, &cpu_out.qpos);
        let v_err = rel_l2_f32_f64(gpu_v, &cpu_out.qvel);
        assert!(q_err < 1e-4, "world {w} forward qpos err={q_err}");
        assert!(v_err < 5e-4, "world {w} forward qvel err={v_err}");

        let gpu_dq = &dq[w * model.nq()..(w + 1) * model.nq()];
        let gpu_dv = &dv[w * model.nv()..(w + 1) * model.nv()];
        let gpu_du = &du[w * model.nu()..(w + 1) * model.nu()];

        let du_err = rel_l2_f32_f64(gpu_du, &cpu_grad.dctrl);
        let dv_err = rel_l2_f32_f64(gpu_dv, &cpu_grad.dqvel);
        let dq_err = rel_l2_f32_f64(gpu_dq, &cpu_grad.dqpos);

        let an_u = dot_f32_f64(gpu_du, &dir_u);
        let ref_u: f64 = cpu_grad.dctrl.iter().zip(&dir_u).map(|(a, b)| a * b).sum();
        let an_v = dot_f32_f64(gpu_dv, &dir_v);
        let ref_v: f64 = cpu_grad.dqvel.iter().zip(&dir_v).map(|(a, b)| a * b).sum();
        let an_q = dot_f32_f64(gpu_dq, &dir_q);
        let ref_q: f64 = cpu_grad.dqpos.iter().zip(&dir_q).map(|(a, b)| a * b).sum();

        let tol_grad = if w == 0 { 1e-3 } else { 2e-2 };
        assert!(
            du_err < tol_grad,
            "world {w} dctrl rel_l2={du_err} (dir {an_u} vs {ref_u})"
        );
        assert!(
            dv_err < tol_grad,
            "world {w} dqvel rel_l2={dv_err} (dir {an_v} vs {ref_v})"
        );
        assert!(
            dq_err < tol_grad,
            "world {w} dqpos rel_l2={dq_err} (dir {an_q} vs {ref_q})"
        );
    }
}

#[test]
fn forest_multi_robot_corpus_step_and_vjp_match_cpu_reference_on_metal() {
    let Ok(export_dir) = std::env::var("NABLA_EXPORT_DIR") else {
        return;
    };
    let device = ForestEngine::default_device().unwrap();
    let dir = std::path::Path::new(&export_dir);
    let specs = [
        ("rp1", "waist_yaw_link", 28usize, 0.72f64),
        ("rpo", "torso_link", 23usize, 0.73f64),
        ("dr02_std", "body", 21usize, 0.89f64),
        ("dr02_pro", "body", 31usize, 0.89f64),
        ("a3", "torso_Link", 31usize, 0.96f64),
        ("pm01", "LINK_TORSO_YAW", 24usize, 0.80f64),
    ];

    for (name, com_body, expected_nu, z_con) in specs {
        let path = dir.join(format!("{name}.json"));
        if !path.exists() {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read exported robot json");
        let mut model: EngineModel = serde_json::from_str(&text).expect("parse robot json");
        assert_eq!(model.nu(), expected_nu);
        model.substeps_per_control_step = 2;
        model.options.iterations = 15;
        model.options.ls_iterations = 10;

        let layout = Layout::from_model(&model, com_body).expect("layout from model");
        let body_invw = compute_body_invweight0(&model, &layout);
        let forest = ForestEngine::from_model(&device, &model, &layout).expect("ForestEngine");

        // World 0: free flight; World 1: active foot-floor contact.
        let mut q_air = model.init_qpos.clone();
        q_air[2] = q_air[2].max(0.9) + 0.6;
        let mut q_con = model.init_qpos.clone();
        q_con[2] = z_con;
        // Nudge any joint sitting strictly on a limit boundary (e.g. knee range [0, 2.5] at 0.0)
        // slightly interior so f32/f64 active-set comparison is well-defined.
        for j in &model.joints {
            if j.limited && j.qposadr >= 7 && j.qposadr < q_con.len() {
                let lo = j.range[0] + 0.02;
                let hi = j.range[1] - 0.02;
                if lo < hi {
                    q_con[j.qposadr] = q_con[j.qposadr].clamp(lo, hi);
                }
            }
        }
        let v0: Vec<f64> = (0..model.nv())
            .map(|i| 0.08 * ((i as f64) * 0.5).sin())
            .collect();
        let u0: Vec<f64> = (0..model.nu())
            .map(|i| 0.04 * ((i as f64) * 0.3).cos())
            .collect();
        let bar_q: Vec<f64> = (0..model.nq())
            .map(|i| ((i as f64) * 0.41 + 0.1).sin())
            .collect();
        let bar_v: Vec<f64> = (0..model.nv())
            .map(|i| ((i as f64) * 0.33 - 0.2).cos())
            .collect();

        let q_all: Vec<f32> = q_air
            .iter()
            .chain(q_con.iter())
            .map(|&x| x as f32)
            .collect();
        let v_all: Vec<f32> = v0.iter().chain(v0.iter()).map(|&x| x as f32).collect();
        let u_all: Vec<f32> = u0.iter().chain(u0.iter()).map(|&x| x as f32).collect();
        let bq_all: Vec<f32> = bar_q
            .iter()
            .chain(bar_q.iter())
            .map(|&x| x as f32)
            .collect();
        let bv_all: Vec<f32> = bar_v
            .iter()
            .chain(bar_v.iter())
            .map(|&x| x as f32)
            .collect();

        let state = State {
            qpos: Tensor::from_data(TensorData::new(q_all, [2, model.nq()]), &device),
            qvel: Tensor::from_data(TensorData::new(v_all, [2, model.nv()]), &device),
            warm: Tensor::zeros([2, model.nv()], &device),
        };
        let ctrl = Tensor::from_data(TensorData::new(u_all, [2, model.nu()]), &device);
        let domain = Domain {
            friction: Tensor::ones([2], &device),
            com: Tensor::zeros([2, 3], &device),
        };

        let (out, tape) = forest.step(&state, &ctrl, &domain).unwrap();
        let (dq, dv, du) = forest
            .vjp(
                &tape,
                &domain,
                &Tensor::from_data(TensorData::new(bq_all, [2, model.nq()]), &device),
                &Tensor::from_data(TensorData::new(bv_all, [2, model.nv()]), &device),
            )
            .unwrap();
        let kin = forest.kinematics(&out, &domain).unwrap();
        assert_eq!(kin.xpos.dims(), [2, model.nbody(), 3]);
        let out_q = values(out.qpos);
        let out_v = values(out.qvel);
        let dq_all = values(dq);
        let dv_all = values(dv);
        let du_all = values(du);

        for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
            let cpu_in = SimState {
                qpos: q_init.clone(),
                qvel: v0.clone(),
                warm: vec![0.0; model.nv()],
            };
            let (cpu_out, cpu_tapes) = step_control(
                &model,
                &layout,
                &body_invw,
                &cpu_in,
                &u0,
                DomainParams::default(),
                model.substeps_per_control_step,
            );
            let cpu_grad = step_control_vjp(
                &model,
                &layout,
                &body_invw,
                &cpu_tapes,
                DomainParams::default(),
                &bar_q,
                &bar_v,
            );

            let q_err = rel_l2_f32_f64(&out_q[w * model.nq()..(w + 1) * model.nq()], &cpu_out.qpos);
            let v_err = rel_l2_f32_f64(&out_v[w * model.nv()..(w + 1) * model.nv()], &cpu_out.qvel);
            let du_err = rel_l2_f32_f64(
                &du_all[w * model.nu()..(w + 1) * model.nu()],
                &cpu_grad.dctrl,
            );
            let dv_err = rel_l2_f32_f64(
                &dv_all[w * model.nv()..(w + 1) * model.nv()],
                &cpu_grad.dqvel,
            );
            let dq_err = rel_l2_f32_f64(
                &dq_all[w * model.nq()..(w + 1) * model.nq()],
                &cpu_grad.dqpos,
            );
            let tag = if w == 0 { "air" } else { "contact" };
            eprintln!(
                "  [{name} ({expected_nu} DoF, {tag})] Metal vs CPU f64: q={q_err:.2e} v={v_err:.2e} du={du_err:.2e} dv={dv_err:.2e} dq={dq_err:.2e}"
            );
            let tol_v = if w == 0 { 5e-4 } else { 5e-3 };
            let tol_du_dv = if w == 0 { 2e-3 } else { 5e-3 };
            let tol_dq = if w == 0 { 2e-3 } else { 1e-1 };
            assert!(q_err < 5e-4, "{name} ({tag}) q_err={q_err}");
            assert!(v_err < tol_v, "{name} ({tag}) v_err={v_err}");
            assert!(du_err < tol_du_dv, "{name} ({tag}) du_err={du_err}");
            assert!(dv_err < tol_du_dv, "{name} ({tag}) dv_err={dv_err}");
            assert!(dq_err < tol_dq, "{name} ({tag}) dq_err={dq_err}");
        }
    }
}

#[test]
fn forest_beni_7dof_step_and_vjp_match_cpu_reference_on_metal() {
    let path = std::env::var("NABLA_EXPORT_DIR")
        .map(|d| std::path::PathBuf::from(d).join("beni.json"))
        .unwrap_or_else(|_| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/models/beni.json")
        });
    if !path.exists() {
        return;
    }
    let device = ForestEngine::default_device().unwrap();
    let text = std::fs::read_to_string(&path).expect("read exported beni json");
    let mut model: EngineModel = serde_json::from_str(&text).expect("parse beni json");
    assert_eq!(model.nu(), 7);
    model.substeps_per_control_step = 2;
    model.options.iterations = 20;
    model.options.ls_iterations = 20;

    let layout = Layout::from_model(&model, "base_link").expect("layout from beni model");
    let body_invw = compute_body_invweight0(&model, &layout);
    let forest = ForestEngine::from_model(&device, &model, &layout).expect("ForestEngine for beni");

    // World 0: free flight; World 1: active wheel-floor cylinder contact (~2 mm standing contact).
    let mut q_air = model.init_qpos.clone();
    q_air[2] = 0.5;
    let mut q_con = model.init_qpos.clone();
    q_con[2] = 0.109;

    let v0: Vec<f64> = (0..model.nv())
        .map(|i| 0.15 * ((i as f64) * 0.5).sin())
        .collect();
    // Drive both leg position servos and continuous wheel velocity servos (LW=3, RW=6).
    let u0: Vec<f64> = (0..model.nu())
        .map(|i| {
            if i == 3 {
                4.0
            } else if i == 6 {
                -3.0
            } else {
                0.2 * ((i as f64) * 0.3).cos()
            }
        })
        .collect();
    let bar_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.41 + 0.1).sin())
        .collect();
    let bar_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.33 - 0.2).cos())
        .collect();

    let q_all: Vec<f32> = q_air
        .iter()
        .chain(q_con.iter())
        .map(|&x| x as f32)
        .collect();
    let v_all: Vec<f32> = v0.iter().chain(v0.iter()).map(|&x| x as f32).collect();
    let u_all: Vec<f32> = u0.iter().chain(u0.iter()).map(|&x| x as f32).collect();
    let bq_all: Vec<f32> = bar_q
        .iter()
        .chain(bar_q.iter())
        .map(|&x| x as f32)
        .collect();
    let bv_all: Vec<f32> = bar_v
        .iter()
        .chain(bar_v.iter())
        .map(|&x| x as f32)
        .collect();

    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_all, [2, model.nq()]), &device),
        qvel: Tensor::from_data(TensorData::new(v_all, [2, model.nv()]), &device),
        warm: Tensor::zeros([2, model.nv()], &device),
    };
    let ctrl = Tensor::from_data(TensorData::new(u_all, [2, model.nu()]), &device);
    let domain = Domain {
        friction: Tensor::ones([2], &device),
        com: Tensor::zeros([2, 3], &device),
    };

    let (out, tape) = forest.step(&state, &ctrl, &domain).unwrap();
    let (dq, dv, du) = forest
        .vjp(
            &tape,
            &domain,
            &Tensor::from_data(TensorData::new(bq_all, [2, model.nq()]), &device),
            &Tensor::from_data(TensorData::new(bv_all, [2, model.nv()]), &device),
        )
        .unwrap();
    let kin = forest.kinematics(&out, &domain).unwrap();
    assert_eq!(kin.xpos.dims(), [2, model.nbody(), 3]);
    let out_q = values(out.qpos);
    let out_v = values(out.qvel);
    let dq_all = values(dq);
    let dv_all = values(dv);
    let du_all = values(du);

    for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
        let cpu_in = SimState {
            qpos: q_init.clone(),
            qvel: v0.clone(),
            warm: vec![0.0; model.nv()],
        };
        let (cpu_out, cpu_tapes) = step_control(
            &model,
            &layout,
            &body_invw,
            &cpu_in,
            &u0,
            DomainParams::default(),
            model.substeps_per_control_step,
        );
        let cpu_grad = step_control_vjp(
            &model,
            &layout,
            &body_invw,
            &cpu_tapes,
            DomainParams::default(),
            &bar_q,
            &bar_v,
        );

        let q_err = rel_l2_f32_f64(&out_q[w * model.nq()..(w + 1) * model.nq()], &cpu_out.qpos);
        let v_err = rel_l2_f32_f64(&out_v[w * model.nv()..(w + 1) * model.nv()], &cpu_out.qvel);
        let du_err = rel_l2_f32_f64(
            &du_all[w * model.nu()..(w + 1) * model.nu()],
            &cpu_grad.dctrl,
        );
        let dv_err = rel_l2_f32_f64(
            &dv_all[w * model.nv()..(w + 1) * model.nv()],
            &cpu_grad.dqvel,
        );
        let dq_err = rel_l2_f32_f64(
            &dq_all[w * model.nq()..(w + 1) * model.nq()],
            &cpu_grad.dqpos,
        );
        let tag = if w == 0 { "air" } else { "wheel-contact" };
        eprintln!(
            "  [beni (7 DoF, {tag})] Metal vs CPU f64: q={q_err:.2e} v={v_err:.2e} du={du_err:.2e} dv={dv_err:.2e} dq={dq_err:.2e}"
        );
        let tol_v = if w == 0 { 5e-4 } else { 5e-3 };
        let tol_du_dv = 2e-3;
        let tol_dq = if w == 0 { 2e-3 } else { 2e-2 };
        assert!(q_err < 5e-4, "beni ({tag}) q_err={q_err}");
        assert!(v_err < tol_v, "beni ({tag}) v_err={v_err}");
        assert!(du_err < tol_du_dv, "beni ({tag}) du_err={du_err}");
        assert!(dv_err < tol_du_dv, "beni ({tag}) dv_err={dv_err}");
        assert!(dq_err < tol_dq, "beni ({tag}) dq_err={dq_err}");
    }
}

#[test]
fn forest_sphere_cylinder_contact_and_vjp_match_cpu_reference_on_metal() {
    use surprise_model::{Body, ContactPair, Dof, Geom, GeomType, Joint, JointType};

    let beni_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/models/beni.json");
    if !beni_path.is_file() {
        return;
    }
    let mut model: EngineModel =
        serde_json::from_str(&std::fs::read_to_string(&beni_path).unwrap()).unwrap();
    model.substeps_per_control_step = 1;
    model.options.timestep = 0.005;
    model.options.iterations = 12;
    model.options.ls_iterations = 20;

    // Add a second free-body sphere (R = 0.22 m) directly under Beni's cylinder wheels.
    let rad = 0.22;
    let ball_mass = 1.5;
    let ball_inertia = 0.4 * ball_mass * rad * rad;
    let ball_body = model.bodies.len();
    let ball_jnt = model.joints.len();
    let ball_qadr = model.init_qpos.len();
    let ball_dadr = model.dofs.len();
    let ball_geom = model.geoms.len();
    model.bodies.push(Body {
        name: "ball".into(),
        parent: 0,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0; 3],
        iquat: [1.0, 0.0, 0.0, 0.0],
        mass: ball_mass,
        inertia: [ball_inertia; 3],
        gravcomp: 0.0,
        jntnum: 1,
        jntadr: ball_jnt,
        dofnum: 6,
        dofadr: ball_dadr,
        geomnum: 1,
        geomadr: ball_geom,
        rootid: ball_body,
        weldid: ball_body,
    });
    model.joints.push(Joint {
        name: "ball_free".into(),
        kind: JointType::Free,
        body: ball_body,
        qposadr: ball_qadr,
        dofadr: ball_dadr,
        axis: [0.0, 0.0, 1.0],
        pos: [0.0; 3],
        range: [0.0, 0.0],
        limited: false,
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        stiffness: 0.0,
        actfrclimited: false,
        actfrcrange: [0.0, 0.0],
    });
    for k in 0..6 {
        let iw = if k < 3 {
            1.0 / ball_mass
        } else {
            1.0 / ball_inertia
        };
        model.dofs.push(Dof {
            body: ball_body,
            joint: ball_jnt,
            parent: if k == 0 {
                usize::MAX
            } else {
                ball_dadr + k - 1
            },
            armature: 0.0,
            damping: 0.0,
            frictionloss: 0.0,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            invweight0: [iw, 0.0],
            m0: 1.0 / iw,
        });
    }
    model.geoms.push(Geom {
        name: "ball_geom".into(),
        kind: GeomType::Sphere,
        body: ball_body,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        size: [rad, 0.0, 0.0],
        rbound: rad,
        contype: 0,
        conaffinity: 0,
        condim: 3,
        friction: [1.2, 1.2, 0.005],
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
        priority: 0,
        solmix: 1.0,
        group: 0,
        dataid: -1,
    });
    let lw_g = model
        .geoms
        .iter()
        .position(|g| g.name == "LW_collision")
        .unwrap();
    let rw_g = model
        .geoms
        .iter()
        .position(|g| g.name == "RW_collision")
        .unwrap();
    let floor_g = 0usize;
    let mk = |g1, g2| ContactPair {
        name: format!("p_{g1}_{g2}"),
        geom1: g1,
        geom2: g2,
        dim: 3,
        friction: [1.2, 1.2, 0.005, 0.0001, 0.0001],
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
    };
    model.pairs = vec![
        mk(floor_g, ball_geom),
        mk(ball_geom, lw_g),
        mk(ball_geom, rw_g),
    ];
    model.record_foot_pairs();

    // Place Beni slightly pressed into the top of the sphere so both Sphere-Cylinder contacts fire.
    let y_wheel = 0.08f64;
    let z_crown = rad + (rad * rad - y_wheel * y_wheel).sqrt();
    model.init_qpos[2] = z_crown + 0.105;
    model
        .init_qpos
        .extend_from_slice(&[0.0, 0.0, rad - 0.001, 1.0, 0.0, 0.0, 0.0]);

    let device = ForestEngine::default_device().unwrap();
    let layout = Layout::from_model(&model, "base_link").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    let nq = model.nq();
    let nv = model.nv();
    let nu = model.nu();
    let q0 = model.init_qpos.clone();
    let v0 = vec![0.0; nv];
    let mut ctrl = vec![0.0; nu];
    ctrl[3] = 2.0; // spin LW on sphere
    ctrl[6] = 2.0; // spin RW on sphere

    let body_invw = compute_body_invweight0(&model, &layout);
    let cpu_in = SimState {
        qpos: q0.clone(),
        qvel: v0.clone(),
        warm: vec![0.0; nv],
    };
    let (cpu_out, cpu_tapes) = step_control(
        &model,
        &layout,
        &body_invw,
        &cpu_in,
        &ctrl,
        DomainParams::default(),
        1,
    );
    assert!(
        cpu_tapes[0].contacts.len() >= 3,
        "expected floor-ball + 2 wheel-ball contacts, got {}",
        cpu_tapes[0].contacts.len()
    );

    let state = State {
        qpos: Tensor::from_data(
            TensorData::new(q0.iter().map(|&x| x as f32).collect::<Vec<_>>(), [1, nq]),
            &device,
        ),
        qvel: Tensor::from_data(
            TensorData::new(v0.iter().map(|&x| x as f32).collect::<Vec<_>>(), [1, nv]),
            &device,
        ),
        warm: Tensor::zeros([1, nv], &device),
    };
    let u = Tensor::from_data(
        TensorData::new(ctrl.iter().map(|&x| x as f32).collect::<Vec<_>>(), [1, nu]),
        &device,
    );
    let domain = Domain {
        friction: Tensor::ones([1], &device),
        com: Tensor::zeros([1, 3], &device),
    };
    let (next, tape) = forest.step(&state, &u, &domain).unwrap();
    let gpu_q = values(next.qpos);
    let gpu_v = values(next.qvel);

    let bar_q_f64: Vec<f64> = (0..nq).map(|i| ((i as f64) * 0.23 + 0.1).sin()).collect();
    let bar_v_f64: Vec<f64> = (0..nv).map(|i| ((i as f64) * 0.19 - 0.3).cos()).collect();
    let bar_q = Tensor::from_data(
        TensorData::new(
            bar_q_f64.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            [1, nq],
        ),
        &device,
    );
    let bar_v = Tensor::from_data(
        TensorData::new(
            bar_v_f64.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            [1, nv],
        ),
        &device,
    );
    let (dq_gpu, dv_gpu, du_gpu) = forest.vjp(&tape, &domain, &bar_q, &bar_v).unwrap();
    let cpu_grad = step_control_vjp(
        &model,
        &layout,
        &body_invw,
        &cpu_tapes,
        DomainParams::default(),
        &bar_q_f64,
        &bar_v_f64,
    );

    let dq_g = values(dq_gpu);
    let q_err = rel_l2_f32_f64(&gpu_q, &cpu_out.qpos);
    let v_err = rel_l2_f32_f64(&gpu_v, &cpu_out.qvel);
    let du_err = rel_l2_f32_f64(&values(du_gpu), &cpu_grad.dctrl);
    let dv_err = rel_l2_f32_f64(&values(dv_gpu), &cpu_grad.dqvel);
    let dq_err = rel_l2_f32_f64(&dq_g, &cpu_grad.dqpos);
    eprintln!(
        "  [beni on ball (Sphere-Cylinder)] Metal vs CPU f64: q={q_err:.2e} v={v_err:.2e} du={du_err:.2e} dv={dv_err:.2e} dq={dq_err:.2e}"
    );
    assert!(q_err < 1e-4, "sphere-cylinder q_err={q_err}");
    assert!(v_err < 1e-3, "sphere-cylinder v_err={v_err}");
    assert!(du_err < 2e-3, "sphere-cylinder du_err={du_err}");
    assert!(dv_err < 2e-3, "sphere-cylinder dv_err={dv_err}");
    assert!(dq_err < 1e-1, "sphere-cylinder dq_err={dq_err}");
}

#[test]
#[ignore = "Metal GPU throughput benchmark (run with --ignored --nocapture)"]
fn bench_forest_g1_2048_worlds_metal() {
    use std::time::Instant;
    let device = ForestEngine::default_device().unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 4;
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    let n = 2048usize;
    let mut q_data = Vec::with_capacity(n * 36);
    for w in 0..n {
        for (i, &v) in model.init_qpos.iter().enumerate().take(36) {
            let mut val = v as f32;
            if i == 2 {
                val -= 0.01;
            } else if i >= 7 {
                val += 0.05 * ((w as f32 * 0.13 + i as f32 * 0.37).sin());
            }
            q_data.push(val);
        }
    }
    let state = State {
        qpos: Tensor::from_data(TensorData::new(q_data, [n, 36]), &device),
        qvel: Tensor::zeros([n, 35], &device),
        warm: Tensor::zeros([n, 35], &device),
    };
    let ctrl = Tensor::zeros([n, 29], &device);
    let domain = Domain {
        friction: Tensor::ones([n], &device),
        com: Tensor::zeros([n, 3], &device),
    };
    let dq = Tensor::ones([n, 36], &device);
    let dv = Tensor::ones([n, 35], &device);

    let f_warm = forest.forward(&state, &ctrl, &domain).unwrap();
    let (s_f, t_f) = forest.step(&state, &ctrl, &domain).unwrap();
    let (_, _, du_w) = forest.vjp(&t_f, &domain, &dq, &dv).unwrap();
    let _ = values(f_warm.qpos);
    let _ = values(s_f.qpos);
    let _ = values(du_w);

    let steps = 20usize;
    let t1 = Instant::now();
    let mut cur = state.clone();
    for _ in 0..steps {
        cur = forest.forward(&cur, &ctrl, &domain).unwrap();
    }
    let _ = values(cur.qpos);
    let forest_fwd_ms = t1.elapsed().as_secs_f64() * 1000.0 / steps as f64;

    let t2 = Instant::now();
    let mut cur = state;
    let mut last_du = None;
    for _ in 0..steps {
        let (next, tape) = forest.step(&cur, &ctrl, &domain).unwrap();
        let (_, _, du) = forest.vjp(&tape, &domain, &dq, &dv).unwrap();
        last_du = Some(du);
        cur = next;
    }
    let _ = values(cur.qpos);
    if let Some(du) = last_du {
        let _ = values(du);
    }
    let forest_ms = t2.elapsed().as_secs_f64() * 1000.0 / steps as f64;

    eprintln!(
        "2048w G1 (4 substeps): forest_32lane_sparse: fwd={forest_fwd_ms:.2} ms, vjp={:.2} ms, total={forest_ms:.2} ms",
        forest_ms - forest_fwd_ms,
    );
}

#[test]
#[ignore = "Metal GPU multi-robot throughput benchmark (run with --ignored --nocapture)"]
fn bench_forest_multi_robot_2048_worlds_metal() {
    use std::time::Instant;
    let device = ForestEngine::default_device().unwrap();
    let dir = std::env::var("NABLA_EXPORT_DIR").unwrap_or_else(|_| "../../runs/models".to_string());
    let specs: &[(&str, &str)] = &[
        ("beni", "base_link"),
        ("serialleg", "base_link"),
        ("pm01", "LINK_TORSO_YAW"),
        ("g1", "torso_link"),
        ("dr02_pro", "body"),
    ];
    let n = 2048usize;
    let steps = 20usize;
    for &(name, com_body) in specs {
        let path = std::path::Path::new(&dir).join(format!("{name}.json"));
        let Ok(text) = std::fs::read_to_string(&path) else {
            eprintln!("[skip] {name}: missing {}", path.display());
            continue;
        };
        let mut model: EngineModel = serde_json::from_str(&text).unwrap();
        model.substeps_per_control_step = 4;
        let layout = Layout::from_model(&model, com_body).unwrap();
        let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

        let nq = model.nq();
        let nv = model.nv();
        let nu = model.nu();
        let mut q_data = Vec::with_capacity(n * nq);
        for w in 0..n {
            for (i, &v) in model.init_qpos.iter().enumerate().take(nq) {
                let mut val = v as f32;
                if i == 2 {
                    val -= 0.01;
                } else if i >= 7 {
                    val += 0.05 * ((w as f32 * 0.13 + i as f32 * 0.37).sin());
                }
                q_data.push(val);
            }
        }
        let state = State {
            qpos: Tensor::from_data(TensorData::new(q_data, [n, nq]), &device),
            qvel: Tensor::zeros([n, nv], &device),
            warm: Tensor::zeros([n, nv], &device),
        };
        let ctrl = Tensor::zeros([n, nu], &device);
        let domain = Domain {
            friction: Tensor::ones([n], &device),
            com: Tensor::zeros([n, 3], &device),
        };
        let dq = Tensor::ones([n, nq], &device);
        let dv = Tensor::ones([n, nv], &device);

        // Warm up forward, step, and vjp PSOs before timing.
        let f_w = forest.forward(&state, &ctrl, &domain).unwrap();
        let (s_w, t_w) = forest.step(&state, &ctrl, &domain).unwrap();
        let (_, _, du_w) = forest.vjp(&t_w, &domain, &dq, &dv).unwrap();
        let _ = values(f_w.qpos);
        let _ = values(s_w.qpos);
        let _ = values(du_w);

        let t1 = Instant::now();
        let mut cur = state.clone();
        for _ in 0..steps {
            cur = forest.forward(&cur, &ctrl, &domain).unwrap();
        }
        let _ = values(cur.qpos);
        let fwd_ms = t1.elapsed().as_secs_f64() * 1000.0 / steps as f64;

        let t2 = Instant::now();
        let mut cur = state;
        let mut last_du = None;
        for _ in 0..steps {
            let (next, tape) = forest.step(&cur, &ctrl, &domain).unwrap();
            let (_, _, du) = forest.vjp(&tape, &domain, &dq, &dv).unwrap();
            last_du = Some(du);
            cur = next;
        }
        let _ = values(cur.qpos);
        if let Some(du) = last_du {
            let _ = values(du);
        }
        let total_ms = t2.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        eprintln!(
            "2048w {name:<10} (nv={nv:2}, nu={nu:2}, 4 substeps): fwd={fwd_ms:6.2} ms, vjp={:6.2} ms, total={total_ms:6.2} ms",
            total_ms - fwd_ms
        );
    }
}
