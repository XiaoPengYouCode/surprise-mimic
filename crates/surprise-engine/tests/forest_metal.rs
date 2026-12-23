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
fn forest_sphere_cylinder_contact_and_vjp_match_cpu_reference_on_metal() {
    use surprise_model::{
        Actuator, Body, ContactPair, Dof, Geom, GeomType, Joint, JointType, Options,
    };

    // Self-contained multi-tree model:
    //   Tree 1: free chassis (body 1) -> actuated hinge cylinder wheel (body 2)
    //   Tree 2: free sphere ball (body 3) resting on ground plane (body 0)
    // Exercises Plane-Sphere, Sphere-Cylinder, and velocity-servo actuation on Metal.
    let ball_r = 0.22f64;
    let ball_m = 1.5f64;
    let ball_i = 0.4 * ball_m * ball_r * ball_r;
    let cyl_r = 0.10f64;
    let cyl_half_len = 0.12f64;
    let cyl_m = 0.8f64;
    let cyl_i_ax = 0.5 * cyl_m * cyl_r * cyl_r;
    let cyl_i_tr = cyl_m * (3.0 * cyl_r * cyl_r + 4.0 * cyl_half_len * cyl_half_len) / 12.0;
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    let mut model = EngineModel {
        robot: "cyl_on_ball".into(),
        source: "synthetic".into(),
        bodies: vec![
            Body {
                name: "world".into(),
                parent: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: 0.0,
                inertia: [0.0; 3],
                gravcomp: 0.0,
                jntnum: 0,
                jntadr: 0,
                dofnum: 0,
                dofadr: 0,
                geomnum: 1,
                geomadr: 0,
                rootid: 0,
                weldid: 0,
            },
            Body {
                name: "chassis".into(),
                parent: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: 2.0,
                inertia: [0.05, 0.05, 0.05],
                gravcomp: 0.0,
                jntnum: 1,
                jntadr: 0,
                dofnum: 6,
                dofadr: 0,
                geomnum: 0,
                geomadr: 0,
                rootid: 1,
                weldid: 1,
            },
            Body {
                name: "wheel".into(),
                parent: 1,
                pos: [0.0, 0.0, -0.10],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: cyl_m,
                inertia: [cyl_i_tr, cyl_i_ax, cyl_i_tr],
                gravcomp: 0.0,
                jntnum: 1,
                jntadr: 1,
                dofnum: 1,
                dofadr: 6,
                geomnum: 1,
                geomadr: 1,
                rootid: 1,
                weldid: 2,
            },
            Body {
                name: "ball".into(),
                parent: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0; 3],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: ball_m,
                inertia: [ball_i; 3],
                gravcomp: 0.0,
                jntnum: 1,
                jntadr: 2,
                dofnum: 6,
                dofadr: 7,
                geomnum: 1,
                geomadr: 2,
                rootid: 3,
                weldid: 3,
            },
        ],
        joints: vec![
            Joint {
                name: "chassis_free".into(),
                kind: JointType::Free,
                body: 1,
                qposadr: 0,
                dofadr: 0,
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
            },
            Joint {
                name: "wheel_hinge".into(),
                kind: JointType::Hinge,
                body: 2,
                qposadr: 7,
                dofadr: 6,
                axis: [0.0, 1.0, 0.0],
                pos: [0.0; 3],
                range: [0.0, 0.0],
                limited: false,
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                stiffness: 0.0,
                actfrclimited: false,
                actfrcrange: [0.0, 0.0],
            },
            Joint {
                name: "ball_free".into(),
                kind: JointType::Free,
                body: 3,
                qposadr: 8,
                dofadr: 7,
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
            },
        ],
        dofs: (0..13)
            .map(|i| {
                let (body, joint, parent) = if i < 6 {
                    (1, 0, if i == 0 { usize::MAX } else { i - 1 })
                } else if i == 6 {
                    (2, 1, 5)
                } else {
                    (3, 2, if i == 7 { usize::MAX } else { i - 1 })
                };
                Dof {
                    body,
                    joint,
                    parent,
                    armature: if i == 6 { 0.01 } else { 0.0 },
                    damping: 0.0,
                    frictionloss: 0.0,
                    solref: [0.02, 1.0],
                    solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                    invweight0: [1.0, 0.0],
                    m0: 1.0,
                }
            })
            .collect(),
        geoms: vec![
            Geom {
                name: "floor".into(),
                kind: GeomType::Plane,
                body: 0,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                size: [5.0, 5.0, 0.1],
                rbound: 0.0,
                contype: 0,
                conaffinity: 0,
                condim: 3,
                friction: [1.2, 0.005, 0.0001],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
                priority: 0,
                solmix: 1.0,
                group: 0,
                dataid: -1,
            },
            Geom {
                name: "wheel_cyl".into(),
                kind: GeomType::Cylinder,
                body: 2,
                pos: [0.0; 3],
                // Rotate cylinder Z-axis onto body Y-axis.
                quat: [inv_sqrt2, inv_sqrt2, 0.0, 0.0],
                size: [cyl_r, cyl_half_len, 0.0],
                rbound: (cyl_r * cyl_r + cyl_half_len * cyl_half_len).sqrt(),
                contype: 0,
                conaffinity: 0,
                condim: 3,
                friction: [1.2, 0.005, 0.0001],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
                priority: 0,
                solmix: 1.0,
                group: 0,
                dataid: -1,
            },
            Geom {
                name: "ball_sph".into(),
                kind: GeomType::Sphere,
                body: 3,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                size: [ball_r, 0.0, 0.0],
                rbound: ball_r,
                contype: 0,
                conaffinity: 0,
                condim: 3,
                friction: [1.2, 0.005, 0.0001],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
                priority: 0,
                solmix: 1.0,
                group: 0,
                dataid: -1,
            },
        ],
        pairs: vec![
            ContactPair {
                name: "floor_ball".into(),
                geom1: 0,
                geom2: 2,
                dim: 3,
                friction: [1.2, 1.2, 0.005, 0.0001, 0.0001],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
            },
            ContactPair {
                name: "ball_wheel".into(),
                geom1: 2,
                geom2: 1,
                dim: 3,
                friction: [1.2, 1.2, 0.005, 0.0001, 0.0001],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
            },
        ],
        actuators: vec![Actuator {
            name: "wheel_vel".into(),
            trntype: 0,
            target: Some(1),
            target_name: "wheel_hinge".into(),
            dyntype: 0,
            gaintype: 0,
            biastype: 1,
            gainprm: vec![2.5],
            biasprm: vec![0.0, 0.0, -2.5],
            gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrlrange: [-10.0, 10.0],
            ctrllimited: true,
            forcerange: [-20.0, 20.0],
            forcelimited: true,
            dynprm: Vec::new(),
            lengthrange: [0.0, 0.0],
            tendon_target: None,
        }],
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: Vec::new(),
        tendons: Vec::new(),
        cameras: Vec::new(),
        options: Options {
            timestep: 0.005,
            gravity: [0.0, 0.0, -9.81],
            integrator: 0,
            solver: 2,
            cone: 0,
            iterations: 16,
            ls_iterations: 20,
            tolerance: 1e-8,
            ls_tolerance: 0.01,
            impratio: 1.0,
            ccd_iterations: 0,
            noslip_iterations: 0,
            noslip_tolerance: 1e-6,
            disableflags: 0,
            enableflags: 0,
        },
        // Wheel sits at chassis.z - 0.10; press cylinder 4 mm into top of ball (ball.z + ball_r).
        init_qpos: vec![
            0.0,
            0.0,
            (ball_r - 0.001) + ball_r + cyl_r - 0.002 + 0.10,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            ball_r - 0.001,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "chassis".into(),
        substeps_per_control_step: 1,
        mujoco_version: "synthetic".into(),
    };
    model.record_foot_pairs();

    let device = ForestEngine::default_device().unwrap();
    let layout = Layout::from_model(&model, "chassis").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    let nq = model.nq();
    let nv = model.nv();
    let nu = model.nu();
    let q0 = model.init_qpos.clone();
    let v0 = vec![0.0f64; nv];
    let ctrl = vec![2.0f64];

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
    assert_eq!(
        cpu_tapes[0].contacts.len(),
        2,
        "expected floor-ball and ball-wheel contacts, got {}",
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
    assert!(q_err < 1e-4, "sphere-cylinder q_err={q_err}");
    assert!(v_err < 1e-3, "sphere-cylinder v_err={v_err}");
    assert!(du_err < 2e-3, "sphere-cylinder du_err={du_err}");
    assert!(dv_err < 2e-3, "sphere-cylinder dv_err={dv_err}");
    // Metal uses frozen-normal contact VJP (omitting curved-surface d(normal)/dq in lateral axes),
    // so normal-axis penetration gradient (chassis z, index 2) and wheel hinge (index 7) match closely.
    let z_err = (f64::from(dq_g[2]) - cpu_grad.dqpos[2]).abs() / cpu_grad.dqpos[2].abs().max(1.0);
    let w_err = (f64::from(dq_g[7]) - cpu_grad.dqpos[7]).abs() / cpu_grad.dqpos[7].abs().max(1.0);
    assert!(z_err < 1e-3, "sphere-cylinder dqpos[z] rel_err={z_err}");
    assert!(w_err < 1e-3, "sphere-cylinder dqpos[wheel] rel_err={w_err}");
}
