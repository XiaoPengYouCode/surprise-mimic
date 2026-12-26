#![cfg(target_os = "macos")]

mod common;

use burn::tensor::{Tensor, TensorData};
use common::{dot_f32_f64, gpu_step_directional_fd, values};
use surprise_engine::{Domain, ForestEngine, State};
use surprise_layout::Layout;
use surprise_model::EngineModel;

#[test]
fn forest_g1_step_and_vjp_match_mujoco_and_fd_on_metal() {
    let device = ForestEngine::default_device().unwrap();
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    model.substeps_per_control_step = 2;
    model.options.iterations = 20;
    model.options.ls_iterations = 12;

    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let forest = ForestEngine::from_model(&device, &model, &layout).unwrap();

    // World 0: contact-free in air; World 1: active foot-floor contact.
    let mut q_air = model.init_qpos.clone();
    q_air[2] = 1.4;
    let mut q_con = model.init_qpos.clone();
    q_con[2] -= 0.02;

    let v0: Vec<f64> = (0..model.nv())
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.45 + 0.15 * ((i as f64) * 0.6).sin())
        })
        .collect();
    let u0: Vec<f64> = (0..model.nu())
        .map(|i| model.init_qpos[7 + i] + 0.05 * ((i as f64) * 0.3).cos())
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
        .map(|i| {
            let s = ((i as f64) * 0.71 + 0.3).cos();
            if (3..7).contains(&i) { 0.2 * s } else { s }
        })
        .collect();
    let dir_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.59 - 0.5).sin())
        .collect();
    let dir_u: Vec<f64> = (0..model.nu())
        .map(|i| ((i as f64) * 0.83 + 0.2).sin())
        .collect();

    for (w, q_init) in [(&q_air), (&q_con)].into_iter().enumerate() {
        let gpu_q = &out_q[w * model.nq()..(w + 1) * model.nq()];
        let gpu_v = &out_v[w * model.nv()..(w + 1) * model.nv()];
        assert!(
            gpu_q.iter().all(|x| x.is_finite()),
            "world {w} non-finite qpos"
        );
        assert!(
            gpu_v.iter().all(|x| x.is_finite()),
            "world {w} non-finite qvel"
        );

        // 1. Direct forward parity against MuJoCo.
        #[cfg(feature = "mujoco")]
        {
            let mj = common::mujoco_ref::step(
                &model,
                "torso_link",
                q_init,
                &v0,
                &u0,
                model.substeps_per_control_step,
                1.0,
                [0.0; 3],
            );
            if w == 0 {
                assert_eq!(mj.ncon, 0, "world 0 should be contact-free in MuJoCo");
            } else {
                assert!(
                    mj.ncon > 0,
                    "world 1 should have active foot-floor contact in MuJoCo"
                );
            }
            let q_err = common::rel_l2_f32_f64(gpu_q, &mj.qpos);
            let v_err = common::rel_l2_f32_f64(gpu_v, &mj.qvel);
            assert!(q_err < 5e-4, "world {w} GPU vs MuJoCo qpos rel_l2={q_err}");
            assert!(v_err < 2e-3, "world {w} GPU vs MuJoCo qvel rel_l2={v_err}");
        }

        // 2. Analytical GPU VJP verified against GPU central directional finite differences.
        let gpu_dq = &dq[w * model.nq()..(w + 1) * model.nq()];
        let gpu_dv = &dv[w * model.nv()..(w + 1) * model.nv()];
        let gpu_du = &du[w * model.nu()..(w + 1) * model.nu()];

        let eps = 5e-4;
        let an_u = dot_f32_f64(gpu_du, &dir_u);
        let fd_u = gpu_step_directional_fd(
            &device,
            &forest,
            q_init,
            &v0,
            &u0,
            1.0,
            [0.0; 3],
            &bar_q,
            &bar_v,
            None,
            None,
            Some(&dir_u),
            eps,
        );
        let an_v = dot_f32_f64(gpu_dv, &dir_v);
        let fd_v = gpu_step_directional_fd(
            &device,
            &forest,
            q_init,
            &v0,
            &u0,
            1.0,
            [0.0; 3],
            &bar_q,
            &bar_v,
            None,
            Some(&dir_v),
            None,
            eps,
        );
        let an_q = dot_f32_f64(gpu_dq, &dir_q);
        let fd_q = gpu_step_directional_fd(
            &device,
            &forest,
            q_init,
            &v0,
            &u0,
            1.0,
            [0.0; 3],
            &bar_q,
            &bar_v,
            Some(&dir_q),
            None,
            None,
            eps,
        );

        let tol_u = if w == 0 { 1e-2 } else { 3e-2 };
        let tol_v = if w == 0 { 1e-2 } else { 3e-2 };
        let tol_q = if w == 0 { 1e-2 } else { 5e-2 };
        let err_u = (an_u - fd_u).abs() / fd_u.abs().max(1.0);
        let err_v = (an_v - fd_v).abs() / fd_v.abs().max(1.0);
        let err_q = (an_q - fd_q).abs() / fd_q.abs().max(1.0);
        assert!(
            err_u < tol_u,
            "world {w} dctrl dir FD mismatch: an={an_u}, fd={fd_u}, rel={err_u}"
        );
        assert!(
            err_v < tol_v,
            "world {w} dqvel dir FD mismatch: an={an_v}, fd={fd_v}, rel={err_v}"
        );
        assert!(
            err_q < tol_q,
            "world {w} dqpos dir FD mismatch: an={an_q}, fd={fd_q}, rel={err_q}"
        );
    }
}

#[test]
fn forest_sphere_cylinder_contact_and_vjp_match_mujoco_and_fd_on_metal() {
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
            iterations: 20,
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

    let state = State {
        qpos: common::tensor_1x(&q0, &device),
        qvel: common::tensor_1x(&v0, &device),
        warm: Tensor::zeros([1, nv], &device),
    };
    let u = common::tensor_1x(&ctrl, &device);
    let domain = Domain {
        friction: Tensor::ones([1], &device),
        com: Tensor::zeros([1, 3], &device),
    };
    let (next, tape) = forest.step(&state, &u, &domain).unwrap();
    let gpu_q = values(next.qpos);
    let gpu_v = values(next.qvel);
    assert!(gpu_q.iter().all(|x| x.is_finite()));
    assert!(gpu_v.iter().all(|x| x.is_finite()));

    // Direct forward parity against MuJoCo.
    #[cfg(feature = "mujoco")]
    {
        let mj = common::mujoco_ref::step(&model, "chassis", &q0, &v0, &ctrl, 1, 1.0, [0.0; 3]);
        assert_eq!(
            mj.ncon, 2,
            "expected floor-ball and ball-wheel contacts in MuJoCo, got {}",
            mj.ncon
        );
        let q_err = common::rel_l2_f32_f64(&gpu_q, &mj.qpos);
        let v_err = common::rel_l2_f32_f64(&gpu_v, &mj.qvel);
        assert!(q_err < 5e-4, "sphere-cylinder GPU vs MuJoCo q_err={q_err}");
        assert!(v_err < 2e-3, "sphere-cylinder GPU vs MuJoCo v_err={v_err}");
    }

    // Analytical GPU VJP verified against GPU central finite differences.
    let bar_q_f64: Vec<f64> = (0..nq).map(|i| ((i as f64) * 0.23 + 0.1).sin()).collect();
    let bar_v_f64: Vec<f64> = (0..nv).map(|i| ((i as f64) * 0.19 - 0.3).cos()).collect();
    let (dq_gpu, dv_gpu, du_gpu) = forest
        .vjp(
            &tape,
            &domain,
            &common::tensor_1x(&bar_q_f64, &device),
            &common::tensor_1x(&bar_v_f64, &device),
        )
        .unwrap();
    let dq_g = values(dq_gpu);
    let dv_g = values(dv_gpu);
    let du_g = values(du_gpu);

    let eps = 5e-4;
    let dir_u = vec![1.0f64; nu];
    let fd_u = gpu_step_directional_fd(
        &device,
        &forest,
        &q0,
        &v0,
        &ctrl,
        1.0,
        [0.0; 3],
        &bar_q_f64,
        &bar_v_f64,
        None,
        None,
        Some(&dir_u),
        eps,
    );
    let an_u = dot_f32_f64(&du_g, &dir_u);
    assert!(
        (an_u - fd_u).abs() / fd_u.abs().max(1.0) < 1e-2,
        "sphere-cylinder dctrl mismatch: an={an_u}, fd={fd_u}"
    );

    let dir_v: Vec<f64> = (0..nv).map(|i| ((i as f64) * 0.41 + 0.2).cos()).collect();
    let fd_v = gpu_step_directional_fd(
        &device,
        &forest,
        &q0,
        &v0,
        &ctrl,
        1.0,
        [0.0; 3],
        &bar_q_f64,
        &bar_v_f64,
        None,
        Some(&dir_v),
        None,
        eps,
    );
    let an_v = dot_f32_f64(&dv_g, &dir_v);
    assert!(
        (an_v - fd_v).abs() / fd_v.abs().max(1.0) < 2e-2,
        "sphere-cylinder dqvel mismatch: an={an_v}, fd={fd_v}"
    );

    // Normal-axis penetration gradient (chassis z, index 2) and wheel hinge (index 7).
    for (label, idx) in [("chassis_z", 2usize), ("wheel_hinge", 7usize)] {
        let mut dir_q = vec![0.0; nq];
        dir_q[idx] = 1.0;
        let fd_q = gpu_step_directional_fd(
            &device,
            &forest,
            &q0,
            &v0,
            &ctrl,
            1.0,
            [0.0; 3],
            &bar_q_f64,
            &bar_v_f64,
            Some(&dir_q),
            None,
            None,
            eps,
        );
        let an_q = f64::from(dq_g[idx]);
        assert!(
            (an_q - fd_q).abs() / fd_q.abs().max(1.0) < 2e-2,
            "sphere-cylinder dqpos[{label}] mismatch: an={an_q}, fd={fd_q}"
        );
    }
}
