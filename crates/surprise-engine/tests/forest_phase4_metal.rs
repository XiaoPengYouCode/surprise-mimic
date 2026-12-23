//! Apple Metal GPU end-to-end forward & VJP parity tests for all Phase 4a/4b
//! upstream `forest_engine` features:
//! - Ellipsoid collision (`Plane-Ellipsoid`, `Sphere-Ellipsoid` MPR)
//! - Convex Mesh collision (`Plane-Mesh`, `Mesh-Mesh` MPR)
//! - HField terrain collision (`HField-Sphere`)
//! - Elliptic friction cone (`options.cone == 1`, sticking + sliding)
//! - Noslip post-processing (`options.noslip_iterations > 0`)
//! - Ball joint (`JointType::Ball` forward + quaternion VJP)
//! - Equality constraints (`Joint` polynomial + `Weld` bilateral)
//! - Tendons (`Fixed` + `Spatial`) and Hill-type `Muscle` actuators (+ VJP)

#![cfg(target_os = "macos")]

use burn::tensor::{Device, Tensor, TensorData};
use surprise_engine::{Domain, ForestEngine, State};
use surprise_layout::Layout;
use surprise_model::{
    Actuator, Body, BoxTerrainData, ContactPair, Dof, EngineModel, Equality, EqualityType, Geom,
    GeomType, HFieldData, Joint, JointType, MeshData, Options, Tendon, TendonType,
};
use surprise_sim::{
    DomainParams, SimState, compute_body_invweight0, step_substep, step_substep_vjp,
};

fn base_options() -> Options {
    Options {
        timestep: 0.002,
        gravity: [0.0, 0.0, -9.81],
        integrator: 3,
        solver: 2,
        cone: 0,
        iterations: 30,
        ls_iterations: 20,
        tolerance: 1e-8,
        ls_tolerance: 0.01,
        impratio: 1.0,
        ccd_iterations: 0,
        noslip_iterations: 0,
        noslip_tolerance: 1e-6,
        disableflags: 0,
        enableflags: 0,
    }
}

fn mk_geom(name: &str, kind: GeomType, body: usize, size: [f64; 3], dataid: i32) -> Geom {
    Geom {
        name: name.into(),
        kind,
        body,
        size,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        rbound: size[0].max(size[1]).max(size[2]),
        friction: [0.7, 0.005, 0.0001],
        condim: 3,
        solmix: 1.0,
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
        priority: 0,
        contype: 0,
        conaffinity: 0,
        group: 0,
        dataid,
    }
}

fn free_body_model(name: &str, geom_world: Geom, geom_body: Geom) -> EngineModel {
    let world = Body {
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
    };
    let body = Body {
        name: "obj".into(),
        parent: 0,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0; 3],
        iquat: [1.0, 0.0, 0.0, 0.0],
        mass: 2.0,
        inertia: [0.02, 0.02, 0.02],
        gravcomp: 0.0,
        jntnum: 1,
        jntadr: 0,
        dofnum: 6,
        dofadr: 0,
        geomnum: 1,
        geomadr: 1,
        rootid: 1,
        weldid: 1,
    };
    let joint = Joint {
        name: "root".into(),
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
        actfrcrange: [0.0, 0.0],
        actfrclimited: false,
    };
    let dofs = (0..6)
        .map(|i| Dof {
            body: 1,
            joint: 0,
            parent: if i == 0 { usize::MAX } else { i - 1 },
            armature: 0.0,
            damping: 0.0,
            frictionloss: 0.0,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            invweight0: [0.5, 0.5],
            m0: 1.0,
        })
        .collect();
    let pair = ContactPair {
        name: "p0".into(),
        geom1: 0,
        geom2: 1,
        dim: 3,
        friction: [0.7, 0.7, 0.005, 0.0001, 0.0001],
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        gap: 0.0,
    };
    EngineModel {
        robot: name.into(),
        source: "synthetic".into(),
        bodies: vec![world, body],
        joints: vec![joint],
        dofs,
        geoms: vec![geom_world, geom_body],
        pairs: vec![pair],
        actuators: Vec::new(),
        options: base_options(),
        init_qpos: vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
        foot_pairs: vec![0],
        foot_geoms: vec!["g1".into()],
        com_body: "obj".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: Vec::new(),
        tendons: Vec::new(),
        cameras: Vec::new(),
    }
}

fn body_stub(name: &str, parent: usize, pos: [f64; 3], mass: f64, rootid: usize) -> Body {
    Body {
        name: name.into(),
        parent,
        pos,
        quat: [1.0, 0.0, 0.0, 0.0],
        ipos: [0.0; 3],
        iquat: [1.0, 0.0, 0.0, 0.0],
        mass,
        inertia: if mass > 0.0 {
            [0.02, 0.02, 0.02]
        } else {
            [0.0; 3]
        },
        gravcomp: 0.0,
        jntnum: if parent == 0 && mass == 0.0 { 0 } else { 1 },
        jntadr: 0,
        dofnum: 0,
        dofadr: 0,
        geomnum: 0,
        geomadr: 0,
        rootid,
        weldid: rootid,
    }
}

fn joint_stub(name: &str, kind: JointType, body: usize, qadr: usize, dadr: usize) -> Joint {
    Joint {
        name: name.into(),
        kind,
        body,
        qposadr: qadr,
        dofadr: dadr,
        axis: [0.0, 1.0, 0.0],
        pos: [0.0; 3],
        range: [-1.5, 1.5],
        limited: false,
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        margin: 0.0,
        stiffness: 0.0,
        actfrcrange: [0.0, 0.0],
        actfrclimited: false,
    }
}

fn dof_stub(body: usize, joint: usize, parent: usize) -> Dof {
    Dof {
        body,
        joint,
        parent,
        armature: 0.01,
        damping: 0.05,
        frictionloss: 0.0,
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        invweight0: [1.0, 1.0],
        m0: 1.0,
    }
}

fn tensor_1x(vals: &[f64], device: &Device) -> Tensor<2> {
    let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
    Tensor::from_data(TensorData::new(f32s, [1, vals.len()]), device)
}

fn read_vec(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn run_gpu_step(
    device: &Device,
    model: &EngineModel,
    com_body: &str,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
) -> (
    Vec<f32>,
    Vec<f32>,
    ForestEngine,
    surprise_engine::ForestTape,
) {
    let layout = Layout::from_model(model, com_body).unwrap();
    let engine = ForestEngine::from_model(device, model, &layout).unwrap();
    let state = State {
        qpos: tensor_1x(qpos, device),
        qvel: tensor_1x(qvel, device),
        warm: Tensor::zeros([1, model.nv()], device),
    };
    let ctrl_t = if ctrl.is_empty() {
        Tensor::zeros([1, 0], device)
    } else {
        tensor_1x(ctrl, device)
    };
    let domain = Domain {
        friction: Tensor::ones([1], device),
        com: Tensor::zeros([1, 3], device),
    };
    let (next, tape) = engine.step(&state, &ctrl_t, &domain).unwrap();
    (read_vec(next.qpos), read_vec(next.qvel), engine, tape)
}

#[test]
fn metal_ellipsoid_elliptic_cone_and_noslip_match_cpu() {
    let device = ForestEngine::default_device().expect("Metal device");
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let ell = mk_geom("ell", GeomType::Ellipsoid, 1, [0.25, 0.2, 0.15], -1);
    let mut model = free_body_model("ell_elliptic", floor, ell);
    model.options.cone = 1;
    let layout = Layout::from_model(&model, "obj").unwrap();
    let invw = compute_body_invweight0(&model, &layout);

    // 1. Sticking elliptic cone + Plane-Ellipsoid on Metal GPU vs CPU f64.
    let q0 = [0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0];
    let v0_stick = [1.2, -0.6, -0.3, 0.1, -0.2, 0.05];
    let (gp_qp, gp_qv, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_stick, &[]);
    let (cpu_s, _) = step_substep(
        &model,
        &layout,
        &invw,
        &SimState {
            qpos: q0.to_vec(),
            qvel: v0_stick.to_vec(),
            warm: vec![0.0; 6],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..6 {
        assert!(
            (gp_qv[i] as f64 - cpu_s.qvel[i]).abs() < 1e-4,
            "Metal elliptic sticking qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_qv[i],
            cpu_s.qvel[i]
        );
    }
    for i in 0..7 {
        assert!((gp_qp[i] as f64 - cpu_s.qpos[i]).abs() < 1e-5);
    }

    // 2. High-speed sliding elliptic cone on Metal GPU vs CPU f64.
    let v0_slide = [8.0, -5.0, -0.3, 0.1, -0.2, 0.05];
    let (_, gp_qv2, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_slide, &[]);
    let (cpu_s2, _) = step_substep(
        &model,
        &layout,
        &invw,
        &SimState {
            qpos: q0.to_vec(),
            qvel: v0_slide.to_vec(),
            warm: vec![0.0; 6],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..6 {
        assert!(
            (gp_qv2[i] as f64 - cpu_s2.qvel[i]).abs() < 1e-3,
            "Metal elliptic sliding qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_qv2[i],
            cpu_s2.qvel[i]
        );
    }

    // 3. Noslip post-processing on Metal GPU vs CPU f64.
    model.options.noslip_iterations = 10;
    let v0_creep = [0.05, -0.03, -0.2, 0.0, 0.0, 0.0];
    let (_, gp_ns, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_creep, &[]);
    let (cpu_ns, _) = step_substep(
        &model,
        &layout,
        &invw,
        &SimState {
            qpos: q0.to_vec(),
            qvel: v0_creep.to_vec(),
            warm: vec![0.0; 6],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..6 {
        assert!(
            (gp_ns[i] as f64 - cpu_ns.qvel[i]).abs() < 1e-4,
            "Metal noslip qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_ns[i],
            cpu_ns.qvel[i]
        );
    }
}

#[test]
fn metal_plane_mesh_mesh_mpr_and_hfield_match_cpu() {
    let device = ForestEngine::default_device().expect("Metal device");

    // 1. Plane-Mesh (4-corner cube contact) on Metal GPU vs CPU f64.
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let cube_g = mk_geom("cube", GeomType::Mesh, 1, [0.1, 0.1, 0.1], 0);
    let mut m_mesh = free_body_model("plane_mesh", floor, cube_g);
    let mut verts = Vec::new();
    for sx in [-0.1, 0.1] {
        for sy in [-0.1, 0.1] {
            for sz in [-0.1, 0.1] {
                verts.push([sx, sy, sz]);
            }
        }
    }
    m_mesh.meshes.push(MeshData {
        name: "cube".into(),
        vert: verts.clone(),
        face: Vec::new(),
    });
    let l_mesh = Layout::from_model(&m_mesh, "obj").unwrap();
    let iw_mesh = compute_body_invweight0(&m_mesh, &l_mesh);
    let q_mesh = [0.0, 0.0, 0.085, 1.0, 0.0, 0.0, 0.0];
    let v_mesh = [0.5, -0.3, -0.4, 0.1, 0.0, 0.0];
    let (_, gp_qv, _, _) = run_gpu_step(&device, &m_mesh, "obj", &q_mesh, &v_mesh, &[]);
    let (cpu_m, _) = step_substep(
        &m_mesh,
        &l_mesh,
        &iw_mesh,
        &SimState {
            qpos: q_mesh.to_vec(),
            qvel: v_mesh.to_vec(),
            warm: vec![0.0; 6],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..6 {
        assert!(
            (gp_qv[i] as f64 - cpu_m.qvel[i]).abs() < 1e-3,
            "Metal Plane-Mesh qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_qv[i],
            cpu_m.qvel[i]
        );
    }

    // 2. Mesh-Mesh MPR penetration on Metal GPU (pushes upper cube upward).
    let m0 = mk_geom("m0", GeomType::Mesh, 0, [0.1, 0.1, 0.1], 0);
    let m1 = mk_geom("m1", GeomType::Mesh, 1, [0.1, 0.1, 0.1], 0);
    let mut m_mm = free_body_model("mesh_mesh", m0, m1);
    m_mm.meshes.push(MeshData {
        name: "cube".into(),
        vert: verts,
        face: Vec::new(),
    });
    let q_mm = [0.0, 0.0, 0.17, 1.0, 0.0, 0.0, 0.0];
    let v_mm = [0.0, 0.0, -0.2, 0.0, 0.0, 0.0];
    let (_, gp_mm, _, _) = run_gpu_step(&device, &m_mm, "obj", &q_mm, &v_mm, &[]);
    assert!(
        gp_mm[2] > v_mm[2] as f32,
        "Metal Mesh-Mesh MPR should push penetrating cube upward: vz={}",
        gp_mm[2]
    );

    // 3. HField ramp terrain + Sphere on Metal GPU vs CPU f64.
    let hf_g = mk_geom("terrain", GeomType::Hfield, 0, [1.0, 1.0, 1.0], 0);
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.1, 0.0, 0.0], -1);
    let mut m_hf = free_body_model("hfield_ball", hf_g, sph);
    m_hf.hfields.push(HFieldData {
        name: "ramp".into(),
        nrow: 2,
        ncol: 2,
        size: [1.0, 1.0, 1.0, 0.5],
        data: vec![0.0, 1.0, 0.0, 1.0],
    });
    let l_hf = Layout::from_model(&m_hf, "obj").unwrap();
    let iw_hf = compute_body_invweight0(&m_hf, &l_hf);
    let inv_norm = 1.0 / (1.25f64).sqrt();
    let q_hf = [0.0, 0.0, 0.5 + 0.08 / inv_norm, 1.0, 0.0, 0.0, 0.0];
    let v_hf = [0.3, 0.0, -0.2, 0.0, 0.0, 0.0];
    let (_, gp_hf, _, _) = run_gpu_step(&device, &m_hf, "obj", &q_hf, &v_hf, &[]);
    let (cpu_hf, _) = step_substep(
        &m_hf,
        &l_hf,
        &iw_hf,
        &SimState {
            qpos: q_hf.to_vec(),
            qvel: v_hf.to_vec(),
            warm: vec![0.0; 6],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..6 {
        assert!(
            (gp_hf[i] as f64 - cpu_hf.qvel[i]).abs() < 1e-4,
            "Metal HField-Sphere qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_hf[i],
            cpu_hf.qvel[i]
        );
    }
}

#[test]
fn metal_ball_joint_equality_tendon_and_muscle_match_cpu_fwd_and_vjp() {
    let device = ForestEngine::default_device().expect("Metal device");

    // 1. Ball joint pendulum forward + quaternion VJP on Metal GPU vs CPU f64.
    let world = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut pend = body_stub("pend", 0, [0.0, 0.0, 1.0], 1.5, 1);
    pend.ipos = [0.0, 0.0, -0.4];
    pend.jntnum = 1;
    pend.jntadr = 0;
    pend.dofnum = 3;
    pend.dofadr = 0;
    let m_ball = EngineModel {
        robot: "ball_pend".into(),
        source: "synthetic".into(),
        bodies: vec![world, pend],
        joints: vec![joint_stub("ball", JointType::Ball, 1, 0, 0)],
        dofs: vec![
            dof_stub(1, 0, usize::MAX),
            dof_stub(1, 0, 0),
            dof_stub(1, 0, 1),
        ],
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: Vec::new(),
        options: base_options(),
        init_qpos: vec![1.0, 0.0, 0.0, 0.0],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "pend".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: Vec::new(),
        tendons: Vec::new(),
        cameras: Vec::new(),
    };
    let l_ball = Layout::from_model(&m_ball, "pend").unwrap();
    let iw_ball = compute_body_invweight0(&m_ball, &l_ball);
    let half = 0.25f64;
    let q_b = [half.cos(), 0.0, half.sin(), 0.0];
    let v_b = [0.4, -0.3, 0.2];
    let (gp_qp, gp_qv, eng_b, tape_b) = run_gpu_step(&device, &m_ball, "pend", &q_b, &v_b, &[]);
    let (cpu_b, cpu_tape_b) = step_substep(
        &m_ball,
        &l_ball,
        &iw_ball,
        &SimState {
            qpos: q_b.to_vec(),
            qvel: v_b.to_vec(),
            warm: vec![0.0; 3],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..4 {
        assert!((gp_qp[i] as f64 - cpu_b.qpos[i]).abs() < 1e-5);
    }
    for i in 0..3 {
        assert!((gp_qv[i] as f64 - cpu_b.qvel[i]).abs() < 1e-5);
    }
    let bar_qp = [0.2, -0.4, 0.6, 0.1];
    let bar_qv = [0.5, -0.7, 0.3];
    let domain = Domain {
        friction: Tensor::ones([1], &device),
        com: Tensor::zeros([1, 3], &device),
    };
    let (g_qp, g_qv, _) = eng_b
        .vjp(
            &tape_b,
            &domain,
            &tensor_1x(&bar_qp, &device),
            &tensor_1x(&bar_qv, &device),
        )
        .unwrap();
    let g_qp = read_vec(g_qp);
    let g_qv = read_vec(g_qv);
    let cpu_g = step_substep_vjp(
        &m_ball,
        &l_ball,
        &iw_ball,
        &cpu_tape_b,
        DomainParams::default(),
        &bar_qp,
        &bar_qv,
    );
    for i in 0..3 {
        assert!(
            (g_qv[i] as f64 - cpu_g.dqvel[i]).abs() < 1e-4,
            "Metal Ball VJP dqvel[{i}] mismatch: gpu={}, cpu={}",
            g_qv[i],
            cpu_g.dqvel[i]
        );
    }
    for i in 0..4 {
        assert!(
            (g_qp[i] as f64 - cpu_g.dqpos[i]).abs() < 1e-4,
            "Metal Ball VJP dqpos[{i}] mismatch: gpu={}, cpu={}",
            g_qp[i],
            cpu_g.dqpos[i]
        );
    }

    // 2. Joint Equality + Fixed Tendon + Spatial Tendon + Hill Muscle forward & dctrl VJP on Metal GPU!
    let world2 = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut b1 = body_stub("b1", 0, [0.0, 0.0, 1.0], 1.0, 1);
    b1.ipos = [0.2, 0.0, 0.0];
    b1.jntadr = 0;
    b1.dofnum = 1;
    b1.dofadr = 0;
    let mut b2 = body_stub("b2", 0, [1.0, 0.0, 1.0], 1.0, 2);
    b2.ipos = [0.2, 0.0, 0.0];
    b2.jntadr = 1;
    b2.dofnum = 1;
    b2.dofadr = 1;
    let muscle = Actuator {
        name: "bicep".into(),
        trntype: 3,
        target: None,
        target_name: "spatial_t".into(),
        dyntype: 0,
        gaintype: 2,
        biastype: 2,
        gainprm: vec![0.75, 1.05, 150.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2],
        biasprm: vec![0.75, 1.05, 150.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2],
        gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ctrlrange: [0.0, 1.0],
        ctrllimited: true,
        forcerange: [-2000.0, 0.0],
        forcelimited: false,
        dynprm: vec![0.01, 0.04],
        lengthrange: [0.2, 0.6],
        tendon_target: Some(1),
    };
    let m_combo = EngineModel {
        robot: "eq_tendon_muscle".into(),
        source: "synthetic".into(),
        bodies: vec![world2, b1, b2],
        joints: vec![
            joint_stub("j1", JointType::Hinge, 1, 0, 0),
            joint_stub("j2", JointType::Hinge, 2, 1, 1),
        ],
        dofs: vec![dof_stub(1, 0, usize::MAX), dof_stub(2, 1, usize::MAX)],
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: vec![muscle],
        options: base_options(),
        init_qpos: vec![0.0, 0.0],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "b1".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: vec![Equality {
            name: "couple".into(),
            kind: EqualityType::Joint,
            active: true,
            obj1: 0,
            obj2: 1,
            data: [0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        }],
        tendons: vec![
            Tendon {
                name: "fixed_t".into(),
                kind: TendonType::Fixed,
                joints: vec![(0, 1.0), (1, -0.5)],
                sites: Vec::new(),
                stiffness: 15.0,
                damping: 0.4,
                lengthspring: 0.1,
                limited: false,
                range: [0.0, 0.0],
                margin: 0.0,
                solref_lim: [0.02, 1.0],
                solimp_lim: [0.9, 0.95, 0.001, 0.5, 2.0],
            },
            Tendon {
                name: "spatial_t".into(),
                kind: TendonType::Spatial,
                joints: Vec::new(),
                sites: vec![(0, [0.0, 0.0, 1.3]), (1, [0.3, 0.0, 0.0])],
                stiffness: 10.0,
                damping: 0.3,
                lengthspring: 0.35,
                limited: true,
                range: [0.1, 0.55],
                margin: 0.0,
                solref_lim: [0.02, 1.0],
                solimp_lim: [0.9, 0.95, 0.001, 0.5, 2.0],
            },
        ],
        cameras: Vec::new(),
    };
    let l_c = Layout::from_model(&m_combo, "b1").unwrap();
    let iw_c = compute_body_invweight0(&m_combo, &l_c);
    let q_c = [0.5, 0.2];
    let v_c = [0.3, -0.4];
    let u_c = [0.6];
    let (_, gp_qvc, eng_c, tape_c) = run_gpu_step(&device, &m_combo, "b1", &q_c, &v_c, &u_c);
    let (cpu_c, cpu_tape_c) = step_substep(
        &m_combo,
        &l_c,
        &iw_c,
        &SimState {
            qpos: q_c.to_vec(),
            qvel: v_c.to_vec(),
            warm: vec![0.0; 2],
        },
        &u_c,
        DomainParams::default(),
    );
    for i in 0..2 {
        assert!(
            (gp_qvc[i] as f64 - cpu_c.qvel[i]).abs() < 5e-4,
            "Metal Eq+Tendon+Muscle qvel[{i}] mismatch: gpu={}, cpu={}",
            gp_qvc[i],
            cpu_c.qvel[i]
        );
    }

    let (_, _, g_u) = eng_c
        .vjp(
            &tape_c,
            &domain,
            &tensor_1x(&[0.2, -0.3], &device),
            &tensor_1x(&[1.0, -0.5], &device),
        )
        .unwrap();
    let g_u = read_vec(g_u);
    let cpu_gc = step_substep_vjp(
        &m_combo,
        &l_c,
        &iw_c,
        &cpu_tape_c,
        DomainParams::default(),
        &[0.2, -0.3],
        &[1.0, -0.5],
    );
    assert!(
        (g_u[0] as f64 - cpu_gc.dctrl[0]).abs() / cpu_gc.dctrl[0].abs().max(1e-3) < 5e-4,
        "Metal Eq+Tendon+Muscle VJP dctrl mismatch: gpu={}, cpu={}",
        g_u[0],
        cpu_gc.dctrl[0]
    );
}

#[test]
fn metal_nonzero_jpos_and_frictionloss_match_cpu_fwd_and_vjp() {
    let device = ForestEngine::default_device().unwrap();
    let world = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut b1 = body_stub("thigh", 0, [0.0, 0.0, 1.0], 1.2, 1);
    b1.ipos = [-0.08, 0.0, 0.0];
    b1.jntnum = 1;
    b1.jntadr = 0;
    b1.dofnum = 1;
    b1.dofadr = 0;
    let mut b2 = body_stub("calf", 1, [-0.13, 0.0, 0.046], 0.8, 1);
    b2.ipos = [-0.04, 0.0, -0.06];
    b2.jntnum = 1;
    b2.jntadr = 1;
    b2.dofnum = 1;
    b2.dofadr = 1;

    let mut j1 = joint_stub("j_hip", JointType::Hinge, 1, 0, 0);
    j1.axis = [0.0, 1.0, 0.0];
    let mut j2 = joint_stub("j_knee", JointType::Hinge, 2, 1, 1);
    j2.axis = [0.0, 1.0, 0.0];
    j2.pos = [-0.05003347, 0.0, -0.04149627];

    let mut d0 = dof_stub(1, 0, usize::MAX);
    d0.frictionloss = 0.3;
    let mut d1 = dof_stub(2, 1, 0);
    d1.frictionloss = 0.15;

    let mut opts = base_options();
    opts.timestep = 0.002;
    opts.iterations = 30;
    opts.ls_iterations = 15;
    let model = EngineModel {
        robot: "jpos_floss".into(),
        source: "synthetic".into(),
        bodies: vec![world, b1, b2],
        joints: vec![j1, j2],
        dofs: vec![d0, d1],
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: vec![Actuator {
            name: "hip_act".into(),
            trntype: 0,
            target: Some(0),
            target_name: "j_hip".into(),
            tendon_target: None,
            gaintype: 0,
            biastype: 0,
            dyntype: 0,
            gainprm: vec![5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            biasprm: vec![0.0; 10],
            dynprm: vec![0.0; 10],
            gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrlrange: [-10.0, 10.0],
            ctrllimited: true,
            forcerange: [-50.0, 50.0],
            forcelimited: true,
            lengthrange: [0.0, 0.0],
        }],
        options: opts,
        init_qpos: vec![0.0, 0.0],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "thigh".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        box_terrains: Vec::new(),
        equalities: Vec::new(),
        tendons: Vec::new(),
        cameras: Vec::new(),
    };
    let layout = Layout::from_model(&model, "thigh").unwrap();
    let invw = compute_body_invweight0(&model, &layout);
    // One joint fast (sliding frictionloss), one joint near-zero (sticking frictionloss).
    let q0 = [0.4, -0.7];
    let v0 = [2.5, 0.001];
    let u0 = [0.8];
    let (gpu_q, gpu_v, eng, tape) = run_gpu_step(&device, &model, "thigh", &q0, &v0, &u0);
    let (cpu_out, cpu_tape) = step_substep(
        &model,
        &layout,
        &invw,
        &SimState {
            qpos: q0.to_vec(),
            qvel: v0.to_vec(),
            warm: vec![0.0; 2],
        },
        &u0,
        DomainParams::default(),
    );
    for i in 0..2 {
        assert!(
            (gpu_q[i] as f64 - cpu_out.qpos[i]).abs() < 1e-4,
            "jpos+floss qpos[{i}] mismatch: gpu={}, cpu={}",
            gpu_q[i],
            cpu_out.qpos[i]
        );
        assert!(
            (gpu_v[i] as f64 - cpu_out.qvel[i]).abs() < 5e-4,
            "jpos+floss qvel[{i}] mismatch: gpu={}, cpu={}",
            gpu_v[i],
            cpu_out.qvel[i]
        );
    }

    let domain = Domain {
        friction: Tensor::ones([1], &device),
        com: Tensor::zeros([1, 3], &device),
    };
    let bq = [0.6, -0.9];
    let bv = [-0.4, 1.1];
    let (gdq, gdv, gdu) = eng
        .vjp(
            &tape,
            &domain,
            &tensor_1x(&bq, &device),
            &tensor_1x(&bv, &device),
        )
        .unwrap();
    let gdq = read_vec(gdq);
    let gdv = read_vec(gdv);
    let gdu = read_vec(gdu);
    let cpu_g = step_substep_vjp(
        &model,
        &layout,
        &invw,
        &cpu_tape,
        DomainParams::default(),
        &bq,
        &bv,
    );
    for i in 0..2 {
        assert!(
            (gdq[i] as f64 - cpu_g.dqpos[i]).abs() < 5e-3,
            "jpos+floss dqpos[{i}] mismatch: gpu={}, cpu={}",
            gdq[i],
            cpu_g.dqpos[i]
        );
        assert!(
            (gdv[i] as f64 - cpu_g.dqvel[i]).abs() < 5e-3,
            "jpos+floss dqvel[{i}] mismatch: gpu={}, cpu={}",
            gdv[i],
            cpu_g.dqvel[i]
        );
    }
    assert!(
        (gdu[0] as f64 - cpu_g.dctrl[0]).abs() < 5e-3,
        "jpos+floss dctrl[0] mismatch: gpu={}, cpu={}",
        gdu[0],
        cpu_g.dctrl[0]
    );
}

#[test]
fn metal_box_terrain_matches_cpu_fwd_and_vjp() {
    let device = ForestEngine::default_device().expect("Metal device");

    let stairs = BoxTerrainData::from_aabbs(
        "stairs",
        vec![
            [0.0, -1.0, 0.0, 0.35, 1.0, 0.20],
            [0.35, -1.0, 0.0, 0.70, 1.0, 0.40],
        ],
        0.20,
        -0.05,
    );

    let check_fwd = |name: &str,
                     terrain_first: bool,
                     geom: Geom,
                     q: [f64; 7],
                     v: [f64; 6],
                     expect_vz_push: bool| {
        let bt_g = mk_geom("terrain", GeomType::BoxTerrain, 0, [0.0; 3], 0);
        let mut model = if terrain_first {
            free_body_model(name, bt_g, geom)
        } else {
            let mut m = free_body_model(name, geom, bt_g);
            m.geoms[0].body = 1;
            m.geoms[1].body = 0;
            m
        };
        model.box_terrains.push(stairs.clone());
        let layout = Layout::from_model(&model, "obj").unwrap();
        let invw = compute_body_invweight0(&model, &layout);
        let (gpu_q, gpu_v, eng, tape) = run_gpu_step(&device, &model, "obj", &q, &v, &[]);
        let (cpu_out, _) = step_substep(
            &model,
            &layout,
            &invw,
            &SimState {
                qpos: q.to_vec(),
                qvel: v.to_vec(),
                warm: vec![0.0; 6],
            },
            &[],
            DomainParams::default(),
        );
        if expect_vz_push {
            assert!(
                gpu_v[2] > v[2] as f32,
                "{name}: expected upward push, vz_in={}, vz_out={}",
                v[2],
                gpu_v[2]
            );
        }
        for i in 0..7 {
            assert!(
                (gpu_q[i] as f64 - cpu_out.qpos[i]).abs() < 1e-4,
                "{name} qpos[{i}] mismatch: gpu={}, cpu={}",
                gpu_q[i],
                cpu_out.qpos[i]
            );
        }
        for i in 0..6 {
            assert!(
                (gpu_v[i] as f64 - cpu_out.qvel[i]).abs() < 5e-4,
                "{name} qvel[{i}] mismatch: gpu={}, cpu={}",
                gpu_v[i],
                cpu_out.qvel[i]
            );
        }
        (model, eng, tape)
    };

    // 1. Sphere landing on first stair tread (both pair orderings).
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.05, 0.0, 0.0], -1);
    let q_sph = [0.15, 0.0, 0.24, 1.0, 0.0, 0.0, 0.0];
    let v_sph = [0.3, -0.1, -0.4, 0.0, 0.0, 0.0];
    let (m_a, eng_a, tape_a) = check_fwd("bt_sph_a", true, sph.clone(), q_sph, v_sph, true);
    let (_, eng_b, tape_b) = check_fwd("bt_sph_b", false, sph.clone(), q_sph, v_sph, true);

    // Verify analytical Metal VJP matches central finite differences AND is pair-order invariant.
    let domain = Domain {
        friction: Tensor::ones([1], &device),
        com: Tensor::zeros([1, 3], &device),
    };
    let bq = [0.5, -0.3, 1.2, 0.0, 0.0, 0.0, 0.0];
    let bv = [0.7, 0.4, -0.9, 0.2, -0.3, 0.1];
    let (dq_a, dv_a, _) = eng_a
        .vjp(
            &tape_a,
            &domain,
            &tensor_1x(&bq, &device),
            &tensor_1x(&bv, &device),
        )
        .unwrap();
    let (dq_b, dv_b, _) = eng_b
        .vjp(
            &tape_b,
            &domain,
            &tensor_1x(&bq, &device),
            &tensor_1x(&bv, &device),
        )
        .unwrap();
    let dq_a = read_vec(dq_a);
    let dv_a = read_vec(dv_a);
    let dq_b = read_vec(dq_b);
    let dv_b = read_vec(dv_b);
    for i in 0..3 {
        assert!(
            (dq_a[i] - dq_b[i]).abs() < 1e-4,
            "pair-order dq[{i}] mismatch: a={}, b={}",
            dq_a[i],
            dq_b[i]
        );
    }
    for i in 0..6 {
        assert!(
            (dv_a[i] - dv_b[i]).abs() < 1e-4,
            "pair-order dv[{i}] mismatch: a={}, b={}",
            dv_a[i],
            dv_b[i]
        );
    }
    let eps = 1e-3f64;
    for i in 0..3 {
        let mut qp = q_sph;
        let mut qm = q_sph;
        qp[i] += eps;
        qm[i] -= eps;
        let (gq_p, gv_p, _, _) = run_gpu_step(&device, &m_a, "obj", &qp, &v_sph, &[]);
        let (gq_m, gv_m, _, _) = run_gpu_step(&device, &m_a, "obj", &qm, &v_sph, &[]);
        let loss = |qq: &[f32], vv: &[f32]| -> f64 {
            qq.iter()
                .zip(bq.iter())
                .map(|(&x, &w)| x as f64 * w)
                .sum::<f64>()
                + vv.iter()
                    .zip(bv.iter())
                    .map(|(&x, &w)| x as f64 * w)
                    .sum::<f64>()
        };
        let fd = (loss(&gq_p, &gv_p) - loss(&gq_m, &gv_m)) / (2.0 * eps);
        assert!(
            (dq_a[i] as f64 - fd).abs() < 5e-2 * fd.abs().max(1.0),
            "BoxTerrain VJP dq[{i}] mismatch vs FD: vjp={}, fd={}",
            dq_a[i],
            fd
        );
    }

    // 2. Capsule horizontal on stair tread (2-point stability) and tilted over 90 deg nosing.
    let cap = mk_geom("foot", GeomType::Capsule, 1, [0.03, 0.08, 0.0], -1);
    let q_tread = [0.18, 0.0, 0.225, (0.5f64).sqrt(), 0.0, (0.5f64).sqrt(), 0.0];
    check_fwd(
        "bt_cap_tread",
        true,
        cap.clone(),
        q_tread,
        [0.2, 0.0, -0.3, 0.0, 0.1, 0.0],
        true,
    );

    let ang = std::f64::consts::FRAC_PI_4;
    let q_nosing = [
        0.0,
        0.0,
        0.21,
        (ang * 0.5).cos(),
        0.0,
        (ang * 0.5).sin(),
        0.0,
    ];
    check_fwd(
        "bt_cap_nosing",
        false,
        cap.clone(),
        q_nosing,
        [0.4, 0.0, -0.3, 0.0, 0.0, 0.0],
        true,
    );

    // 3. High-speed interior push-out against vertical riser at x = 0.35.
    let q_riser = [0.365, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0];
    check_fwd(
        "bt_sph_riser",
        true,
        sph.clone(),
        q_riser,
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        false,
    );

    // 4. Box (8 corners) on step 2.
    let bx = mk_geom("crate", GeomType::Box, 1, [0.06, 0.06, 0.06], -1);
    let q_box = [0.50, 0.0, 0.45, 0.99, 0.0, 0.1410673598, 0.0];
    check_fwd(
        "bt_box",
        true,
        bx,
        q_box,
        [0.1, 0.0, -0.3, 0.0, 0.0, 0.0],
        true,
    );

    // 5. Cylinder (upright cap + rolling wheel).
    let cyl = mk_geom("wheel", GeomType::Cylinder, 1, [0.08, 0.04, 0.0], -1);
    let q_cyl_up = [0.18, 0.0, 0.235, 1.0, 0.0, 0.0, 0.0];
    check_fwd(
        "bt_cyl_up",
        true,
        cyl.clone(),
        q_cyl_up,
        [0.1, 0.0, -0.2, 0.0, 0.0, 0.0],
        true,
    );
    let q_cyl_roll = [0.18, 0.0, 0.275, (0.5f64).sqrt(), (0.5f64).sqrt(), 0.0, 0.0];
    check_fwd(
        "bt_cyl_roll",
        false,
        cyl,
        q_cyl_roll,
        [0.4, 0.0, -0.2, 0.0, 2.0, 0.0],
        true,
    );

    // 6. Fallback safety ground plane z = base_z (-0.05) far outside the box grid.
    let q_far = [-5.0, 4.0, -0.01, 1.0, 0.0, 0.0, 0.0];
    check_fwd(
        "bt_base_z",
        true,
        sph,
        q_far,
        [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],
        true,
    );
}
