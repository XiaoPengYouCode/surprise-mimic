//! Apple Metal GPU end-to-end forward (direct MuJoCo parity) & VJP (directional FD)
//! tests for all Phase 4a/4b `forest_engine` features:
//! - Ellipsoid collision (`Plane-Ellipsoid`)
//! - Convex Mesh collision (`Plane-Mesh`, `Mesh-Mesh` MPR)
//! - HField terrain collision (`HField-Sphere`)
//! - BoxTerrain (`Sphere`, `Capsule`, `Box`, `Cylinder` on stairs + base plane)
//! - Elliptic friction cone (`options.cone == 1`, sticking + sliding)
//! - Noslip post-processing (`options.noslip_iterations > 0`)
//! - Ball joint (`JointType::Ball` forward + quaternion VJP)
//! - Equality constraints (`Joint` polynomial)
//! - Tendons (`Fixed` + `Spatial`) and Hill-type `Muscle` actuators (+ VJP)
//! - Non-zero `joint.pos` anchor offsets and dry `frictionloss` (+ VJP)

#![cfg(target_os = "macos")]

mod common;

use burn::tensor::Tensor;
use common::{gpu_step_directional_fd, read_vec, run_gpu_step, tensor_1x};
use surprise_engine::{Domain, ForestEngine};
use surprise_model::{
    Actuator, Body, BoxTerrainData, ContactPair, Dof, EngineModel, Equality, EqualityType, Geom,
    GeomType, HFieldData, Joint, JointType, MeshData, Options, Tendon, TendonType,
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

#[allow(unused_variables)]
fn assert_matches_mujoco(
    label: &str,
    model: &EngineModel,
    com_body: &str,
    q0: &[f64],
    v0: &[f64],
    u0: &[f64],
    gpu_q: &[f32],
    gpu_v: &[f32],
    tol_q: f64,
    tol_v: f64,
) {
    assert!(
        gpu_q.iter().all(|x| x.is_finite()),
        "{label}: non-finite qpos"
    );
    assert!(
        gpu_v.iter().all(|x| x.is_finite()),
        "{label}: non-finite qvel"
    );

    #[cfg(feature = "mujoco")]
    {
        let mj = common::mujoco_ref::step(model, com_body, q0, v0, u0, 1, 1.0, [0.0; 3]);
        for i in 0..q0.len() {
            assert!(
                (f64::from(gpu_q[i]) - mj.qpos[i]).abs() < tol_q,
                "{label} qpos[{i}] GPU vs MuJoCo mismatch: gpu={}, mj={}",
                gpu_q[i],
                mj.qpos[i]
            );
        }
        for i in 0..v0.len() {
            assert!(
                (f64::from(gpu_v[i]) - mj.qvel[i]).abs() < tol_v,
                "{label} qvel[{i}] GPU vs MuJoCo mismatch: gpu={}, mj={}",
                gpu_v[i],
                mj.qvel[i]
            );
        }
    }
}

#[test]
fn metal_ellipsoid_elliptic_cone_and_noslip_match_mujoco() {
    let device = ForestEngine::default_device().expect("Metal device");
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let ell = mk_geom("ell", GeomType::Ellipsoid, 1, [0.25, 0.2, 0.15], -1);
    let mut model = free_body_model("ell_elliptic", floor, ell);
    model.options.cone = 1;

    // 1. Sticking elliptic cone + Plane-Ellipsoid on Metal GPU vs MuJoCo.
    let q0 = [0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0];
    let v0_stick = [1.2, -0.6, -0.3, 0.1, -0.2, 0.05];
    let (gp_qp, gp_qv, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_stick, &[]);
    assert!(gp_qv[2] > v0_stick[2] as f32);
    assert_matches_mujoco(
        "elliptic_stick",
        &model,
        "obj",
        &q0,
        &v0_stick,
        &[],
        &gp_qp,
        &gp_qv,
        1e-4,
        5e-3,
    );

    // 2. High-speed sliding elliptic cone on Metal GPU vs MuJoCo.
    let v0_slide = [8.0, -5.0, -0.3, 0.1, -0.2, 0.05];
    let (gp_qp2, gp_qv2, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_slide, &[]);
    assert!(gp_qv2[2] > v0_slide[2] as f32);
    assert_matches_mujoco(
        "elliptic_slide",
        &model,
        "obj",
        &q0,
        &v0_slide,
        &[],
        &gp_qp2,
        &gp_qv2,
        1e-4,
        1e-2,
    );

    // 3. Noslip post-processing on Metal GPU vs MuJoCo.
    model.options.noslip_iterations = 10;
    let v0_creep = [0.05, -0.03, -0.2, 0.0, 0.0, 0.0];
    let (gp_qp3, gp_ns, _, _) = run_gpu_step(&device, &model, "obj", &q0, &v0_creep, &[]);
    assert_matches_mujoco(
        "elliptic_noslip",
        &model,
        "obj",
        &q0,
        &v0_creep,
        &[],
        &gp_qp3,
        &gp_ns,
        1e-4,
        5e-3,
    );
}

#[test]
fn metal_plane_mesh_mesh_mpr_and_hfield_match_mujoco() {
    let device = ForestEngine::default_device().expect("Metal device");

    // 1. Plane-Mesh (4-corner cube contact) on Metal GPU vs MuJoCo.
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
    let q_mesh = [0.0, 0.0, 0.085, 1.0, 0.0, 0.0, 0.0];
    let v_mesh = [0.5, -0.3, -0.4, 0.1, 0.0, 0.0];
    let (gp_qp, gp_qv, _, _) = run_gpu_step(&device, &m_mesh, "obj", &q_mesh, &v_mesh, &[]);
    assert!(gp_qv[2] > v_mesh[2] as f32);
    assert_matches_mujoco(
        "plane_mesh",
        &m_mesh,
        "obj",
        &q_mesh,
        &v_mesh,
        &[],
        &gp_qp,
        &gp_qv,
        5e-4,
        5e-3,
    );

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

    // 3. HField ramp terrain + Sphere on Metal GPU vs MuJoCo.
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
    let inv_norm = 1.0 / (1.25f64).sqrt();
    let q_hf = [0.0, 0.0, 0.5 + 0.08 / inv_norm, 1.0, 0.0, 0.0, 0.0];
    let v_hf = [0.3, 0.0, -0.2, 0.0, 0.0, 0.0];
    let (gp_qp_hf, gp_hf, _, _) = run_gpu_step(&device, &m_hf, "obj", &q_hf, &v_hf, &[]);
    assert!(gp_hf[2] > v_hf[2] as f32);
    assert_matches_mujoco(
        "hfield_sphere",
        &m_hf,
        "obj",
        &q_hf,
        &v_hf,
        &[],
        &gp_qp_hf,
        &gp_hf,
        5e-4,
        5e-3,
    );
}

#[test]
fn metal_ball_joint_equality_tendon_and_muscle_match_mujoco_and_fd() {
    let device = ForestEngine::default_device().expect("Metal device");

    // 1. Ball joint pendulum forward (vs MuJoCo) + quaternion VJP (vs GPU FD).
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
    let half = 0.25f64;
    let q_b = [half.cos(), 0.0, half.sin(), 0.0];
    let v_b = [0.4, -0.3, 0.2];
    let (gp_qp, gp_qv, eng_b, tape_b) = run_gpu_step(&device, &m_ball, "pend", &q_b, &v_b, &[]);
    assert_matches_mujoco(
        "ball_pend",
        &m_ball,
        "pend",
        &q_b,
        &v_b,
        &[],
        &gp_qp,
        &gp_qv,
        1e-4,
        1e-3,
    );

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
    let eps = 5e-4;
    for i in 0..3 {
        let mut dir_v = vec![0.0; 3];
        dir_v[i] = 1.0;
        let fd = gpu_step_directional_fd(
            &device,
            &eng_b,
            &q_b,
            &v_b,
            &[],
            1.0,
            [0.0; 3],
            &bar_qp,
            &bar_qv,
            None,
            Some(&dir_v),
            None,
            eps,
        );
        assert!(
            (f64::from(g_qv[i]) - fd).abs() < 5e-3 * fd.abs().max(1.0),
            "Metal Ball VJP dqvel[{i}] mismatch vs FD: gpu={}, fd={fd}",
            g_qv[i]
        );
    }
    for i in 0..4 {
        let mut dir_q = vec![0.0; 4];
        dir_q[i] = 1.0;
        let fd = gpu_step_directional_fd(
            &device,
            &eng_b,
            &q_b,
            &v_b,
            &[],
            1.0,
            [0.0; 3],
            &bar_qp,
            &bar_qv,
            Some(&dir_q),
            None,
            None,
            eps,
        );
        assert!(
            (f64::from(g_qp[i]) - fd).abs() < 5e-3 * fd.abs().max(1.0),
            "Metal Ball VJP dqpos[{i}] mismatch vs FD: gpu={}, fd={fd}",
            g_qp[i]
        );
    }

    // 2. Joint Equality + Fixed Tendon + Spatial Tendon + Hill Muscle forward (vs MuJoCo) & dctrl VJP (vs FD).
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
        dofs: {
            // Exact hinge invweight0 = 1 / (I_yy + m * ipos_x^2 + armature) = 1 / 0.07.
            let invw = 1.0 / (0.02 + 1.0 * 0.2 * 0.2 + 0.01);
            let mut d0 = dof_stub(1, 0, usize::MAX);
            d0.invweight0 = [invw, invw];
            let mut d1 = dof_stub(2, 1, usize::MAX);
            d1.invweight0 = [invw, invw];
            vec![d0, d1]
        },
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: vec![muscle],
        // Use explicit Euler (integrator=0, eulerdamp disabled) so MuJoCo matches
        // ForestEngine without implicit tendon/muscle velocity linearization.
        options: {
            let mut o = base_options();
            o.integrator = 0;
            o.disableflags = 1 << 16;
            o
        },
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
    let q_c = [0.5, 0.2];
    let v_c = [0.3, -0.4];
    let u_c = [0.6];
    let (gp_qpc, gp_qvc, eng_c, tape_c) = run_gpu_step(&device, &m_combo, "b1", &q_c, &v_c, &u_c);
    assert_matches_mujoco(
        "eq_tendon_muscle",
        &m_combo,
        "b1",
        &q_c,
        &v_c,
        &u_c,
        &gp_qpc,
        &gp_qvc,
        5e-4,
        5e-3,
    );

    let bar_qc = [0.2, -0.3];
    let bar_vc = [1.0, -0.5];
    let (_, _, g_u) = eng_c
        .vjp(
            &tape_c,
            &domain,
            &tensor_1x(&bar_qc, &device),
            &tensor_1x(&bar_vc, &device),
        )
        .unwrap();
    let g_u = read_vec(g_u);
    let fd_u = gpu_step_directional_fd(
        &device,
        &eng_c,
        &q_c,
        &v_c,
        &u_c,
        1.0,
        [0.0; 3],
        &bar_qc,
        &bar_vc,
        None,
        None,
        Some(&[1.0]),
        eps,
    );
    assert!(
        (f64::from(g_u[0]) - fd_u).abs() / fd_u.abs().max(1e-3) < 5e-3,
        "Metal Eq+Tendon+Muscle VJP dctrl mismatch vs FD: gpu={}, fd={fd_u}",
        g_u[0]
    );
}

#[test]
fn metal_nonzero_jpos_and_frictionloss_match_mujoco_and_fd() {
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
    // One joint fast (sliding frictionloss), one joint near-zero (sticking frictionloss).
    let q0 = [0.4, -0.7];
    let v0 = [2.5, 0.001];
    let u0 = [0.8];
    let (gpu_q, gpu_v, eng, tape) = run_gpu_step(&device, &model, "thigh", &q0, &v0, &u0);
    assert_matches_mujoco(
        "jpos_floss",
        &model,
        "thigh",
        &q0,
        &v0,
        &u0,
        &gpu_q,
        &gpu_v,
        5e-4,
        5e-3,
    );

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
    let eps = 5e-4;
    for i in 0..2 {
        let mut dir_q = vec![0.0; 2];
        dir_q[i] = 1.0;
        let fd_q = gpu_step_directional_fd(
            &device,
            &eng,
            &q0,
            &v0,
            &u0,
            1.0,
            [0.0; 3],
            &bq,
            &bv,
            Some(&dir_q),
            None,
            None,
            eps,
        );
        assert!(
            (f64::from(gdq[i]) - fd_q).abs() < 2e-2 * fd_q.abs().max(1.0),
            "jpos+floss dqpos[{i}] mismatch vs FD: gpu={}, fd={fd_q}",
            gdq[i]
        );

        let mut dir_v = vec![0.0; 2];
        dir_v[i] = 1.0;
        let fd_v = gpu_step_directional_fd(
            &device,
            &eng,
            &q0,
            &v0,
            &u0,
            1.0,
            [0.0; 3],
            &bq,
            &bv,
            None,
            Some(&dir_v),
            None,
            eps,
        );
        assert!(
            (f64::from(gdv[i]) - fd_v).abs() < 2e-2 * fd_v.abs().max(1.0),
            "jpos+floss dqvel[{i}] mismatch vs FD: gpu={}, fd={fd_v}",
            gdv[i]
        );
    }
    let fd_u = gpu_step_directional_fd(
        &device,
        &eng,
        &q0,
        &v0,
        &u0,
        1.0,
        [0.0; 3],
        &bq,
        &bv,
        None,
        None,
        Some(&[1.0]),
        eps,
    );
    assert!(
        (f64::from(gdu[0]) - fd_u).abs() < 2e-2 * fd_u.abs().max(1.0),
        "jpos+floss dctrl[0] mismatch vs FD: gpu={}, fd={fd_u}",
        gdu[0]
    );
}

#[test]
fn metal_box_terrain_matches_mujoco_and_fd() {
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
                     expect_vz_push: bool,
                     compare_mujoco: bool| {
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
        let (gpu_q, gpu_v, eng, tape) = run_gpu_step(&device, &model, "obj", &q, &v, &[]);
        if expect_vz_push {
            assert!(
                gpu_v[2] > v[2] as f32,
                "{name}: expected upward push, vz_in={}, vz_out={}",
                v[2],
                gpu_v[2]
            );
        }
        if compare_mujoco {
            assert_matches_mujoco(name, &model, "obj", &q, &v, &[], &gpu_q, &gpu_v, 5e-4, 2e-2);
        }
        (model, eng, tape)
    };

    // 1. Sphere landing on first stair tread (both pair orderings).
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.05, 0.0, 0.0], -1);
    let q_sph = [0.15, 0.0, 0.24, 1.0, 0.0, 0.0, 0.0];
    let v_sph = [0.3, -0.1, -0.4, 0.0, 0.0, 0.0];
    let (m_a, eng_a, tape_a) = check_fwd("bt_sph_a", true, sph.clone(), q_sph, v_sph, true, true);
    let (_, eng_b, tape_b) = check_fwd("bt_sph_b", false, sph.clone(), q_sph, v_sph, true, true);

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
                .map(|(&x, &w)| f64::from(x) * w)
                .sum::<f64>()
                + vv.iter()
                    .zip(bv.iter())
                    .map(|(&x, &w)| f64::from(x) * w)
                    .sum::<f64>()
        };
        let fd = (loss(&gq_p, &gv_p) - loss(&gq_m, &gv_m)) / (2.0 * eps);
        assert!(
            (f64::from(dq_a[i]) - fd).abs() < 5e-2 * fd.abs().max(1.0),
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
        cap,
        q_nosing,
        [0.4, 0.0, -0.3, 0.0, 0.0, 0.0],
        true,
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
        true,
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
        true,
    );
}
