//! Phase 4a CPU reference tests: Ellipsoid, Convex Mesh (Plane-Mesh + GJK/EPA),
//! HField terrain, Elliptic friction cone (+ IFT adjoint vs finite differences),
//! noslip post-processing, and MuJoCo 3.17 numerical parity.

use surprise_layout::Layout;
use surprise_model::{
    Body, ContactPair, Dof, EngineModel, Geom, GeomType, HFieldData, Joint, JointType, MeshData,
    Options,
};
use surprise_sim::{
    DomainParams, SimState, compute_body_invweight0, detect_contacts, eval_elliptic, forward,
    step_substep, step_substep_vjp,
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
        pos: [0.0, 0.0, 0.0],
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
        friction: [0.6, 0.6, 0.005, 0.0001, 0.0001],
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

fn mk_geom(name: &str, kind: GeomType, body: usize, size: [f64; 3], dataid: i32) -> Geom {
    Geom {
        name: name.into(),
        kind,
        body,
        size,
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        rbound: size[0].max(size[1]).max(size[2]),
        friction: [0.6, 0.005, 0.0001],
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

#[test]
fn plane_ellipsoid_and_ellipsoid_sphere_contacts_are_exact() {
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let ell = mk_geom("ell", GeomType::Ellipsoid, 1, [0.3, 0.2, 0.1], -1);
    let model = free_body_model("plane_ell", floor, ell);
    let layout = Layout::from_model(&model, "obj").unwrap();

    // Tilted 45 deg around X: effective z-extent is sqrt((0.2 sin 45)^2 + (0.1 cos 45)^2) = sqrt(0.025).
    let s = (std::f64::consts::FRAC_PI_8).sin();
    let c = (std::f64::consts::FRAC_PI_8).cos();
    let z_ext = (0.5f64 * (0.2 * 0.2 + 0.1 * 0.1)).sqrt();
    let qpos = vec![0.0, 0.0, z_ext - 0.02, c, s, 0.0, 0.0];
    let kin = forward(&model, &layout, &qpos, &[0.0; 6]);
    let cons = detect_contacts(&model, &kin, 1.0);
    assert_eq!(cons.len(), 1);
    assert!(
        (cons[0].dist - (-0.02)).abs() < 1e-10,
        "expected dist -0.02, got {}",
        cons[0].dist
    );
    assert!((cons[0].frame[0][2] - 1.0).abs() < 1e-10);

    // Sphere vs Ellipsoid via GJK/EPA.
    let sph = mk_geom("sph", GeomType::Sphere, 0, [0.1, 0.0, 0.0], -1);
    let ell2 = mk_geom("ell2", GeomType::Ellipsoid, 1, [0.3, 0.2, 0.15], -1);
    let model2 = free_body_model("sph_ell", sph, ell2);
    let layout2 = Layout::from_model(&model2, "obj").unwrap();
    // Place ellipsoid at z = 0.23 -> penetration = (0.1 + 0.15) - 0.23 = 0.02.
    let qpos2 = vec![0.0, 0.0, 0.23, 1.0, 0.0, 0.0, 0.0];
    let kin2 = forward(&model2, &layout2, &qpos2, &[0.0; 6]);
    let cons2 = detect_contacts(&model2, &kin2, 1.0);
    assert_eq!(cons2.len(), 1);
    assert!(
        (cons2[0].dist - (-0.02)).abs() < 1e-3,
        "sphere-ellipsoid dist={}",
        cons2[0].dist
    );
    assert!(cons2[0].frame[0][2] > 0.99);
}

#[test]
fn plane_mesh_and_mesh_mesh_gjk_epa_contacts() {
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let mesh_geom = mk_geom("cube_mesh", GeomType::Mesh, 1, [0.1, 0.1, 0.1], 0);
    let mut model = free_body_model("plane_mesh", floor, mesh_geom);
    // Unit cube of half-extent 0.1.
    let mut verts = Vec::new();
    for sx in [-0.1, 0.1] {
        for sy in [-0.1, 0.1] {
            for sz in [-0.1, 0.1] {
                verts.push([sx, sy, sz]);
            }
        }
    }
    model.meshes.push(MeshData {
        name: "cube".into(),
        vert: verts.clone(),
        face: Vec::new(),
    });
    let layout = Layout::from_model(&model, "obj").unwrap();
    let qpos = vec![0.0, 0.0, 0.085, 1.0, 0.0, 0.0, 0.0];
    let kin = forward(&model, &layout, &qpos, &[0.0; 6]);
    let cons = detect_contacts(&model, &kin, 1.0);
    assert_eq!(cons.len(), 4, "flat cube should produce 4 corner contacts");
    for c in &cons {
        assert!((c.dist - (-0.015)).abs() < 1e-10);
    }

    // Mesh vs Mesh GJK/EPA.
    let m0 = mk_geom("m0", GeomType::Mesh, 0, [0.1, 0.1, 0.1], 0);
    let m1 = mk_geom("m1", GeomType::Mesh, 1, [0.1, 0.1, 0.1], 0);
    let mut model2 = free_body_model("mesh_mesh", m0, m1);
    model2.meshes.push(MeshData {
        name: "cube".into(),
        vert: verts,
        face: Vec::new(),
    });
    let layout2 = Layout::from_model(&model2, "obj").unwrap();
    let qpos2 = vec![0.0, 0.0, 0.17, 1.0, 0.0, 0.0, 0.0];
    let kin2 = forward(&model2, &layout2, &qpos2, &[0.0; 6]);
    let cons2 = detect_contacts(&model2, &kin2, 1.0);
    assert_eq!(cons2.len(), 1);
    assert!(
        (cons2[0].dist - (-0.03)).abs() < 1e-3,
        "mesh-mesh dist={}",
        cons2[0].dist
    );
    assert!(cons2[0].frame[0][2] > 0.99);
}

#[test]
fn hfield_ramp_terrain_contact_normal_and_depth() {
    // 2x2 heightfield forming a linear slope z(x) = 0.5 * (x + 1) on [-1, 1] x [-1, 1]:
    // dz/dx = 0.5 => normal = (-0.5, 0, 1) / sqrt(1.25).
    let hf_geom = mk_geom("terrain", GeomType::Hfield, 0, [1.0, 1.0, 1.0], 0);
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.1, 0.0, 0.0], -1);
    let mut model = free_body_model("hfield_ball", hf_geom, sph);
    model.hfields.push(HFieldData {
        name: "ramp".into(),
        nrow: 2,
        ncol: 2,
        size: [1.0, 1.0, 1.0, 0.5],
        data: vec![0.0, 1.0, 0.0, 1.0],
    });
    let layout = Layout::from_model(&model, "obj").unwrap();
    // At x = 0, y = 0: surface z = 0.5. Normal z-component = 1/sqrt(1.25) = 0.89442719.
    // Place sphere center at z = 0.5 + 0.08 / n_z => signed normal dist = 0.08 - 0.1 = -0.02.
    let inv_norm = 1.0 / (1.25f64).sqrt();
    let qpos = vec![0.0, 0.0, 0.5 + 0.08 / inv_norm, 1.0, 0.0, 0.0, 0.0];
    let kin = forward(&model, &layout, &qpos, &[0.0; 6]);
    let cons = detect_contacts(&model, &kin, 1.0);
    assert_eq!(cons.len(), 1);
    assert!((cons[0].dist - (-0.02)).abs() < 1e-10);
    assert!((cons[0].frame[0][0] - (-0.5 * inv_norm)).abs() < 1e-10);
    assert!((cons[0].frame[0][2] - inv_norm).abs() < 1e-10);
}

#[test]
fn elliptic_cone_continuity_gradient_and_vjp_match_finite_diff() {
    // 1. Verify eval_elliptic gradient and Hessian against finite differences in all 3 zones.
    let d0 = 40.0;
    let mu = [0.7, 0.5];
    let gamma = 2.0;
    let samples = [
        [0.5, 0.1, -0.1],  // Zone 1: detached
        [-2.0, 0.2, -0.1], // Zone 2: sticking
        [-0.3, 1.4, -0.8], // Zone 3: sliding
    ];
    let eps = 1e-6;
    for r in samples {
        let (_, f, h) = eval_elliptic(r, d0, mu, gamma);
        for k in 0..3 {
            let mut rp = r;
            let mut rm = r;
            rp[k] += eps;
            rm[k] -= eps;
            let (cp, fp, _) = eval_elliptic(rp, d0, mu, gamma);
            let (cm, fm, _) = eval_elliptic(rm, d0, mu, gamma);
            let grad_fd = (cp - cm) / (2.0 * eps);
            assert!(
                (-f[k] - grad_fd).abs() < 1e-6,
                "elliptic grad mismatch at r={r:?}, k={k}: ana={}, fd={grad_fd}",
                -f[k]
            );
            for j in 0..3 {
                let h_fd = -(fp[j] - fm[j]) / (2.0 * eps);
                assert!(
                    (h[j][k] - h_fd).abs() < 1e-5,
                    "elliptic hess mismatch at r={r:?}, ({j},{k}): ana={}, fd={h_fd}",
                    h[j][k]
                );
            }
        }
    }

    // 2. Verify full step_substep + step_substep_vjp with elliptic cone against finite differences!
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.1, 0.0, 0.0], -1);
    let mut model = free_body_model("elliptic_ball", floor, sph);
    model.options.cone = 1;
    let layout = Layout::from_model(&model, "obj").unwrap();
    let invw = compute_body_invweight0(&model, &layout);
    let state = SimState {
        qpos: vec![0.0, 0.0, 0.088, 1.0, 0.0, 0.0, 0.0],
        qvel: vec![1.5, -0.8, -0.4, 0.2, -0.3, 0.1],
        warm: vec![0.0; 6],
    };
    let (next, tape) = step_substep(&model, &layout, &invw, &state, &[], DomainParams::default());
    // Sliding along (+x, -y) should decelerate vx and vy via isotropic elliptic friction.
    assert!(next.qvel[0] < state.qvel[0]);
    assert!(next.qvel[1] > state.qvel[1]);

    let bar_qp = [0.3, -0.5, 0.7, 0.0, 0.0, 0.0, 0.0];
    let bar_qv = [1.1, -0.4, 0.9, 0.2, -0.1, 0.3];
    let grad = step_substep_vjp(
        &model,
        &layout,
        &invw,
        &tape,
        DomainParams::default(),
        &bar_qp,
        &bar_qv,
    );
    let loss_of = |st: &SimState| -> f64 {
        let (ns, _) = step_substep(&model, &layout, &invw, st, &[], DomainParams::default());
        ns.qpos.iter().zip(&bar_qp).map(|(a, b)| a * b).sum::<f64>()
            + ns.qvel.iter().zip(&bar_qv).map(|(a, b)| a * b).sum::<f64>()
    };
    let fd_eps = 1e-6;
    for i in 0..6 {
        let mut sp = state.clone();
        let mut sm = state.clone();
        sp.qvel[i] += fd_eps;
        sm.qvel[i] -= fd_eps;
        let fd = (loss_of(&sp) - loss_of(&sm)) / (2.0 * fd_eps);
        let rel = (grad.dqvel[i] - fd).abs() / fd.abs().max(1e-2);
        assert!(
            rel < 2e-3,
            "elliptic VJP dqvel[{i}] mismatch: ana={}, fd={fd}, rel={rel:.3e}",
            grad.dqvel[i]
        );
    }
}

#[test]
fn noslip_eliminates_tangential_creep_on_inclined_contact() {
    let floor = mk_geom("floor", GeomType::Plane, 0, [5.0, 5.0, 0.1], -1);
    let sph = mk_geom("ball", GeomType::Sphere, 1, [0.1, 0.0, 0.0], -1);
    let mut m_plain = free_body_model("noslip_test", floor.clone(), sph.clone());
    m_plain.options.cone = 1;
    m_plain.options.noslip_iterations = 0;
    let mut m_noslip = free_body_model("noslip_test", floor, sph);
    m_noslip.options.cone = 1;
    m_noslip.options.noslip_iterations = 10;

    let layout = Layout::from_model(&m_plain, "obj").unwrap();
    let invw = compute_body_invweight0(&m_plain, &layout);
    let state = SimState {
        qpos: vec![0.0, 0.0, 0.085, 1.0, 0.0, 0.0, 0.0],
        qvel: vec![0.05, -0.03, -0.2, 0.0, 0.0, 0.0],
        warm: vec![0.0; 6],
    };
    let (next_plain, _) = step_substep(
        &m_plain,
        &layout,
        &invw,
        &state,
        &[],
        DomainParams::default(),
    );
    let (next_ns, _) = step_substep(
        &m_noslip,
        &layout,
        &invw,
        &state,
        &[],
        DomainParams::default(),
    );
    // Noslip removes tangential velocity compliance, reducing slip speed strictly below plain solver.
    let slip_plain = (next_plain.qvel[0].powi(2) + next_plain.qvel[1].powi(2)).sqrt();
    let slip_ns = (next_ns.qvel[0].powi(2) + next_ns.qvel[1].powi(2)).sqrt();
    assert!(
        slip_ns < slip_plain && slip_ns < 0.03,
        "noslip should suppress tangential slip: plain={slip_plain:.6}, noslip={slip_ns:.6}"
    );
}

#[cfg(feature = "mujoco")]
#[test]
fn mujoco_parity_ellipsoid_and_elliptic_cone() {
    use mujoco_rs::prelude::*;
    use surprise_model::{ExportOptions, export_mjcf_str};

    let xml = r#"
<mujoco model="ell_elliptic">
  <option timestep="0.002" integrator="implicitfast" solver="Newton" cone="elliptic" iterations="30" impratio="1"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <body name="obj" pos="0 0 0.14">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="ell" type="ellipsoid" size="0.25 0.2 0.15" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut opts = ExportOptions::default();
    opts.robot = "ell_elliptic".into();
    opts.com_body = "obj".into();
    let model = export_mjcf_str(xml, "inline", &opts).expect("export ellipsoid+elliptic");
    let layout = Layout::from_model(&model, "obj").unwrap();
    let invw = compute_body_invweight0(&model, &layout);

    let mj_model = MjModel::from_xml_string(xml).unwrap();
    let mut mj_data = mj_model.make_data();
    mj_data
        .qpos_mut()
        .copy_from_slice(&[0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0]);
    mj_data
        .qvel_mut()
        .copy_from_slice(&[1.2, -0.6, -0.3, 0.1, -0.2, 0.05]);
    mj_data.step();

    let state = SimState {
        qpos: vec![0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0],
        qvel: vec![1.2, -0.6, -0.3, 0.1, -0.2, 0.05],
        warm: vec![0.0; 6],
    };
    let (next, _) = step_substep(&model, &layout, &invw, &state, &[], DomainParams::default());

    let mut max_v_err = 0.0f64;
    for i in 0..6 {
        let e = (next.qvel[i] - mj_data.qvel()[i]).abs();
        max_v_err = max_v_err.max(e);
    }
    assert!(
        max_v_err < 1e-10,
        "Ellipsoid + elliptic cone (sticking) vs MuJoCo 3.17 qvel mismatch: max_err={max_v_err:.3e}"
    );

    // Also verify Zone 3 (high-speed sliding on elliptic cone boundary) against MuJoCo 3.17!
    let mut mj_data2 = mj_model.make_data();
    mj_data2
        .qpos_mut()
        .copy_from_slice(&[0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0]);
    mj_data2
        .qvel_mut()
        .copy_from_slice(&[8.0, -5.0, -0.3, 0.1, -0.2, 0.05]);
    mj_data2.step();
    let state2 = SimState {
        qpos: vec![0.0, 0.0, 0.135, 1.0, 0.0, 0.0, 0.0],
        qvel: vec![8.0, -5.0, -0.3, 0.1, -0.2, 0.05],
        warm: vec![0.0; 6],
    };
    let (next2, _) = step_substep(
        &model,
        &layout,
        &invw,
        &state2,
        &[],
        DomainParams::default(),
    );
    let max_v_err2 = (0..6)
        .map(|i| (next2.qvel[i] - mj_data2.qvel()[i]).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_v_err2 < 1e-10,
        "Ellipsoid + elliptic cone (sliding) vs MuJoCo 3.17 qvel mismatch: max_err={max_v_err2:.3e}, sim={:?}, mj={:?}",
        next2.qvel,
        mj_data2.qvel()
    );
}
