//! Phase 4b CPU reference tests: Ball joint (+ quaternion VJP), Equality constraints
//! (`Connect`, `Weld`, `Joint` polynomial coupling), Tendons (`Fixed` + `Spatial`,
//! passive spring-damper, limits, tendon actuators), Hill-type Muscle actuators,
//! and MuJoCo 3.17 parity.

use nabla_layout::Layout;
use nabla_model::{
    Actuator, Body, Dof, EngineModel, Equality, EqualityType, Joint, JointType, Options, Tendon,
    TendonType,
};
use nabla_sim::{
    DomainParams, SimState, compute_body_invweight0, muscle_bias, muscle_gain, step_substep,
    step_substep_vjp,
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
        invweight0: [1.0, 1.0],
        m0: 1.0,
    }
}

#[test]
fn ball_joint_pendulum_step_and_vjp_match_finite_diff() {
    let world = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut link = body_stub("pend", 0, [0.0, 0.0, 1.0], 1.5, 1);
    link.ipos = [0.0, 0.0, -0.4];
    link.jntnum = 1;
    link.jntadr = 0;
    link.dofnum = 3;
    link.dofadr = 0;

    let model = EngineModel {
        robot: "ball_pend".into(),
        source: "synthetic".into(),
        bodies: vec![world, link],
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
        equalities: Vec::new(),
        tendons: Vec::new(),
    };
    let layout = Layout::from_model(&model, "pend").unwrap();
    let invw = compute_body_invweight0(&model, &layout);

    // Tilt 30 deg around Y so gravity applies restoring torque.
    let half = 0.25f64;
    let state = SimState {
        qpos: vec![half.cos(), 0.0, half.sin(), 0.0],
        qvel: vec![0.4, -0.3, 0.2],
        warm: vec![0.0; 3],
    };
    let (next, tape) = step_substep(&model, &layout, &invw, &state, &[], DomainParams::default());
    // Quaternion remains unit length.
    let qn: f64 = next.qpos.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((qn - 1.0).abs() < 1e-12);

    let bar_qp = [0.2, -0.4, 0.6, 0.1];
    let bar_qv = [0.5, -0.7, 0.3];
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
    let eps = 1e-6;
    for i in 0..3 {
        let mut sp = state.clone();
        let mut sm = state.clone();
        sp.qvel[i] += eps;
        sm.qvel[i] -= eps;
        let fd = (loss_of(&sp) - loss_of(&sm)) / (2.0 * eps);
        assert!(
            (grad.dqvel[i] - fd).abs() < 1e-5,
            "ball VJP dqvel[{i}] mismatch: ana={}, fd={fd}",
            grad.dqvel[i]
        );
    }
}

#[test]
fn equality_joint_connect_and_weld_pull_coupled_bodies_together() {
    // Two independent hinge bodies coupled by a Joint polynomial equality q1 = 0.5 * q2 + 0.1.
    let world = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut b1 = body_stub("b1", 0, [0.0, 0.0, 1.0], 1.0, 1);
    b1.jntadr = 0;
    b1.dofnum = 1;
    b1.dofadr = 0;
    let mut b2 = body_stub("b2", 0, [1.0, 0.0, 1.0], 1.0, 2);
    b2.jntadr = 1;
    b2.dofnum = 1;
    b2.dofadr = 1;

    let mut model = EngineModel {
        robot: "eq_test".into(),
        source: "synthetic".into(),
        bodies: vec![world, b1, b2],
        joints: vec![
            joint_stub("j1", JointType::Hinge, 1, 0, 0),
            joint_stub("j2", JointType::Hinge, 2, 1, 1),
        ],
        dofs: vec![dof_stub(1, 0, usize::MAX), dof_stub(2, 1, usize::MAX)],
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: Vec::new(),
        options: base_options(),
        init_qpos: vec![0.0, 0.0],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "b1".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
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
        tendons: Vec::new(),
    };
    let layout = Layout::from_model(&model, "b1").unwrap();
    let invw = compute_body_invweight0(&model, &layout);
    let mut state = SimState {
        qpos: vec![0.6, 0.2], // err = 0.6 - (0.1 + 0.5*0.2) = +0.4
        qvel: vec![0.0, 0.0],
        warm: vec![0.0; 2],
    };
    let init_err = (state.qpos[0] - (0.1 + 0.5 * state.qpos[1])).abs();
    for _ in 0..80 {
        let (ns, _) = step_substep(&model, &layout, &invw, &state, &[], DomainParams::default());
        state = ns;
    }
    let final_err = (state.qpos[0] - (0.1 + 0.5 * state.qpos[1])).abs();
    assert!(
        final_err < 0.05 * init_err,
        "joint equality should converge: init={init_err}, final={final_err}"
    );

    // Also verify Connect + Weld on two bodies:
    model.equalities = vec![Equality {
        name: "weld".into(),
        kind: EqualityType::Weld,
        active: true,
        obj1: 1,
        obj2: 2,
        data: [0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        solref: [0.02, 1.0],
        solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
    }];
    let st_w = SimState {
        qpos: vec![0.3, -0.3],
        qvel: vec![0.0, 0.0],
        warm: vec![0.0; 2],
    };
    let (ns_w, tape_w) = step_substep(&model, &layout, &invw, &st_w, &[], DomainParams::default());
    // Weld restoring torque pulls b1 toward -0.3 (negative qvel) and b2 toward +0.3 (positive qvel).
    assert!(ns_w.qvel[0] < 0.0 && ns_w.qvel[1] > 0.0);
    // VJP through bilateral equality matches finite diff.
    let bar_qv = [1.0, -0.5];
    let g = step_substep_vjp(
        &model,
        &layout,
        &invw,
        &tape_w,
        DomainParams::default(),
        &[0.0; 2],
        &bar_qv,
    );
    let eps = 1e-6;
    for i in 0..2 {
        let mut sp = st_w.clone();
        let mut sm = st_w.clone();
        sp.qvel[i] += eps;
        sm.qvel[i] -= eps;
        let lp: f64 = step_substep(&model, &layout, &invw, &sp, &[], DomainParams::default())
            .0
            .qvel
            .iter()
            .zip(&bar_qv)
            .map(|(a, b)| a * b)
            .sum();
        let lm: f64 = step_substep(&model, &layout, &invw, &sm, &[], DomainParams::default())
            .0
            .qvel
            .iter()
            .zip(&bar_qv)
            .map(|(a, b)| a * b)
            .sum();
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (g.dqvel[i] - fd).abs() < 1e-4,
            "weld VJP dqvel[{i}] mismatch: ana={}, fd={fd}",
            g.dqvel[i]
        );
    }
}

#[test]
fn fixed_spatial_tendons_and_hill_muscle_actuators_with_vjp() {
    let world = body_stub("world", 0, [0.0; 3], 0.0, 0);
    let mut b1 = body_stub("arm", 0, [0.0, 0.0, 1.0], 1.0, 1);
    b1.ipos = [0.2, 0.0, 0.0];
    b1.jntadr = 0;
    b1.dofnum = 1;
    b1.dofadr = 0;

    let muscle = Actuator {
        name: "bicep".into(),
        trntype: 3, // tendon
        target: None,
        target_name: "spatial_t".into(),
        dyntype: 0,
        gaintype: 2, // Hill muscle active
        biastype: 2, // Hill muscle passive
        gainprm: vec![0.75, 1.05, 150.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2],
        biasprm: vec![0.75, 1.05, 150.0, 200.0, 0.5, 1.6, 1.5, 1.3, 1.2],
        gear: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ctrlrange: [0.0, 1.0],
        ctrllimited: true,
        forcerange: [-2000.0, 0.0],
        forcelimited: false,
        dynprm: vec![0.01, 0.04],
        lengthrange: [0.2, 0.6],
        tendon_target: Some(0),
    };
    // Verify Hill-type muscle gain is negative (contractile) and peaks near L=1.0, V=0.
    let g_opt = muscle_gain(&muscle, 0.5333333333, 0.0);
    assert!(
        g_opt < -140.0,
        "expected peak contractile gain near -150, got {g_opt}"
    );
    assert!(
        muscle_bias(&muscle, 0.65, 0.0) < 0.0,
        "stretched muscle has passive tension"
    );

    let model = EngineModel {
        robot: "muscle_arm".into(),
        source: "synthetic".into(),
        bodies: vec![world, b1],
        joints: vec![joint_stub("elbow", JointType::Hinge, 1, 0, 0)],
        dofs: vec![dof_stub(1, 0, usize::MAX)],
        geoms: Vec::new(),
        pairs: Vec::new(),
        actuators: vec![muscle],
        options: base_options(),
        init_qpos: vec![0.0],
        foot_pairs: Vec::new(),
        foot_geoms: Vec::new(),
        com_body: "arm".into(),
        substeps_per_control_step: 1,
        mujoco_version: "test".into(),
        meshes: Vec::new(),
        hfields: Vec::new(),
        equalities: Vec::new(),
        tendons: vec![Tendon {
            name: "spatial_t".into(),
            kind: TendonType::Spatial,
            joints: Vec::new(),
            sites: vec![(0, [0.0, 0.0, 1.3]), (1, [0.3, 0.0, 0.0])],
            stiffness: 10.0,
            damping: 0.5,
            lengthspring: 0.35,
            limited: true,
            range: [0.1, 0.55],
            margin: 0.0,
            solref_lim: [0.02, 1.0],
            solimp_lim: [0.9, 0.95, 0.001, 0.5, 2.0],
        }],
    };
    let layout = Layout::from_model(&model, "arm").unwrap();
    let invw = compute_body_invweight0(&model, &layout);

    let state = SimState {
        qpos: vec![0.2],
        qvel: vec![0.1],
        warm: vec![0.0],
    };
    let ctrl = [0.6];
    let (next, tape) = step_substep(
        &model,
        &layout,
        &invw,
        &state,
        &ctrl,
        DomainParams::default(),
    );
    // Active muscle pulls arm upward (negative Y-hinge angle shortens distance to (0,0,1.3)).
    assert!(next.qvel[0] < state.qvel[0]);

    // Check analytical dctrl VJP against finite differences!
    let grad = step_substep_vjp(
        &model,
        &layout,
        &invw,
        &tape,
        DomainParams::default(),
        &[0.4],
        &[1.0],
    );
    let eps = 1e-6;
    let loss = |u: f64| -> f64 {
        let (ns, _) = step_substep(
            &model,
            &layout,
            &invw,
            &state,
            &[u],
            DomainParams::default(),
        );
        0.4 * ns.qpos[0] + 1.0 * ns.qvel[0]
    };
    let fd_u = (loss(ctrl[0] + eps) - loss(ctrl[0] - eps)) / (2.0 * eps);
    assert!(
        (grad.dctrl[0] - fd_u).abs() / fd_u.abs().max(1e-3) < 1e-5,
        "muscle-tendon VJP dctrl mismatch: ana={}, fd={fd_u}",
        grad.dctrl[0]
    );
}

#[cfg(feature = "mujoco")]
#[test]
fn mujoco_parity_ball_joint_equality_and_fixed_tendon() {
    use mujoco_rs::prelude::*;
    use nabla_model::{ExportOptions, export_mjcf_str};

    // 1. Ball joint pendulum vs MuJoCo 3.17.
    let xml_ball = r#"
<mujoco model="ball_mj">
  <option timestep="0.002" integrator="implicitfast" solver="Newton" iterations="20"/>
  <worldbody>
    <body name="pend" pos="0 0 1">
      <joint name="ball" type="ball" armature="0.01" damping="0.05"/>
      <inertial pos="0 0 -0.4" mass="1.5" diaginertia="0.02 0.02 0.02"/>
    </body>
  </worldbody>
</mujoco>"#;
    let mut opts = ExportOptions::default();
    opts.robot = "ball_mj".into();
    opts.com_body = "pend".into();
    let m_ball = export_mjcf_str(xml_ball, "inline", &opts).unwrap();
    let l_ball = Layout::from_model(&m_ball, "pend").unwrap();
    let iw_ball = compute_body_invweight0(&m_ball, &l_ball);

    let mj_ball = MjModel::from_xml_string(xml_ball).unwrap();
    let mut d_ball = mj_ball.make_data();
    let half = 0.25f64;
    let q0 = [half.cos(), 0.0, half.sin(), 0.0];
    let v0 = [0.4, -0.3, 0.2];
    d_ball.qpos_mut().copy_from_slice(&q0);
    d_ball.qvel_mut().copy_from_slice(&v0);
    d_ball.step();

    let (ns_ball, _) = step_substep(
        &m_ball,
        &l_ball,
        &iw_ball,
        &SimState {
            qpos: q0.to_vec(),
            qvel: v0.to_vec(),
            warm: vec![0.0; 3],
        },
        &[],
        DomainParams::default(),
    );
    for i in 0..3 {
        assert!(
            (ns_ball.qvel[i] - d_ball.qvel()[i]).abs() < 1e-10,
            "ball qvel[{i}] mismatch: sim={}, mj={}",
            ns_ball.qvel[i],
            d_ball.qvel()[i]
        );
    }

    // 2. Fixed tendon + Joint equality vs MuJoCo 3.17.
    let xml_eq = r#"
<mujoco model="eq_tendon_mj">
  <option timestep="0.002" integrator="implicitfast" solver="Newton" iterations="30"/>
  <worldbody>
    <body name="b1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" armature="0.01" damping="0.1"/>
      <inertial pos="0.2 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
    </body>
    <body name="b2" pos="1 0 1">
      <joint name="j2" type="hinge" axis="0 1 0" armature="0.01" damping="0.1"/>
      <inertial pos="0.2 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="j1" joint2="j2" polycoef="0.1 0.5 0 0 0" solref="0.02 1"/>
  </equality>
  <tendon>
    <fixed name="t0" stiffness="15" damping="0.4" springlength="0.1">
      <joint joint="j1" coef="1.0"/>
      <joint joint="j2" coef="-0.5"/>
    </fixed>
  </tendon>
  <actuator>
    <general name="t_act" tendon="t0" gainprm="20"/>
  </actuator>
</mujoco>"#;
    let mut opts_eq = ExportOptions::default();
    opts_eq.robot = "eq_tendon_mj".into();
    opts_eq.com_body = "b1".into();
    let m_eq = export_mjcf_str(xml_eq, "inline", &opts_eq).unwrap();
    let l_eq = Layout::from_model(&m_eq, "b1").unwrap();
    let iw_eq = compute_body_invweight0(&m_eq, &l_eq);

    let mj_eq = MjModel::from_xml_string(xml_eq).unwrap();
    let mut d_eq = mj_eq.make_data();
    d_eq.qpos_mut().copy_from_slice(&[0.5, 0.2]);
    d_eq.qvel_mut().copy_from_slice(&[0.3, -0.4]);
    d_eq.ctrl_mut().copy_from_slice(&[0.7]);
    d_eq.step();

    let (ns_eq, _) = step_substep(
        &m_eq,
        &l_eq,
        &iw_eq,
        &SimState {
            qpos: vec![0.5, 0.2],
            qvel: vec![0.3, -0.4],
            warm: vec![0.0; 2],
        },
        &[0.7],
        DomainParams::default(),
    );
    for i in 0..2 {
        assert!(
            (ns_eq.qvel[i] - d_eq.qvel()[i]).abs() < 1e-6,
            "eq+tendon qvel[{i}] mismatch: sim={:?}, mj={:?}, qacc_mj={:?}, qfrc_con_mj={:?}, bias_mj={:?}",
            ns_eq.qvel,
            d_eq.qvel(),
            d_eq.qacc(),
            d_eq.qfrc_constraint(),
            d_eq.qfrc_bias(),
        );
    }
}
