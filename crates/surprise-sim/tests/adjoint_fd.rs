use surprise_layout::Layout;
use surprise_model::EngineModel;
use surprise_sim::{
    DomainParams, SimState, compute_body_invweight0, step_control, step_control_vjp,
};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn check_directional_vjp(
    model: &EngineModel,
    com_body: &str,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    substeps: usize,
    tol: f64,
) {
    let layout = Layout::from_model(model, com_body).unwrap();
    let body_invw = compute_body_invweight0(model, &layout);
    let domain = DomainParams::default();
    let state = SimState {
        qpos: qpos.to_vec(),
        qvel: qvel.to_vec(),
        warm: vec![0.0; model.nv()],
    };

    let (_out, tapes) = step_control(model, &layout, &body_invw, &state, ctrl, domain, substeps);
    let bar_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.43 + 0.1).sin())
        .collect();
    let bar_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.37 - 0.2).cos())
        .collect();
    let grad = step_control_vjp(model, &layout, &body_invw, &tapes, domain, &bar_q, &bar_v);

    let eval_loss = |q: &[f64], v: &[f64], u: &[f64]| -> f64 {
        let s = SimState {
            qpos: q.to_vec(),
            qvel: v.to_vec(),
            warm: vec![0.0; model.nv()],
        };
        let (o, _) = step_control(model, &layout, &body_invw, &s, u, domain, substeps);
        dot(&o.qpos, &bar_q) + dot(&o.qvel, &bar_v)
    };

    let eps = 1e-6;
    let dir_q: Vec<f64> = (0..model.nq())
        .map(|i| ((i as f64) * 0.71 + 0.3).cos())
        .collect();
    let dir_v: Vec<f64> = (0..model.nv())
        .map(|i| ((i as f64) * 0.59 - 0.5).sin())
        .collect();
    let dir_u: Vec<f64> = (0..model.nu())
        .map(|i| ((i as f64) * 0.83 + 0.2).sin())
        .collect();

    // Directional derivative w.r.t. qpos.
    let qp: Vec<f64> = qpos.iter().zip(&dir_q).map(|(x, d)| x + eps * d).collect();
    let qm: Vec<f64> = qpos.iter().zip(&dir_q).map(|(x, d)| x - eps * d).collect();
    let fd_q = (eval_loss(&qp, qvel, ctrl) - eval_loss(&qm, qvel, ctrl)) / (2.0 * eps);
    let an_q = dot(&grad.dqpos, &dir_q);
    let rel_q = (an_q - fd_q).abs() / fd_q.abs().max(1.0);
    assert!(
        rel_q < tol,
        "{} dqpos directional derivative mismatch: analytic={an_q} fd={fd_q} rel={rel_q}",
        model.robot
    );

    // Directional derivative w.r.t. qvel.
    let vp: Vec<f64> = qvel.iter().zip(&dir_v).map(|(x, d)| x + eps * d).collect();
    let vm: Vec<f64> = qvel.iter().zip(&dir_v).map(|(x, d)| x - eps * d).collect();
    let fd_v = (eval_loss(qpos, &vp, ctrl) - eval_loss(qpos, &vm, ctrl)) / (2.0 * eps);
    let an_v = dot(&grad.dqvel, &dir_v);
    let rel_v = (an_v - fd_v).abs() / fd_v.abs().max(1.0);
    assert!(
        rel_v < tol,
        "{} dqvel directional derivative mismatch: analytic={an_v} fd={fd_v} rel={rel_v}",
        model.robot
    );

    // Directional derivative w.r.t. ctrl.
    let up: Vec<f64> = ctrl.iter().zip(&dir_u).map(|(x, d)| x + eps * d).collect();
    let um: Vec<f64> = ctrl.iter().zip(&dir_u).map(|(x, d)| x - eps * d).collect();
    let fd_u = (eval_loss(qpos, qvel, &up) - eval_loss(qpos, qvel, &um)) / (2.0 * eps);
    let an_u = dot(&grad.dctrl, &dir_u);
    let rel_u = (an_u - fd_u).abs() / fd_u.abs().max(1.0);
    assert!(
        rel_u < tol,
        "{} dctrl directional derivative mismatch: analytic={an_u} fd={fd_u} rel={rel_u}",
        model.robot
    );
}

#[test]
fn g1_adjoint_matches_float64_central_differences_free_and_contact() {
    let mut model: EngineModel = serde_json::from_str(include_str!(
        "../../surprise-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    // Converge Newton tightly so IFT optimality holds to high precision.
    model.options.iterations = 30;
    model.options.ls_iterations = 20;

    let qvel: Vec<f64> = (0..model.nv())
        .map(|i| 0.12 * ((i as f64) * 0.6).sin())
        .collect();
    let ctrl: Vec<f64> = (0..model.nu())
        .map(|i| 0.05 * ((i as f64) * 0.3).cos())
        .collect();

    // 1. Contact-free, 2 substeps.
    let mut qpos_air = model.init_qpos.clone();
    qpos_air[2] = 1.4;
    check_directional_vjp(&model, "torso_link", &qpos_air, &qvel, &ctrl, 2, 1e-4);

    // 2. Active foot-floor contact, 2 substeps.
    let mut qpos_ground = model.init_qpos.clone();
    qpos_ground[2] -= 0.02;
    check_directional_vjp(&model, "torso_link", &qpos_ground, &qvel, &ctrl, 2, 2e-3);
}
