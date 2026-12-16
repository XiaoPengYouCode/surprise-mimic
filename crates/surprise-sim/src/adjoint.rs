//! CPU reference reverse-mode adjoint (VJP) for [`crate::step_substep`] and
//! [`crate::step_control`], using the Implicit Function Theorem (IFT) on the
//! converged primal Newton active set.
//!
//! Used both as a standalone differentiable reference simulator and as the
//! gradient oracle for validating the CubeCL Metal adjoint kernels.

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use surprise_layout::Layout;
use surprise_model::{EngineModel, JointType};

use crate::collision::{Contact, detect_contacts};
use crate::dynamics::{
    actuator_and_passive_forces_full, cholesky_factor, cholesky_solve, dynamics,
    eval_actuator_gain_bias, eval_tendon,
};
use crate::kinematics::{quat, vec3};
use crate::solver::{
    DomainParams, SubstepTape, build_constraint_set, eval_elliptic, eval_friction_dof,
};

/// Reverse-mode gradients for one or more physics steps.
#[derive(Clone, Debug, PartialEq)]
pub struct StepGrad {
    pub dqpos: Vec<f64>,
    pub dqvel: Vec<f64>,
    pub dctrl: Vec<f64>,
}

/// Evaluate the IFT scalar Lagrangian `L(q, v, u)` at fixed `(qacc, qacc_con, lam1, lam2)`
/// and fixed active contact/limit geometry.
#[allow(clippy::too_many_arguments)]
fn ift_residual_scalar(
    model: &EngineModel,
    layout: &Layout,
    body_invw: &[f64],
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    domain: DomainParams,
    qacc: &[f64],
    qacc_con: &[f64],
    lam1: &[f64],
    lam2: &[f64],
    active_contacts_mask: &[bool],
) -> f64 {
    let nv = model.dofs.len();
    let dyn_state = dynamics(model, layout, qpos, qvel);
    let (qfrc_act, qfrc_passive) =
        actuator_and_passive_forces_full(model, Some(layout), Some(&dyn_state), qpos, qvel, ctrl);

    // Stage 2 term: -lam2^T M(q) (qacc - qacc_con).
    let mut val = 0.0;
    for i in 0..nv {
        let mut m_diff = 0.0;
        for j in 0..nv {
            m_diff += dyn_state.mass[i][j] * (qacc[j] - qacc_con[j]);
        }
        val -= lam2[i] * m_diff;
    }

    // Stage 1 smooth term: -lam1^T (M(q) qacc_con + bias(q, v) - qfrc_act - qfrc_passive).
    for i in 0..nv {
        let mut m_ac = 0.0;
        for j in 0..nv {
            m_ac += dyn_state.mass[i][j] * qacc_con[j];
        }
        let g_smooth = m_ac + dyn_state.bias[i] - qfrc_act[i] - qfrc_passive[i];
        val -= lam1[i] * g_smooth;
    }

    // Stage 1 active constraint term: unilateral/bilateral rows + elliptic friction cones.
    let contacts = detect_contacts(model, &dyn_state.kin, domain.friction_scale);
    let cset = build_constraint_set(model, layout, &dyn_state, body_invw, qpos, qvel, &contacts);
    for (idx, row) in cset.rows.iter().enumerate() {
        let active = row.bilateral
            || active_contacts_mask.get(idx).copied().unwrap_or_else(|| {
                let r: f64 = row.j.iter().zip(qacc_con).map(|(a, b)| a * b).sum::<f64>() - row.aref;
                r < 0.0
            });
        if !active {
            continue;
        }
        let r: f64 = row.j.iter().zip(qacc_con).map(|(a, b)| a * b).sum::<f64>() - row.aref;
        let j_lam: f64 = row.j.iter().zip(lam1).map(|(a, b)| a * b).sum();
        val -= row.d_weight * r * j_lam;
    }
    for ec in &cset.elliptic {
        let r = [
            ec.j[0]
                .iter()
                .zip(qacc_con)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                - ec.aref[0],
            ec.j[1]
                .iter()
                .zip(qacc_con)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                - ec.aref[1],
            ec.j[2]
                .iter()
                .zip(qacc_con)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                - ec.aref[2],
        ];
        let (_, f, _) = eval_elliptic(r, ec.d0, ec.mu, ec.impratio);
        let j_lam = [
            ec.j[0].iter().zip(lam1).map(|(a, b)| a * b).sum::<f64>(),
            ec.j[1].iter().zip(lam1).map(|(a, b)| a * b).sum::<f64>(),
            ec.j[2].iter().zip(lam1).map(|(a, b)| a * b).sum::<f64>(),
        ];
        val += f[0] * j_lam[0] + f[1] * j_lam[1] + f[2] * j_lam[2];
    }
    for fr in &cset.friction_dof {
        let (_, f, _) = eval_friction_dof(qacc_con[fr.dof] - fr.aref, fr.d_weight, fr.floss);
        val += f * lam1[fr.dof];
    }

    val
}

/// Exact analytical VJP of `q_out = normalize(q_in * exp(0.5 * dt * w))` (including
/// canonical `w >= 0` sign flip matching `wxyz`).
fn quat_integrate_vjp(
    q_in_raw: [f64; 4],
    w: Vector3<f64>,
    dt: f64,
    bar_q_out: [f64; 4],
) -> ([f64; 4], Vector3<f64>) {
    let q_raw_vec = [q_in_raw[0], q_in_raw[1], q_in_raw[2], q_in_raw[3]];
    let q_norm = (q_raw_vec.iter().map(|x| x * x).sum::<f64>())
        .sqrt()
        .max(1e-15);
    let q_in = Quaternion::new(
        q_raw_vec[0] / q_norm,
        q_raw_vec[1] / q_norm,
        q_raw_vec[2] / q_norm,
        q_raw_vec[3] / q_norm,
    );

    let w_norm = w.norm();
    let angle = w_norm * dt;
    let (dq, ddq_dw): (Quaternion<f64>, [[f64; 3]; 4]) = if angle > 1e-8 {
        let u = w / w_norm;
        let half = 0.5 * angle;
        let c = half.cos();
        let s = half.sin();
        let dq = Quaternion::new(c, u.x * s, u.y * s, u.z * s);
        let d_w = -0.5 * dt * s * u;
        let k1 = s / w_norm;
        let k2 = 0.5 * dt * c - k1;
        let jac_vec = Matrix3::identity() * k1 + (u * u.transpose()) * k2;
        (
            dq,
            [
                [d_w.x, d_w.y, d_w.z],
                [jac_vec[(0, 0)], jac_vec[(0, 1)], jac_vec[(0, 2)]],
                [jac_vec[(1, 0)], jac_vec[(1, 1)], jac_vec[(1, 2)]],
                [jac_vec[(2, 0)], jac_vec[(2, 1)], jac_vec[(2, 2)]],
            ],
        )
    } else {
        let dq = Quaternion::new(1.0, 0.5 * dt * w.x, 0.5 * dt * w.y, 0.5 * dt * w.z);
        let h = 0.5 * dt;
        (
            dq,
            [[0.0, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0], [0.0, 0.0, h]],
        )
    };

    let prod = q_in * dq;
    let p_norm = (prod.w * prod.w + prod.i * prod.i + prod.j * prod.j + prod.k * prod.k)
        .sqrt()
        .max(1e-15);
    let sign = if prod.w < 0.0 { -1.0 } else { 1.0 };
    let b_out = Quaternion::new(
        sign * bar_q_out[0],
        sign * bar_q_out[1],
        sign * bar_q_out[2],
        sign * bar_q_out[3],
    );
    // Project through normalization of `prod`.
    let p_unit = prod / p_norm;
    let dot_p = b_out.w * p_unit.w + b_out.i * p_unit.i + b_out.j * p_unit.j + b_out.k * p_unit.k;
    let b_prod = (b_out - p_unit * dot_p) / p_norm;

    // Product rule for quaternion multiplication `prod = q_in * dq`:
    // d(prod) = dq_in * dq + q_in * ddq
    // Using inner product <b_prod, dq_in * dq> = <b_prod * conj(dq), dq_in>
    // and <b_prod, q_in * ddq> = <conj(q_in) * b_prod, ddq>.
    let dq_conj = Quaternion::new(dq.w, -dq.i, -dq.j, -dq.k);
    let q_in_conj = Quaternion::new(q_in.w, -q_in.i, -q_in.j, -q_in.k);
    let b_q_unit = b_prod * dq_conj;
    let b_dq = q_in_conj * b_prod;

    // Project `b_q_unit` through input normalization `q_in = q_raw / q_norm`.
    let dot_q =
        b_q_unit.w * q_in.w + b_q_unit.i * q_in.i + b_q_unit.j * q_in.j + b_q_unit.k * q_in.k;
    let b_q_raw = [
        (b_q_unit.w - q_in.w * dot_q) / q_norm,
        (b_q_unit.i - q_in.i * dot_q) / q_norm,
        (b_q_unit.j - q_in.j * dot_q) / q_norm,
        (b_q_unit.k - q_in.k * dot_q) / q_norm,
    ];

    let b_dq_arr = [b_dq.w, b_dq.i, b_dq.j, b_dq.k];
    let mut b_w = Vector3::zeros();
    for k in 0..3 {
        let mut s = 0.0;
        for r in 0..4 {
            s += b_dq_arr[r] * ddq_dw[r][k];
        }
        b_w[k] = s;
    }

    (b_q_raw, b_w)
}

/// Exact reverse-mode VJP of a single substep using the recorded [`SubstepTape`].
#[allow(clippy::too_many_arguments)]
pub fn step_substep_vjp(
    model: &EngineModel,
    layout: &Layout,
    body_invw: &[f64],
    tape: &SubstepTape,
    domain: DomainParams,
    bar_qpos_out: &[f64],
    bar_qvel_out: &[f64],
) -> StepGrad {
    let nq = model.nq();
    let nv = model.nv();
    let nu = model.nu();
    let dt = model.options.timestep;

    let mut bar_qpos_in = vec![0.0; nq];
    let mut bar_qvel_out_tot = bar_qvel_out.to_vec();

    // 1. Reverse semi-implicit Euler position integration.
    for joint in &model.joints {
        let qa = joint.qposadr;
        let da = joint.dofadr;
        match joint.kind {
            JointType::Free => {
                for k in 0..3 {
                    bar_qpos_in[qa + k] += bar_qpos_out[qa + k];
                    bar_qvel_out_tot[da + k] += dt * bar_qpos_out[qa + k];
                }
                let q_in = [
                    tape.qpos_in[qa + 3],
                    tape.qpos_in[qa + 4],
                    tape.qpos_in[qa + 5],
                    tape.qpos_in[qa + 6],
                ];
                let w = Vector3::new(
                    tape.qvel_out[da + 3],
                    tape.qvel_out[da + 4],
                    tape.qvel_out[da + 5],
                );
                let b_qo = [
                    bar_qpos_out[qa + 3],
                    bar_qpos_out[qa + 4],
                    bar_qpos_out[qa + 5],
                    bar_qpos_out[qa + 6],
                ];
                let (b_qi, b_w) = quat_integrate_vjp(q_in, w, dt, b_qo);
                for k in 0..4 {
                    bar_qpos_in[qa + 3 + k] += b_qi[k];
                }
                for k in 0..3 {
                    bar_qvel_out_tot[da + 3 + k] += b_w[k];
                }
            }
            JointType::Hinge | JointType::Slide => {
                bar_qpos_in[qa] += bar_qpos_out[qa];
                bar_qvel_out_tot[da] += dt * bar_qpos_out[qa];
            }
            JointType::Ball => {
                let q_in = [
                    tape.qpos_in[qa],
                    tape.qpos_in[qa + 1],
                    tape.qpos_in[qa + 2],
                    tape.qpos_in[qa + 3],
                ];
                let w = Vector3::new(
                    tape.qvel_out[da],
                    tape.qvel_out[da + 1],
                    tape.qvel_out[da + 2],
                );
                let b_qo = [
                    bar_qpos_out[qa],
                    bar_qpos_out[qa + 1],
                    bar_qpos_out[qa + 2],
                    bar_qpos_out[qa + 3],
                ];
                let (b_qi, b_w) = quat_integrate_vjp(q_in, w, dt, b_qo);
                for k in 0..4 {
                    bar_qpos_in[qa + k] += b_qi[k];
                }
                for k in 0..3 {
                    bar_qvel_out_tot[da + k] += b_w[k];
                }
            }
        }
    }

    // 2. Reverse velocity update `qvel_out = qvel_in + dt * qacc`.
    let mut bar_qvel_in = bar_qvel_out_tot.clone();
    let bar_qacc: Vec<f64> = bar_qvel_out_tot.iter().map(|&g| dt * g).collect();

    // 3. Coupled IFT adjoint solves:
    //    Stage 2: M_eff * lam2 = bar_qacc
    //    Stage 1: H * lam1 = M * lam2
    let eff_model_owned;
    let eff_model = if domain.com_offset == [0.0; 3] {
        model
    } else {
        let mut m = model.clone();
        if let Some(body) = m.bodies.get_mut(layout.torso) {
            body.ipos[0] += domain.com_offset[0];
            body.ipos[1] += domain.com_offset[1];
            body.ipos[2] += domain.com_offset[2];
        }
        eff_model_owned = m;
        &eff_model_owned
    };

    let dyn_in = dynamics(eff_model, layout, &tape.qpos_in, &tape.qvel_in);
    let m_eff_chol = cholesky_factor(&tape.m_eff);
    let lam2 = cholesky_solve(&m_eff_chol, &bar_qacc);

    // Recover qacc_con from Stage 2: M qacc_con = M_eff qacc.
    let mut m_eff_qacc = vec![0.0; nv];
    for i in 0..nv {
        let mut s = 0.0;
        for j in 0..nv {
            s += tape.m_eff[i][j] * tape.qacc[j];
        }
        m_eff_qacc[i] = s;
    }
    let qacc_con = cholesky_solve(&dyn_in.chol_l, &m_eff_qacc);

    let mut m_lam2 = vec![0.0; nv];
    for i in 0..nv {
        let mut s = 0.0;
        for j in 0..nv {
            s += dyn_in.mass[i][j] * lam2[j];
        }
        m_lam2[i] = s;
    }
    let lam1 = cholesky_solve(&tape.hessian_chol, &m_lam2);

    // 4. Exact analytical actuator VJP `dctrl`.
    let mut dctrl = vec![0.0; nu];
    let actuation_disabled = (eff_model.options.disableflags & (1 << 10)) != 0;
    let clampctrl_disabled = (eff_model.options.disableflags & (1 << 7)) != 0;
    if !actuation_disabled {
        for (a, act) in eff_model.actuators.iter().enumerate() {
            let raw_u = tape.ctrl.get(a).copied().unwrap_or(0.0);
            let mut u = raw_u;
            if act.ctrllimited && !clampctrl_disabled {
                if raw_u < act.ctrlrange[0] || raw_u > act.ctrlrange[1] {
                    continue; // Saturated ctrlrange -> zero gradient.
                }
                u = raw_u.clamp(act.ctrlrange[0], act.ctrlrange[1]);
            }
            if act.gaintype == 2 {
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                u = u.clamp(0.0, 1.0);
            }
            let gear = act.gear[0];

            if act.trntype == 3 {
                let Some(t_idx) = act.tendon_target else {
                    continue;
                };
                let Some(tendon) = eff_model.tendons.get(t_idx) else {
                    continue;
                };
                let (t_len, t_vel, j_row) = eval_tendon(
                    eff_model,
                    layout,
                    &dyn_in,
                    &tape.qpos_in,
                    &tape.qvel_in,
                    tendon,
                );
                let (gain, bias) = eval_actuator_gain_bias(act, gear * t_len, gear * t_vel);
                let raw_force = gain * u + bias;
                if act.forcelimited
                    && (raw_force < act.forcerange[0] || raw_force > act.forcerange[1])
                {
                    continue;
                }
                let j_lam: f64 = j_row.iter().zip(&lam1).map(|(x, y)| x * y).sum();
                dctrl[a] += gear * gain * j_lam;
                continue;
            }

            let Some(target) = act.target else { continue };
            let Some(joint) = eff_model.joints.get(target) else {
                continue;
            };
            let d = joint.dofadr;
            let q = joint.qposadr;
            let length = gear * tape.qpos_in[q];
            let velocity = gear * tape.qvel_in[d];
            let (gain, bias) = eval_actuator_gain_bias(act, length, velocity);
            let raw_force = gain * u + bias;
            if act.forcelimited && (raw_force < act.forcerange[0] || raw_force > act.forcerange[1])
            {
                continue;
            }
            let raw_tau = gear * raw_force;
            if joint.actfrclimited
                && (raw_tau < joint.actfrcrange[0] || raw_tau > joint.actfrcrange[1])
            {
                continue;
            }
            dctrl[a] += gear * gain * lam1[d];
        }
    }

    // 5. Compute active constraint mask at `(qpos_in, qvel_in)` and differentiate
    //    the fixed-set IFT scalar residual w.r.t. `(qpos_in, qvel_in)` (no Newton or Cholesky).
    let cset_base = build_constraint_set(
        eff_model,
        layout,
        &dyn_in,
        body_invw,
        &tape.qpos_in,
        &tape.qvel_in,
        &tape.contacts,
    );
    let active_mask: Vec<bool> = cset_base
        .rows
        .iter()
        .map(|row| {
            row.bilateral
                || (row.j.iter().zip(&qacc_con).map(|(a, b)| a * b).sum::<f64>() - row.aref) < 0.0
        })
        .collect();

    let eps = 1e-6;
    let mut qp_work = tape.qpos_in.clone();
    for i in 0..nq {
        let orig = qp_work[i];
        qp_work[i] = orig + eps;
        let lp = ift_residual_scalar(
            eff_model,
            layout,
            body_invw,
            &qp_work,
            &tape.qvel_in,
            &tape.ctrl,
            domain,
            &tape.qacc,
            &qacc_con,
            &lam1,
            &lam2,
            &active_mask,
        );
        qp_work[i] = orig - eps;
        let lm = ift_residual_scalar(
            eff_model,
            layout,
            body_invw,
            &qp_work,
            &tape.qvel_in,
            &tape.ctrl,
            domain,
            &tape.qacc,
            &qacc_con,
            &lam1,
            &lam2,
            &active_mask,
        );
        qp_work[i] = orig;
        bar_qpos_in[i] += (lp - lm) / (2.0 * eps);
    }

    let mut qv_work = tape.qvel_in.clone();
    for i in 0..nv {
        let orig = qv_work[i];
        qv_work[i] = orig + eps;
        let lp = ift_residual_scalar(
            eff_model,
            layout,
            body_invw,
            &tape.qpos_in,
            &qv_work,
            &tape.ctrl,
            domain,
            &tape.qacc,
            &qacc_con,
            &lam1,
            &lam2,
            &active_mask,
        );
        qv_work[i] = orig - eps;
        let lm = ift_residual_scalar(
            eff_model,
            layout,
            body_invw,
            &tape.qpos_in,
            &qv_work,
            &tape.ctrl,
            domain,
            &tape.qacc,
            &qacc_con,
            &lam1,
            &lam2,
            &active_mask,
        );
        qv_work[i] = orig;
        bar_qvel_in[i] += (lp - lm) / (2.0 * eps);
    }

    let _ = (quat, vec3, Contact::clone, UnitQuaternion::<f64>::identity);

    StepGrad {
        dqpos: bar_qpos_in,
        dqvel: bar_qvel_in,
        dctrl,
    }
}

/// Reverse-mode VJP through a multi-substep control step (replaying substep tapes in reverse).
pub fn step_control_vjp(
    model: &EngineModel,
    layout: &Layout,
    body_invw: &[f64],
    tapes: &[SubstepTape],
    domain: DomainParams,
    bar_qpos_out: &[f64],
    bar_qvel_out: &[f64],
) -> StepGrad {
    let mut bar_q = bar_qpos_out.to_vec();
    let mut bar_v = bar_qvel_out.to_vec();
    let mut bar_u = vec![0.0; model.nu()];

    for tape in tapes.iter().rev() {
        let g = step_substep_vjp(model, layout, body_invw, tape, domain, &bar_q, &bar_v);
        bar_q = g.dqpos;
        bar_v = g.dqvel;
        for (acc, &du) in bar_u.iter_mut().zip(&g.dctrl) {
            *acc += du;
        }
    }

    StepGrad {
        dqpos: bar_q,
        dqvel: bar_v,
        dctrl: bar_u,
    }
}
