//! CPU reference forward step: contact & joint-limit constraint assembly,
//! MuJoCo primal Newton solver with piecewise-quadratic line search,
//! semi-implicit Euler integration, and step tape for adjoints.

use nabla_layout::Layout;
use nabla_model::{EngineModel, JointType};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};

use crate::collision::{Contact, detect_contacts};
use crate::dynamics::{
    Dynamics, actuator_and_passive_forces, cholesky_factor, cholesky_solve, dynamics,
};
use crate::kinematics::{quat, vec3, wxyz};

/// Simulation state for a single world.
#[derive(Clone, Debug, PartialEq)]
pub struct SimState {
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub warm: Vec<f64>,
}

/// Optional per-world domain randomization matching `nabla-engine::Domain`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomainParams {
    pub friction_scale: f64,
    pub com_offset: [f64; 3],
}

impl Default for DomainParams {
    fn default() -> Self {
        Self {
            friction_scale: 1.0,
            com_offset: [0.0; 3],
        }
    }
}

/// One unilateral constraint row `J_row · qacc >= aref` with quadratic penalty
/// weight `D = 1 / R` when violated (`J_row · qacc - aref < 0`).
#[derive(Clone, Debug)]
pub struct ConstraintRow {
    pub j: Vec<f64>,
    pub aref: f64,
    pub d_weight: f64,
}

/// Recorded substep data used by the reverse-mode adjoint pass.
#[derive(Clone, Debug)]
pub struct SubstepTape {
    pub qpos_in: Vec<f64>,
    pub qvel_in: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub qacc: Vec<f64>,
    pub qvel_out: Vec<f64>,
    pub qpos_out: Vec<f64>,
    pub active_rows: Vec<ConstraintRow>,
    pub m_eff: Vec<Vec<f64>>,
    pub hessian_chol: Vec<f64>,
    pub contacts: Vec<Contact>,
}

/// Compute MuJoCo's `body_invweight0` (translational diagonal average `trace(J M⁻¹ J^T) / 3`
/// at MuJoCo's `qpos0` reference pose) for every body.
pub fn compute_body_invweight0(model: &EngineModel, layout: &Layout) -> Vec<f64> {
    let nb = model.bodies.len();
    let nv = model.dofs.len();
    let mut invw = vec![0.0; nb];
    if nv == 0 || model.init_qpos.is_empty() {
        return invw;
    }
    let mut qpos0 = vec![0.0; model.nq()];
    for joint in &model.joints {
        if joint.kind == JointType::Free {
            let b = &model.bodies[joint.body];
            qpos0[joint.qposadr..joint.qposadr + 3].copy_from_slice(&b.pos);
            qpos0[joint.qposadr + 3..joint.qposadr + 7].copy_from_slice(&b.quat);
        } else if joint.kind == JointType::Ball {
            qpos0[joint.qposadr] = 1.0;
        }
    }
    let qvel0 = vec![0.0; nv];
    let dyn0 = dynamics(model, layout, &qpos0, &qvel0);
    let dof_parents = layout.dof_parents();

    for b in 1..nb {
        let p = vec3(dyn0.kin.xipos[b]);
        let root = layout.topology.root_of()[b];
        let origin = vec3(dyn0.kin.subtree_com[root]);
        let offset = p - origin;

        // Build 3×nv translational Jacobian at body COM.
        let mut j_rows = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
        let mut cur_body = b;
        while cur_body > 0 {
            let info = &model.bodies[cur_body];
            if let Some(joint) = model.joints.get(info.jntadr) {
                let width = match joint.kind {
                    JointType::Free => 6,
                    JointType::Ball => 3,
                    JointType::Hinge | JointType::Slide => 1,
                };
                for k in 0..width {
                    let d = joint.dofadr + k;
                    let c = dyn0.cdof[d];
                    let w = Vector3::new(c[0], c[1], c[2]);
                    let v = Vector3::new(c[3], c[4], c[5]);
                    let col = v + w.cross(&offset);
                    j_rows[0][d] = col.x;
                    j_rows[1][d] = col.y;
                    j_rows[2][d] = col.z;
                }
            }
            cur_body = layout.topology.parents()[cur_body];
        }
        let _ = &dof_parents;

        let mut trace = 0.0;
        for row in &j_rows {
            let minv_j = cholesky_solve(&dyn0.chol_l, row);
            let dot: f64 = row.iter().zip(&minv_j).map(|(a, b)| a * b).sum();
            trace += dot;
        }
        invw[b] = trace / 3.0;
    }
    invw
}

/// Evaluate MuJoCo's `solref`/`solimp` impedance `(k, b, imp)`.
pub fn eval_kbimp(
    solref: [f64; 2],
    solimp: [f64; 5],
    pos_imp: f64,
    dt: f64,
    refsafe: bool,
) -> (f64, f64, f64) {
    let dmin = solimp[0].clamp(1e-4, 0.9999);
    let dmax = solimp[1].clamp(1e-4, 0.9999);
    let width = solimp[2].max(1e-15);
    let mid = solimp[3].clamp(1e-4, 0.9999);
    let power = solimp[4].max(1.0);

    let (k, b) = if solref[0] > 0.0 {
        let tc = if refsafe {
            solref[0].max(2.0 * dt)
        } else {
            solref[0]
        };
        let dr = solref[1];
        let k = 1.0 / (dmax * dmax * tc * tc * dr * dr).max(1e-15);
        let b = 2.0 / (dmax * tc).max(1e-15);
        (k, b)
    } else {
        let k = -solref[0] / (dmax * dmax).max(1e-15);
        let b = -solref[1] / dmax.max(1e-15);
        (k, b)
    };

    let imp = if (dmin - dmax).abs() <= 1e-15 || solimp[2] <= 1e-15 {
        0.5 * (dmin + dmax)
    } else {
        let x = pos_imp.abs() / width;
        if x <= 0.0 {
            dmin
        } else if x >= 1.0 {
            dmax
        } else if (power - 1.0).abs() <= 1e-15 {
            dmin + x * (dmax - dmin)
        } else {
            let y = if x <= mid {
                x.powf(power) / mid.powf(power - 1.0)
            } else {
                1.0 - (1.0 - x).powf(power) / (1.0 - mid).powf(power - 1.0)
            };
            (dmin + y * (dmax - dmin)).clamp(dmin.min(dmax), dmin.max(dmax))
        }
    };

    (k, b, imp)
}

/// Assemble the 3×`nv` relative point velocity Jacobian `J(body2, p) - J(body1, p)`
/// projected onto contact frame `[n, t1, t2]`.
fn contact_jacobian(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    contact: &Contact,
) -> [Vec<f64>; 3] {
    let nv = model.dofs.len();
    let mut j = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
    let p = vec3(contact.pos);
    let axes = [
        vec3(contact.frame[0]),
        vec3(contact.frame[1]),
        vec3(contact.frame[2]),
    ];

    let mut accumulate_body = |body: usize, sign: f64| {
        if body == 0 {
            return;
        }
        let root = layout.topology.root_of()[body];
        let origin = vec3(dyn_state.kin.subtree_com[root]);
        let offset = p - origin;
        let mut cur = body;
        while cur > 0 {
            let info = &model.bodies[cur];
            if let Some(joint) = model.joints.get(info.jntadr) {
                let width = match joint.kind {
                    JointType::Free => 6,
                    JointType::Ball => 3,
                    JointType::Hinge | JointType::Slide => 1,
                };
                for k in 0..width {
                    let d = joint.dofadr + k;
                    let c = dyn_state.cdof[d];
                    let w = Vector3::new(c[0], c[1], c[2]);
                    let v = Vector3::new(c[3], c[4], c[5]);
                    let v_pt = (v + w.cross(&offset)) * sign;
                    j[0][d] += axes[0].dot(&v_pt);
                    j[1][d] += axes[1].dot(&v_pt);
                    j[2][d] += axes[2].dot(&v_pt);
                }
            }
            cur = layout.topology.parents()[cur];
        }
    };

    accumulate_body(contact.body1, -1.0);
    accumulate_body(contact.body2, 1.0);
    j
}

/// Assemble all active unilateral constraint rows (joint limits + pyramidal contacts).
pub fn build_constraints(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body_invw: &[f64],
    qpos: &[f64],
    qvel: &[f64],
    contacts: &[Contact],
) -> Vec<ConstraintRow> {
    let nv = model.dofs.len();
    let dt = model.options.timestep;
    let refsafe = (model.options.disableflags & (1 << 11)) == 0;
    let limits_disabled = (model.options.disableflags & (1 << 3)) != 0;
    let impratio = model.options.impratio.max(1e-12);
    let mut rows = Vec::new();

    // 1. Joint limits.
    if !limits_disabled {
        for joint in &model.joints {
            if !joint.limited || !matches!(joint.kind, JointType::Hinge | JointType::Slide) {
                continue;
            }
            let q = qpos[joint.qposadr];
            let d = joint.dofadr;
            let (dist, sign) = if q - joint.range[0] < joint.margin {
                (q - joint.range[0], 1.0)
            } else if joint.range[1] - q < joint.margin {
                (joint.range[1] - q, -1.0)
            } else {
                continue;
            };
            let pos = dist - joint.margin;
            let vel = sign * qvel[d];
            let (k, b, imp) = eval_kbimp(joint.solref, joint.solimp, pos, dt, refsafe);
            let iw = model.dofs[d].invweight0[0].max(1e-12);
            let r = (iw * (1.0 - imp) / imp).max(1e-15);
            let mut j = vec![0.0; nv];
            j[d] = sign;
            rows.push(ConstraintRow {
                j,
                aref: -b * vel - k * imp * pos,
                d_weight: 1.0 / r,
            });
        }
    }

    // 2. Contacts (condim=1 frictionless normal, condim>=3 pyramidal 4-facet cone).
    for c in contacts {
        let pos = c.dist - (c.margin - c.gap);
        if pos >= 0.0 {
            continue;
        }
        let j_frame = contact_jacobian(model, layout, dyn_state, c);
        let (k, b, imp) = eval_kbimp(c.solref, c.solimp, pos, dt, refsafe);
        let iw_base = (body_invw[c.body1] + body_invw[c.body2]).max(1e-12);

        if c.dim <= 1 {
            let vel: f64 = j_frame[0].iter().zip(qvel).map(|(a, b)| a * b).sum();
            let r = (iw_base * (1.0 - imp) / imp).max(1e-15);
            rows.push(ConstraintRow {
                j: j_frame[0].clone(),
                aref: -b * vel - k * imp * pos,
                d_weight: 1.0 / r,
            });
        } else {
            let mu1 = c.friction[0];
            let mu2 = c.friction[1];
            let facets = [
                (&j_frame[1], mu1, 1.0),
                (&j_frame[1], mu1, -1.0),
                (&j_frame[2], mu2, 1.0),
                (&j_frame[2], mu2, -1.0),
            ];
            for (jt, mu, sign) in facets {
                let mut j_row = vec![0.0; nv];
                for i in 0..nv {
                    j_row[i] = j_frame[0][i] + sign * mu * jt[i];
                }
                let vel: f64 = j_row.iter().zip(qvel).map(|(a, b)| a * b).sum();
                let iw = iw_base * (1.0 + mu * mu) * 2.0 * mu * mu / impratio;
                let r = (iw * (1.0 - imp) / imp).max(1e-15);
                rows.push(ConstraintRow {
                    j: j_row,
                    aref: -b * vel - k * imp * pos,
                    d_weight: 1.0 / r,
                });
            }
        }
    }

    rows
}

/// Evaluate MuJoCo's primal Newton objective `0.5 (a - a0)^T M (a - a0) + 0.5 Σ_{r_i < 0} D_i r_i^2`.
fn primal_cost(
    m_eff: &[Vec<f64>],
    qacc: &[f64],
    qacc_smooth: &[f64],
    rows: &[ConstraintRow],
) -> f64 {
    let nv = qacc.len();
    let mut diff = vec![0.0; nv];
    for i in 0..nv {
        diff[i] = qacc[i] - qacc_smooth[i];
    }
    let mut cost = 0.0;
    for i in 0..nv {
        let mut md = 0.0;
        for j in 0..nv {
            md += m_eff[i][j] * diff[j];
        }
        cost += 0.5 * diff[i] * md;
    }
    for row in rows {
        let ja: f64 = row.j.iter().zip(qacc).map(|(a, b)| a * b).sum();
        let r = ja - row.aref;
        if r < 0.0 {
            cost += 0.5 * row.d_weight * r * r;
        }
    }
    cost
}

/// Exact 1D Newton line search for the piecewise-quadratic primal objective along `qacc + alpha * dir`.
fn primal_linesearch(
    m_eff: &[Vec<f64>],
    qacc: &[f64],
    qacc_smooth: &[f64],
    dir: &[f64],
    rows: &[ConstraintRow],
    ls_iters: usize,
) -> f64 {
    let nv = qacc.len();
    // Gauss quadratic terms: 0.5 (a + alpha d - a0)^T M (a + alpha d - a0)
    // d/d(alpha) = d^T M (a - a0) + alpha * (d^T M d)
    let mut md = vec![0.0; nv];
    for i in 0..nv {
        let mut s = 0.0;
        for j in 0..nv {
            s += m_eff[i][j] * dir[j];
        }
        md[i] = s;
    }
    let g0: f64 = md
        .iter()
        .enumerate()
        .map(|(i, &mdi)| mdi * (qacc[i] - qacc_smooth[i]))
        .sum();
    let h0: f64 = dir.iter().zip(&md).map(|(a, b)| a * b).sum();

    let ja_base: Vec<f64> = rows
        .iter()
        .map(|row| row.j.iter().zip(qacc).map(|(a, b)| a * b).sum::<f64>() - row.aref)
        .collect();
    let jd_dir: Vec<f64> = rows
        .iter()
        .map(|row| row.j.iter().zip(dir).map(|(a, b)| a * b).sum::<f64>())
        .collect();

    let eval_d1_d2 = |alpha: f64| -> (f64, f64) {
        let mut d1 = g0 + alpha * h0;
        let mut d2 = h0;
        for (i, row) in rows.iter().enumerate() {
            let r = ja_base[i] + alpha * jd_dir[i];
            if r < 0.0 {
                d1 += row.d_weight * r * jd_dir[i];
                d2 += row.d_weight * jd_dir[i] * jd_dir[i];
            }
        }
        (d1, d2)
    };

    let mut alpha = 1.0;
    for _ in 0..ls_iters.max(8) {
        let (d1, d2) = eval_d1_d2(alpha);
        if d2 <= 1e-18 || d1.abs() < 1e-12 {
            break;
        }
        let step = d1 / d2;
        alpha = (alpha - step).clamp(0.0, 2.0);
        if step.abs() < 1e-12 {
            break;
        }
    }
    alpha
}

/// Solve the primal Newton contact/limit problem, returning `(qacc, hessian_chol, active_rows)`.
fn solve_primal_newton(
    m_eff: &[Vec<f64>],
    m_chol: &[f64],
    qacc_smooth: &[f64],
    warm: &[f64],
    rows: &[ConstraintRow],
    max_iters: usize,
    ls_iters: usize,
) -> (Vec<f64>, Vec<f64>, Vec<ConstraintRow>) {
    let nv = qacc_smooth.len();
    if rows.is_empty() {
        return (qacc_smooth.to_vec(), m_chol.to_vec(), Vec::new());
    }

    let mut qacc = if warm.len() == nv
        && primal_cost(m_eff, warm, qacc_smooth, rows)
            < primal_cost(m_eff, qacc_smooth, qacc_smooth, rows)
    {
        warm.to_vec()
    } else {
        qacc_smooth.to_vec()
    };

    let mut grad = vec![0.0; nv];
    let mut hess = vec![vec![0.0; nv]; nv];

    for _iter in 0..max_iters.max(1) {
        // Compute gradient and Hessian for current active set.
        for i in 0..nv {
            let mut sum = 0.0;
            for j in 0..nv {
                sum += m_eff[i][j] * (qacc[j] - qacc_smooth[j]);
                hess[i][j] = m_eff[i][j];
            }
            grad[i] = sum;
        }

        for row in rows {
            let r: f64 = row.j.iter().zip(&qacc).map(|(a, b)| a * b).sum::<f64>() - row.aref;
            if r < 0.0 {
                let wr = row.d_weight * r;
                for i in 0..nv {
                    let ji = row.j[i];
                    if ji == 0.0 {
                        continue;
                    }
                    grad[i] += wr * ji;
                    let wji = row.d_weight * ji;
                    for j in 0..=i {
                        if row.j[j] != 0.0 {
                            let v = wji * row.j[j];
                            hess[i][j] += v;
                            if i != j {
                                hess[j][i] += v;
                            }
                        }
                    }
                }
            }
        }

        let g_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if g_norm < 1e-10 {
            break;
        }

        let iter_chol = cholesky_factor(&hess);
        let neg_grad: Vec<f64> = grad.iter().map(|g| -g).collect();
        let dir = cholesky_solve(&iter_chol, &neg_grad);
        let alpha = primal_linesearch(m_eff, &qacc, qacc_smooth, &dir, rows, ls_iters);
        for i in 0..nv {
            qacc[i] += alpha * dir[i];
        }
        let step_norm: f64 = dir.iter().map(|d| (alpha * d).powi(2)).sum::<f64>().sqrt();
        if step_norm < 1e-11 {
            break;
        }
    }

    // Recompute final active rows & Hessian Cholesky at converged `qacc` (for exact adjoints).
    let mut active_rows = Vec::new();
    for i in 0..nv {
        for j in 0..nv {
            hess[i][j] = m_eff[i][j];
        }
    }
    for row in rows {
        let r: f64 = row.j.iter().zip(&qacc).map(|(a, b)| a * b).sum::<f64>() - row.aref;
        if r < 0.0 {
            for i in 0..nv {
                let ji = row.j[i];
                if ji == 0.0 {
                    continue;
                }
                let wji = row.d_weight * ji;
                for j in 0..=i {
                    if row.j[j] != 0.0 {
                        let v = wji * row.j[j];
                        hess[i][j] += v;
                        if i != j {
                            hess[j][i] += v;
                        }
                    }
                }
            }
            active_rows.push(row.clone());
        }
    }
    let h_chol = cholesky_factor(&hess);

    (qacc, h_chol, active_rows)
}

/// Integrate generalized position `qpos` forward by `dt` using `qvel_next`,
/// matching MuJoCo's `mj_integratePos` (exact quaternion exponential map).
pub fn integrate_qpos(model: &EngineModel, qpos: &[f64], qvel_next: &[f64], dt: f64) -> Vec<f64> {
    let mut next = qpos.to_vec();
    for joint in &model.joints {
        let qa = joint.qposadr;
        let da = joint.dofadr;
        match joint.kind {
            JointType::Free => {
                for k in 0..3 {
                    next[qa + k] = qpos[qa + k] + dt * qvel_next[da + k];
                }
                let q = quat([qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]]);
                let w = Vector3::new(qvel_next[da + 3], qvel_next[da + 4], qvel_next[da + 5]);
                let angle = w.norm() * dt;
                let dq = if angle > 1e-12 {
                    let axis = w / w.norm();
                    let half = 0.5 * angle;
                    UnitQuaternion::new_normalize(Quaternion::new(
                        half.cos(),
                        axis.x * half.sin(),
                        axis.y * half.sin(),
                        axis.z * half.sin(),
                    ))
                } else {
                    UnitQuaternion::new_normalize(Quaternion::new(
                        1.0,
                        0.5 * dt * w.x,
                        0.5 * dt * w.y,
                        0.5 * dt * w.z,
                    ))
                };
                let q_next = q * dq;
                let arr = wxyz(q_next);
                next[qa + 3..qa + 7].copy_from_slice(&arr);
            }
            JointType::Hinge | JointType::Slide => {
                next[qa] = qpos[qa] + dt * qvel_next[da];
            }
            JointType::Ball => {
                let q = quat([qpos[qa], qpos[qa + 1], qpos[qa + 2], qpos[qa + 3]]);
                let w = Vector3::new(qvel_next[da], qvel_next[da + 1], qvel_next[da + 2]);
                let angle = w.norm() * dt;
                let dq = if angle > 1e-12 {
                    let axis = w / w.norm();
                    let half = 0.5 * angle;
                    UnitQuaternion::new_normalize(Quaternion::new(
                        half.cos(),
                        axis.x * half.sin(),
                        axis.y * half.sin(),
                        axis.z * half.sin(),
                    ))
                } else {
                    UnitQuaternion::identity()
                };
                let arr = wxyz(q * dq);
                next[qa..qa + 4].copy_from_slice(&arr);
            }
        }
    }
    next
}

/// Build an effective model view with optional torso COM offset applied.
fn apply_com_offset(model: &EngineModel, layout: &Layout, com_offset: [f64; 3]) -> EngineModel {
    if com_offset == [0.0; 3] {
        return model.clone();
    }
    let mut m = model.clone();
    if let Some(body) = m.bodies.get_mut(layout.torso) {
        body.ipos[0] += com_offset[0];
        body.ipos[1] += com_offset[1];
        body.ipos[2] += com_offset[2];
    }
    m
}

/// Advance one physics substep (`dt = model.options.timestep`) and return the
/// next [`SimState`] plus a [`SubstepTape`] for exact reverse-mode adjoints.
pub fn step_substep(
    model: &EngineModel,
    layout: &Layout,
    body_invw: &[f64],
    state: &SimState,
    ctrl: &[f64],
    domain: DomainParams,
) -> (SimState, SubstepTape) {
    let eff_model_owned;
    let eff_model = if domain.com_offset == [0.0; 3] {
        model
    } else {
        eff_model_owned = apply_com_offset(model, layout, domain.com_offset);
        &eff_model_owned
    };

    let nv = eff_model.dofs.len();
    let dt = eff_model.options.timestep;
    let dyn_state = dynamics(eff_model, layout, &state.qpos, &state.qvel);
    let (qfrc_act, qfrc_passive) =
        actuator_and_passive_forces(eff_model, &state.qpos, &state.qvel, ctrl);

    let mut rhs = vec![0.0; nv];
    for i in 0..nv {
        rhs[i] = qfrc_act[i] + qfrc_passive[i] - dyn_state.bias[i];
    }

    // Stage 1 (matching MuJoCo `mj_fwdConstraint`): solve smooth + contact/limit
    // constraints using the pure CRBA mass matrix `M` (including armature).
    let qacc_smooth = cholesky_solve(&dyn_state.chol_l, &rhs);

    let contacts = detect_contacts(eff_model, &dyn_state.kin, domain.friction_scale);
    let rows = build_constraints(
        eff_model,
        layout,
        &dyn_state,
        body_invw,
        &state.qpos,
        &state.qvel,
        &contacts,
    );

    let max_iters = (eff_model.options.iterations.max(1)) as usize;
    let ls_iters = (eff_model.options.ls_iterations.max(1)) as usize;
    let (qacc_con, hessian_chol, active_rows) = solve_primal_newton(
        &dyn_state.mass,
        &dyn_state.chol_l,
        &qacc_smooth,
        &state.warm,
        &rows,
        max_iters,
        ls_iters,
    );

    // Stage 2 (matching MuJoCo `mj_implicit` / `mj_Euler` with eulerdamp):
    // apply implicit velocity damping to total generalized force `M * qacc_con`.
    let eulerdamp_disabled = (eff_model.options.disableflags & (1 << 16)) != 0;
    let implicit_damp = eff_model.options.integrator == 3
        || (eff_model.options.integrator == 0 && !eulerdamp_disabled);
    let (qacc, m_eff) = if implicit_damp {
        let mut m_eff = dyn_state.mass.clone();
        let passive_disabled = (eff_model.options.disableflags & (1 << 5)) != 0;
        if !passive_disabled {
            for (i, dof) in eff_model.dofs.iter().enumerate() {
                m_eff[i][i] += dt * dof.damping;
            }
        }
        if eff_model.options.integrator == 3 {
            for act in &eff_model.actuators {
                if act.biastype == 1
                    && let Some(target) = act.target
                {
                    let d = eff_model.joints[target].dofadr;
                    let kv = -act.biasprm.get(2).copied().unwrap_or(0.0);
                    let g2 = act.gear[0] * act.gear[0];
                    if kv > 0.0 {
                        m_eff[d][d] += dt * kv * g2;
                    }
                }
            }
        }
        let mut qfrc_total = vec![0.0; nv];
        for i in 0..nv {
            let mut s = 0.0;
            for j in 0..nv {
                s += dyn_state.mass[i][j] * qacc_con[j];
            }
            qfrc_total[i] = s;
        }
        let m_eff_chol = cholesky_factor(&m_eff);
        (cholesky_solve(&m_eff_chol, &qfrc_total), m_eff)
    } else {
        (qacc_con.clone(), dyn_state.mass.clone())
    };

    let mut qvel_out = vec![0.0; nv];
    for i in 0..nv {
        qvel_out[i] = state.qvel[i] + dt * qacc[i];
    }
    let qpos_out = integrate_qpos(eff_model, &state.qpos, &qvel_out, dt);

    let next_state = SimState {
        qpos: qpos_out.clone(),
        qvel: qvel_out.clone(),
        warm: qacc_con,
    };
    let tape = SubstepTape {
        qpos_in: state.qpos.clone(),
        qvel_in: state.qvel.clone(),
        ctrl: ctrl.to_vec(),
        qacc,
        qvel_out,
        qpos_out,
        active_rows,
        m_eff,
        hessian_chol,
        contacts,
    };
    (next_state, tape)
}

/// Advance one control step (`substeps` physics substeps), returning the next
/// state and all substep tapes.
pub fn step_control(
    model: &EngineModel,
    layout: &Layout,
    body_invw: &[f64],
    state: &SimState,
    ctrl: &[f64],
    domain: DomainParams,
    substeps: usize,
) -> (SimState, Vec<SubstepTape>) {
    let mut cur = state.clone();
    let mut tapes = Vec::with_capacity(substeps);
    for _ in 0..substeps {
        let (next, tape) = step_substep(model, layout, body_invw, &cur, ctrl, domain);
        tapes.push(tape);
        cur = next;
    }
    (cur, tapes)
}
