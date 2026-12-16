//! CPU reference forward step: contact & joint-limit constraint assembly,
//! MuJoCo primal Newton solver with piecewise-quadratic line search,
//! semi-implicit Euler integration, and step tape for adjoints.

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use surprise_layout::Layout;
use surprise_model::{EngineModel, EqualityType, JointType};

use crate::collision::{Contact, detect_contacts};
use crate::dynamics::{
    Dynamics, actuator_and_passive_forces_full, body_point_jacobian, cholesky_factor,
    cholesky_solve, dynamics, eval_tendon,
};
use crate::kinematics::{quat, vec3, wxyz};

/// Simulation state for a single world.
#[derive(Clone, Debug, PartialEq)]
pub struct SimState {
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub warm: Vec<f64>,
}

/// Optional per-world domain randomization matching `surprise-engine::Domain`.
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

/// One constraint row `J_row · qacc - aref`.
/// - When `bilateral == false`: unilateral (`>= 0`), quadratic penalty `0.5 * D * r^2` when `r < 0`.
/// - When `bilateral == true`: equality (`== 0`), quadratic penalty `0.5 * D * r^2` always active.
#[derive(Clone, Debug)]
pub struct ConstraintRow {
    pub j: Vec<f64>,
    pub aref: f64,
    pub d_weight: f64,
    pub bilateral: bool,
}

/// One 3D elliptic friction-cone contact (`options.cone == 1`, `condim >= 3`).
#[derive(Clone, Debug)]
pub struct EllipticContact {
    pub j: [Vec<f64>; 3],
    pub aref: [f64; 3],
    pub d0: f64,
    pub mu: [f64; 2],
    pub impratio: f64,
}

/// One scalar DOF dry-friction (`mjCNSTR_FRICTION_DOF`) constraint row with
/// 1-hot Jacobian `e_dof`, clamping force to `[-floss, +floss]`.
#[derive(Clone, Debug)]
pub struct FrictionDofRow {
    pub dof: usize,
    pub aref: f64,
    pub d_weight: f64,
    pub floss: f64,
}

/// Combined constraint set for primal Newton + IFT adjoint.
#[derive(Clone, Debug, Default)]
pub struct ConstraintSet {
    pub rows: Vec<ConstraintRow>,
    pub elliptic: Vec<EllipticContact>,
    pub friction_dof: Vec<FrictionDofRow>,
}

/// Evaluate MuJoCo's exact 3-zone Huber penalty for a scalar DOF dry-friction row:
/// returns `(cost, force = -dΦ/dr, hess_diag = d²Φ/dr²)`.
pub fn eval_friction_dof(res: f64, d_weight: f64, floss: f64) -> (f64, f64, f64) {
    let rf = floss / d_weight.max(1e-15);
    if res <= -rf {
        (floss * (-0.5 * rf - res), floss, 0.0)
    } else if res >= rf {
        (floss * (res - 0.5 * rf), -floss, 0.0)
    } else {
        (0.5 * d_weight * res * res, -d_weight * res, d_weight)
    }
}

/// Evaluate MuJoCo's exact 3-zone primal elliptic cone penalty, force `f = -∇_r Φ(r)`,
/// and symmetric positive semi-definite 3×3 Hessian `H_c = ∇²_r Φ(r)`.
pub fn eval_elliptic(
    r: [f64; 3],
    d0: f64,
    mu: [f64; 2],
    impratio: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let gamma = impratio.max(1e-12);
    let mu1 = mu[0].max(1e-6);
    let mu2 = mu[1].max(1e-6);
    // MuJoCo elliptic cone metric: R_1 = R_0 / impratio, R_2 = R_1 * (mu1/mu2)^2,
    // so effective cone ratio in scaled (f0, f1/mu1, f2/mu2) space is gamma_eff = impratio / mu1^2.
    let gamma_eff = gamma / (mu1 * mu1);
    let n = r[0];
    let t1 = mu1 * r[1];
    let t2 = mu2 * r[2];
    let t = (t1 * t1 + t2 * t2).sqrt();

    // Zone 1: Detached (in dual cone: N >= T).
    if n >= t {
        return (0.0, [0.0; 3], [[0.0; 3]; 3]);
    }

    // Zone 2: Sticking (quadratic: N + gamma_eff * T <= 0).
    if n + gamma_eff * t <= 0.0 {
        let d1 = d0 * gamma;
        let d2 = d0 * gamma * (mu2 / mu1) * (mu2 / mu1);
        let cost = 0.5 * (d0 * r[0] * r[0] + d1 * r[1] * r[1] + d2 * r[2] * r[2]);
        let force = [-d0 * r[0], -d1 * r[1], -d2 * r[2]];
        let hess = [[d0, 0.0, 0.0], [0.0, d1, 0.0], [0.0, 0.0, d2]];
        return (cost, force, hess);
    }

    // Zone 3: Sliding (exact cone boundary projection).
    let dm = d0 * gamma_eff / (gamma_eff + 1.0);
    let diff = t - n; // strictly positive in Zone 3
    let cost = 0.5 * dm * diff * diff;
    let t_safe = t.max(1e-15);
    let u1 = t1 / t_safe;
    let u2 = t2 / t_safe;
    let s = dm * diff;
    let force = [s, -s * mu1 * u1, -s * mu2 * u2];

    let c_curv = dm * diff / t_safe;
    // In (N, T1, T2) coords: dm * v v^T + c_curv * (I_t - u u^T), v = [1, -u1, -u2].
    let h00 = dm;
    let h01 = -dm * u1 * mu1;
    let h02 = -dm * u2 * mu2;
    let h11 = (dm * u1 * u1 + c_curv * (1.0 - u1 * u1)) * mu1 * mu1;
    let h12 = (dm - c_curv) * u1 * u2 * mu1 * mu2;
    let h22 = (dm * u2 * u2 + c_curv * (1.0 - u2 * u2)) * mu2 * mu2;
    let hess = [[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]];
    (cost, force, hess)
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

/// Compute the 3×`nv` world-frame angular velocity Jacobian of `body`.
fn body_rot_jacobian(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body: usize,
) -> [Vec<f64>; 3] {
    let nv = model.dofs.len();
    let mut j = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
    if body == 0 {
        return j;
    }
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
                j[0][d] += c[0];
                j[1][d] += c[1];
                j[2][d] += c[2];
            }
        }
        cur = layout.topology.parents()[cur];
    }
    j
}

/// Assemble all active constraint rows (equalities, joint/tendon limits, pyramidal/elliptic contacts).
pub fn build_constraint_set(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body_invw: &[f64],
    qpos: &[f64],
    qvel: &[f64],
    contacts: &[Contact],
) -> ConstraintSet {
    let nv = model.dofs.len();
    let dt = model.options.timestep;
    let refsafe = (model.options.disableflags & (1 << 11)) == 0;
    let equality_disabled = (model.options.disableflags & (1 << 1)) != 0;
    let frictionloss_disabled = (model.options.disableflags & (1 << 2)) != 0;
    let limits_disabled = (model.options.disableflags & (1 << 3)) != 0;
    let impratio = model.options.impratio.max(1e-12);
    let elliptic_mode = model.options.cone == 1;
    let mut rows = Vec::new();
    let mut elliptic = Vec::new();
    let mut friction_dof = Vec::new();

    // 0b. DOF dry-friction constraints (`mjCNSTR_FRICTION_DOF`).
    if !frictionloss_disabled {
        for (d, dof) in model.dofs.iter().enumerate() {
            if dof.frictionloss > 0.0 {
                let (_, b, imp) = eval_kbimp(dof.solref, dof.solimp, 0.0, dt, refsafe);
                let iw = dof.invweight0[0].max(1e-12);
                let r = (iw * (1.0 - imp) / imp).max(1e-15);
                friction_dof.push(FrictionDofRow {
                    dof: d,
                    aref: -b * qvel[d],
                    d_weight: 1.0 / r,
                    floss: dof.frictionloss,
                });
            }
        }
    }

    // 0. Bilateral equality constraints (Connect, Weld, Joint).
    if !equality_disabled {
        for eq in &model.equalities {
            if !eq.active {
                continue;
            }
            match eq.kind {
                EqualityType::Connect => {
                    let b1 = eq.obj1;
                    let b2 = eq.obj2;
                    if b1 >= model.bodies.len() || b2 >= model.bodies.len() {
                        continue;
                    }
                    let q1 = quat(dyn_state.kin.xquat[b1]);
                    let q2 = quat(dyn_state.kin.xquat[b2]);
                    let p1 = vec3(dyn_state.kin.xpos[b1])
                        + q1 * Vector3::new(eq.data[0], eq.data[1], eq.data[2]);
                    let p2 = vec3(dyn_state.kin.xpos[b2])
                        + q2 * Vector3::new(eq.data[3], eq.data[4], eq.data[5]);
                    let err = p1 - p2;
                    let j1 = body_point_jacobian(model, layout, dyn_state, b1, p1);
                    let j2 = body_point_jacobian(model, layout, dyn_state, b2, p2);
                    let (k, b, imp) = eval_kbimp(eq.solref, eq.solimp, err.norm(), dt, refsafe);
                    let iw = (body_invw[b1] + body_invw[b2]).max(1e-12);
                    let r = (iw * (1.0 - imp) / imp).max(1e-15);
                    for axis in 0..3 {
                        let mut j_row = vec![0.0; nv];
                        for d in 0..nv {
                            j_row[d] = j1[axis][d] - j2[axis][d];
                        }
                        let vel = dot_slice(&j_row, qvel);
                        rows.push(ConstraintRow {
                            j: j_row,
                            aref: -b * vel - k * imp * err[axis],
                            d_weight: 1.0 / r,
                            bilateral: true,
                        });
                    }
                }
                EqualityType::Weld => {
                    let b1 = eq.obj1;
                    let b2 = eq.obj2;
                    if b1 >= model.bodies.len() || b2 >= model.bodies.len() {
                        continue;
                    }
                    let q1 = quat(dyn_state.kin.xquat[b1]);
                    let q2 = quat(dyn_state.kin.xquat[b2]);
                    let p1 = vec3(dyn_state.kin.xpos[b1])
                        + q1 * Vector3::new(eq.data[0], eq.data[1], eq.data[2]);
                    let p2 = vec3(dyn_state.kin.xpos[b2])
                        + q2 * Vector3::new(eq.data[3], eq.data[4], eq.data[5]);
                    let err_p = p1 - p2;
                    let rel_raw = [eq.data[6], eq.data[7], eq.data[8], eq.data[9]];
                    let rel_norm = rel_raw.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let rel = if rel_norm > 1e-12 {
                        quat(rel_raw)
                    } else {
                        UnitQuaternion::identity()
                    };
                    let torquescale = if eq.data[10] > 0.0 { eq.data[10] } else { 1.0 };
                    // Rotational error in world frame matching MuJoCo mju_subQuat(q1 * rel, q2):
                    let q_target = q1 * rel;
                    let q_diff = q2.inverse() * q_target;
                    let qd_inner = if q_diff.w < 0.0 {
                        -q_diff.into_inner()
                    } else {
                        q_diff.into_inner()
                    };
                    let vec_part = Vector3::new(qd_inner.i, qd_inner.j, qd_inner.k);
                    let vn = vec_part.norm();
                    let err_r_local = if vn > 1e-12 {
                        let angle = 2.0 * vn.atan2(qd_inner.w);
                        vec_part * (angle / vn)
                    } else {
                        vec_part * 2.0
                    };
                    let err_r = (q2 * err_r_local) * torquescale;

                    let pos_imp = (err_p.norm_squared() + err_r.norm_squared()).sqrt();
                    let (k, b, imp) = eval_kbimp(eq.solref, eq.solimp, pos_imp, dt, refsafe);
                    let j1 = body_point_jacobian(model, layout, dyn_state, b1, p1);
                    let j2 = body_point_jacobian(model, layout, dyn_state, b2, p2);
                    let iw_p = (body_invw[b1] + body_invw[b2]).max(1e-12);
                    let r_p = (iw_p * (1.0 - imp) / imp).max(1e-15);
                    for axis in 0..3 {
                        let mut j_row = vec![0.0; nv];
                        for d in 0..nv {
                            j_row[d] = j1[axis][d] - j2[axis][d];
                        }
                        let vel = dot_slice(&j_row, qvel);
                        rows.push(ConstraintRow {
                            j: j_row,
                            aref: -b * vel - k * imp * err_p[axis],
                            d_weight: 1.0 / r_p,
                            bilateral: true,
                        });
                    }
                    let jr1 = body_rot_jacobian(model, layout, dyn_state, b1);
                    let jr2 = body_rot_jacobian(model, layout, dyn_state, b2);
                    for axis in 0..3 {
                        let mut j_row = vec![0.0; nv];
                        for d in 0..nv {
                            j_row[d] = (jr1[axis][d] - jr2[axis][d]) * torquescale;
                        }
                        let minv_j = cholesky_solve(&dyn_state.chol_l, &j_row);
                        let iw_r = dot_slice(&j_row, &minv_j).max(1e-12);
                        let r_r = (iw_r * (1.0 - imp) / imp).max(1e-15);
                        let vel = dot_slice(&j_row, qvel);
                        rows.push(ConstraintRow {
                            j: j_row,
                            aref: -b * vel - k * imp * err_r[axis],
                            d_weight: 1.0 / r_r,
                            bilateral: true,
                        });
                    }
                }
                EqualityType::Joint => {
                    let Some(j1) = model.joints.get(eq.obj1) else {
                        continue;
                    };
                    let c = &eq.data[0..5];
                    let (pos, mut j_row, iw) = if eq.obj2 == usize::MAX {
                        let mut j = vec![0.0; nv];
                        j[j1.dofadr] = 1.0;
                        let iw = model.dofs[j1.dofadr].invweight0[0].max(1e-12);
                        (qpos[j1.qposadr] - c[0], j, iw)
                    } else if let Some(j2) = model.joints.get(eq.obj2) {
                        let y = qpos[j2.qposadr];
                        let poly = c[0] + y * (c[1] + y * (c[2] + y * (c[3] + y * c[4])));
                        let dpoly = c[1] + y * (2.0 * c[2] + y * (3.0 * c[3] + y * 4.0 * c[4]));
                        let mut j = vec![0.0; nv];
                        j[j1.dofadr] = 1.0;
                        j[j2.dofadr] = -dpoly;
                        let iw = (model.dofs[j1.dofadr].invweight0[0]
                            + model.dofs[j2.dofadr].invweight0[0])
                            .max(1e-12);
                        (qpos[j1.qposadr] - poly, j, iw)
                    } else {
                        continue;
                    };
                    let _ = &mut j_row;
                    let vel = dot_slice(&j_row, qvel);
                    let (k, b, imp) = eval_kbimp(eq.solref, eq.solimp, pos.abs(), dt, refsafe);
                    let r = (iw * (1.0 - imp) / imp).max(1e-15);
                    rows.push(ConstraintRow {
                        j: j_row,
                        aref: -b * vel - k * imp * pos,
                        d_weight: 1.0 / r,
                        bilateral: true,
                    });
                }
            }
        }
    }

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
                bilateral: false,
            });
        }
        // 1b. Tendon limits.
        for tendon in &model.tendons {
            if !tendon.limited {
                continue;
            }
            let (t_len, t_vel, j_base) = eval_tendon(model, layout, dyn_state, qpos, qvel, tendon);
            let (dist, sign) = if t_len - tendon.range[0] < tendon.margin {
                (t_len - tendon.range[0], 1.0)
            } else if tendon.range[1] - t_len < tendon.margin {
                (tendon.range[1] - t_len, -1.0)
            } else {
                continue;
            };
            let pos = dist - tendon.margin;
            let vel = sign * t_vel;
            let (k, b, imp) = eval_kbimp(tendon.solref_lim, tendon.solimp_lim, pos, dt, refsafe);
            let minv_j = cholesky_solve(&dyn_state.chol_l, &j_base);
            let iw = dot_slice(&j_base, &minv_j).max(1e-12);
            let r = (iw * (1.0 - imp) / imp).max(1e-15);
            let j: Vec<f64> = j_base.into_iter().map(|v| sign * v).collect();
            rows.push(ConstraintRow {
                j,
                aref: -b * vel - k * imp * pos,
                d_weight: 1.0 / r,
                bilateral: false,
            });
        }
    }

    // 2. Contacts (condim=1 frictionless normal, condim>=3 pyramidal or elliptic cone).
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
                bilateral: false,
            });
        } else if elliptic_mode {
            let vn: f64 = j_frame[0].iter().zip(qvel).map(|(a, b)| a * b).sum();
            let vt1: f64 = j_frame[1].iter().zip(qvel).map(|(a, b)| a * b).sum();
            let vt2: f64 = j_frame[2].iter().zip(qvel).map(|(a, b)| a * b).sum();
            let r0 = (iw_base * (1.0 - imp) / imp).max(1e-15);
            elliptic.push(EllipticContact {
                j: j_frame,
                aref: [-b * vn - k * imp * pos, -b * vt1, -b * vt2],
                d0: 1.0 / r0,
                mu: [c.friction[0].max(1e-5), c.friction[1].max(1e-5)],
                impratio,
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
                    bilateral: false,
                });
            }
        }
    }

    ConstraintSet {
        rows,
        elliptic,
        friction_dof,
    }
}

/// Assemble scalar constraint rows (compatibility helper for pyramidal-only callers).
pub fn build_constraints(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body_invw: &[f64],
    qpos: &[f64],
    qvel: &[f64],
    contacts: &[Contact],
) -> Vec<ConstraintRow> {
    build_constraint_set(model, layout, dyn_state, body_invw, qpos, qvel, contacts).rows
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Evaluate MuJoCo's primal Newton objective over unilateral/bilateral rows and elliptic cones.
fn primal_cost(m_eff: &[Vec<f64>], qacc: &[f64], qacc_smooth: &[f64], cset: &ConstraintSet) -> f64 {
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
    for row in &cset.rows {
        let r = dot_slice(&row.j, qacc) - row.aref;
        if row.bilateral || r < 0.0 {
            cost += 0.5 * row.d_weight * r * r;
        }
    }
    for ec in &cset.elliptic {
        let r = [
            dot_slice(&ec.j[0], qacc) - ec.aref[0],
            dot_slice(&ec.j[1], qacc) - ec.aref[1],
            dot_slice(&ec.j[2], qacc) - ec.aref[2],
        ];
        let (c, _, _) = eval_elliptic(r, ec.d0, ec.mu, ec.impratio);
        cost += c;
    }
    for fr in &cset.friction_dof {
        let (c, _, _) = eval_friction_dof(qacc[fr.dof] - fr.aref, fr.d_weight, fr.floss);
        cost += c;
    }
    cost
}

/// Exact 1D Newton line search along `qacc + alpha * dir` for scalar rows + elliptic cones.
fn primal_linesearch(
    m_eff: &[Vec<f64>],
    qacc: &[f64],
    qacc_smooth: &[f64],
    dir: &[f64],
    cset: &ConstraintSet,
    ls_iters: usize,
) -> f64 {
    let nv = qacc.len();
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
    let h0 = dot_slice(dir, &md);

    let ja_base: Vec<f64> = cset
        .rows
        .iter()
        .map(|row| dot_slice(&row.j, qacc) - row.aref)
        .collect();
    let jd_dir: Vec<f64> = cset.rows.iter().map(|row| dot_slice(&row.j, dir)).collect();

    let ec_base: Vec<[f64; 3]> = cset
        .elliptic
        .iter()
        .map(|ec| {
            [
                dot_slice(&ec.j[0], qacc) - ec.aref[0],
                dot_slice(&ec.j[1], qacc) - ec.aref[1],
                dot_slice(&ec.j[2], qacc) - ec.aref[2],
            ]
        })
        .collect();
    let ec_dir: Vec<[f64; 3]> = cset
        .elliptic
        .iter()
        .map(|ec| {
            [
                dot_slice(&ec.j[0], dir),
                dot_slice(&ec.j[1], dir),
                dot_slice(&ec.j[2], dir),
            ]
        })
        .collect();

    let eval_d1_d2 = |alpha: f64| -> (f64, f64) {
        let mut d1 = g0 + alpha * h0;
        let mut d2 = h0;
        for (i, row) in cset.rows.iter().enumerate() {
            let r = ja_base[i] + alpha * jd_dir[i];
            if row.bilateral || r < 0.0 {
                d1 += row.d_weight * r * jd_dir[i];
                d2 += row.d_weight * jd_dir[i] * jd_dir[i];
            }
        }
        for (i, ec) in cset.elliptic.iter().enumerate() {
            let r = [
                ec_base[i][0] + alpha * ec_dir[i][0],
                ec_base[i][1] + alpha * ec_dir[i][1],
                ec_base[i][2] + alpha * ec_dir[i][2],
            ];
            let (_, f, hc) = eval_elliptic(r, ec.d0, ec.mu, ec.impratio);
            let dr = ec_dir[i];
            d1 -= f[0] * dr[0] + f[1] * dr[1] + f[2] * dr[2];
            for a in 0..3 {
                for b in 0..3 {
                    d2 += dr[a] * hc[a][b] * dr[b];
                }
            }
        }
        for fr in &cset.friction_dof {
            let dr = dir[fr.dof];
            let r = (qacc[fr.dof] - fr.aref) + alpha * dr;
            let (_, f, h) = eval_friction_dof(r, fr.d_weight, fr.floss);
            d1 -= f * dr;
            d2 += h * dr * dr;
        }
        (d1, d2)
    };

    let mut lo = 0.0;
    let mut hi = 2.0;
    let mut has_hi = false;
    let mut alpha = 1.0;
    for _ in 0..ls_iters.max(8) {
        let (d1, d2) = eval_d1_d2(alpha);
        if d1.abs() < 1e-12 {
            break;
        }
        if d1 < 0.0 {
            lo = alpha;
        } else {
            hi = alpha;
            has_hi = true;
        }
        let next = if d2 > 1e-18 {
            let cand = alpha - d1 / d2;
            if cand > lo && cand < hi {
                cand
            } else if has_hi {
                0.5 * (lo + hi)
            } else {
                (alpha * 2.0).min(2.0)
            }
        } else if has_hi {
            0.5 * (lo + hi)
        } else {
            (alpha * 2.0).min(2.0)
        };
        if (next - alpha).abs() < 1e-12 {
            alpha = next;
            break;
        }
        alpha = next;
    }
    alpha
}

/// Solve the primal Newton contact/limit/equality problem, returning `(qacc, hessian_chol, active_rows)`.
fn solve_primal_newton(
    m_eff: &[Vec<f64>],
    m_chol: &[f64],
    qacc_smooth: &[f64],
    warm: &[f64],
    cset: &ConstraintSet,
    max_iters: usize,
    ls_iters: usize,
) -> (Vec<f64>, Vec<f64>, Vec<ConstraintRow>) {
    let nv = qacc_smooth.len();
    if cset.rows.is_empty() && cset.elliptic.is_empty() && cset.friction_dof.is_empty() {
        return (qacc_smooth.to_vec(), m_chol.to_vec(), Vec::new());
    }

    let mut qacc = if warm.len() == nv
        && primal_cost(m_eff, warm, qacc_smooth, cset)
            < primal_cost(m_eff, qacc_smooth, qacc_smooth, cset)
    {
        warm.to_vec()
    } else {
        qacc_smooth.to_vec()
    };

    let mut grad = vec![0.0; nv];
    let mut hess = vec![vec![0.0; nv]; nv];

    for _iter in 0..max_iters.max(1) {
        for i in 0..nv {
            let mut sum = 0.0;
            for j in 0..nv {
                sum += m_eff[i][j] * (qacc[j] - qacc_smooth[j]);
                hess[i][j] = m_eff[i][j];
            }
            grad[i] = sum;
        }

        for row in &cset.rows {
            let r = dot_slice(&row.j, &qacc) - row.aref;
            if row.bilateral || r < 0.0 {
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

        for ec in &cset.elliptic {
            let r = [
                dot_slice(&ec.j[0], &qacc) - ec.aref[0],
                dot_slice(&ec.j[1], &qacc) - ec.aref[1],
                dot_slice(&ec.j[2], &qacc) - ec.aref[2],
            ];
            let (_, f, hc) = eval_elliptic(r, ec.d0, ec.mu, ec.impratio);
            if f == [0.0; 3] && hc[0][0] == 0.0 {
                continue;
            }
            for i in 0..nv {
                let ji = [ec.j[0][i], ec.j[1][i], ec.j[2][i]];
                if ji[0] == 0.0 && ji[1] == 0.0 && ji[2] == 0.0 {
                    continue;
                }
                grad[i] -= ji[0] * f[0] + ji[1] * f[1] + ji[2] * f[2];
                let hji = [
                    hc[0][0] * ji[0] + hc[0][1] * ji[1] + hc[0][2] * ji[2],
                    hc[1][0] * ji[0] + hc[1][1] * ji[1] + hc[1][2] * ji[2],
                    hc[2][0] * ji[0] + hc[2][1] * ji[1] + hc[2][2] * ji[2],
                ];
                for j in 0..=i {
                    let jj = [ec.j[0][j], ec.j[1][j], ec.j[2][j]];
                    let v = hji[0] * jj[0] + hji[1] * jj[1] + hji[2] * jj[2];
                    if v != 0.0 {
                        hess[i][j] += v;
                        if i != j {
                            hess[j][i] += v;
                        }
                    }
                }
            }
        }

        for fr in &cset.friction_dof {
            let (_, f, h) = eval_friction_dof(qacc[fr.dof] - fr.aref, fr.d_weight, fr.floss);
            grad[fr.dof] -= f;
            hess[fr.dof][fr.dof] += h;
        }

        let g_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if g_norm < 1e-10 {
            break;
        }

        let iter_chol = cholesky_factor(&hess);
        let neg_grad: Vec<f64> = grad.iter().map(|g| -g).collect();
        let dir = cholesky_solve(&iter_chol, &neg_grad);
        let alpha = primal_linesearch(m_eff, &qacc, qacc_smooth, &dir, cset, ls_iters);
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
    for row in &cset.rows {
        let r = dot_slice(&row.j, &qacc) - row.aref;
        if row.bilateral || r < 0.0 {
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
    for ec in &cset.elliptic {
        let r = [
            dot_slice(&ec.j[0], &qacc) - ec.aref[0],
            dot_slice(&ec.j[1], &qacc) - ec.aref[1],
            dot_slice(&ec.j[2], &qacc) - ec.aref[2],
        ];
        let (_, _, hc) = eval_elliptic(r, ec.d0, ec.mu, ec.impratio);
        if hc[0][0] == 0.0 && hc[1][1] == 0.0 && hc[2][2] == 0.0 {
            continue;
        }
        for i in 0..nv {
            let ji = [ec.j[0][i], ec.j[1][i], ec.j[2][i]];
            let hji = [
                hc[0][0] * ji[0] + hc[0][1] * ji[1] + hc[0][2] * ji[2],
                hc[1][0] * ji[0] + hc[1][1] * ji[1] + hc[1][2] * ji[2],
                hc[2][0] * ji[0] + hc[2][1] * ji[1] + hc[2][2] * ji[2],
            ];
            for j in 0..=i {
                let jj = [ec.j[0][j], ec.j[1][j], ec.j[2][j]];
                let v = hji[0] * jj[0] + hji[1] * jj[1] + hji[2] * jj[2];
                if v != 0.0 {
                    hess[i][j] += v;
                    if i != j {
                        hess[j][i] += v;
                    }
                }
            }
        }
    }
    for fr in &cset.friction_dof {
        let (_, _, h) = eval_friction_dof(qacc[fr.dof] - fr.aref, fr.d_weight, fr.floss);
        hess[fr.dof][fr.dof] += h;
    }
    let h_chol = cholesky_factor(&hess);

    (qacc, h_chol, active_rows)
}

/// MuJoCo `mj_solNoSlip` post-processing: PGS pass over tangential friction rows
/// with zero regularization (`R_t = 0`), clamped to the contact friction cone.
#[allow(clippy::too_many_arguments)]
fn apply_noslip(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body_invw: &[f64],
    qvel: &[f64],
    contacts: &[Contact],
    qacc: &mut [f64],
) {
    let iters = model.options.noslip_iterations;
    if iters <= 0 || contacts.is_empty() {
        return;
    }
    let nv = model.dofs.len();
    let dt = model.options.timestep;
    let refsafe = (model.options.disableflags & (1 << 11)) == 0;
    let impratio = model.options.impratio.max(1e-12);
    let elliptic_mode = model.options.cone == 1;

    struct NoslipContact {
        jt1: Vec<f64>,
        jt2: Vec<f64>,
        minv_jt1: Vec<f64>,
        minv_jt2: Vec<f64>,
        a11: f64,
        a12: f64,
        a22: f64,
        aref_t: [f64; 2],
        fn_cap: f64,
        mu: [f64; 2],
        ft: [f64; 2],
    }

    let mut active = Vec::new();
    for c in contacts {
        if c.dim < 3 {
            continue;
        }
        let pos = c.dist - (c.margin - c.gap);
        if pos >= 0.0 {
            continue;
        }
        let j_frame = contact_jacobian(model, layout, dyn_state, c);
        let (k, b, imp) = eval_kbimp(c.solref, c.solimp, pos, dt, refsafe);
        let iw_base = (body_invw[c.body1] + body_invw[c.body2]).max(1e-12);
        let vn = dot_slice(&j_frame[0], qvel);
        let vt1 = dot_slice(&j_frame[1], qvel);
        let vt2 = dot_slice(&j_frame[2], qvel);
        let mu1 = c.friction[0].max(1e-5);
        let mu2 = c.friction[1].max(1e-5);

        let (fn_val, ft_init) = if elliptic_mode {
            let r0 = (iw_base * (1.0 - imp) / imp).max(1e-15);
            let r = [
                dot_slice(&j_frame[0], qacc) - (-b * vn - k * imp * pos),
                dot_slice(&j_frame[1], qacc) - (-b * vt1),
                dot_slice(&j_frame[2], qacc) - (-b * vt2),
            ];
            let (_, f, _) = eval_elliptic(r, 1.0 / r0, [mu1, mu2], impratio);
            (f[0], [f[1], f[2]])
        } else {
            let mut fn_sum = 0.0;
            let mut ft = [0.0; 2];
            for (t_idx, mu, sign) in [
                (0usize, mu1, 1.0),
                (0, mu1, -1.0),
                (1, mu2, 1.0),
                (1, mu2, -1.0),
            ] {
                let jt = &j_frame[1 + t_idx];
                let mut ja = 0.0;
                let mut v = 0.0;
                for i in 0..nv {
                    let ji = j_frame[0][i] + sign * mu * jt[i];
                    ja += ji * qacc[i];
                    v += ji * qvel[i];
                }
                let aref = -b * v - k * imp * pos;
                let r = ja - aref;
                if r < 0.0 {
                    let iw = iw_base * (1.0 + mu * mu) * 2.0 * mu * mu / impratio;
                    let d = 1.0 / (iw * (1.0 - imp) / imp).max(1e-15);
                    let f = -d * r;
                    fn_sum += f;
                    ft[t_idx] += sign * mu * f;
                }
            }
            (fn_sum, ft)
        };
        if fn_val <= 1e-12 {
            continue;
        }
        let minv_jt1 = cholesky_solve(&dyn_state.chol_l, &j_frame[1]);
        let minv_jt2 = cholesky_solve(&dyn_state.chol_l, &j_frame[2]);
        let a11 = dot_slice(&j_frame[1], &minv_jt1);
        let a12 = dot_slice(&j_frame[1], &minv_jt2);
        let a22 = dot_slice(&j_frame[2], &minv_jt2);
        active.push(NoslipContact {
            jt1: j_frame[1].clone(),
            jt2: j_frame[2].clone(),
            minv_jt1,
            minv_jt2,
            a11,
            a12,
            a22,
            aref_t: [-vt1 / dt, -vt2 / dt],
            fn_cap: fn_val,
            mu: [mu1, mu2],
            ft: ft_init,
        });
    }

    let tol = model.options.noslip_tolerance.max(1e-12);
    for _ in 0..iters {
        let mut max_delta = 0.0f64;
        for nc in &mut active {
            let r1 =
                dot_slice(&nc.jt1, qacc) - nc.aref_t[0] - (nc.a11 * nc.ft[0] + nc.a12 * nc.ft[1]);
            let r2 =
                dot_slice(&nc.jt2, qacc) - nc.aref_t[1] - (nc.a12 * nc.ft[0] + nc.a22 * nc.ft[1]);
            let det = nc.a11 * nc.a22 - nc.a12 * nc.a12;
            let (mut f1, mut f2) = if det > 1e-15 {
                (
                    (-nc.a22 * r1 + nc.a12 * r2) / det,
                    (nc.a12 * r1 - nc.a11 * r2) / det,
                )
            } else {
                (
                    if nc.a11 > 1e-15 { -r1 / nc.a11 } else { 0.0 },
                    if nc.a22 > 1e-15 { -r2 / nc.a22 } else { 0.0 },
                )
            };
            // Project onto friction cone.
            if elliptic_mode {
                let s1 = f1 / nc.mu[0];
                let s2 = f2 / nc.mu[1];
                let norm = (s1 * s1 + s2 * s2).sqrt();
                if norm > nc.fn_cap {
                    let scale = nc.fn_cap / norm;
                    f1 *= scale;
                    f2 *= scale;
                }
            } else {
                let lim1 = nc.mu[0] * nc.fn_cap;
                let lim2 = nc.mu[1] * nc.fn_cap;
                f1 = f1.clamp(-lim1, lim1);
                f2 = f2.clamp(-lim2, lim2);
            }
            let df1 = f1 - nc.ft[0];
            let df2 = f2 - nc.ft[1];
            max_delta = max_delta.max(df1.abs()).max(df2.abs());
            nc.ft = [f1, f2];
            for i in 0..nv {
                qacc[i] += nc.minv_jt1[i] * df1 + nc.minv_jt2[i] * df2;
            }
        }
        if max_delta < tol {
            break;
        }
    }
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
                    UnitQuaternion::new_normalize(Quaternion::new(
                        1.0,
                        0.5 * dt * w.x,
                        0.5 * dt * w.y,
                        0.5 * dt * w.z,
                    ))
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
    let (qfrc_act, qfrc_passive) = actuator_and_passive_forces_full(
        eff_model,
        Some(layout),
        Some(&dyn_state),
        &state.qpos,
        &state.qvel,
        ctrl,
    );

    let mut rhs = vec![0.0; nv];
    for i in 0..nv {
        rhs[i] = qfrc_act[i] + qfrc_passive[i] - dyn_state.bias[i];
    }

    // Stage 1 (matching MuJoCo `mj_fwdConstraint`): solve smooth + contact/limit
    // constraints using the pure CRBA mass matrix `M` (including armature).
    let qacc_smooth = cholesky_solve(&dyn_state.chol_l, &rhs);

    let contacts = detect_contacts(eff_model, &dyn_state.kin, domain.friction_scale);
    let cset = build_constraint_set(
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
    let (mut qacc_con, hessian_chol, active_rows) = solve_primal_newton(
        &dyn_state.mass,
        &dyn_state.chol_l,
        &qacc_smooth,
        &state.warm,
        &cset,
        max_iters,
        ls_iters,
    );
    apply_noslip(
        eff_model,
        layout,
        &dyn_state,
        body_invw,
        &state.qvel,
        &contacts,
        &mut qacc_con,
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
            if eff_model.tendons.iter().any(|t| t.damping > 0.0) {
                let sp = layout.sparse_pattern();
                for tendon in &eff_model.tendons {
                    if tendon.damping > 0.0 {
                        let (_, _, j_row) = eval_tendon(
                            eff_model,
                            layout,
                            &dyn_state,
                            &state.qpos,
                            &state.qvel,
                            tendon,
                        );
                        // MuJoCo `implicitfast` restricts `-dt * d(qfrc_passive)/dqvel` to
                        // the kinematic tree's `SparsePattern` (preserving zero fill-in).
                        for i in 0..nv {
                            if j_row[i] == 0.0 {
                                continue;
                            }
                            for &j in &sp.col_ind[sp.row_ptr[i]..sp.row_ptr[i + 1]] {
                                let v = dt * tendon.damping * j_row[i] * j_row[j];
                                m_eff[i][j] += v;
                                if i != j {
                                    m_eff[j][i] += v;
                                }
                            }
                        }
                    }
                }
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
