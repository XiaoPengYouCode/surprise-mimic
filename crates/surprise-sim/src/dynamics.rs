//! CPU reference rigid-body dynamics for an arbitrary [`Layout`]:
//! - CRBA mass matrix `M(q)` (exact match to MuJoCo `mj_fullM`);
//! - RNEA bias forces `qfrc_bias(q, v)` (exact match to MuJoCo `mj_rne`);
//! - Tree Cholesky factorization & solve (`M⁻¹ b`);
//! - Actuator + passive forces and unconstrained forward acceleration `qacc`.

use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};
use surprise_layout::Layout;
use surprise_model::{Actuator, EngineModel, JointType, Tendon, TendonType};

use crate::kinematics::{Kinematics, quat, rows_to_mat3, vec3};

/// Dynamics state computed at `(qpos, qvel)`.
#[derive(Clone, Debug)]
pub struct Dynamics {
    /// Kinematics at `(qpos, qvel)`.
    pub kin: Kinematics,
    /// Per-DOF spatial motion subspace `[ang; lin]` expressed at the tree's `subtree_com`.
    pub cdof: Vec<[f64; 6]>,
    /// Dense `nv × nv` symmetric positive-definite mass matrix `M(q)` (with armature).
    pub mass: Vec<Vec<f64>>,
    /// Bias generalized forces `qfrc_bias` (Coriolis + centrifugal + gravity).
    pub bias: Vec<f64>,
    /// Lower-triangular Cholesky factor `L` of `M(q)` (`M = L L^T`), row-major `nv × nv`.
    pub chol_l: Vec<f64>,
}

fn skew(v: Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Spatial motion cross product: `m1 ×_m m2 = [w1 × w2; w1 × v2 + v1 × w2]`.
fn cross_motion(a: Vector6<f64>, b: Vector6<f64>) -> Vector6<f64> {
    let wa = Vector3::new(a[0], a[1], a[2]);
    let va = Vector3::new(a[3], a[4], a[5]);
    let wb = Vector3::new(b[0], b[1], b[2]);
    let vb = Vector3::new(b[3], b[4], b[5]);
    let w = wa.cross(&wb);
    let v = wa.cross(&vb) + va.cross(&wb);
    Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z)
}

/// Spatial force cross product: `m ×_f f = [w × tau + v × flin; w × flin]`.
fn cross_force(m: Vector6<f64>, f: Vector6<f64>) -> Vector6<f64> {
    let w = Vector3::new(m[0], m[1], m[2]);
    let v = Vector3::new(m[3], m[4], m[5]);
    let tau = Vector3::new(f[0], f[1], f[2]);
    let flin = Vector3::new(f[3], f[4], f[5]);
    let t = w.cross(&tau) + v.cross(&flin);
    let l = w.cross(&flin);
    Vector6::new(t.x, t.y, t.z, l.x, l.y, l.z)
}

/// Build the 6x6 spatial inertia matrix of body `b` expressed at world-oriented
/// origin `origin` (`subtree_com[root_of[b]]`).
fn spatial_inertia(
    model: &EngineModel,
    kin: &Kinematics,
    body: usize,
    origin: Vector3<f64>,
) -> Matrix6<f64> {
    let info = &model.bodies[body];
    let m = info.mass;
    let d = vec3(kin.xipos[body]) - origin;
    let r = rows_to_mat3(kin.ximat[body]);
    let i_com = r * Matrix3::from_diagonal(&vec3(info.inertia)) * r.transpose();
    let i_o = i_com + Matrix3::identity() * (m * d.norm_squared()) - (d * d.transpose()) * m;
    let md_skew = skew(d) * m;

    let mut mat = Matrix6::zeros();
    mat.fixed_view_mut::<3, 3>(0, 0).copy_from(&i_o);
    mat.fixed_view_mut::<3, 3>(0, 3).copy_from(&md_skew);
    mat.fixed_view_mut::<3, 3>(3, 0).copy_from(&(-md_skew));
    mat.fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&(Matrix3::identity() * m));
    mat
}

/// Compute `cdof`, `M(q)` (CRBA), `qfrc_bias` (RNEA), and Cholesky factor `L`
/// for arbitrary single-tree or multi-tree models.
pub fn dynamics(model: &EngineModel, layout: &Layout, qpos: &[f64], qvel: &[f64]) -> Dynamics {
    let kin = crate::kinematics::forward(model, layout, qpos, qvel);
    let nb = model.bodies.len();
    let nv = model.dofs.len();

    // 1. Per-body spatial inertias at each tree's subtree_com.
    let mut cinert = vec![Matrix6::zeros(); nb];
    for (b, slot) in cinert.iter_mut().enumerate().skip(1) {
        let root = layout.topology.root_of()[b];
        let origin = vec3(kin.subtree_com[root]);
        *slot = spatial_inertia(model, &kin, b, origin);
    }

    // 2. Per-DOF motion subspaces `cdof` and `cdof_dot`.
    let mut cdof = vec![Vector6::zeros(); nv];
    let mut cdof_dot = vec![Vector6::zeros(); nv];
    let mut body_cvel = vec![Vector6::zeros(); nb];
    for b in 1..nb {
        let cv = kin.cvel[b];
        body_cvel[b] = Vector6::new(cv[0], cv[1], cv[2], cv[3], cv[4], cv[5]);
    }

    for b in 1..nb {
        let info = &model.bodies[b];
        let Some(joint) = model.joints.get(info.jntadr) else {
            continue;
        };
        let parent = layout.topology.parents()[b];
        let root = layout.topology.root_of()[b];
        let origin = vec3(kin.subtree_com[root]);
        let qb = quat(kin.xquat[b]);
        let xb = vec3(kin.xpos[b]);
        let da = joint.dofadr;

        match joint.kind {
            JointType::Free => {
                // Linear DOFs 0..3: world unit axes, zero angular velocity.
                for k in 0..3 {
                    let mut e = Vector3::zeros();
                    e[k] = 1.0;
                    cdof[da + k] = Vector6::new(0.0, 0.0, 0.0, e.x, e.y, e.z);
                    cdof_dot[da + k] = Vector6::zeros();
                }
                // Angular DOFs 3..6: body-local axes rotated to world frame.
                let v_lin = Vector6::new(0.0, 0.0, 0.0, qvel[da], qvel[da + 1], qvel[da + 2]);
                let offset = origin - xb;
                for k in 0..3 {
                    let mut e = Vector3::zeros();
                    e[k] = 1.0;
                    let axis = qb * e;
                    let lin = axis.cross(&offset);
                    let c = Vector6::new(axis.x, axis.y, axis.z, lin.x, lin.y, lin.z);
                    cdof[da + 3 + k] = c;
                    cdof_dot[da + 3 + k] = cross_motion(v_lin, c);
                }
            }
            JointType::Hinge => {
                let axis = qb * vec3(joint.axis).normalize();
                let anchor = xb + qb * vec3(joint.pos);
                let lin = axis.cross(&(origin - anchor));
                let c = Vector6::new(axis.x, axis.y, axis.z, lin.x, lin.y, lin.z);
                cdof[da] = c;
                cdof_dot[da] = cross_motion(body_cvel[parent], c);
            }
            JointType::Slide => {
                let axis = qb * vec3(joint.axis).normalize();
                let c = Vector6::new(0.0, 0.0, 0.0, axis.x, axis.y, axis.z);
                cdof[da] = c;
                cdof_dot[da] = cross_motion(body_cvel[parent], c);
            }
            JointType::Ball => {
                let anchor = xb + qb * vec3(joint.pos);
                let offset = origin - anchor;
                for k in 0..3 {
                    let mut e = Vector3::zeros();
                    e[k] = 1.0;
                    let axis = qb * e;
                    let lin = axis.cross(&offset);
                    let c = Vector6::new(axis.x, axis.y, axis.z, lin.x, lin.y, lin.z);
                    cdof[da + k] = c;
                    cdof_dot[da + k] = cross_motion(body_cvel[parent], c);
                }
            }
        }
    }

    // 3. CRBA: composite rigid body inertias leaves-to-root, then mass matrix M(q).
    let mut crb = cinert.clone();
    for b in (1..nb).rev() {
        let p = layout.topology.parents()[b];
        if p > 0 {
            let child_crb = crb[b];
            crb[p] += child_crb;
        }
    }

    let dof_parents = layout.dof_parents();
    let mut mass = vec![vec![0.0; nv]; nv];
    for i in 0..nv {
        let b = model.dofs[i].body;
        let buf = crb[b] * cdof[i];
        mass[i][i] = cdof[i].dot(&buf) + model.dofs[i].armature;
        let mut parent = dof_parents[i];
        while let Some(j) = parent {
            let val = cdof[j].dot(&buf);
            mass[i][j] = val;
            mass[j][i] = val;
            parent = dof_parents[j];
        }
    }

    // 4. RNEA: bias forces (gravity + Coriolis + centrifugal).
    let g = model.options.gravity;
    let gravity_disabled = (model.options.disableflags & (1 << 6)) != 0;
    let mut cacc = vec![Vector6::zeros(); nb];
    if !gravity_disabled {
        cacc[0] = Vector6::new(0.0, 0.0, 0.0, -g[0], -g[1], -g[2]);
    }
    let mut cfrc = vec![Vector6::zeros(); nb];

    for b in 1..nb {
        let p = layout.topology.parents()[b];
        let mut a = cacc[p];
        let info = &model.bodies[b];
        if let Some(joint) = model.joints.get(info.jntadr) {
            let width = match joint.kind {
                JointType::Free => 6,
                JointType::Ball => 3,
                JointType::Hinge | JointType::Slide => 1,
            };
            for k in 0..width {
                let d = joint.dofadr + k;
                if d < nv {
                    a += cdof_dot[d] * qvel[d];
                }
            }
        }
        cacc[b] = a;

        let mut f = cinert[b] * a + cross_force(body_cvel[b], cinert[b] * body_cvel[b]);
        // Optional body gravity compensation (`gravcomp`).
        if !gravity_disabled && info.gravcomp != 0.0 {
            let root = layout.topology.root_of()[b];
            let origin = vec3(kin.subtree_com[root]);
            let d = vec3(kin.xipos[b]) - origin;
            let f_comp = vec3(g) * (info.mass * info.gravcomp);
            let tau_comp = d.cross(&f_comp);
            f += Vector6::new(
                tau_comp.x, tau_comp.y, tau_comp.z, f_comp.x, f_comp.y, f_comp.z,
            );
        }
        cfrc[b] = f;
    }

    for b in (1..nb).rev() {
        let p = layout.topology.parents()[b];
        if p > 0 {
            let child_f = cfrc[b];
            cfrc[p] += child_f;
        }
    }

    let mut bias = vec![0.0; nv];
    for i in 0..nv {
        let b = model.dofs[i].body;
        bias[i] = cdof[i].dot(&cfrc[b]);
    }

    let chol_l = cholesky_factor(&mass);
    let cdof_arr = cdof
        .into_iter()
        .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]])
        .collect();

    Dynamics {
        kin,
        cdof: cdof_arr,
        mass,
        bias,
        chol_l,
    }
}

/// Lower-triangular Cholesky factorization `M = L L^T` (stored row-major `nv × nv`).
pub fn cholesky_factor(mass: &[Vec<f64>]) -> Vec<f64> {
    let n = mass.len();
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mass[i][j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-18).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

/// Solve `L L^T x = b` using a lower-triangular Cholesky factor `L` (`nv × nv`).
pub fn cholesky_solve(chol_l: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= chol_l[i * n + k] * y[k];
        }
        y[i] = sum / chol_l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= chol_l[k * n + i] * x[k];
        }
        x[i] = sum / chol_l[i * n + i];
    }
    x
}

/// Compute the 3×`nv` world-frame translational velocity Jacobian of `world_pt`
/// attached to `body` (at `subtree_com` origin matching MuJoCo `mj_jac`).
pub(crate) fn body_point_jacobian(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    body: usize,
    world_pt: Vector3<f64>,
) -> [Vec<f64>; 3] {
    let nv = model.dofs.len();
    let mut j = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
    if body == 0 {
        return j;
    }
    let root = layout.topology.root_of()[body];
    let origin = vec3(dyn_state.kin.subtree_com[root]);
    let offset = world_pt - origin;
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
                let col = v + w.cross(&offset);
                j[0][d] += col.x;
                j[1][d] += col.y;
                j[2][d] += col.z;
            }
        }
        cur = layout.topology.parents()[cur];
    }
    j
}

/// Evaluate a [`Tendon`] (`Fixed` linear joint combination or `Spatial` polyline),
/// returning `(length, velocity, j_row)`.
pub fn eval_tendon(
    model: &EngineModel,
    layout: &Layout,
    dyn_state: &Dynamics,
    qpos: &[f64],
    qvel: &[f64],
    tendon: &Tendon,
) -> (f64, f64, Vec<f64>) {
    let nv = model.dofs.len();
    let mut j_row = vec![0.0; nv];
    let mut length = 0.0;

    match tendon.kind {
        TendonType::Fixed => {
            for &(j_idx, coef) in &tendon.joints {
                if let Some(joint) = model.joints.get(j_idx) {
                    length += coef * qpos[joint.qposadr];
                    j_row[joint.dofadr] += coef;
                }
            }
        }
        TendonType::Spatial => {
            let world_pts: Vec<(usize, Vector3<f64>)> = tendon
                .sites
                .iter()
                .map(|&(body, local)| {
                    let xb = vec3(dyn_state.kin.xpos[body]);
                    let qb = quat(dyn_state.kin.xquat[body]);
                    (body, xb + qb * vec3(local))
                })
                .collect();
            for pair in world_pts.windows(2) {
                let (b0, p0) = pair[0];
                let (b1, p1) = pair[1];
                let seg = p1 - p0;
                let seg_len = seg.norm();
                length += seg_len;
                if seg_len > 1e-12 {
                    let dir = seg / seg_len;
                    let j0 = body_point_jacobian(model, layout, dyn_state, b0, p0);
                    let j1 = body_point_jacobian(model, layout, dyn_state, b1, p1);
                    for d in 0..nv {
                        let dvx = j1[0][d] - j0[0][d];
                        let dvy = j1[1][d] - j0[1][d];
                        let dvz = j1[2][d] - j0[2][d];
                        j_row[d] += dir.x * dvx + dir.y * dvy + dir.z * dvz;
                    }
                }
            }
        }
    }

    let vel: f64 = j_row.iter().zip(qvel).map(|(a, b)| a * b).sum();
    (length, vel, j_row)
}

/// MuJoCo piecewise-quadratic Hill-type bump function (`mju_muscleGain` helper).
fn muscle_bump(l: f64, a: f64, mid: f64, b: f64) -> f64 {
    let left = 0.5 * (a + mid);
    let right = 0.5 * (mid + b);
    if l <= a || l >= b {
        0.0
    } else if l < left {
        let x = (l - a) / (left - a).max(1e-12);
        0.5 * x * x
    } else if l < mid {
        let x = (mid - l) / (mid - left).max(1e-12);
        1.0 - 0.5 * x * x
    } else if l < right {
        let x = (l - mid) / (right - mid).max(1e-12);
        1.0 - 0.5 * x * x
    } else {
        let x = (b - l) / (b - right).max(1e-12);
        0.5 * x * x
    }
}

/// Normalize muscle `(length, velocity)` into `(L_norm, V_norm, F0, lmin, lmax, fpmax, fvmax)`
/// following MuJoCo `mju_muscleGain` / `mju_muscleBias`.
fn muscle_params(
    act: &Actuator,
    prm: &[f64],
    length: f64,
    velocity: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let r0 = prm.first().copied().filter(|&v| v > 0.0).unwrap_or(0.75);
    let r1 = prm.get(1).copied().filter(|&v| v > r0).unwrap_or(1.05);
    let force_prm = prm.get(2).copied().unwrap_or(-1.0);
    let scale = prm.get(3).copied().filter(|&v| v > 0.0).unwrap_or(200.0);
    let f0 = if force_prm > 0.0 { force_prm } else { scale };
    let lmin = prm.get(4).copied().filter(|&v| v > 0.0).unwrap_or(0.5);
    let lmax = prm.get(5).copied().filter(|&v| v > 1.0).unwrap_or(1.6);
    let vmax = prm.get(6).copied().filter(|&v| v > 0.0).unwrap_or(1.5);
    let fpmax = prm.get(7).copied().filter(|&v| v >= 0.0).unwrap_or(1.3);
    let fvmax = prm.get(8).copied().filter(|&v| v > 1.0).unwrap_or(1.2);

    let (lr0, lr1) = (act.lengthrange[0], act.lengthrange[1]);
    let (l_norm, v_norm) = if lr1 > lr0 + 1e-12 {
        let l0 = (lr1 - lr0) / (r1 - r0);
        (r0 + (length - lr0) / l0, velocity / (l0 * vmax))
    } else {
        (1.0 + length, velocity / vmax)
    };
    (l_norm, v_norm, f0, lmin, lmax, fpmax, fvmax)
}

/// MuJoCo Hill-type active muscle gain `-F0 * FL(L) * FV(V)`.
pub fn muscle_gain(act: &Actuator, length: f64, velocity: f64) -> f64 {
    let (l, v, f0, lmin, lmax, _, fvmax) = muscle_params(act, &act.gainprm, length, velocity);
    let fl =
        muscle_bump(l, lmin, 1.0, lmax) + 0.15 * muscle_bump(l, lmin, 0.5 * (lmin + 0.95), 0.95);
    let y = (fvmax - 1.0).max(1e-12);
    let fv = if v <= -1.0 {
        0.0
    } else if v <= 0.0 {
        (v + 1.0) * (v + 1.0)
    } else if v <= y {
        fvmax - (y - v) * (y - v) / y
    } else {
        fvmax
    };
    -f0 * fl * fv
}

/// MuJoCo Hill-type passive muscle bias `-F0 * FP(L)`.
pub fn muscle_bias(act: &Actuator, length: f64, velocity: f64) -> f64 {
    let (l, _, f0, _, lmax, fpmax, _) = muscle_params(act, &act.biasprm, length, velocity);
    let b = 0.5 * (lmax + 1.0);
    let fp = if l <= 1.0 {
        0.0
    } else if l <= b {
        let x = (l - 1.0) / (b - 1.0).max(1e-12);
        0.25 * fpmax * x * x * x
    } else {
        let x = (l - b) / (b - 1.0).max(1e-12);
        0.25 * fpmax * (1.0 + 3.0 * x)
    };
    -f0 * fp
}

/// Evaluate one actuator's scalar `(gain, bias)` given its transmission `(length, velocity)`.
pub(crate) fn eval_actuator_gain_bias(act: &Actuator, length: f64, velocity: f64) -> (f64, f64) {
    let gain = match act.gaintype {
        1 => {
            let g0 = act.gainprm.first().copied().unwrap_or(0.0);
            let g1 = act.gainprm.get(1).copied().unwrap_or(0.0);
            let g2 = act.gainprm.get(2).copied().unwrap_or(0.0);
            g0 + g1 * length + g2 * velocity
        }
        2 => muscle_gain(act, length, velocity),
        _ => act.gainprm.first().copied().unwrap_or(1.0),
    };
    let bias = match act.biastype {
        1 => {
            let b0 = act.biasprm.first().copied().unwrap_or(0.0);
            let b1 = act.biasprm.get(1).copied().unwrap_or(0.0);
            let b2 = act.biasprm.get(2).copied().unwrap_or(0.0);
            b0 + b1 * length + b2 * velocity
        }
        2 => muscle_bias(act, length, velocity),
        _ => 0.0,
    };
    (gain, bias)
}

/// Compute generalized actuator forces `qfrc_actuator` and passive damping/tendon forces
/// `qfrc_passive` at `(qpos, qvel, ctrl)` with full tendon and muscle support.
pub fn actuator_and_passive_forces_full(
    model: &EngineModel,
    layout: Option<&Layout>,
    dyn_state: Option<&Dynamics>,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nv = model.dofs.len();
    let mut qfrc_act = vec![0.0; nv];
    let mut qfrc_passive = vec![0.0; nv];

    let passive_disabled = (model.options.disableflags & (1 << 5)) != 0;
    if !passive_disabled {
        for (i, dof) in model.dofs.iter().enumerate() {
            qfrc_passive[i] = -dof.damping * qvel[i];
        }
        // Passive tendon spring-damper forces.
        if let (Some(lay), Some(ds)) = (layout, dyn_state) {
            for tendon in &model.tendons {
                if tendon.stiffness == 0.0 && tendon.damping == 0.0 {
                    continue;
                }
                let (t_len, t_vel, j_row) = eval_tendon(model, lay, ds, qpos, qvel, tendon);
                let f_pass =
                    -tendon.stiffness * (t_len - tendon.lengthspring) - tendon.damping * t_vel;
                for d in 0..nv {
                    qfrc_passive[d] += f_pass * j_row[d];
                }
            }
        }
    }

    let actuation_disabled = (model.options.disableflags & (1 << 10)) != 0;
    let clampctrl_disabled = (model.options.disableflags & (1 << 7)) != 0;
    if !actuation_disabled {
        for (a, act) in model.actuators.iter().enumerate() {
            let mut u = ctrl.get(a).copied().unwrap_or(0.0);
            if act.ctrllimited && !clampctrl_disabled {
                u = u.clamp(act.ctrlrange[0], act.ctrlrange[1]);
            }
            if act.gaintype == 2 {
                // Muscle activation is in [0, 1].
                u = u.clamp(0.0, 1.0);
            }
            let gear = act.gear[0];

            if act.trntype == 3 {
                // Tendon transmission.
                let Some(t_idx) = act.tendon_target else {
                    continue;
                };
                let (Some(tendon), Some(lay), Some(ds)) =
                    (model.tendons.get(t_idx), layout, dyn_state)
                else {
                    continue;
                };
                let (t_len, t_vel, j_row) = eval_tendon(model, lay, ds, qpos, qvel, tendon);
                let length = gear * t_len;
                let velocity = gear * t_vel;
                let (gain, bias) = eval_actuator_gain_bias(act, length, velocity);
                let mut force = gain * u + bias;
                if act.forcelimited {
                    force = force.clamp(act.forcerange[0], act.forcerange[1]);
                }
                let tau = gear * force;
                for d in 0..nv {
                    qfrc_act[d] += tau * j_row[d];
                }
                continue;
            }

            let Some(target) = act.target else { continue };
            let Some(joint) = model.joints.get(target) else {
                continue;
            };
            let d = joint.dofadr;
            let q = joint.qposadr;
            let length = gear * qpos[q];
            let velocity = gear * qvel[d];
            let (gain, bias) = eval_actuator_gain_bias(act, length, velocity);
            let mut force = gain * u + bias;
            if act.forcelimited {
                force = force.clamp(act.forcerange[0], act.forcerange[1]);
            }
            let mut tau = gear * force;
            if joint.actfrclimited {
                tau = tau.clamp(joint.actfrcrange[0], joint.actfrcrange[1]);
            }
            qfrc_act[d] += tau;
        }
    }

    (qfrc_act, qfrc_passive)
}

/// Compute generalized actuator forces `qfrc_actuator` and passive damping forces
/// `qfrc_passive` at `(qpos, qvel, ctrl)` (joint-only compatibility wrapper).
pub fn actuator_and_passive_forces(
    model: &EngineModel,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    actuator_and_passive_forces_full(model, None, None, qpos, qvel, ctrl)
}

/// Compute unconstrained generalized acceleration `qacc = M_eff⁻¹ (qfrc_act + qfrc_passive - qfrc_bias)`
/// matching MuJoCo's Euler / `implicitfast` smooth step (without contacts).
pub fn forward_smooth_qacc(
    model: &EngineModel,
    dyn_state: &Dynamics,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nv = model.dofs.len();
    let (qfrc_act, qfrc_passive) = actuator_and_passive_forces(model, qpos, qvel, ctrl);
    let mut rhs = vec![0.0; nv];
    for i in 0..nv {
        rhs[i] = qfrc_act[i] + qfrc_passive[i] - dyn_state.bias[i];
    }

    // For `implicitfast` (integrator == 3) or Euler with eulerdamp enabled,
    // MuJoCo adds `-h * d(qfrc_passive + qfrc_act)/d(qvel)` to the mass matrix diagonal.
    let eulerdamp_disabled = (model.options.disableflags & (1 << 16)) != 0;
    let implicit_damp =
        model.options.integrator == 3 || (model.options.integrator == 0 && !eulerdamp_disabled);

    let chol = if implicit_damp {
        let h = model.options.timestep;
        let mut m_eff = dyn_state.mass.clone();
        let passive_disabled = (model.options.disableflags & (1 << 5)) != 0;
        if !passive_disabled {
            for (i, dof) in model.dofs.iter().enumerate() {
                m_eff[i][i] += h * dof.damping;
            }
        }
        if model.options.integrator == 3 {
            for act in &model.actuators {
                if act.biastype == 1
                    && let Some(target) = act.target
                {
                    let d = model.joints[target].dofadr;
                    let kv = -act.biasprm.get(2).copied().unwrap_or(0.0);
                    let g2 = act.gear[0] * act.gear[0];
                    if kv > 0.0 {
                        m_eff[d][d] += h * kv * g2;
                    }
                }
            }
        }
        cholesky_factor(&m_eff)
    } else {
        dyn_state.chol_l.clone()
    };

    let qacc = cholesky_solve(&chol, &rhs);
    (qacc, rhs, chol)
}
