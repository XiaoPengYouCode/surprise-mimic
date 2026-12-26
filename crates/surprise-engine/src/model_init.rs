//! Host-side physics model initialization helpers shared by [`crate::forest_solver`]:
//! - [`compute_body_invweight0`]: MuJoCo `body_invweight0` (`trace(J M⁻¹ J^T) / 3` at `qpos0`).
//! - [`eval_kbimp`]: MuJoCo `solref`/`solimp` constraint impedance `(k, b, imp)`.

use surprise_layout::Layout;
use surprise_model::{EngineModel, JointType};

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm_sq3(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

#[inline]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm_sq3(v).sqrt();
    if n > 0.0 { scale3(v, 1.0 / n) } else { v }
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 0.0 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn quat_from_axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let half = 0.5 * angle;
    let s = half.sin();
    [half.cos(), axis[0] * s, axis[1] * s, axis[2] * s]
}

#[inline]
fn quat_rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = scale3(cross3(qv, v), 2.0);
    add3(add3(v, scale3(t, q[0])), cross3(qv, t))
}

#[inline]
fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

#[inline]
fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn mat6_mul_vec6(m: &[[f64; 6]; 6], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for r in 0..6 {
        out[r] = dot6(m[r], v);
    }
    out
}

#[inline]
fn mat6_add_assign(dst: &mut [[f64; 6]; 6], src: &[[f64; 6]; 6]) {
    for r in 0..6 {
        for c in 0..6 {
            dst[r][c] += src[r][c];
        }
    }
}

/// 6x6 spatial inertia matrix of `body` expressed at world-oriented `origin`.
fn spatial_inertia(
    model: &EngineModel,
    xipos: [f64; 3],
    ximat: [[f64; 3]; 3],
    body: usize,
    origin: [f64; 3],
) -> [[f64; 6]; 6] {
    let info = &model.bodies[body];
    let m = info.mass;
    let d = sub3(xipos, origin);
    let d_sq = norm_sq3(d);

    let mut mat = [[0.0; 6]; 6];
    // Top-left 3x3: R * diag(inertia) * R^T + m * (|d|^2 I - d d^T)
    for r in 0..3 {
        for c in 0..3 {
            let mut val = ximat[r][0] * info.inertia[0] * ximat[c][0]
                + ximat[r][1] * info.inertia[1] * ximat[c][1]
                + ximat[r][2] * info.inertia[2] * ximat[c][2]
                - m * d[r] * d[c];
            if r == c {
                val += m * d_sq;
            }
            mat[r][c] = val;
        }
    }
    // Top-right 3x3: m * skew(d); bottom-left 3x3: -m * skew(d)
    let md = scale3(d, m);
    let skew = [
        [0.0, -md[2], md[1]],
        [md[2], 0.0, -md[0]],
        [-md[1], md[0], 0.0],
    ];
    for r in 0..3 {
        for c in 0..3 {
            mat[r][3 + c] = skew[r][c];
            mat[3 + r][c] = -skew[r][c];
        }
        mat[3 + r][3 + r] = m;
    }
    mat
}

/// Lower-triangular Cholesky factorization `M = L L^T` (stored row-major `nv × nv`).
fn cholesky_factor(mass: &[Vec<f64>]) -> Vec<f64> {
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
fn cholesky_solve(chol_l: &[f64], b: &[f64]) -> Vec<f64> {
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

/// Compute MuJoCo's `body_invweight0` (translational diagonal average `trace(J M⁻¹ J^T) / 3`
/// at MuJoCo's `qpos0` reference pose) for every body.
pub(crate) fn compute_body_invweight0(model: &EngineModel, layout: &Layout) -> Vec<f64> {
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

    // 1. Static forward kinematics at qpos0.
    let mut xpos = vec![[0.0; 3]; nb];
    let mut xquat = vec![[1.0, 0.0, 0.0, 0.0]; nb];
    let mut xipos = vec![[0.0; 3]; nb];
    let mut ximat = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; nb];

    for body in 1..nb {
        let parent = layout.topology.parents()[body];
        let info = &model.bodies[body];
        let joint = model.joints.get(info.jntadr);
        let kind = joint.map_or(JointType::Hinge, |j| j.kind);
        let qa = layout.qadr[body] as usize;

        match kind {
            JointType::Free => {
                xpos[body] = [qpos0[qa], qpos0[qa + 1], qpos0[qa + 2]];
                xquat[body] =
                    quat_normalize([qpos0[qa + 3], qpos0[qa + 4], qpos0[qa + 5], qpos0[qa + 6]]);
            }
            JointType::Hinge => {
                let qp = xquat[parent];
                let qb = quat_normalize(info.quat);
                let j_axis = joint.map_or([0.0, 0.0, 1.0], |j| j.axis);
                let j_pos = joint.map_or([0.0; 3], |j| j.pos);
                let axis = normalize3(j_axis);
                let q_rel = quat_mul(qb, quat_from_axis_angle(axis, qpos0[qa]));
                let q = quat_normalize(quat_mul(qp, q_rel));
                let anchor = add3(
                    add3(xpos[parent], quat_rot(qp, info.pos)),
                    quat_rot(quat_mul(qp, qb), j_pos),
                );
                xpos[body] = sub3(anchor, quat_rot(q, j_pos));
                xquat[body] = q;
            }
            JointType::Slide => {
                let qp = xquat[parent];
                let qb = quat_normalize(info.quat);
                let q = quat_normalize(quat_mul(qp, qb));
                let j_axis = joint.map_or([0.0, 0.0, 1.0], |j| j.axis);
                let world_axis = quat_rot(q, normalize3(j_axis));
                let r = add3(quat_rot(qp, info.pos), scale3(world_axis, qpos0[qa]));
                xpos[body] = add3(xpos[parent], r);
                xquat[body] = q;
            }
            JointType::Ball => {
                let qp = xquat[parent];
                let qb = quat_normalize(info.quat);
                let j_pos = joint.map_or([0.0; 3], |j| j.pos);
                let q_ball =
                    quat_normalize([qpos0[qa], qpos0[qa + 1], qpos0[qa + 2], qpos0[qa + 3]]);
                let q = quat_normalize(quat_mul(quat_mul(qp, qb), q_ball));
                let anchor = add3(
                    add3(xpos[parent], quat_rot(qp, info.pos)),
                    quat_rot(quat_mul(qp, qb), j_pos),
                );
                xpos[body] = sub3(anchor, quat_rot(q, j_pos));
                xquat[body] = q;
            }
        }

        let q = xquat[body];
        xipos[body] = add3(xpos[body], quat_rot(q, info.ipos));
        ximat[body] = quat_to_mat3(quat_normalize(quat_mul(q, quat_normalize(info.iquat))));
    }

    // Subtree COMs leaves-to-root.
    let mut mass_sum = vec![0.0; nb];
    let mut com_sum = vec![[0.0; 3]; nb];
    for b in 1..nb {
        mass_sum[b] = model.bodies[b].mass;
        com_sum[b] = scale3(xipos[b], mass_sum[b]);
    }
    for b in (1..nb).rev() {
        let p = layout.topology.parents()[b];
        mass_sum[p] += mass_sum[b];
        com_sum[p] = add3(com_sum[p], com_sum[b]);
    }
    let mut subtree_com = vec![[0.0; 3]; nb];
    for b in 1..nb {
        subtree_com[b] = if mass_sum[b] > 0.0 {
            scale3(com_sum[b], 1.0 / mass_sum[b])
        } else {
            xpos[b]
        };
    }

    // 2. Per-body spatial inertias and per-DOF motion subspaces `cdof`.
    let mut crb = vec![[[0.0; 6]; 6]; nb];
    for b in 1..nb {
        let root = layout.topology.root_of()[b];
        crb[b] = spatial_inertia(model, xipos[b], ximat[b], b, subtree_com[root]);
    }
    for b in (1..nb).rev() {
        let p = layout.topology.parents()[b];
        if p > 0 {
            let child = crb[b];
            mat6_add_assign(&mut crb[p], &child);
        }
    }

    let mut cdof = vec![[0.0; 6]; nv];
    let unit_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for b in 1..nb {
        let info = &model.bodies[b];
        let Some(joint) = model.joints.get(info.jntadr) else {
            continue;
        };
        let root = layout.topology.root_of()[b];
        let origin = subtree_com[root];
        let qb = xquat[b];
        let xb = xpos[b];
        let da = joint.dofadr;

        match joint.kind {
            JointType::Free => {
                for k in 0..3 {
                    let e = unit_axes[k];
                    cdof[da + k] = [0.0, 0.0, 0.0, e[0], e[1], e[2]];
                }
                let offset = sub3(origin, xb);
                for k in 0..3 {
                    let axis = quat_rot(qb, unit_axes[k]);
                    let lin = cross3(axis, offset);
                    cdof[da + 3 + k] = [axis[0], axis[1], axis[2], lin[0], lin[1], lin[2]];
                }
            }
            JointType::Hinge => {
                let axis = quat_rot(qb, normalize3(joint.axis));
                let anchor = add3(xb, quat_rot(qb, joint.pos));
                let lin = cross3(axis, sub3(origin, anchor));
                cdof[da] = [axis[0], axis[1], axis[2], lin[0], lin[1], lin[2]];
            }
            JointType::Slide => {
                let axis = quat_rot(qb, normalize3(joint.axis));
                cdof[da] = [0.0, 0.0, 0.0, axis[0], axis[1], axis[2]];
            }
            JointType::Ball => {
                let anchor = add3(xb, quat_rot(qb, joint.pos));
                let offset = sub3(origin, anchor);
                for k in 0..3 {
                    let axis = quat_rot(qb, unit_axes[k]);
                    let lin = cross3(axis, offset);
                    cdof[da + k] = [axis[0], axis[1], axis[2], lin[0], lin[1], lin[2]];
                }
            }
        }
    }

    // 3. CRBA mass matrix M(qpos0) and Cholesky factor L.
    let dof_parents = layout.dof_parents();
    let mut mass = vec![vec![0.0; nv]; nv];
    for i in 0..nv {
        let b = model.dofs[i].body;
        let buf = mat6_mul_vec6(&crb[b], cdof[i]);
        mass[i][i] = dot6(cdof[i], buf) + model.dofs[i].armature;
        let mut parent = dof_parents[i];
        while let Some(j) = parent {
            let val = dot6(cdof[j], buf);
            mass[i][j] = val;
            mass[j][i] = val;
            parent = dof_parents[j];
        }
    }
    let chol_l = cholesky_factor(&mass);

    // 4. Translational diagonal average trace(J M⁻¹ J^T) / 3 at each body COM.
    for b in 1..nb {
        let root = layout.topology.root_of()[b];
        let offset = sub3(xipos[b], subtree_com[root]);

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
                    let c = cdof[d];
                    let col = add3([c[3], c[4], c[5]], cross3([c[0], c[1], c[2]], offset));
                    j_rows[0][d] = col[0];
                    j_rows[1][d] = col[1];
                    j_rows[2][d] = col[2];
                }
            }
            cur_body = layout.topology.parents()[cur_body];
        }

        let mut trace = 0.0;
        for row in &j_rows {
            let minv_j = cholesky_solve(&chol_l, row);
            let dot: f64 = row.iter().zip(&minv_j).map(|(a, b)| a * b).sum();
            trace += dot;
        }
        invw[b] = trace / 3.0;
    }
    invw
}

/// Evaluate MuJoCo's `solref`/`solimp` impedance `(k, b, imp)`.
pub(crate) fn eval_kbimp(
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
