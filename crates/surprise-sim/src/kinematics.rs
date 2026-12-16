//! CPU forward kinematics for an arbitrary [`Layout`], supporting single-tree
//! and multi-tree forests with free, hinge, and slide joints.

use nalgebra::{Matrix3, Quaternion, Unit, UnitQuaternion, Vector3};
use surprise_layout::Layout;
use surprise_model::{EngineModel, JointType};

#[derive(Clone, Debug, PartialEq)]
pub struct Kinematics {
    pub xpos: Vec<[f64; 3]>,
    pub xquat: Vec<[f64; 4]>,
    pub xipos: Vec<[f64; 3]>,
    pub ximat: Vec<[[f64; 3]; 3]>,
    pub cvel: Vec<[f64; 6]>,
    pub subtree_com: Vec<[f64; 3]>,
    /// World-frame geom positions.
    pub geom_xpos: Vec<[f64; 3]>,
    /// World-frame geom orientation matrices (row-major 3x3).
    pub geom_xmat: Vec<[[f64; 3]; 3]>,
}

pub(crate) fn quat(v: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(v[0], v[1], v[2], v[3]))
}

pub(crate) fn wxyz(q: UnitQuaternion<f64>) -> [f64; 4] {
    [q.w, q.i, q.j, q.k]
}

pub(crate) fn vec3(v: [f64; 3]) -> Vector3<f64> {
    Vector3::new(v[0], v[1], v[2])
}

pub(crate) fn mat3_to_rows(m: Matrix3<f64>) -> [[f64; 3]; 3] {
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

pub(crate) fn rows_to_mat3(r: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::new(
        r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2],
    )
}

pub fn forward(model: &EngineModel, layout: &Layout, qpos: &[f64], qvel: &[f64]) -> Kinematics {
    let nb = model.bodies.len();
    let mut xpos = vec![[0.0; 3]; nb];
    let mut xquat = vec![[1.0, 0.0, 0.0, 0.0]; nb];
    let mut xipos = vec![[0.0; 3]; nb];
    let mut ximat = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; nb];
    let mut w = vec![Vector3::zeros(); nb];
    let mut v = vec![Vector3::zeros(); nb];

    for body in 1..nb {
        let parent = layout.topology.parents()[body];
        let info = &model.bodies[body];
        let joint = model.joints.get(info.jntadr);
        let kind = joint.map_or(JointType::Hinge, |j| j.kind);

        match kind {
            JointType::Free => {
                let qa = layout.qadr[body] as usize;
                let da = layout.dadr[body] as usize;
                xpos[body] = [qpos[qa], qpos[qa + 1], qpos[qa + 2]];
                let q = quat([qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]]);
                xquat[body] = wxyz(q);
                v[body] = Vector3::new(qvel[da], qvel[da + 1], qvel[da + 2]);
                w[body] = q * Vector3::new(qvel[da + 3], qvel[da + 4], qvel[da + 5]);
            }
            JointType::Hinge => {
                let qp = quat(xquat[parent]);
                let r = qp * vec3(info.pos);
                let qb = quat(info.quat);
                let j_axis = joint.map_or([0.0, 0.0, 1.0], |j| j.axis);
                let j_pos = joint.map_or([0.0; 3], |j| j.pos);
                let axis = Unit::new_normalize(vec3(j_axis));
                let angle = qpos[layout.qadr[body] as usize];
                let q_rel = qb * UnitQuaternion::from_axis_angle(&axis, angle);
                let q = qp * q_rel;
                // Account for optional non-zero joint anchor offset in body frame.
                let anchor_world = vec3(xpos[parent]) + r + (qp * qb) * vec3(j_pos);
                let x = anchor_world - q * vec3(j_pos);
                xpos[body] = [x.x, x.y, x.z];
                xquat[body] = wxyz(q);

                let world_axis = (qp * qb) * axis.into_inner();
                let qd = qvel[layout.dadr[body] as usize];
                w[body] = w[parent] + world_axis * qd;
                v[body] = v[parent]
                    + w[parent].cross(&(x - vec3(xpos[parent])))
                    + (world_axis * qd).cross(&(x - anchor_world));
            }
            JointType::Slide => {
                let qp = quat(xquat[parent]);
                let qb = quat(info.quat);
                let q = qp * qb;
                let j_axis = joint.map_or([0.0, 0.0, 1.0], |j| j.axis);
                let world_axis = q * vec3(j_axis).normalize();
                let disp = qpos[layout.qadr[body] as usize];
                let r = qp * vec3(info.pos) + world_axis * disp;
                let x = vec3(xpos[parent]) + r;
                xpos[body] = [x.x, x.y, x.z];
                xquat[body] = wxyz(q);

                let qd = qvel[layout.dadr[body] as usize];
                w[body] = w[parent];
                v[body] = v[parent] + w[parent].cross(&r) + world_axis * qd;
            }
            JointType::Ball => {
                let qp = quat(xquat[parent]);
                let r = qp * vec3(info.pos);
                let qb = quat(info.quat);
                let j_pos = joint.map_or([0.0; 3], |j| j.pos);
                let qa = layout.qadr[body] as usize;
                let da = layout.dadr[body] as usize;
                let q_ball = quat([qpos[qa], qpos[qa + 1], qpos[qa + 2], qpos[qa + 3]]);
                let q = qp * qb * q_ball;
                let anchor_world = vec3(xpos[parent]) + r + (qp * qb) * vec3(j_pos);
                let x = anchor_world - q * vec3(j_pos);
                xpos[body] = [x.x, x.y, x.z];
                xquat[body] = wxyz(q);
                let w_rel = q * Vector3::new(qvel[da], qvel[da + 1], qvel[da + 2]);
                w[body] = w[parent] + w_rel;
                v[body] = v[parent]
                    + w[parent].cross(&(x - vec3(xpos[parent])))
                    + w_rel.cross(&(x - anchor_world));
            }
        }

        let q = quat(xquat[body]);
        let c = vec3(xpos[body]) + q * vec3(info.ipos);
        xipos[body] = [c.x, c.y, c.z];
        let imat = (q * quat(info.iquat)).to_rotation_matrix().into_inner();
        ximat[body] = mat3_to_rows(imat);
    }

    // Subtree masses and COM sums, leaves to root.
    let mut mass = vec![0.0; nb];
    let mut com_sum = vec![Vector3::zeros(); nb];
    for body in 1..nb {
        mass[body] = model.bodies[body].mass;
        com_sum[body] = vec3(xipos[body]) * mass[body];
    }
    for body in (1..nb).rev() {
        let parent = layout.topology.parents()[body];
        mass[parent] += mass[body];
        let child_sum = com_sum[body];
        com_sum[parent] += child_sum;
    }
    let mut subtree_com = vec![[0.0; 3]; nb];
    for body in 1..nb {
        if mass[body] > 0.0 {
            let c = com_sum[body] / mass[body];
            subtree_com[body] = [c.x, c.y, c.z];
        } else {
            subtree_com[body] = xpos[body];
        }
    }
    if mass[0] > 0.0 {
        let c0 = com_sum[0] / mass[0];
        subtree_com[0] = [c0.x, c0.y, c0.z];
    } else if nb > 1 {
        subtree_com[0] = subtree_com[1];
    }

    // MuJoCo cvel: [W; V + W x (subtree_com[root_of[b]] - X)].
    let mut cvel = vec![[0.0; 6]; nb];
    for body in 1..nb {
        let root = layout.topology.root_of()[body];
        let root_com = vec3(subtree_com[root]);
        let u = w[body].cross(&(root_com - vec3(xpos[body])));
        let value = v[body] + u;
        cvel[body] = [w[body].x, w[body].y, w[body].z, value.x, value.y, value.z];
    }

    // World-frame geom poses.
    let mut geom_xpos = Vec::with_capacity(model.geoms.len());
    let mut geom_xmat = Vec::with_capacity(model.geoms.len());
    for g in &model.geoms {
        let b = g.body;
        let qb = quat(xquat[b]);
        let p = vec3(xpos[b]) + qb * vec3(g.pos);
        let qg = qb * quat(g.quat);
        geom_xpos.push([p.x, p.y, p.z]);
        geom_xmat.push(mat3_to_rows(qg.to_rotation_matrix().into_inner()));
    }

    Kinematics {
        xpos,
        xquat,
        xipos,
        ximat,
        cvel,
        subtree_com,
        geom_xpos,
        geom_xmat,
    }
}
