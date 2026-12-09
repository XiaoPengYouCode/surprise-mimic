//! CPU forward kinematics for an arbitrary `Layout`, used as the reference for
//! the CubeCL kernels and checked against MuJoCo.

use nabla_layout::Layout;
use nabla_model::EngineModel;
use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};

#[derive(Clone, Debug, PartialEq)]
pub struct Kinematics {
    pub xpos: Vec<[f64; 3]>,
    pub xquat: Vec<[f64; 4]>,
    pub cvel: Vec<[f64; 6]>,
    pub subtree_com: Vec<[f64; 3]>,
}

fn quat(v: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(v[0], v[1], v[2], v[3]))
}

fn wxyz(q: UnitQuaternion<f64>) -> [f64; 4] {
    [q.w, q.i, q.j, q.k]
}

fn vec3(v: [f64; 3]) -> Vector3<f64> {
    Vector3::new(v[0], v[1], v[2])
}

pub fn forward(model: &EngineModel, layout: &Layout, qpos: &[f64], qvel: &[f64]) -> Kinematics {
    let nb = model.bodies.len();
    let mut xpos = vec![[0.0; 3]; nb];
    let mut xquat = vec![[1.0, 0.0, 0.0, 0.0]; nb];
    let mut w = vec![Vector3::zeros(); nb];
    let mut v = vec![Vector3::zeros(); nb];

    // World body.
    xpos[0] = [0.0; 3];
    xquat[0] = [1.0, 0.0, 0.0, 0.0];

    for body in 1..nb {
        let parent = layout.topology.parents()[body];
        if body == 1 {
            xpos[body] = [qpos[0], qpos[1], qpos[2]];
            let q = quat([qpos[3], qpos[4], qpos[5], qpos[6]]);
            xquat[body] = wxyz(q);
            v[body] = Vector3::new(qvel[0], qvel[1], qvel[2]);
            w[body] = q * Vector3::new(qvel[3], qvel[4], qvel[5]);
            continue;
        }

        let qp = quat(xquat[parent]);
        let r = qp * vec3(model.bodies[body].pos);
        let qb = quat(model.bodies[body].quat);
        let axis = Unit::new_normalize(vec3(layout.axis[body].map(|x| x as f64)));
        let angle = qpos[layout.qadr[body] as usize];
        let q = qp * qb * UnitQuaternion::from_axis_angle(&axis, angle);
        let x = vec3(xpos[parent]) + r;
        xpos[body] = [x.x, x.y, x.z];
        xquat[body] = wxyz(q);
        w[body] = w[parent] + (qp * qb * axis.into_inner()) * qvel[layout.dadr[body] as usize];
        v[body] = v[parent] + w[parent].cross(&r);
    }

    // Subtree masses and COM sums, leaves to root.
    let mut mass = vec![0.0; nb];
    let mut com_sum = vec![Vector3::zeros(); nb];
    for body in 1..nb {
        let q = quat(xquat[body]);
        let c = vec3(xpos[body]) + q * vec3(model.bodies[body].ipos);
        mass[body] = model.bodies[body].mass;
        com_sum[body] = c * mass[body];
    }
    for body in (1..nb).rev() {
        let parent = layout.topology.parents()[body];
        mass[parent] += mass[body];
        let child_sum = com_sum[body];
        com_sum[parent] += child_sum;
    }
    let mut subtree_com = vec![[0.0; 3]; nb];
    for body in 1..nb {
        let c = com_sum[body] / mass[body];
        subtree_com[body] = [c.x, c.y, c.z];
    }
    subtree_com[0] = subtree_com[1];

    // MuJoCo cvel: [W; V + W x (subtree_com_root - X)].
    let root_com = vec3(subtree_com[1]);
    let mut cvel = vec![[0.0; 6]; nb];
    for body in 1..nb {
        let u = w[body].cross(&(root_com - vec3(xpos[body])));
        let value = v[body] + u;
        cvel[body] = [w[body].x, w[body].y, w[body].z, value.x, value.y, value.z];
    }

    Kinematics {
        xpos,
        xquat,
        cvel,
        subtree_com,
    }
}
