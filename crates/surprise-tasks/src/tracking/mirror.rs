//! Robot-agnostic sagittal-plane (XZ) trajectory mirroring derived from [`Model`] geometry.
//!
//! Derives left/right joint pairings, 3D-axis mirror signs, tracked-body pairings, and goal-channel
//! affine transforms directly from a compiled [`Model`], then runs a deterministic forward-kinematics
//! (FK) symmetry self-test at construction time so mismatched URDF/MJCF link frames or joint axes
//! fail fast rather than corrupting training silently.

use crate::{Error, Result};
use burn::tensor::{Device, Int, Tensor, TensorData};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use std::collections::HashMap;
use surprise_lab::assets::Model;
use surprise_lab::assets::model::{Body, quat};

/// Sagittal-plane component signs for a 13-element tracked [`Body`] row:
/// `[pos(3), quat_wxyz(4), linvel(3), angvel(3)]`.
pub const BODY_MIRROR_SIGNS: [f32; 13] = [
    1.0, -1.0, 1.0, // pos: (x, -y, z)
    1.0, -1.0, 1.0, -1.0, // quat wxyz: (w, -x, y, -z)
    1.0, -1.0, 1.0, // linvel: (vx, -vy, vz)
    -1.0, 1.0, -1.0, // angvel: (-wx, wy, -wz)
];

const AXIS_ALIGN_MIN_DOT: f64 = 0.99;
/// Real CAD-exported humanoids can carry millimeter-scale lateral origin offsets (e.g. RP1's 3 mm
/// `base_link` offset) or sub-degree joint-axis rounding (e.g. PM01's 0.15 deg elbow X-axis).
/// These tolerances accept realistic CAD imperfections while rejecting wrong pairings/signs
/// (which produce ~0.2–3.14 rad orientation errors and >0.1 m position errors).
const FK_POS_TOL: f64 = 0.02;
const FK_ORI_TOL: f64 = 0.02;
const FK_LV_TOL: f64 = 0.05;
const FK_AV_TOL: f64 = 0.02;

/// Validated sagittal-plane mirror specification for a [`Model`].
#[derive(Clone, Debug, PartialEq)]
pub struct MirrorMap {
    /// Involution mapping each joint `j in 0..nj` to its mirrored counterpart.
    pub joint_perm: Vec<usize>,
    /// Per-joint mirror sign (`+1.0` or `-1.0`) derived from world-frame rest joint axes.
    pub joint_sign: Vec<f32>,
    /// Involution mapping each tracked body slot `b in 0..B` to its mirrored tracked slot.
    pub body_perm: Vec<usize>,
    /// Mirrored tracked-body slot for `model.torso` (equals `torso_tracked` for central torsos).
    pub torso_mirror_tracked: usize,
    /// Goal-channel permutation (`len == model.goal_channels()`).
    pub goal_perm: Vec<usize>,
    /// Goal-channel multiplicative sign (`len == model.goal_channels()`).
    pub goal_sign: Vec<f32>,
    /// Goal-channel additive bias handling asymmetric `default_pose` offsets (`len == model.goal_channels()`).
    pub goal_bias: Vec<f32>,
}

/// Device-resident lookup tables compiled from a [`MirrorMap`] for zero-sync per-env mirroring.
#[derive(Clone)]
pub struct GpuMirrorTables {
    map: MirrorMap,
    qpos_perm: Tensor<1, Int>,
    qpos_sign: Tensor<2>,
    qvel_perm: Tensor<1, Int>,
    qvel_sign: Tensor<2>,
    body_perm: Tensor<1, Int>,
    body_comp_sign: Tensor<3>,
    goal_perm: Tensor<1, Int>,
    goal_sign: Tensor<1>,
    goal_bias: Tensor<1>,
    goal_window_perm: Tensor<1, Int>,
    goal_window_sign: Tensor<2>,
    goal_window_bias: Tensor<2>,
}

impl MirrorMap {
    /// Automatically derives and FK-validates the sagittal-plane [`MirrorMap`] for `model`.
    pub fn from_model(model: &Model) -> Result<Self> {
        let nj = model.joints();
        if nj == 0 {
            return Err(Error::Invalid(format!(
                "cannot derive mirror map for `{}`: model has 0 joints",
                model.id
            )));
        }
        if model.tracked.is_empty() {
            return Err(Error::Invalid(format!(
                "cannot derive mirror map for `{}`: model has no tracked bodies",
                model.id
            )));
        }

        // 1. Pair joints by canonical left/right naming (falling back to owning link names when
        //    joint names carry numeric prefixes like `J00_HIP_PITCH_L` / `J06_HIP_PITCH_R`).
        let joint_names: Vec<String> = (0..nj).map(|j| model.joint_name(j).into_owned()).collect();
        let link_names: Vec<String> = model.links[1..].iter().map(|l| l.name.clone()).collect();
        let joint_perm = derive_joint_involution(&joint_names, &link_names, &model.id)?;

        // 2. Compute world-frame rest rotations so tilted/rotated parent frames are handled exactly.
        let mut rest_rot = vec![UnitQuaternion::<f64>::identity(); model.links.len()];
        for (i, link) in model.links.iter().enumerate().skip(1) {
            if link.parent >= i {
                return Err(Error::Invalid(format!(
                    "model `{}` link `{}` has non-topological parent {} >= {i}",
                    model.id, link.name, link.parent
                )));
            }
            rest_rot[i] = rest_rot[link.parent] * quat(&link.rotation);
        }

        // 3. Derive per-joint mirror signs from world-frame 3D joint axes (pseudovector mirror).
        let mut joint_sign = vec![1.0_f32; nj];
        for j in 0..nj {
            let k = joint_perm[j];
            let link_j = &model.links[j + 1];
            let link_k = &model.links[k + 1];
            let axis_j = Vector3::from(link_j.axis);
            let axis_k = Vector3::from(link_k.axis);
            if axis_j.norm() < 1e-6 || axis_k.norm() < 1e-6 {
                return Err(Error::Invalid(format!(
                    "model `{}` joint `{}` or `{}` has near-zero rotation axis",
                    model.id, joint_names[j], joint_names[k]
                )));
            }
            let world_j = (rest_rot[j + 1] * axis_j).normalize();
            let world_k = (rest_rot[k + 1] * axis_k).normalize();
            // Reflection M = diag(1, -1, 1) maps axial vectors as (ax, ay, az) -> (-ax, ay, -az).
            let mirrored_j = Vector3::new(-world_j.x, world_j.y, -world_j.z);
            let dot = mirrored_j.dot(&world_k);
            if dot.abs() < AXIS_ALIGN_MIN_DOT {
                return Err(Error::Invalid(format!(
                    "model `{}` joint pair (`{}`, `{}`) axes are not sagittal mirrors (|dot| = {:.4} < {AXIS_ALIGN_MIN_DOT})",
                    model.id,
                    joint_names[j],
                    joint_names[k],
                    dot.abs()
                )));
            }
            joint_sign[j] = if dot >= 0.0 { 1.0 } else { -1.0 };

            let vel_j = model.velocity_joints.get(j).copied().unwrap_or(false);
            let vel_k = model.velocity_joints.get(k).copied().unwrap_or(false);
            if vel_j != vel_k {
                return Err(Error::Invalid(format!(
                    "model `{}` joint pair (`{}`, `{}`) disagrees on velocity_joints ({vel_j} vs {vel_k})",
                    model.id, joint_names[j], joint_names[k]
                )));
            }
        }
        for j in 0..nj {
            let k = joint_perm[j];
            if (joint_sign[j] - joint_sign[k]).abs() > 1e-6 {
                return Err(Error::Invalid(format!(
                    "model `{}` joint pair (`{}`, `{}`) mirror signs are not symmetric ({} vs {})",
                    model.id, joint_names[j], joint_names[k], joint_sign[j], joint_sign[k]
                )));
            }
        }

        // 4. Pair tracked bodies by left/right name.
        let tracked_names: Vec<String> = model
            .tracked
            .iter()
            .map(|&id| model.links[id].name.clone())
            .collect();
        let body_perm = derive_involution(&tracked_names, "tracked body", &model.id)?;
        let torso_tracked = model
            .tracked
            .iter()
            .position(|&id| id == model.torso)
            .ok_or_else(|| {
                Error::Invalid(format!("model `{}` torso link is not tracked", model.id))
            })?;
        let torso_mirror_tracked = body_perm[torso_tracked];

        // 5. Build affine goal-channel mirror tables matching `motion::append_clip`.
        let gc = model.goal_channels();
        let mut goal_perm = Vec::with_capacity(gc);
        let mut goal_sign = Vec::with_capacity(gc);
        let mut goal_bias = Vec::with_capacity(gc);

        // 0..nj: q_j - offset_j (0 for velocity joints)
        // q'_j - offset_j = s_j * (q_k - offset_k) + (s_j * offset_k - offset_j)
        for j in 0..nj {
            let k = joint_perm[j];
            let s = joint_sign[j];
            let is_vel = model.velocity_joints.get(j).copied().unwrap_or(false);
            let bias = if is_vel {
                0.0
            } else {
                (f64::from(s) * model.offset[k] - model.offset[j]) as f32
            };
            goal_perm.push(k);
            goal_sign.push(s);
            goal_bias.push(bias);
        }
        // nj..2*nj: qvel[6 + j] * 0.2
        for j in 0..nj {
            goal_perm.push(nj + joint_perm[j]);
            goal_sign.push(joint_sign[j]);
            goal_bias.push(0.0);
        }
        // 2*nj..2*nj+10: [gravity(3), root_ang_vel(3), heading_lin_vel(3), root_z(1)]
        let tail_signs: [f32; 10] = [
            1.0, -1.0, 1.0, // projected gravity: (gx, -gy, gz)
            -1.0, 1.0, -1.0, // local root angular velocity: (-wx, wy, -wz)
            1.0, -1.0, 1.0, // yaw-heading linear velocity: (hx, -hy, hz)
            1.0, // root height z
        ];
        for (i, &s) in tail_signs.iter().enumerate() {
            goal_perm.push(2 * nj + i);
            goal_sign.push(s);
            goal_bias.push(0.0);
        }
        debug_assert_eq!(goal_perm.len(), gc);

        let map = Self {
            joint_perm,
            joint_sign,
            body_perm,
            torso_mirror_tracked,
            goal_perm,
            goal_sign,
            goal_bias,
        };
        map.verify_fk_symmetry(model)?;
        Ok(map)
    }

    /// Mirrors a MuJoCo-ordered `qpos` slice (`[px, py, pz, qw, qx, qy, qz, joints...]`).
    #[must_use]
    pub fn mirror_qpos(&self, qpos: &[f64]) -> Vec<f64> {
        let nj = self.joint_perm.len();
        debug_assert_eq!(qpos.len(), nj + 7);
        let mut out = vec![0.0; qpos.len()];
        out[0] = qpos[0];
        out[1] = -qpos[1];
        out[2] = qpos[2];
        out[3] = qpos[3];
        out[4] = -qpos[4];
        out[5] = qpos[5];
        out[6] = -qpos[6];
        for j in 0..nj {
            out[7 + j] = f64::from(self.joint_sign[j]) * qpos[7 + self.joint_perm[j]];
        }
        out
    }

    /// Mirrors a MuJoCo-ordered `qvel` slice (`[vx, vy, vz, wx, wy, wz, joint_vels...]`).
    #[must_use]
    pub fn mirror_qvel(&self, qvel: &[f64]) -> Vec<f64> {
        let nj = self.joint_perm.len();
        debug_assert_eq!(qvel.len(), nj + 6);
        let mut out = vec![0.0; qvel.len()];
        out[0] = qvel[0];
        out[1] = -qvel[1];
        out[2] = qvel[2];
        out[3] = -qvel[3];
        out[4] = qvel[4];
        out[5] = -qvel[5];
        for j in 0..nj {
            out[6 + j] = f64::from(self.joint_sign[j]) * qvel[6 + self.joint_perm[j]];
        }
        out
    }

    /// Mirrors a single [`Body`] kinematics state across the XZ sagittal plane.
    #[must_use]
    pub fn mirror_body(body: &Body) -> Body {
        let q = body.q;
        Body {
            p: Vector3::new(body.p.x, -body.p.y, body.p.z),
            q: UnitQuaternion::new_normalize(Quaternion::new(q.w, -q.i, q.j, -q.k)),
            v: Vector3::new(body.v.x, -body.v.y, body.v.z),
            w: Vector3::new(-body.w.x, body.w.y, -body.w.z),
        }
    }

    /// Runs a deterministic forward-kinematics check verifying `FK(mirror(qpos, qvel))` equals
    /// `mirror(FK(qpos, qvel))` across all tracked bodies.
    fn verify_fk_symmetry(&self, model: &Model) -> Result<()> {
        let nj = model.joints();
        let mut qpos = vec![0.0; model.qpos()];
        let mut qvel = vec![0.0; model.qvel()];

        qpos[0] = 0.37;
        qpos[1] = -0.52;
        qpos[2] = 0.81;
        let q_root = UnitQuaternion::new_normalize(Quaternion::new(0.87, 0.19, -0.27, 0.36));
        qpos[3] = q_root.w;
        qpos[4] = q_root.i;
        qpos[5] = q_root.j;
        qpos[6] = q_root.k;

        qvel[0] = 0.61;
        qvel[1] = -0.43;
        qvel[2] = 0.25;
        qvel[3] = 0.35;
        qvel[4] = -0.51;
        qvel[5] = 0.42;

        for j in 0..nj {
            let link = &model.links[j + 1];
            let seed = (j as f64) + 1.0;
            let angle = if link.limit[0] < link.limit[1] {
                let mid = 0.5 * (link.limit[0] + link.limit[1]);
                let half = 0.5 * (link.limit[1] - link.limit[0]);
                (mid + 0.35 * half * (0.73 * seed).sin()).clamp(link.limit[0], link.limit[1])
            } else {
                0.35 * (0.73 * seed).sin()
            };
            qpos[7 + j] = angle;
            qvel[6 + j] = 0.45 * (1.13 * seed).cos();
        }

        let orig = model.bodies(&qpos, &qvel);
        let qpos_m = self.mirror_qpos(&qpos);
        let qvel_m = self.mirror_qvel(&qvel);
        let fk_m = model.bodies(&qpos_m, &qvel_m);

        for (b, &link_id) in model.tracked.iter().enumerate() {
            let src_link_id = model.tracked[self.body_perm[b]];
            let expected = Self::mirror_body(&orig[src_link_id]);
            let actual = &fk_m[link_id];

            let pos_err = (actual.p - expected.p).norm();
            let dot = actual
                .q
                .coords
                .dot(&expected.q.coords)
                .abs()
                .clamp(0.0, 1.0);
            let ori_err = 2.0 * dot.acos();
            let lv_err = (actual.v - expected.v).norm();
            let av_err = (actual.w - expected.w).norm();

            if pos_err > FK_POS_TOL
                || ori_err > FK_ORI_TOL
                || lv_err > FK_LV_TOL
                || av_err > FK_AV_TOL
            {
                return Err(Error::Invalid(format!(
                    "model `{}` failed FK symmetry check on tracked body `{}` (paired with `{}`): pos_err={pos_err:.2e}, ori_err={ori_err:.2e}, lv_err={lv_err:.2e}, av_err={av_err:.2e}",
                    model.id, model.links[link_id].name, model.links[src_link_id].name
                )));
            }
        }
        Ok(())
    }

    /// Uploads this mirror map into device-resident GPU tables for zero-sync runtime mirroring.
    pub fn to_gpu(&self, device: &Device) -> Result<GpuMirrorTables> {
        let nj = self.joint_perm.len();
        let nq = nj + 7;
        let nv = nj + 6;
        let nb = self.body_perm.len();
        let gc = self.goal_perm.len();

        let mut qpos_perm_vals = Vec::with_capacity(nq);
        let mut qpos_sign_vals = Vec::with_capacity(nq);
        qpos_perm_vals.extend([0i32, 1, 2, 3, 4, 5, 6]);
        qpos_sign_vals.extend([1.0f32, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0]);
        for j in 0..nj {
            qpos_perm_vals.push(i32::try_from(7 + self.joint_perm[j])?);
            qpos_sign_vals.push(self.joint_sign[j]);
        }

        let mut qvel_perm_vals = Vec::with_capacity(nv);
        let mut qvel_sign_vals = Vec::with_capacity(nv);
        qvel_perm_vals.extend([0i32, 1, 2, 3, 4, 5]);
        qvel_sign_vals.extend([1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0]);
        for j in 0..nj {
            qvel_perm_vals.push(i32::try_from(6 + self.joint_perm[j])?);
            qvel_sign_vals.push(self.joint_sign[j]);
        }

        let body_perm_vals: Vec<i32> = self
            .body_perm
            .iter()
            .map(|&b| i32::try_from(b))
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let goal_perm_vals: Vec<i32> = self
            .goal_perm
            .iter()
            .map(|&c| i32::try_from(c))
            .collect::<std::result::Result<Vec<_>, _>>()?;

        const KNOTS: usize = 4;
        let mut gw_perm = Vec::with_capacity(KNOTS * gc);
        let mut gw_sign = Vec::with_capacity(KNOTS * gc);
        let mut gw_bias = Vec::with_capacity(KNOTS * gc);
        for knot in 0..KNOTS {
            let off = knot * gc;
            for c in 0..gc {
                gw_perm.push(i32::try_from(off + self.goal_perm[c])?);
                gw_sign.push(self.goal_sign[c]);
                gw_bias.push(self.goal_bias[c]);
            }
        }

        Ok(GpuMirrorTables {
            map: self.clone(),
            qpos_perm: Tensor::from_data(TensorData::new(qpos_perm_vals, [nq]), device),
            qpos_sign: Tensor::from_data(TensorData::new(qpos_sign_vals, [1, nq]), device),
            qvel_perm: Tensor::from_data(TensorData::new(qvel_perm_vals, [nv]), device),
            qvel_sign: Tensor::from_data(TensorData::new(qvel_sign_vals, [1, nv]), device),
            body_perm: Tensor::from_data(TensorData::new(body_perm_vals, [nb]), device),
            body_comp_sign: Tensor::from_data(
                TensorData::new(BODY_MIRROR_SIGNS.to_vec(), [1, 1, 13]),
                device,
            ),
            goal_perm: Tensor::from_data(TensorData::new(goal_perm_vals, [gc]), device),
            goal_sign: Tensor::from_data(TensorData::new(self.goal_sign.clone(), [gc]), device),
            goal_bias: Tensor::from_data(TensorData::new(self.goal_bias.clone(), [gc]), device),
            goal_window_perm: Tensor::from_data(TensorData::new(gw_perm, [KNOTS * gc]), device),
            goal_window_sign: Tensor::from_data(TensorData::new(gw_sign, [1, KNOTS * gc]), device),
            goal_window_bias: Tensor::from_data(TensorData::new(gw_bias, [1, KNOTS * gc]), device),
        })
    }
}

impl GpuMirrorTables {
    /// Underlying validated host [`MirrorMap`].
    #[must_use]
    pub fn map(&self) -> &MirrorMap {
        &self.map
    }

    /// Tracked-body permutation `[B]` (`I32`) for fused kernels.
    #[must_use]
    pub fn body_perm_host(&self) -> &[usize] {
        &self.map.body_perm
    }

    /// Mirrored tracked slot for the torso link.
    #[must_use]
    pub fn torso_mirror_tracked(&self) -> usize {
        self.map.torso_mirror_tracked
    }

    /// Goal-channel permutation `[goal_ch]` (`I32`) for fused observation kernels.
    #[must_use]
    pub fn goal_perm(&self) -> &Tensor<1, Int> {
        &self.goal_perm
    }

    /// Goal-channel sign `[goal_ch]` (`F32`) for fused observation kernels.
    #[must_use]
    pub fn goal_sign(&self) -> &Tensor<1> {
        &self.goal_sign
    }

    /// Goal-channel additive bias `[goal_ch]` (`F32`) for fused observation kernels.
    #[must_use]
    pub fn goal_bias(&self) -> &Tensor<1> {
        &self.goal_bias
    }

    /// Applies per-env sagittal mirroring to gathered reference `qpos` `[N, nq]`.
    #[must_use]
    pub fn apply_qpos(&self, qpos: Tensor<2>, mirrored: &Tensor<1, Int>) -> Tensor<2> {
        let dims = qpos.dims();
        let mir = qpos.clone().select(1, self.qpos_perm.clone()) * self.qpos_sign.clone();
        let mask = mirrored
            .clone()
            .not_equal_elem(0)
            .unsqueeze_dim::<2>(1)
            .expand(dims);
        qpos.mask_where(mask, mir)
    }

    /// Applies per-env sagittal mirroring to gathered reference `qvel` `[N, nv]`.
    #[must_use]
    pub fn apply_qvel(&self, qvel: Tensor<2>, mirrored: &Tensor<1, Int>) -> Tensor<2> {
        let dims = qvel.dims();
        let mir = qvel.clone().select(1, self.qvel_perm.clone()) * self.qvel_sign.clone();
        let mask = mirrored
            .clone()
            .not_equal_elem(0)
            .unsqueeze_dim::<2>(1)
            .expand(dims);
        qvel.mask_where(mask, mir)
    }

    /// Applies per-env sagittal mirroring to gathered tracked reference `bodies` `[N, B, 13]`.
    #[must_use]
    pub fn apply_bodies(&self, bodies: Tensor<3>, mirrored: &Tensor<1, Int>) -> Tensor<3> {
        let dims = bodies.dims();
        let mir = bodies.clone().select(1, self.body_perm.clone()) * self.body_comp_sign.clone();
        let mask = mirrored
            .clone()
            .not_equal_elem(0)
            .unsqueeze_dim::<2>(1)
            .unsqueeze_dim::<3>(2)
            .expand(dims);
        bodies.mask_where(mask, mir)
    }

    /// Applies per-env sagittal mirroring to gathered 4-knot static `goal` `[N, 4 * goal_ch]`.
    #[must_use]
    pub fn apply_goal_window(&self, goal: Tensor<2>, mirrored: &Tensor<1, Int>) -> Tensor<2> {
        let dims = goal.dims();
        let mir = goal.clone().select(1, self.goal_window_perm.clone())
            * self.goal_window_sign.clone()
            + self.goal_window_bias.clone();
        let mask = mirrored
            .clone()
            .not_equal_elem(0)
            .unsqueeze_dim::<2>(1)
            .expand(dims);
        goal.mask_where(mask, mir)
    }
}

fn derive_joint_involution(
    joint_names: &[String],
    link_names: &[String],
    robot_id: &str,
) -> Result<Vec<usize>> {
    let mut joint_idx: HashMap<&str, usize> = HashMap::with_capacity(joint_names.len());
    for (i, name) in joint_names.iter().enumerate() {
        if joint_idx.insert(name.as_str(), i).is_some() {
            return Err(Error::Invalid(format!(
                "model `{robot_id}` has duplicate joint name `{name}`"
            )));
        }
    }
    let mut link_idx: HashMap<&str, usize> = HashMap::with_capacity(link_names.len());
    for (i, name) in link_names.iter().enumerate() {
        link_idx.insert(name.as_str(), i);
    }

    let mut perm = vec![0usize; joint_names.len()];
    for (i, jname) in joint_names.iter().enumerate() {
        if let Some(swapped) = swap_lr_name(jname, &joint_idx) {
            let Some(&k) = joint_idx.get(swapped.as_str()) else {
                return Err(Error::Invalid(format!(
                    "model `{robot_id}` joint `{jname}` has no mirrored counterpart `{swapped}`"
                )));
            };
            perm[i] = k;
        } else if let Some(swapped_link) = swap_lr_name(&link_names[i], &link_idx) {
            let Some(&k) = link_idx.get(swapped_link.as_str()) else {
                return Err(Error::Invalid(format!(
                    "model `{robot_id}` joint `{jname}` (link `{}`) has no mirrored counterpart link `{swapped_link}`",
                    link_names[i]
                )));
            };
            perm[i] = k;
        } else {
            perm[i] = i;
        }
    }

    for (i, &k) in perm.iter().enumerate() {
        if perm[k] != i {
            return Err(Error::Invalid(format!(
                "model `{robot_id}` joint mirror mapping is not an involution at `{}` -> `{}` -> `{}`",
                joint_names[i], joint_names[k], joint_names[perm[k]]
            )));
        }
    }
    Ok(perm)
}

fn derive_involution(names: &[String], kind: &str, robot_id: &str) -> Result<Vec<usize>> {
    let mut index_by_name: HashMap<&str, usize> = HashMap::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        if index_by_name.insert(name.as_str(), i).is_some() {
            return Err(Error::Invalid(format!(
                "model `{robot_id}` has duplicate {kind} name `{name}`"
            )));
        }
    }

    let mut perm = vec![0usize; names.len()];
    for (i, name) in names.iter().enumerate() {
        if let Some(swapped) = swap_lr_name(name, &index_by_name) {
            let Some(&k) = index_by_name.get(swapped.as_str()) else {
                return Err(Error::Invalid(format!(
                    "model `{robot_id}` {kind} `{name}` has no mirrored counterpart `{swapped}`"
                )));
            };
            perm[i] = k;
        } else {
            perm[i] = i;
        }
    }

    for (i, &k) in perm.iter().enumerate() {
        if perm[k] != i {
            return Err(Error::Invalid(format!(
                "model `{robot_id}` {kind} mirror mapping is not an involution at `{}` -> `{}` -> `{}`",
                names[i], names[k], names[perm[k]]
            )));
        }
    }
    Ok(perm)
}

/// Attempts to produce the sagittal-mirror counterpart of `name`.
///
/// First replaces explicit `left`/`right` tokens (preserving case); if none exist, falls back to
/// unambiguous single-letter `l`/`r` prefix/suffix tokens only when the swapped target is present
/// in `known`. Returns `None` for central (self-mirrored) names.
fn swap_lr_name(name: &str, known: &HashMap<&str, usize>) -> Option<String> {
    if let Some(swapped) = swap_word_tokens(name) {
        return Some(swapped);
    }
    swap_short_lr_tokens(name, known)
}

fn is_sep(b: u8) -> bool {
    matches!(b, b'_' | b'-' | b'.' | b'/')
}

fn swap_word_tokens(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 2);
    let mut i = 0;
    let mut changed = false;

    while i < len {
        let prev_ok = i == 0 || is_sep(bytes[i - 1]);
        if prev_ok && let Some((matched, replacement)) = match_lr_word(&name[i..]) {
            let next_i = i + matched;
            let next_ok = next_i == len
                || is_sep(bytes[next_i])
                || bytes[next_i].is_ascii_uppercase()
                || bytes[next_i].is_ascii_digit();
            if next_ok {
                out.push_str(replacement);
                i = next_i;
                changed = true;
                continue;
            }
        }
        let ch = name[i..].chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

fn match_lr_word(slice: &str) -> Option<(usize, &'static str)> {
    const PAIRS: [(&str, &str); 6] = [
        ("left", "right"),
        ("right", "left"),
        ("Left", "Right"),
        ("Right", "Left"),
        ("LEFT", "RIGHT"),
        ("RIGHT", "LEFT"),
    ];
    for (pat, rep) in PAIRS {
        if slice.starts_with(pat) {
            return Some((pat.len(), rep));
        }
    }
    None
}

fn swap_short_lr_tokens(name: &str, known: &HashMap<&str, usize>) -> Option<String> {
    const PREFIXES: [(&str, &str); 4] = [("l_", "r_"), ("r_", "l_"), ("L_", "R_"), ("R_", "L_")];
    for (pat, rep) in PREFIXES {
        if let Some(rest) = name.strip_prefix(pat) {
            let candidate = format!("{rep}{rest}");
            if known.contains_key(candidate.as_str()) {
                return Some(candidate);
            }
        }
    }
    const SUFFIXES: [(&str, &str); 4] = [("_l", "_r"), ("_r", "_l"), ("_L", "_R"), ("_R", "_L")];
    for (pat, rep) in SUFFIXES {
        if let Some(stem) = name.strip_suffix(pat) {
            let candidate = format!("{stem}{rep}");
            if known.contains_key(candidate.as_str()) {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::motion::MotionLibrary;
    use std::path::Path;
    use surprise_engine::layout::Layout;
    use surprise_lab::assets::RobotSpec;
    use surprise_model::{EngineModel, RobotProfile};

    #[test]
    fn g1_mirror_map_passes_fk_and_matches_goal_mirror() -> Result<()> {
        let model = Model::new()?;
        let map = MirrorMap::from_model(&model)?;
        assert_eq!(map.joint_perm.len(), model.joints());
        assert_eq!(map.body_perm.len(), model.tracked.len());
        assert_eq!(
            map.torso_mirror_tracked,
            model
                .tracked
                .iter()
                .position(|&id| id == model.torso)
                .unwrap()
        );

        // Build a synthetic 50 Hz clip and compare mirrored MotionLibrary goals against GPU mirror.
        let device = Device::default();
        let nj = model.joints();
        let mut orig_poses = Vec::new();
        let mut mir_poses = Vec::new();
        for t in 0..8 {
            let tf = t as f64 * 0.05;
            let mut q = vec![0.0; model.qpos()];
            q[0] = 0.2 * tf;
            q[1] = 0.15 * tf - 0.1;
            q[2] = 0.78 + 0.02 * tf.sin();
            let qr = UnitQuaternion::from_euler_angles(0.08 * tf.sin(), -0.05 * tf.cos(), 0.3 * tf);
            q[3] = qr.w;
            q[4] = qr.i;
            q[5] = qr.j;
            q[6] = qr.k;
            for j in 0..nj {
                q[7 + j] = model.offset[j] + 0.12 * (tf + 0.4 * (j as f64 + 1.0)).sin();
            }
            mir_poses.push(map.mirror_qpos(&q));
            orig_poses.push(q);
        }

        let lib_orig = MotionLibrary::from_poses(&[("orig", orig_poses)], &model, &device)?;
        let lib_mir = MotionLibrary::from_poses(&[("mir", mir_poses)], &model, &device)?;
        let gpu = map.to_gpu(&device)?;

        let n = usize::try_from(lib_orig.frames)?;
        let all_mir: Tensor<1, Int> = Tensor::ones([n], &device);

        let qpos_got = gpu
            .apply_qpos(lib_orig.qpos.clone(), &all_mir)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let qpos_exp = lib_mir
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        for (a, b) in qpos_got.iter().zip(&qpos_exp) {
            assert!((a - b).abs() < 1e-4, "qpos mismatch: {a} vs {b}");
        }

        let qvel_got = gpu
            .apply_qvel(lib_orig.qvel.clone(), &all_mir)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let qvel_exp = lib_mir
            .qvel
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        for (a, b) in qvel_got.iter().zip(&qvel_exp) {
            assert!((a - b).abs() < 1e-3, "qvel mismatch: {a} vs {b}");
        }

        let bodies_got = gpu
            .apply_bodies(lib_orig.bodies.clone(), &all_mir)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let bodies_exp = lib_mir
            .bodies
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        for idx in 0..n * model.tracked.len() {
            let off = idx * 13;
            for c in 0..3 {
                assert!(
                    (bodies_got[off + c] - bodies_exp[off + c]).abs() < 1e-4,
                    "body pos mismatch at {idx}:{c}"
                );
            }
            // Quaternions q and -q represent identical rotations.
            let dot: f32 = (0..4)
                .map(|c| bodies_got[off + 3 + c] * bodies_exp[off + 3 + c])
                .sum();
            assert!(dot.abs() > 0.9999, "body quat mismatch at {idx}: dot={dot}");
            for c in 7..13 {
                assert!(
                    (bodies_got[off + c] - bodies_exp[off + c]).abs() < 1e-3,
                    "body vel mismatch at {idx}:{c}: {} vs {}",
                    bodies_got[off + c],
                    bodies_exp[off + c]
                );
            }
        }

        // Verify single-knot goal affine mirror matches MotionLibrary::from_poses on mirrored poses.
        let gc = model.goal_channels();
        let goal_orig_4 = Tensor::cat(
            vec![
                lib_orig.goal.clone(),
                lib_orig.goal.clone(),
                lib_orig.goal.clone(),
                lib_orig.goal.clone(),
            ],
            1,
        );
        let goal_got = gpu
            .apply_goal_window(goal_orig_4, &all_mir)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let goal_exp = lib_mir
            .goal
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        for f in 0..n {
            for c in 0..gc {
                let got = goal_got[f * 4 * gc + c];
                let exp = goal_exp[f * gc + c];
                assert!(
                    (got - exp).abs() < 1e-3,
                    "goal mismatch at frame={f} ch={c}: got={got}, exp={exp}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn exported_humanoid_models_auto_derive_valid_mirror_maps() -> Result<()> {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models_dir = ws.join("runs/models");
        if !models_dir.is_dir() {
            return Ok(());
        }
        for id in ["rp1", "rpo", "a3", "dr02_std", "dr02_pro", "pm01", "g1"] {
            let json_path = models_dir.join(format!("{id}.json"));
            if !json_path.is_file() {
                continue;
            }
            let raw = std::fs::read_to_string(&json_path)?;
            let em: EngineModel =
                serde_json::from_str(&raw).map_err(|e| Error::Invalid(e.to_string()))?;
            let profile =
                RobotProfile::load_from_path(ws.join(format!("configs/robots/{id}.toml")))
                    .map_err(|e| Error::Invalid(e.to_string()))?;
            let layout = Layout::from_model(&em, &profile.robot.com_body)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            let tracked_refs: Vec<&str> = profile
                .tracking
                .tracked_bodies
                .iter()
                .map(String::as_str)
                .collect();
            let spec = RobotSpec::from_engine_model(&em, &layout, &tracked_refs)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            let model = Model::from_spec(&spec).map_err(|e| Error::Invalid(e.to_string()))?;
            let map = MirrorMap::from_model(&model)?;
            assert_eq!(map.joint_perm.len(), model.joints(), "{id} joint count");
            assert_eq!(map.body_perm.len(), model.tracked.len(), "{id} body count");
            // RP1 specifically has opposing hip_pitch/knee axes (`-1.0`) and same ankle_pitch (`+1.0`).
            if id == "rp1" {
                let l_hp = (0..model.joints())
                    .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
                    .unwrap();
                let l_knee = (0..model.joints())
                    .find(|&j| model.joint_name(j) == "left_knee_joint")
                    .unwrap();
                let l_ap = (0..model.joints())
                    .find(|&j| model.joint_name(j) == "left_ankle_pitch_joint")
                    .unwrap();
                assert_eq!(map.joint_sign[l_hp], -1.0, "rp1 hip_pitch flips sign");
                assert_eq!(map.joint_sign[l_knee], -1.0, "rp1 knee flips sign");
                assert_eq!(map.joint_sign[l_ap], 1.0, "rp1 ankle_pitch preserves sign");
            }
        }
        Ok(())
    }
}
