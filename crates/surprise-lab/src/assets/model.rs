use crate::Result;
use crate::assets::robot::{
    ClearanceBox, FootCapsule, ModelCamera, RobotSpec, resolve_link_by_name,
};
use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};
use std::borrow::Cow;
use surprise_model::{Camera, parse_mjcf_cameras};

pub use crate::assets::robot::{G1_JOINTS as JOINTS, G1_TRACKED_BODIES as BODY_NAMES, Link};

pub fn quat<T: Copy + Into<f64>>(v: &[T]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(
        v[0].into(),
        v[1].into(),
        v[2].into(),
        v[3].into(),
    ))
}
pub fn wxyz(q: UnitQuaternion<f64>) -> [f64; 4] {
    [q.w, q.i, q.j, q.k]
}

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub links: Vec<Link>,
    feet: Vec<FootCapsule>,
    pub tracked: Vec<usize>,
    /// Link index used as the torso reference by observations and rewards.
    pub torso: usize,
    pub offset: Vec<f64>,
    pub scale: Vec<f64>,
    pub control: [Vec<f64>; 2],
    pub soft: [Vec<f64>; 2],
    pub velocity_joints: Vec<bool>,
    /// Optional SurprisePO target step size (rad) override for position-controlled joints.
    pub position_step_delta: Option<f64>,
    /// Optional SurprisePO target step size (rad/s) override for velocity-controlled joints.
    pub velocity_step_delta: Option<f64>,
    /// Upper-body / torso collision primitives checked for unwanted floor contact.
    pub clearance_boxes: Vec<ClearanceBox>,
    /// Non-foot lower-limb collision capsules (`leads_to_foot` links).
    limb_capsules: Vec<FootCapsule>,
    /// Geometric height ratio relative to a full-scale humanoid (`1.0` for G1, `~0.18` for Beni).
    pub height_scale: f64,
    /// For each policy action `a in 0..num_actions`, the 0-based joint index it drives.
    pub actuated_joint_indices: Vec<usize>,
    /// For each policy action `a in 0..num_actions`, the simulator actuator slot (`0..num_actuators`).
    pub actuator_slots: Vec<usize>,
    /// Total simulator actuator slots (`EngineModel::nu()`).
    pub num_actuators: usize,
    /// Optional nominal standing root Z height from MJCF keyframe (`init_qpos[2]`).
    pub init_root_z: Option<f64>,
    /// True when the robot has closed-chain `<equality>` constraints.
    pub has_closed_chain: bool,
    pub cameras: Vec<ModelCamera>,
}
#[derive(Clone, Copy, Default)]
pub struct Body {
    pub p: Vector3<f64>,
    pub q: UnitQuaternion<f64>,
    pub v: Vector3<f64>,
    pub w: Vector3<f64>,
}
impl Body {
    pub fn components(&self) -> impl Iterator<Item = f64> + '_ {
        self.p
            .iter()
            .copied()
            .chain(wxyz(self.q))
            .chain(self.v.iter().copied())
            .chain(self.w.iter().copied())
    }
}

impl Model {
    /// Build the G1 model. Equivalent to `from_spec(&RobotSpec::g1()?)`.
    pub fn new() -> Result<Self> {
        Self::from_spec(&RobotSpec::g1()?)
    }

    /// Build a robot model of arbitrary joint count from a [`RobotSpec`].
    pub fn from_spec(spec: &RobotSpec) -> Result<Self> {
        let nj = spec.joints;
        if nj == 0
            || spec.links.len() != nj + 1
            || spec.default_pose.len() != nj
            || spec.torso >= spec.links.len()
            || spec.tracked.is_empty()
            || spec.tracked.iter().any(|&id| id >= spec.links.len())
        {
            return Err(crate::Error::Invalid(format!(
                "invalid robot geometry: {} joints, {} links",
                spec.joints,
                spec.links.len()
            )));
        }
        if let Some(scales) = &spec.action_scales
            && (scales.len() != nj || scales.iter().any(|s| !s.is_finite() || *s <= 0.0))
        {
            return Err(crate::Error::Invalid(format!(
                "invalid explicit action_scales for robot `{}`: expected {nj} finite positive entries",
                spec.id
            )));
        }
        if let Some(margin) = spec.ctrl_limit_scale_margin
            && (!margin.is_finite() || margin < 0.0)
        {
            return Err(crate::Error::Invalid(format!(
                "invalid ctrl_limit_scale_margin for robot `{}`: expected finite non-negative value, got {margin}",
                spec.id
            )));
        }
        let mut offset = vec![0.; nj];
        let mut scale = vec![0.; nj];
        let mut ctrl_lo = vec![0.; nj];
        let mut ctrl_hi = vec![0.; nj];
        let mut soft_lo = vec![0.; nj];
        let mut soft_hi = vec![0.; nj];
        for (i, j) in spec.links[1..].iter().enumerate() {
            let is_vel = spec.velocity_joints.get(i).copied().unwrap_or(false);
            offset[i] = if is_vel { 0.0 } else { spec.default_pose[i] };
            scale[i] = if let Some(scales) = &spec.action_scales {
                scales[i]
            } else if j.stiffness > 1e-6 && j.effort > 1e-6 {
                0.25 * j.effort / j.stiffness
            } else {
                let arm = j.armature.max(1e-4);
                0.25 * j.effort / (arm * (10. * std::f64::consts::TAU).powi(2))
            };
            if is_vel {
                // Match mjlab actions.py (clip=None): no artificial ctrl clamp; actuator forcerange enforces torque limits.
                ctrl_lo[i] = -1.0e6;
                ctrl_hi[i] = 1.0e6;
                soft_lo[i] = -1.0e6;
                soft_hi[i] = 1.0e6;
            } else {
                if let Some(margin_scales) = spec.ctrl_limit_scale_margin {
                    ctrl_lo[i] = j.limit[0] - margin_scales * scale[i];
                    ctrl_hi[i] = j.limit[1] + margin_scales * scale[i];
                } else {
                    ctrl_lo[i] = -1.0e6;
                    ctrl_hi[i] = 1.0e6;
                }
                let margin = (j.limit[1] - j.limit[0]) * 0.05;
                soft_lo[i] = j.limit[0] + margin;
                soft_hi[i] = j.limit[1] - margin;
            }
        }
        let velocity_joints = if spec.velocity_joints.len() == nj {
            spec.velocity_joints.clone()
        } else {
            vec![false; nj]
        };
        let actuated_joint_indices = if spec.actuated_joint_indices.is_empty() {
            (0..nj).collect()
        } else {
            if spec.actuated_joint_indices.iter().any(|&j| j >= nj) {
                return Err(crate::Error::Invalid(format!(
                    "actuated_joint_indices out of range for `{}` (joints={nj})",
                    spec.id
                )));
            }
            spec.actuated_joint_indices.clone()
        };
        let actuator_slots = if spec.actuator_slots.is_empty() {
            (0..actuated_joint_indices.len()).collect()
        } else {
            if spec.actuator_slots.len() != actuated_joint_indices.len() {
                return Err(crate::Error::Invalid(format!(
                    "actuator_slots len {} != actuated_joint_indices len {}",
                    spec.actuator_slots.len(),
                    actuated_joint_indices.len()
                )));
            }
            spec.actuator_slots.clone()
        };
        let num_actuators = spec
            .num_actuators
            .max(actuator_slots.iter().copied().max().map_or(0, |m| m + 1));
        for cam in &spec.cameras {
            if let Some(link_idx) = cam.link
                && link_idx >= spec.links.len()
            {
                return Err(crate::Error::IndexOutOfRange {
                    context: "Model::from_spec camera link",
                    index: link_idx,
                    len: spec.links.len(),
                });
            }
        }
        let mut model = Self {
            id: spec.id.clone(),
            links: spec.links.clone(),
            feet: spec.feet.clone(),
            tracked: spec.tracked.clone(),
            torso: spec.torso,
            offset,
            scale,
            control: [ctrl_lo, ctrl_hi],
            soft: [soft_lo, soft_hi],
            velocity_joints,
            position_step_delta: spec.position_step_delta,
            velocity_step_delta: spec.velocity_step_delta,
            clearance_boxes: spec.clearance_boxes.clone(),
            limb_capsules: spec.limb_capsules.clone(),
            height_scale: 1.0,
            actuated_joint_indices,
            actuator_slots,
            num_actuators,
            init_root_z: spec.init_root_z,
            has_closed_chain: spec.has_closed_chain,
            cameras: spec.cameras.clone(),
        };
        let standing_h = model.nominal_standing_z();
        model.height_scale = (standing_h / 0.70).clamp(0.18, 1.0);
        Ok(model)
    }

    /// Number of hinge/slide joints (excluding the free root).
    pub fn joints(&self) -> usize {
        self.links.len() - 1
    }

    /// Canonical name of 0-based hinge/slide joint `idx` (`link.joint` if present, else `joint_{idx}`).
    #[must_use]
    pub fn joint_name(&self, idx: usize) -> Cow<'_, str> {
        match idx.checked_add(1).and_then(|i| self.links.get(i)) {
            Some(link) if !link.joint.is_empty() => Cow::Borrowed(link.joint.as_str()),
            _ => Cow::Owned(format!("joint_{idx}")),
        }
    }

    /// Number of policy-controlled motor actions (`<= joints()`).
    #[must_use]
    pub fn num_actions(&self) -> usize {
        self.actuated_joint_indices.len()
    }

    /// Total simulator actuator slots (`>= num_actions()`).
    #[must_use]
    pub fn num_actuators(&self) -> usize {
        self.num_actuators
    }

    /// True if 0-based joint `j` is driven by a policy motor actuator.
    #[must_use]
    pub fn is_actuated_joint(&self, j: usize) -> bool {
        self.actuated_joint_indices.contains(&j)
    }

    /// Action scales in policy action order (`len == num_actions()`).
    #[must_use]
    pub fn action_scales_actuated(&self) -> Vec<f64> {
        self.actuated_joint_indices
            .iter()
            .map(|&j| self.scale[j])
            .collect()
    }

    /// Velocity-servo flags in policy action order (`len == num_actions()`).
    #[must_use]
    pub fn action_velocity_flags(&self) -> Vec<bool> {
        self.actuated_joint_indices
            .iter()
            .map(|&j| self.velocity_joints[j])
            .collect()
    }

    /// Width of a generalized position vector.
    pub fn qpos(&self) -> usize {
        self.joints() + 7
    }

    /// Width of a generalized velocity vector.
    pub fn qvel(&self) -> usize {
        self.joints() + 6
    }

    /// Per-frame proprioception width used by the observation history.
    pub fn proprio_channels(&self) -> usize {
        3 * self.joints() + 6
    }

    /// Per-frame reference-goal width.
    pub fn goal_channels(&self) -> usize {
        2 * self.joints() + 10
    }

    /// Total actor history input width (10 frames).
    pub fn history_dim(&self) -> usize {
        10 * self.proprio_channels()
    }

    /// Total actor goal input width (4 knot reference frames `[0, 3, 6, 9]` + 6 orientation channels).
    pub fn goal_dim(&self) -> usize {
        4 * self.goal_channels() + 6
    }

    /// Total critic input width derived from joint count.
    pub fn critic_dim(&self) -> usize {
        12 * self.joints() + 69
    }

    pub fn bodies(&self, qpos: &[f64], qvel: &[f64]) -> Vec<Body> {
        let mut out = vec![Body::default(); self.links.len()];
        let q = quat(&qpos[3..7]);
        out[0] = Body {
            p: Vector3::from_column_slice(&qpos[..3]),
            q,
            v: Vector3::from_column_slice(&qvel[..3]),
            w: q * Vector3::from_column_slice(&qvel[3..6]),
        };
        for (i, j) in self.links.iter().enumerate().skip(1) {
            let p = out[j.parent];
            let delta = p.q * Vector3::from(j.offset);
            let target = p.q * quat(&j.rotation);
            let axis = Unit::new_normalize(Vector3::from(j.axis));
            out[i] = Body {
                p: p.p + delta,
                q: target * UnitQuaternion::from_axis_angle(&axis, qpos[i + 6]),
                v: p.v + p.w.cross(&delta),
                w: p.w + (target * axis.into_inner()) * qvel[i + 5],
            };
        }
        out
    }

    #[must_use]
    pub fn feet(&self) -> &[FootCapsule] {
        &self.feet
    }

    /// Non-foot lower-limb collision capsules (`leads_to_foot` links: shins, knees, thighs, hips).
    #[must_use]
    pub fn limb_capsules(&self) -> &[FootCapsule] {
        &self.limb_capsules
    }

    pub fn foot_min(&self, q: &[f64]) -> f64 {
        let zeros = vec![0.; self.qvel()];
        let state = self.bodies(q, &zeros);
        if self.feet.is_empty() {
            return state.iter().map(|b| b.p.z).fold(f64::INFINITY, f64::min);
        }
        self.feet
            .iter()
            .flat_map(|foot| {
                foot.points.iter().map(|p| {
                    let b = state[foot.body];
                    (b.p + b.q * Vector3::from(*p)).z - foot.radius
                })
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Root Z height at which the robot's lowest foot contact rests on `z = 0` in its default pose.
    /// Uses `init_root_z` from the MJCF keyframe when available (required for closed-chain links).
    #[must_use]
    pub fn nominal_standing_z(&self) -> f64 {
        if let Some(z) = self.init_root_z {
            return z.max(0.05);
        }
        let mut q = vec![0.0; self.qpos()];
        q[3] = 1.0;
        q[7..].copy_from_slice(&self.offset);
        (-self.foot_min(&q)).max(0.05)
    }

    #[must_use]
    pub fn camera(&self, name: &str) -> Option<&ModelCamera> {
        self.cameras.iter().find(|c| c.camera.name == name)
    }

    pub fn mount_camera(&mut self, camera: Camera, link: Option<usize>) -> Result<()> {
        if let Some(idx) = link
            && idx >= self.links.len()
        {
            return Err(crate::Error::IndexOutOfRange {
                context: "Model::mount_camera link",
                index: idx,
                len: self.links.len(),
            });
        }
        if let Some(existing) = self
            .cameras
            .iter_mut()
            .find(|c| c.camera.name == camera.name)
        {
            existing.camera = camera;
            existing.link = link;
        } else {
            self.cameras.push(ModelCamera { camera, link });
        }
        Ok(())
    }

    pub fn attach_mjcf_cameras(&mut self, xml: &str) -> Result<usize> {
        let parsed = parse_mjcf_cameras(xml).map_err(|e| crate::Error::Backend(Box::new(e)))?;
        let count = parsed.len();
        for cam in parsed {
            let (link, body) = match cam.body_name.as_deref() {
                None | Some("world") => (None, 0),
                Some(bname) => resolve_link_by_name(&self.links, bname).ok_or_else(|| {
                    crate::Error::Invalid(format!(
                        "camera `{}` references unknown body `{bname}`",
                        cam.name
                    ))
                })?,
            };
            let target_body = match cam.target_body_name.as_deref() {
                None => None,
                Some(tname) => Some(
                    resolve_link_by_name(&self.links, tname)
                        .ok_or_else(|| {
                            crate::Error::Invalid(format!(
                                "camera `{}` references unknown target body `{tname}`",
                                cam.name
                            ))
                        })?
                        .1,
                ),
            };
            self.mount_camera(
                Camera {
                    name: cam.name,
                    body,
                    mode: cam.mode,
                    target_body,
                    pos: cam.pos,
                    quat: cam.quat,
                    fovy: cam.fovy,
                    projection: cam.projection,
                    resolution: cam.resolution,
                    sensorsize: cam.sensorsize,
                    intrinsic: cam.intrinsic,
                    ipd: cam.ipd,
                },
                link,
            )?;
        }
        Ok(count)
    }
}
