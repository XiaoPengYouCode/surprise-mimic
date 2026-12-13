use crate::Result;
use crate::robot::{ClearanceBox, FootCapsule, RobotSpec};
use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};

pub use crate::robot::{G1_JOINTS as JOINTS, G1_TRACKED_BODIES as BODY_NAMES, Link};

pub(crate) fn quat<T: Copy + Into<f64>>(v: &[T]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(
        v[0].into(),
        v[1].into(),
        v[2].into(),
        v[3].into(),
    ))
}
pub(crate) fn wxyz(q: UnitQuaternion<f64>) -> [f64; 4] {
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
    /// Optional NablaPO target step size (rad) override for position-controlled joints.
    pub position_step_delta: Option<f64>,
    /// Optional NablaPO target step size (rad/s) override for velocity-controlled joints.
    pub velocity_step_delta: Option<f64>,
    /// Upper-body / torso collision primitives checked for unwanted floor contact.
    pub clearance_boxes: Vec<ClearanceBox>,
    /// Geometric height ratio relative to a full-scale humanoid (`1.0` for G1, `~0.18` for Beni).
    pub height_scale: f64,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Body {
    pub p: Vector3<f64>,
    pub q: UnitQuaternion<f64>,
    pub v: Vector3<f64>,
    pub w: Vector3<f64>,
}
impl Body {
    pub(crate) fn components(&self) -> impl Iterator<Item = f64> + '_ {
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
        let mut offset = vec![0.; nj];
        let mut scale = vec![0.; nj];
        let mut ctrl_lo = vec![0.; nj];
        let mut ctrl_hi = vec![0.; nj];
        let mut soft_lo = vec![0.; nj];
        let mut soft_hi = vec![0.; nj];
        let is_g1 = spec.id == "g1";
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
                if is_g1 {
                    ctrl_lo[i] = j.limit[0] - 4. * scale[i];
                    ctrl_hi[i] = j.limit[1] + 4. * scale[i];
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
            height_scale: 1.0,
        };
        let mut q_ref = vec![0.0; nj + 7];
        q_ref[3] = 1.0;
        q_ref[7..].copy_from_slice(&spec.default_pose);
        let standing_h = (-model.foot_min(&q_ref)).max(0.05);
        model.height_scale = (standing_h / 0.70).clamp(0.18, 1.0);
        Ok(model)
    }

    /// Number of actuated joints (excluding the free root).
    pub fn joints(&self) -> usize {
        self.links.len() - 1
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

    /// Total actor goal input width (10 reference frames + 6 orientation channels).
    pub fn goal_dim(&self) -> usize {
        10 * self.goal_channels() + 6
    }

    /// Total critic input width derived from joint count.
    pub fn critic_dim(&self) -> usize {
        24 * self.joints() + 129
    }

    pub(crate) fn bodies(&self, qpos: &[f64], qvel: &[f64]) -> Vec<Body> {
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
    #[must_use]
    pub fn nominal_standing_z(&self) -> f64 {
        let mut q = vec![0.0; self.qpos()];
        q[3] = 1.0;
        q[7..].copy_from_slice(&self.offset);
        (-self.foot_min(&q)).max(0.05)
    }
}
