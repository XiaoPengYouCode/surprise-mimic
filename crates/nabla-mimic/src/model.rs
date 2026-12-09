use crate::Result;
use crate::robot::{FootCapsule, RobotSpec};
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

pub struct Model {
    pub links: Vec<Link>,
    feet: Vec<FootCapsule>,
    pub tracked: Vec<usize>,
    /// Link index used as the torso reference by observations and rewards.
    pub torso: usize,
    pub offset: [f64; JOINTS],
    pub scale: [f64; JOINTS],
    pub control: [[f64; JOINTS]; 2],
    pub soft: [[f64; JOINTS]; 2],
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

    /// Build a fixed-size model from a robot specification.
    ///
    /// The current storage is sized for G1, so specs with a different joint count are rejected.
    pub fn from_spec(spec: &RobotSpec) -> Result<Self> {
        if spec.joints != JOINTS
            || spec.links.len() != JOINTS + 1
            || spec.default_pose.len() != JOINTS
            || spec.torso >= spec.links.len()
            || spec.tracked.iter().any(|&id| id >= spec.links.len())
        {
            return Err(crate::Error::Invalid(format!(
                "unsupported robot geometry: {} joints",
                spec.joints
            )));
        }
        let mut offset = [0.; JOINTS];
        let mut scale = [0.; JOINTS];
        let mut control = [[0.; JOINTS]; 2];
        let mut soft = [[0.; JOINTS]; 2];
        for (i, j) in spec.links[1..].iter().enumerate() {
            offset[i] = spec.default_pose[i];
            scale[i] = 0.25 * j.effort / (j.armature * (10. * std::f64::consts::TAU).powi(2));
            control[0][i] = j.limit[0] - 4. * scale[i];
            control[1][i] = j.limit[1] + 4. * scale[i];
            let margin = (j.limit[1] - j.limit[0]) * 0.05;
            soft[0][i] = j.limit[0] + margin;
            soft[1][i] = j.limit[1] - margin;
        }
        Ok(Self {
            links: spec.links.clone(),
            feet: spec.feet.clone(),
            tracked: spec.tracked.clone(),
            torso: spec.torso,
            offset,
            scale,
            control,
            soft,
        })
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

    pub(crate) fn bodies(&self, qpos: &[f64; 36], qvel: &[f64; 35]) -> [Body; 30] {
        let mut out = [Body::default(); 30];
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
            // The embedded G1 model specifies unit joint axes.
            let axis = Unit::new_unchecked(Vector3::from(j.axis));
            out[i] = Body {
                p: p.p + delta,
                q: target * UnitQuaternion::from_axis_angle(&axis, qpos[i + 6]),
                v: p.v + p.w.cross(&delta),
                w: p.w + (target * axis.into_inner()) * qvel[i + 5],
            };
        }
        out
    }
    pub fn foot_min(&self, q: &[f64; 36]) -> f64 {
        let state = self.bodies(q, &[0.; 35]);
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
}
