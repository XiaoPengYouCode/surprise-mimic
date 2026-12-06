use crate::Result;
use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};
use serde::Deserialize;

pub const JOINTS: usize = 29;
pub const BODY_NAMES: [&str; 14] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
];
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

#[derive(Deserialize)]
pub struct Link {
    pub name: String,
    pub parent: usize,
    pub offset: [f64; 3],
    pub rotation: [f64; 4],
    pub axis: [f64; 3],
    pub joint: String,
    pub limit: [f64; 2],
    pub effort: f64,
    pub armature: f64,
}
#[derive(Deserialize)]
struct Capsule {
    body: usize,
    radius: f64,
    points: [[f64; 3]; 2],
}
#[derive(Deserialize)]
struct Geometry {
    links: Vec<Link>,
    feet: Vec<Capsule>,
}

pub struct Model {
    pub links: Vec<Link>,
    feet: Vec<Capsule>,
    pub tracked: Vec<usize>,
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
    pub fn new() -> Result<Self> {
        let Geometry { links, feet } = serde_json::from_str(include_str!("../assets/g1.json"))?;
        if links.len() != 30 || feet.len() != 6 {
            return Err(crate::Error::Invalid("invalid G1 geometry".into()));
        }
        let mut offset = [0.; 29];
        let mut scale = [0.; 29];
        let mut control = [[0.; 29]; 2];
        let mut soft = [[0.; 29]; 2];
        for (i, j) in links[1..].iter().enumerate() {
            offset[i] = [
                ("hip_pitch", -0.312),
                ("knee", 0.669),
                ("ankle_pitch", -0.363),
                ("elbow", 0.6),
                ("left_shoulder_roll", 0.2),
                ("right_shoulder_roll", -0.2),
                ("shoulder_pitch", 0.2),
            ]
            .into_iter()
            .find(|(name, _)| j.joint.contains(name))
            .map_or(0., |(_, v)| v);
            scale[i] = 0.25 * j.effort / (j.armature * (10. * std::f64::consts::TAU).powi(2));
            control[0][i] = j.limit[0] - 4. * scale[i];
            control[1][i] = j.limit[1] + 4. * scale[i];
            let margin = (j.limit[1] - j.limit[0]) * 0.05;
            soft[0][i] = j.limit[0] + margin;
            soft[1][i] = j.limit[1] - margin;
        }
        let tracked = BODY_NAMES
            .iter()
            .map(|n| {
                links
                    .iter()
                    .position(|j| j.name == *n)
                    .ok_or_else(|| crate::Error::Invalid(format!("missing {n}")))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            links,
            feet,
            tracked,
            offset,
            scale,
            control,
            soft,
        })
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
