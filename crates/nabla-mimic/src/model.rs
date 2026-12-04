use anyhow::{Result, ensure};
use glam::{DQuat, DVec3};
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
pub(crate) fn quat(v: &[f64]) -> DQuat {
    DQuat::from_xyzw(v[1], v[2], v[3], v[0]).normalize()
}
pub(crate) fn wxyz(q: DQuat) -> [f64; 4] {
    [q.w, q.x, q.y, q.z]
}

#[derive(Deserialize)]
pub(crate) struct Link {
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

pub(crate) struct Model {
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
    pub p: DVec3,
    pub q: DQuat,
    pub v: DVec3,
    pub w: DVec3,
}
impl Model {
    pub fn new() -> Result<Self> {
        let Geometry { links, feet } = serde_json::from_str(include_str!("../assets/g1.json"))?;
        ensure!(links.len() == 30 && feet.len() == 6, "invalid G1 geometry");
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
                    .ok_or_else(|| anyhow::anyhow!("missing {n}"))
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
    pub fn bodies(&self, qpos: &[f64; 36], qvel: &[f64; 35]) -> [Body; 30] {
        let mut out = [Body::default(); 30];
        let q = quat(&qpos[3..7]);
        out[0] = Body {
            p: DVec3::from_slice(qpos),
            q,
            v: DVec3::from_slice(qvel),
            w: q * DVec3::from_slice(&qvel[3..]),
        };
        for (i, j) in self.links.iter().enumerate().skip(1) {
            let p = out[j.parent];
            let delta = p.q * DVec3::from_array(j.offset);
            let target = p.q * quat(&j.rotation);
            let axis = DVec3::from_array(j.axis);
            out[i] = Body {
                p: p.p + delta,
                q: target * DQuat::from_axis_angle(axis, qpos[i + 6]),
                v: p.v + p.w.cross(delta),
                w: p.w + (target * axis) * qvel[i + 5],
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
                    (b.p + b.q * DVec3::from_array(*p)).z - foot.radius
                })
            })
            .fold(f64::INFINITY, f64::min)
    }
}
