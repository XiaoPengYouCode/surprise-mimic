use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

use nexus3d::rapier::prelude::{Rotation, Vec3};
pub const JOINTS: usize = 29;
pub const PHYSICS_DT: f32 = 0.005;
pub const CONTROL_DECIMATION: usize = 4;
pub const DT: f32 = PHYSICS_DT * CONTROL_DECIMATION as f32;
pub const NAMES: [&str; JOINTS] = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
];

#[derive(Clone)]
pub struct Frame {
    pub xyz: [f32; 3],
    pub xyzw: [f32; 4],
    pub q: [f32; JOINTS],
    pub dq: [f32; JOINTS],
    pub linear: [f32; 3],
    pub angular: [f32; 3],
}

pub fn load(path: &Path) -> Result<Vec<Frame>> {
    let csv = fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let source: Vec<_> = csv
        .lines()
        .enumerate()
        .map(|(i, line)| -> Result<_> {
            let v = line
                .split(',')
                .map(|s| s.trim().parse::<f32>())
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(
                v.len() == 7 + JOINTS && v.iter().all(|n| n.is_finite()),
                "invalid G1 frame {}",
                i + 1
            );
            let norm: f32 = v[3..7].iter().map(|x| x * x).sum();
            ensure!(
                (norm - 1.0).abs() < 0.01,
                "invalid root quaternion at frame {}",
                i + 1
            );
            Ok(Frame {
                xyz: v[..3].try_into()?,
                xyzw: v[3..7].try_into()?,
                q: v[7..].try_into()?,
                dq: [0.; JOINTS],
                linear: [0.; 3],
                angular: [0.; 3],
            })
        })
        .collect::<Result<_>>()?;
    ensure!(source.len() > 1, "motion requires two or more frames");
    let mut frames = resample(&source);
    fill_velocities(&mut frames);
    Ok(frames)
}

fn resample(source: &[Frame]) -> Vec<Frame> {
    (0..=(source.len() - 1) * 5 / 3)
        .map(|i| {
            let (index, rem) = (i * 3 / 5, i * 3 % 5);
            let f = rem as f32 / 5.;
            let a = &source[index];
            let b = &source[(index + 1).min(source.len() - 1)];
            let mut out = a.clone();
            out.xyz = std::array::from_fn(|j| a.xyz[j] + f * (b.xyz[j] - a.xyz[j]));
            out.q = std::array::from_fn(|j| a.q[j] + f * (b.q[j] - a.q[j]));
            out.xyzw = Rotation::from_array(a.xyzw)
                .normalize()
                .slerp(Rotation::from_array(b.xyzw).normalize(), f)
                .to_array();
            out
        })
        .collect()
}

fn fill_velocities(frames: &mut [Frame]) {
    for i in 0..frames.len() {
        let a = i.saturating_sub(1);
        let b = (i + 1).min(frames.len() - 1);
        let dt = (b - a) as f32 * DT;
        let old = &frames[a];
        let next = &frames[b];
        let dq = std::array::from_fn(|j| (next.q[j] - old.q[j]) / dt);
        let linear = (Vec3::from_array(next.xyz) - Vec3::from_array(old.xyz)) / dt;
        let mut diff = Rotation::from_array(next.xyzw).normalize()
            * Rotation::from_array(old.xyzw).normalize().inverse();
        if diff.w < 0. {
            diff = -diff;
        }
        let angular = diff.to_scaled_axis() / dt;
        frames[i].dq = dq;
        frames[i].linear = linear.to_array();
        frames[i].angular = angular.to_array();
    }
    if frames.len() >= 3 {
        let n = frames.len();
        frames[0].angular = frames[1].angular;
        frames[n - 1].angular = frames[n - 2].angular;
    }
}

impl Frame {
    pub fn full_state(&self) -> Vec<f32> {
        let [x, y, z, w] = self.xyzw;
        self.xyz
            .into_iter()
            .chain([w, x, y, z])
            .chain(self.q)
            .chain(self.linear)
            .chain(self.angular)
            .chain(self.dq)
            .collect()
    }
}
