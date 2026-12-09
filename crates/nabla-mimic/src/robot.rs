//! Robot-specific geometry and metadata consumed by the model, motion, and task layers.
//!
//! [`RobotSpec`] is the seam for future multi-robot support. The rest of the crate still
//! assumes the fixed-size G1 layout (29 joints, 14 tracked bodies); [`RobotSpec::g1`] is the
//! only constructor today and [`crate::Model::new`] remains the G1 default.

use crate::Result;
use serde::Deserialize;

pub const G1_JOINTS: usize = 29;
pub const G1_LINKS: usize = 30;
pub const G1_FEET: usize = 6;

pub const G1_TRACKED_BODIES: [&str; 14] = [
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

const G1_GEOMETRY: &str = include_str!("../assets/g1.json");

/// G1 joint angles used as the default pose and observation centering offsets.
const G1_DEFAULT_JOINTS: [(&str, f64); 7] = [
    ("hip_pitch", -0.312),
    ("knee", 0.669),
    ("ankle_pitch", -0.363),
    ("elbow", 0.6),
    ("left_shoulder_roll", 0.2),
    ("right_shoulder_roll", -0.2),
    ("shoulder_pitch", 0.2),
];

#[derive(Clone, Debug, Deserialize)]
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

/// A foot contact capsule attached to a link.
#[derive(Clone, Debug, Deserialize)]
pub struct FootCapsule {
    pub body: usize,
    pub radius: f64,
    pub points: [[f64; 3]; 2],
}

#[derive(Deserialize)]
struct Geometry {
    links: Vec<Link>,
    feet: Vec<FootCapsule>,
}

/// Robot geometry plus the metadata the motion and task layers need.
#[derive(Clone, Debug)]
pub struct RobotSpec {
    /// Stable identifier used to select assets and checkpoints.
    pub id: &'static str,
    /// Human-readable robot name.
    pub name: &'static str,
    /// Number of actuated joints (excluding the free root).
    pub joints: usize,
    /// Generalized position width: root position (3) + quaternion (4) + joints.
    pub qpos: usize,
    /// Generalized velocity width: root linear (3) + angular (3) + joints.
    pub qvel: usize,
    pub links: Vec<Link>,
    pub feet: Vec<FootCapsule>,
    /// Link indices selected for tracking, parallel to [`Self::tracked_bodies`].
    pub tracked: Vec<usize>,
    /// Names of the tracked links in tracking order.
    pub tracked_bodies: Vec<&'static str>,
    /// Joint names in qpos order.
    pub joint_names: Vec<String>,
    /// Per-joint position limits in qpos order.
    pub joint_limits: Vec<[f64; 2]>,
    /// Neutral joint pose in qpos order. For G1 this is also the observation offset.
    pub default_pose: Vec<f64>,
    /// Link index used as the torso reference for root-relative observations.
    pub torso: usize,
}

impl RobotSpec {
    /// Load the embedded Unitree G1 geometry.
    pub fn g1() -> Result<Self> {
        let Geometry { links, feet } = serde_json::from_str(G1_GEOMETRY)?;
        if links.len() != G1_LINKS || feet.len() != G1_FEET {
            return Err(crate::Error::Invalid("invalid G1 geometry".into()));
        }
        let joints = links.len() - 1;
        if joints != G1_JOINTS {
            return Err(crate::Error::Invalid(format!(
                "G1 geometry has {joints} joints, expected {G1_JOINTS}"
            )));
        }
        let tracked = G1_TRACKED_BODIES
            .iter()
            .map(|name| {
                links
                    .iter()
                    .position(|link| link.name == *name)
                    .ok_or_else(|| crate::Error::Invalid(format!("missing {name}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let torso = links
            .iter()
            .position(|link| link.name == "torso_link")
            .ok_or_else(|| crate::Error::Invalid("missing torso_link".into()))?;
        let joint_names = links[1..].iter().map(|link| link.joint.clone()).collect();
        let joint_limits = links[1..].iter().map(|link| link.limit).collect();
        let default_pose = links[1..]
            .iter()
            .map(|link| {
                G1_DEFAULT_JOINTS
                    .into_iter()
                    .find(|(name, _)| link.joint.contains(name))
                    .map_or(0., |(_, value)| value)
            })
            .collect();
        Ok(Self {
            id: "g1",
            name: "Unitree G1",
            joints,
            qpos: joints + 7,
            qvel: joints + 6,
            links,
            feet,
            tracked,
            tracked_bodies: G1_TRACKED_BODIES.to_vec(),
            joint_names,
            joint_limits,
            default_pose,
            torso,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_spec_matches_the_embedded_geometry() -> Result<()> {
        let spec = RobotSpec::g1()?;
        assert_eq!(spec.id, "g1");
        assert_eq!(spec.joints, 29);
        assert_eq!(spec.qpos, 36);
        assert_eq!(spec.qvel, 35);
        assert_eq!(spec.links.len(), 30);
        assert_eq!(spec.feet.len(), 6);
        assert_eq!(spec.tracked.len(), 14);
        assert_eq!(spec.default_pose.len(), spec.joints);
        assert_eq!(spec.joint_names.len(), spec.joints);
        assert_eq!(spec.joint_limits.len(), spec.joints);
        Ok(())
    }

    #[test]
    fn g1_tracked_body_names_resolve_in_the_embedded_json() -> Result<()> {
        let spec = RobotSpec::g1()?;
        for (name, &id) in spec.tracked_bodies.iter().zip(&spec.tracked) {
            assert_eq!(spec.links[id].name, *name);
        }
        assert_eq!(spec.links[spec.torso].name, "torso_link");
        assert!(spec.tracked.contains(&spec.torso));
        Ok(())
    }

    #[test]
    fn g1_default_pose_values_match_the_joint_names() -> Result<()> {
        let spec = RobotSpec::g1()?;
        for (name, &pose) in spec.joint_names.iter().zip(&spec.default_pose) {
            let expected = G1_DEFAULT_JOINTS
                .into_iter()
                .find(|(joint, _)| name.contains(joint))
                .map_or(0., |(_, value)| value);
            assert!((pose - expected).abs() < f64::EPSILON, "{name}: {pose}");
        }
        Ok(())
    }
}
