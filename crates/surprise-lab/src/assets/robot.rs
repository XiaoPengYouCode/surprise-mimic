//! Robot-specific geometry and metadata consumed by the model, motion, and task layers.
//!
//! [`RobotSpec`] can be loaded either from the embedded G1 geometry ([`RobotSpec::g1`])
//! or derived dynamically from any compiled [`EngineModel`] + [`Layout`] via
//! [`RobotSpec::from_engine_model`].

use crate::Result;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::Deserialize;
use surprise_layout::Layout;
use surprise_model::{ActuatorMode, EngineModel, GeomType, JointType, RobotProfile};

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

const G1_GEOMETRY: &str = include_str!("../../assets/g1.json");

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
    #[serde(default)]
    pub stiffness: f64,
    #[serde(default)]
    pub damping: f64,
}

/// A foot contact capsule attached to a link.
#[derive(Clone, Debug, Deserialize)]
pub struct FootCapsule {
    pub body: usize,
    pub radius: f64,
    pub points: [[f64; 3]; 2],
}

/// Upper-body / torso collision primitive checked for unwanted floor contact.
#[derive(Clone, Debug)]
pub struct ClearanceBox {
    /// Link index in [`RobotSpec::links`] (0 = root/base_link).
    pub body: usize,
    /// Geom center in the owning link's local frame.
    pub center: [f64; 3],
    /// Scaled half-axes of the oriented box/capsule in the owning link's local frame.
    pub axes: [[f64; 3]; 3],
    /// Isotropic radius for spheres/capsules/cylinders (`0.0` for boxes).
    pub radius: f64,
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
    pub id: String,
    /// Human-readable robot name.
    pub name: String,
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
    pub tracked_bodies: Vec<String>,
    /// Joint names in qpos order.
    pub joint_names: Vec<String>,
    /// Per-joint position limits in qpos order.
    pub joint_limits: Vec<[f64; 2]>,
    /// Neutral joint pose in qpos order.
    pub default_pose: Vec<f64>,
    /// Explicit per-joint action scale overrides (rad per unit policy action).
    /// When `None`, [`crate::assets::Model::from_spec`] falls back to the effort/armature formula.
    pub action_scales: Option<Vec<f64>>,
    /// Marks continuous velocity-servo joints (e.g. wheels) that track reference velocity
    /// rather than position and have no joint-angle limits.
    pub velocity_joints: Vec<bool>,
    /// Optional SurprisePO target step size (rad) override for position-controlled joints.
    pub position_step_delta: Option<f64>,
    /// Optional SurprisePO target step size (rad/s) override for velocity-controlled joints.
    pub velocity_step_delta: Option<f64>,
    /// Upper-body / torso collision primitives that must not contact the floor.
    pub clearance_boxes: Vec<ClearanceBox>,
    /// Link index used as the torso reference for root-relative observations.
    pub torso: usize,
    /// For each policy action `a in 0..num_actions`, the 0-based hinge/slide joint index
    /// (`0..joints`) driven by that action. Equals `0..joints` for fully actuated robots.
    pub actuated_joint_indices: Vec<usize>,
    /// For each policy action `a in 0..num_actions`, the `EngineModel` actuator slot (`0..num_actuators`).
    pub actuator_slots: Vec<usize>,
    /// Total actuator slots expected by `EngineModel::nu()` (includes passive tendon actuators
    /// such as constant-bias knee gas springs whose control input stays `0.0`).
    pub num_actuators: usize,
    /// Optional nominal standing root Z height extracted from MJCF keyframe / `init_qpos[2]`.
    pub init_root_z: Option<f64>,
    /// True when the robot contains `<equality>` closed-chain constraints (e.g. four-bar legs),
    /// so reset randomization preserves consistent closed-chain joint geometry.
    pub has_closed_chain: bool,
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
            id: "g1".into(),
            name: "Unitree G1".into(),
            joints,
            qpos: joints + 7,
            qvel: joints + 6,
            links,
            feet,
            tracked,
            tracked_bodies: G1_TRACKED_BODIES.iter().map(|&s| s.to_owned()).collect(),
            joint_names,
            joint_limits,
            default_pose,
            action_scales: None,
            velocity_joints: vec![false; joints],
            position_step_delta: None,
            velocity_step_delta: None,
            clearance_boxes: Vec::new(),
            torso,
            actuated_joint_indices: (0..joints).collect(),
            actuator_slots: (0..joints).collect(),
            num_actuators: joints,
            init_root_z: None,
            has_closed_chain: false,
        })
    }

    /// Derive a [`RobotSpec`] dynamically from any compiled [`EngineModel`] and [`Layout`].
    ///
    /// If `tracked_names` is empty, automatically selects root, torso, and key
    /// limb/end-effector bodies (or all bodies if the robot is compact).
    pub fn from_engine_model(
        model: &EngineModel,
        layout: &Layout,
        tracked_names: &[&str],
    ) -> Result<Self> {
        if model.bodies.len() < 3 {
            return Err(crate::Error::Invalid(
                "EngineModel must have world + free root + at least one actuated body".into(),
            ));
        }
        // Build 0-based links from bodies[1..].
        let mut links = Vec::with_capacity(model.bodies.len() - 1);
        let mut velocity_joints = Vec::with_capacity(model.bodies.len().saturating_sub(2));
        for b in 1..model.bodies.len() {
            let body = &model.bodies[b];
            let joint = model.joints.get(body.jntadr).ok_or_else(|| {
                crate::Error::Invalid(format!("body {} missing joint", body.name))
            })?;
            let parent = if body.parent == 0 { 0 } else { body.parent - 1 };
            let (axis, limit, effort, armature, stiffness, damping) =
                if joint.kind == JointType::Free {
                    ([0.0, 0.0, 1.0], [0.0, 0.0], 0.0, 0.0, 0.0, 0.0)
                } else {
                    let dof = model.dofs.get(joint.dofadr);
                    let armature = dof.map_or(0.01, |d| d.armature.max(1e-4));
                    let act = model
                        .actuators
                        .iter()
                        .find(|a| a.target == Some(body.jntadr));
                    let stiffness = act.map_or(0.0, |a| {
                        (-a.biasprm.get(1).copied().unwrap_or(0.0)).max(0.0)
                    });
                    let damping = act.map_or(0.0, |a| {
                        (-a.biasprm.get(2).copied().unwrap_or(0.0)).max(0.0)
                    });
                    let is_vel = act.is_some_and(|a| {
                        a.biastype == 1
                            && a.biasprm.get(1).copied().unwrap_or(0.0).abs() < 1e-12
                            && a.biasprm.get(2).copied().unwrap_or(0.0).abs() > 1e-12
                    });
                    velocity_joints.push(is_vel);
                    let effort = if joint.actfrclimited && joint.actfrcrange[1] > 0.0 {
                        joint.actfrcrange[1]
                    } else if let Some(a) = act
                        && a.forcelimited
                        && a.forcerange[1] > 0.0
                    {
                        a.forcerange[1]
                    } else {
                        88.0
                    };
                    let limit = if joint.limited {
                        joint.range
                    } else {
                        [-std::f64::consts::PI, std::f64::consts::PI]
                    };
                    (joint.axis, limit, effort, armature, stiffness, damping)
                };
            links.push(Link {
                name: body.name.clone(),
                parent,
                offset: body.pos,
                rotation: body.quat,
                axis,
                joint: joint.name.clone(),
                limit,
                effort,
                armature,
                stiffness,
                damping,
            });
        }

        let joints = links.len() - 1;
        let torso = layout.torso.saturating_sub(1);
        if torso >= links.len() {
            return Err(crate::Error::IndexOutOfRange {
                context: "RobotSpec::from_engine_model torso",
                index: torso,
                len: links.len(),
            });
        }

        // Extract foot contact capsules/spheres/boxes/cylinders from foot_geoms or foot bodies.
        let mut feet = Vec::new();
        for g in &model.geoms {
            if g.body == 0 {
                continue;
            }
            let body_lower = model.bodies[g.body].name.to_lowercase();
            let geom_lower = g.name.to_lowercase();
            let is_foot = model.foot_geoms.iter().any(|f| f == &g.name)
                || geom_lower.contains("foot")
                || geom_lower.contains("ankle")
                || body_lower.contains("foot")
                || body_lower.contains("ankle_roll")
                || body_lower.contains("ankle_x");
            if !is_foot {
                continue;
            }
            let link_idx = g.body - 1;
            let q = UnitQuaternion::new_normalize(Quaternion::new(
                g.quat[0], g.quat[1], g.quat[2], g.quat[3],
            ));
            let center = Vector3::from(g.pos);
            match g.kind {
                GeomType::Capsule => {
                    let half = q * Vector3::new(0.0, 0.0, g.size[1]);
                    let p0 = center - half;
                    let p1 = center + half;
                    feet.push(FootCapsule {
                        body: link_idx,
                        radius: g.size[0],
                        points: [[p0.x, p0.y, p0.z], [p1.x, p1.y, p1.z]],
                    });
                }
                GeomType::Sphere => {
                    feet.push(FootCapsule {
                        body: link_idx,
                        radius: g.size[0],
                        points: [g.pos, g.pos],
                    });
                }
                GeomType::Box => {
                    let p0 = center + q * Vector3::new(-g.size[0], 0.0, -g.size[2]);
                    let p1 = center + q * Vector3::new(g.size[0], 0.0, -g.size[2]);
                    feet.push(FootCapsule {
                        body: link_idx,
                        radius: 0.0,
                        points: [[p0.x, p0.y, p0.z], [p1.x, p1.y, p1.z]],
                    });
                }
                GeomType::Cylinder => {
                    let half = q * Vector3::new(0.0, 0.0, g.size[1]);
                    let p0 = center - half;
                    let p1 = center + half;
                    feet.push(FootCapsule {
                        body: link_idx,
                        radius: g.size[0],
                        points: [[p0.x, p0.y, p0.z], [p1.x, p1.y, p1.z]],
                    });
                }
                _ => {}
            }
        }

        // Extract upper-body / torso collision primitives (root, torso, and any non-foot
        // upper branch such as head) so tracking tasks penalize & terminate torso floor contact.
        let mut leads_to_foot = vec![false; links.len()];
        for foot in &feet {
            let mut cur = foot.body;
            while cur != 0 && cur != torso {
                leads_to_foot[cur] = true;
                let parent = links[cur].parent;
                if parent == cur {
                    break;
                }
                cur = parent;
            }
        }
        let mut clearance_boxes = Vec::new();
        for g in &model.geoms {
            if g.body == 0 {
                continue;
            }
            let link_idx = g.body - 1;
            let body_lower = model.bodies[g.body].name.to_lowercase();
            let geom_lower = g.name.to_lowercase();
            let is_foot = model.foot_geoms.iter().any(|f| f == &g.name)
                || geom_lower.contains("foot")
                || geom_lower.contains("ankle")
                || body_lower.contains("foot")
                || body_lower.contains("ankle_roll")
                || body_lower.contains("ankle_x");
            if is_foot {
                continue;
            }
            let is_upper = link_idx == 0
                || link_idx == torso
                || (!feet.is_empty() && !leads_to_foot[link_idx]);
            if !is_upper {
                continue;
            }
            let q = UnitQuaternion::new_normalize(Quaternion::new(
                g.quat[0], g.quat[1], g.quat[2], g.quat[3],
            ));
            match g.kind {
                GeomType::Box => {
                    let ax = q * Vector3::new(g.size[0], 0.0, 0.0);
                    let ay = q * Vector3::new(0.0, g.size[1], 0.0);
                    let az = q * Vector3::new(0.0, 0.0, g.size[2]);
                    clearance_boxes.push(ClearanceBox {
                        body: link_idx,
                        center: g.pos,
                        axes: [[ax.x, ax.y, ax.z], [ay.x, ay.y, ay.z], [az.x, az.y, az.z]],
                        radius: 0.0,
                    });
                }
                GeomType::Sphere => {
                    clearance_boxes.push(ClearanceBox {
                        body: link_idx,
                        center: g.pos,
                        axes: [[0.0; 3]; 3],
                        radius: g.size[0],
                    });
                }
                GeomType::Capsule | GeomType::Cylinder => {
                    let az = q * Vector3::new(0.0, 0.0, g.size[1]);
                    clearance_boxes.push(ClearanceBox {
                        body: link_idx,
                        center: g.pos,
                        axes: [[az.x, az.y, az.z], [0.0; 3], [0.0; 3]],
                        radius: g.size[0],
                    });
                }
                _ => {}
            }
        }

        let tracked: Vec<usize> = if !tracked_names.is_empty() {
            tracked_names
                .iter()
                .map(|name| {
                    links.iter().position(|l| l.name == *name).ok_or_else(|| {
                        crate::Error::Invalid(format!("missing tracked body {name}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let mut picks = vec![0usize];
            if !picks.contains(&torso) {
                picks.push(torso);
            }
            let keywords = [
                "hip_roll",
                "hip_x",
                "knee",
                "ankle_roll",
                "ankle_x",
                "foot",
                "shoulder_roll",
                "shoulder_x",
                "elbow",
                "wrist_yaw",
                "wrist_pitch",
                "hand",
            ];
            for (idx, link) in links.iter().enumerate() {
                if !picks.contains(&idx)
                    && keywords
                        .iter()
                        .any(|kw| link.name.to_lowercase().contains(kw))
                {
                    picks.push(idx);
                }
            }
            // Guarantee at least all leaf links are tracked.
            for (idx, _) in links.iter().enumerate() {
                let has_child = links
                    .iter()
                    .enumerate()
                    .any(|(c, l)| c != 0 && l.parent == idx);
                if !has_child && !picks.contains(&idx) {
                    picks.push(idx);
                }
            }
            picks.sort_unstable();
            picks
        };
        let tracked_bodies = tracked.iter().map(|&i| links[i].name.clone()).collect();
        let joint_names: Vec<String> = links[1..].iter().map(|l| l.joint.clone()).collect();
        let joint_limits = links[1..].iter().map(|l| l.limit).collect();
        let default_pose = if model.init_qpos.len() >= 7 + joints {
            model.init_qpos[7..7 + joints].to_vec()
        } else {
            vec![0.0; joints]
        };
        let mut actuated_joint_indices = Vec::new();
        let mut actuator_slots = Vec::new();
        for (slot, act) in model.actuators.iter().enumerate() {
            let Some(jnt_id) = act.target else {
                continue;
            };
            let Some(jnt) = model.joints.get(jnt_id) else {
                continue;
            };
            if let Some(j_idx) = joint_names.iter().position(|n| n == &jnt.name) {
                actuated_joint_indices.push(j_idx);
                actuator_slots.push(slot);
            }
        }
        let num_actuators = if model.actuators.is_empty() {
            actuated_joint_indices = (0..joints).collect();
            actuator_slots = (0..joints).collect();
            joints
        } else {
            model.actuators.len()
        };
        let init_root_z = (model.init_qpos.len() > 2
            && model.init_qpos[2].is_finite()
            && model.init_qpos[2] > 0.05)
            .then_some(model.init_qpos[2]);
        let has_closed_chain = !model.equalities.is_empty();

        Ok(Self {
            id: model.robot.clone(),
            name: model.robot.clone(),
            joints,
            qpos: joints + 7,
            qvel: joints + 6,
            links,
            feet,
            tracked,
            tracked_bodies,
            joint_names,
            joint_limits,
            default_pose,
            action_scales: None,
            velocity_joints,
            position_step_delta: None,
            velocity_step_delta: None,
            clearance_boxes,
            torso,
            actuated_joint_indices,
            actuator_slots,
            num_actuators,
            init_root_z,
            has_closed_chain,
        })
    }

    /// Overlay explicit `tracked_bodies`, per-joint `action_scales`, and
    /// `default_pose` from a declarative [`RobotProfile`] (`configs/robots/<id>.toml`).
    pub fn with_profile(mut self, profile: &RobotProfile) -> Result<Self> {
        self.name = profile.robot.display_name.clone();
        if !profile.tracking.tracked_bodies.is_empty() {
            let tracked = profile
                .tracking
                .tracked_bodies
                .iter()
                .map(|name| {
                    self.links
                        .iter()
                        .position(|l| l.name == *name)
                        .ok_or_else(|| {
                            crate::Error::Invalid(format!(
                                "profile `{}` references unknown tracked body `{name}`",
                                profile.robot.id
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            self.tracked = tracked;
            self.tracked_bodies = profile.tracking.tracked_bodies.clone();
        }
        for (joint_name, &angle) in &profile.tracking.default_pose {
            let idx = self
                .joint_names
                .iter()
                .position(|j| j == joint_name)
                .ok_or_else(|| {
                    crate::Error::Invalid(format!(
                        "profile `{}` default_pose references unknown joint `{joint_name}`",
                        profile.robot.id
                    ))
                })?;
            self.default_pose[idx] = angle;
        }
        self.action_scales = Some(profile.resolve_action_scales(&self.joint_names));
        self.velocity_joints = profile
            .resolve_modes(&self.joint_names)
            .into_iter()
            .map(|mode| match mode {
                ActuatorMode::Position => false,
                ActuatorMode::Velocity => true,
                _ => false,
            })
            .collect();
        self.position_step_delta = profile.control.position_step_delta;
        self.velocity_step_delta = profile.control.velocity_step_delta;
        Ok(self)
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

    #[test]
    fn robot_profile_overlays_explicit_action_scales_and_tracked_bodies() -> Result<()> {
        let profile = RobotProfile::load_for_robot("g1")
            .map_err(|e| crate::Error::Backend(Box::new(e)))?
            .ok_or_else(|| crate::Error::Invalid("missing g1.toml".into()))?;
        let spec = RobotSpec::g1()?.with_profile(&profile)?;
        assert_eq!(spec.tracked_bodies.len(), 14);
        let scales = spec
            .action_scales
            .as_ref()
            .ok_or_else(|| crate::Error::Invalid("missing action_scales".into()))?;
        assert_eq!(scales.len(), spec.joints);
        let model = crate::assets::Model::from_spec(&spec)?;
        assert_eq!(model.scale, *scales);
        assert!(model.scale.iter().all(|&s| (0.05..=0.60).contains(&s)));
        Ok(())
    }
}
