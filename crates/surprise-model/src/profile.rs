//! Declarative per-robot TOML configuration (`configs/robots/<id>.toml`).
//!
//! Replaces hardcoded servo gains, formula-derived `action_scale`, and keyword-guessed
//! tracked body lists with explicit, version-controlled per-robot profiles.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use nalgebra::{UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::export::ExportOptions;
use crate::model::{
    Camera, CameraMode, CameraProjection, EngineModel, JointType, default_cam_fovy, default_cam_ipd,
};

/// Top-level per-robot configuration parsed from `configs/robots/<id>.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RobotProfile {
    pub robot: RobotIdentity,
    #[serde(default)]
    pub export: ExportProfile,
    #[serde(default)]
    pub control: ControlProfile,
    #[serde(default)]
    pub joints: Vec<JointRule>,
    #[serde(default)]
    pub tracking: TrackingProfile,
    #[serde(default)]
    pub cameras: Vec<CameraProfile>,
}

const fn default_identity_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraProfile {
    pub name: String,
    pub body: String,
    #[serde(default)]
    pub mode: CameraMode,
    #[serde(default)]
    pub target_body: Option<String>,
    #[serde(default)]
    pub pos: [f64; 3],
    #[serde(default = "default_identity_quat")]
    pub quat: [f64; 4],
    #[serde(default)]
    pub euler_deg: Option<[f64; 3]>,
    #[serde(default = "default_cam_fovy")]
    pub fovy: f64,
    #[serde(default)]
    pub projection: CameraProjection,
    #[serde(default)]
    pub resolution: [u32; 2],
    #[serde(default)]
    pub sensorsize: [f64; 2],
    #[serde(default)]
    pub intrinsic: [f64; 4],
    #[serde(default = "default_cam_ipd")]
    pub ipd: f64,
}

impl CameraProfile {
    pub fn resolve_quat(&self) -> Result<[f64; 4]> {
        if let Some([rx, ry, rz]) = self.euler_deg {
            if !rx.is_finite() || !ry.is_finite() || !rz.is_finite() {
                return Err(Error::Invalid(format!(
                    "camera `{}` has non-finite euler_deg {:?}",
                    self.name, self.euler_deg
                )));
            }
            let q = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), rx.to_radians())
                * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), ry.to_radians())
                * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), rz.to_radians());
            Ok([q.w, q.i, q.j, q.k])
        } else {
            let n = (self.quat[0] * self.quat[0]
                + self.quat[1] * self.quat[1]
                + self.quat[2] * self.quat[2]
                + self.quat[3] * self.quat[3])
                .sqrt();
            if !n.is_finite() || n <= 1e-12 {
                return Err(Error::Invalid(format!(
                    "camera `{}` has invalid quaternion {:?}",
                    self.name, self.quat
                )));
            }
            Ok([
                self.quat[0] / n,
                self.quat[1] / n,
                self.quat[2] / n,
                self.quat[3] / n,
            ])
        }
    }
}

/// Identity and source asset location for a robot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RobotIdentity {
    pub id: String,
    pub display_name: String,
    pub relative_asset: String,
    pub com_body: String,
    pub expected_dof: usize,
}

/// Exporter settings applied when compiling MJCF/URDF into [`EngineModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportProfile {
    pub timestep: Option<f64>,
    #[serde(default = "default_substeps")]
    pub substeps: usize,
    pub integrator: Option<i32>,
    pub solver: Option<i32>,
    pub max_iterations: Option<i32>,
    pub max_ls_iterations: Option<i32>,
    #[serde(default)]
    pub fusestatic: bool,
    #[serde(default)]
    pub feet_only: bool,
    #[serde(default)]
    pub locomotion: bool,
    pub key: Option<String>,
    pub default_armature: Option<f64>,
    #[serde(default)]
    pub foot_geoms: Vec<String>,
}

const fn default_substeps() -> usize {
    4
}

impl Default for ExportProfile {
    fn default() -> Self {
        Self {
            timestep: None,
            substeps: default_substeps(),
            integrator: None,
            solver: None,
            max_iterations: None,
            max_ls_iterations: None,
            fusestatic: false,
            feet_only: false,
            locomotion: false,
            key: None,
            default_armature: None,
            foot_geoms: Vec::new(),
        }
    }
}

/// Default PD servo gains, action scales, and safety caps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlProfile {
    /// Keep the source MJCF's original per-joint actuators untouched (used by G1).
    #[serde(default)]
    pub preserve_xml_actuators: bool,
    #[serde(default = "default_kp")]
    pub default_kp: f64,
    #[serde(default = "default_kv")]
    pub default_kv: f64,
    #[serde(default = "default_action_scale")]
    pub default_action_scale: f64,
    /// Optional upper bound clamped onto all actuated DOF `frictionloss` values.
    pub max_frictionloss: Option<f64>,
    /// Optional per-update target step size (rad) for position-controlled actuators in SurprisePO.
    /// Defaults to `0.03` rad when omitted.
    pub position_step_delta: Option<f64>,
    /// Optional per-update target step size (rad/s) for velocity-controlled actuators in SurprisePO.
    /// Defaults to `0.08 * rms(velocity_action_scales)` when omitted.
    pub velocity_step_delta: Option<f64>,
    /// Optional position-control target limit margin expressed as a multiple of each joint's
    /// `action_scale`: `[limit_lo - margin * scale, limit_hi + margin * scale]`.
    /// When omitted, position targets are unclamped (`±1e6`) and torque limits govern actuation.
    #[serde(default)]
    pub ctrl_limit_scale_margin: Option<f64>,
}

const fn default_kp() -> f64 {
    60.0
}

const fn default_kv() -> f64 {
    2.0
}

const fn default_action_scale() -> f64 {
    0.35
}

impl Default for ControlProfile {
    fn default() -> Self {
        Self {
            preserve_xml_actuators: false,
            default_kp: default_kp(),
            default_kv: default_kv(),
            default_action_scale: default_action_scale(),
            max_frictionloss: None,
            position_step_delta: None,
            velocity_step_delta: None,
            ctrl_limit_scale_margin: None,
        }
    }
}

/// Control law applied to a joint actuator during export.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ActuatorMode {
    /// Affine PD position servo: `tau = kp * (u - q) - kv * qdot`.
    #[default]
    Position,
    /// Affine velocity servo: `tau = kv * (u - qdot)` (used by continuous wheels).
    Velocity,
}

/// Substring-matched per-joint control override rule (`[[joints]]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointRule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub mode: Option<ActuatorMode>,
    pub kp: Option<f64>,
    pub kv: Option<f64>,
    pub effort: Option<f64>,
    pub armature: Option<f64>,
    pub action_scale: Option<f64>,
}

/// Resolved per-joint control parameters produced by matching [`JointRule`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointControl {
    pub mode: ActuatorMode,
    pub kp: f64,
    pub kv: f64,
    pub effort: Option<f64>,
    pub armature: Option<f64>,
    pub action_scale: f64,
}

/// Task-level tracking configuration (`[tracking]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackingProfile {
    #[serde(default)]
    pub tracked_bodies: Vec<String>,
    #[serde(default)]
    pub default_pose: BTreeMap<String, f64>,
}

fn validate_positive(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::Invalid(format!(
            "robot profile field `{field}` must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

fn validate_non_negative(field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::Invalid(format!(
            "robot profile field `{field}` must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

impl RobotProfile {
    /// Parse and validate a [`RobotProfile`] from TOML text.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let profile: Self = toml::from_str(text)
            .map_err(|e| Error::Invalid(format!("invalid robot TOML profile: {e}")))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Load and validate a [`RobotProfile`] from an explicit TOML path.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::Invalid(format!(
                "failed to read robot profile `{}`: {e}",
                path.display()
            ))
        })?;
        Self::from_toml_str(&text).map_err(|e| {
            Error::Invalid(format!(
                "failed to parse robot profile `{}`: {e}",
                path.display()
            ))
        })
    }

    /// Locate `configs/robots/<canonical_id>.toml` from the current working directory
    /// or the workspace root, returning `Ok(None)` if no profile exists for `robot_id`.
    pub fn load_for_robot(robot_id: &str) -> Result<Option<Self>> {
        let canonical = crate::robots::preset(robot_id).map_or(robot_id, |p| p.id);
        let Some(path) = Self::find_profile_path(canonical) else {
            return Ok(None);
        };
        Self::load_from_path(path).map(Some)
    }

    /// Return the path to `configs/robots/<id>.toml` if it exists in CWD or the workspace root.
    #[must_use]
    pub fn find_profile_path(id: &str) -> Option<PathBuf> {
        let rel = Path::new("configs/robots").join(format!("{id}.toml"));
        if rel.is_file() {
            return Some(rel);
        }
        let ws = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(&rel);
        if ws.is_file() {
            return Some(ws);
        }
        None
    }

    /// Validate invariants at the parse boundary.
    pub fn validate(&self) -> Result<()> {
        if self.robot.id.trim().is_empty() {
            return Err(Error::Invalid("robot.id must not be empty".into()));
        }
        if self.robot.com_body.trim().is_empty() {
            return Err(Error::Invalid("robot.com_body must not be empty".into()));
        }
        if self.robot.expected_dof == 0 {
            return Err(Error::Invalid("robot.expected_dof must be > 0".into()));
        }
        if self.export.substeps == 0 {
            return Err(Error::Invalid("export.substeps must be > 0".into()));
        }
        if let Some(dt) = self.export.timestep {
            validate_positive("export.timestep", dt)?;
        }
        if let Some(arm) = self.export.default_armature {
            validate_positive("export.default_armature", arm)?;
        }
        validate_positive("control.default_kp", self.control.default_kp)?;
        validate_non_negative("control.default_kv", self.control.default_kv)?;
        validate_positive(
            "control.default_action_scale",
            self.control.default_action_scale,
        )?;
        if let Some(cap) = self.control.max_frictionloss {
            validate_non_negative("control.max_frictionloss", cap)?;
        }
        if let Some(delta) = self.control.position_step_delta {
            validate_positive("control.position_step_delta", delta)?;
        }
        if let Some(delta) = self.control.velocity_step_delta {
            validate_positive("control.velocity_step_delta", delta)?;
        }
        if let Some(margin) = self.control.ctrl_limit_scale_margin {
            validate_non_negative("control.ctrl_limit_scale_margin", margin)?;
        }
        for (idx, rule) in self.joints.iter().enumerate() {
            if rule.pattern.trim().is_empty() {
                return Err(Error::Invalid(format!(
                    "joints[{idx}].match must not be empty"
                )));
            }
            match rule.mode.unwrap_or_default() {
                ActuatorMode::Position => {
                    if let Some(kp) = rule.kp {
                        validate_positive(&format!("joints[{idx}].kp"), kp)?;
                    }
                    if let Some(kv) = rule.kv {
                        validate_non_negative(&format!("joints[{idx}].kv"), kv)?;
                    }
                }
                ActuatorMode::Velocity => {
                    if let Some(kp) = rule.kp
                        && (!kp.is_finite() || kp != 0.0)
                    {
                        return Err(Error::Invalid(format!(
                            "joints[{idx}].kp must be 0 or omitted for velocity mode, got {kp}"
                        )));
                    }
                    let effective_kv = rule.kv.unwrap_or(self.control.default_kv);
                    validate_positive(&format!("joints[{idx}].kv"), effective_kv)?;
                }
            }
            if let Some(eff) = rule.effort {
                validate_positive(&format!("joints[{idx}].effort"), eff)?;
            }
            if let Some(arm) = rule.armature {
                validate_non_negative(&format!("joints[{idx}].armature"), arm)?;
            }
            if let Some(scale) = rule.action_scale {
                validate_positive(&format!("joints[{idx}].action_scale"), scale)?;
            }
        }
        for (joint, &val) in &self.tracking.default_pose {
            if !val.is_finite() {
                return Err(Error::Invalid(format!(
                    "tracking.default_pose.{joint} must be finite, got {val}"
                )));
            }
        }
        let mut seen_cameras = HashSet::new();
        for (idx, cam) in self.cameras.iter().enumerate() {
            if cam.name.trim().is_empty() {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].name must not be empty"
                )));
            }
            if !seen_cameras.insert(cam.name.as_str()) {
                return Err(Error::Invalid(format!(
                    "duplicate camera name `{}` in robot profile",
                    cam.name
                )));
            }
            if cam.body.trim().is_empty() {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].body must not be empty"
                )));
            }
            if let Some(target) = &cam.target_body
                && target.trim().is_empty()
            {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].target_body must not be empty"
                )));
            }
            if !cam.pos.iter().all(|v| v.is_finite()) {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].pos must be finite, got {:?}",
                    cam.pos
                )));
            }
            if !cam.quat.iter().all(|v| v.is_finite()) {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].quat must be finite, got {:?}",
                    cam.quat
                )));
            }
            let qnorm = (cam.quat[0] * cam.quat[0]
                + cam.quat[1] * cam.quat[1]
                + cam.quat[2] * cam.quat[2]
                + cam.quat[3] * cam.quat[3])
                .sqrt();
            if qnorm <= 1e-12 {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].quat must have non-zero norm"
                )));
            }
            if let Some(euler) = cam.euler_deg
                && !euler.iter().all(|v| v.is_finite())
            {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].euler_deg must be finite, got {euler:?}"
                )));
            }
            validate_positive(&format!("cameras[{idx}].fovy"), cam.fovy)?;
            if cam.projection == CameraProjection::Perspective && cam.fovy >= 180.0 {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].fovy must be < 180 for perspective projection, got {}",
                    cam.fovy
                )));
            }
            for (k, &s) in cam.sensorsize.iter().enumerate() {
                validate_non_negative(&format!("cameras[{idx}].sensorsize[{k}]"), s)?;
            }
            if !cam.intrinsic.iter().all(|v| v.is_finite()) {
                return Err(Error::Invalid(format!(
                    "cameras[{idx}].intrinsic must be finite, got {:?}",
                    cam.intrinsic
                )));
            }
            validate_non_negative(&format!("cameras[{idx}].ipd"), cam.ipd)?;
        }
        Ok(())
    }

    /// Resolve per-joint control parameters by cascading all matching `[[joints]]`
    /// rules (case-insensitive substring match) over `[control]` defaults.
    #[must_use]
    pub fn resolve_joint(&self, joint_name: &str) -> JointControl {
        let lower = joint_name.to_ascii_lowercase();
        let mut out = JointControl {
            mode: ActuatorMode::Position,
            kp: self.control.default_kp,
            kv: self.control.default_kv,
            effort: None,
            armature: None,
            action_scale: self.control.default_action_scale,
        };
        for rule in &self.joints {
            if lower.contains(&rule.pattern.to_ascii_lowercase()) {
                if let Some(mode) = rule.mode {
                    out.mode = mode;
                    if matches!(mode, ActuatorMode::Velocity) && rule.kp.is_none() {
                        out.kp = 0.0;
                    }
                }
                if let Some(kp) = rule.kp {
                    out.kp = kp;
                }
                if let Some(kv) = rule.kv {
                    out.kv = kv;
                }
                if let Some(effort) = rule.effort {
                    out.effort = Some(effort);
                }
                if let Some(armature) = rule.armature {
                    out.armature = Some(armature);
                }
                if let Some(scale) = rule.action_scale {
                    out.action_scale = scale;
                }
            }
        }
        out
    }

    /// Resolve explicit per-joint `action_scale` values in `joint_names` order.
    #[must_use]
    pub fn resolve_action_scales(&self, joint_names: &[String]) -> Vec<f64> {
        joint_names
            .iter()
            .map(|name| self.resolve_joint(name).action_scale)
            .collect()
    }

    /// Resolve explicit per-joint [`ActuatorMode`] values in `joint_names` order.
    #[must_use]
    pub fn resolve_modes(&self, joint_names: &[String]) -> Vec<ActuatorMode> {
        joint_names
            .iter()
            .map(|name| self.resolve_joint(name).mode)
            .collect()
    }

    /// Build [`ExportOptions`] populated from `[robot]` and `[export]` with this
    /// profile attached for per-joint control overrides during export.
    #[must_use]
    pub fn to_export_options(&self) -> ExportOptions {
        ExportOptions {
            robot: self.robot.id.clone(),
            foot_geoms: self.export.foot_geoms.clone(),
            com_body: self.robot.com_body.clone(),
            substeps: self.export.substeps,
            key: self.export.key.clone(),
            feet_only: self.export.feet_only,
            locomotion: self.export.locomotion,
            servo: None,
            fusestatic: self.export.fusestatic,
            kp: None,
            damping: None,
            timestep: self.export.timestep,
            integrator: self.export.integrator,
            solver: self.export.solver,
            max_iterations: self.export.max_iterations,
            max_ls_iterations: self.export.max_ls_iterations,
            default_armature: self.export.default_armature,
            profile: Some(self.clone()),
        }
    }

    /// Apply per-joint PD servo gains, effort caps, armature overrides, and
    /// `max_frictionloss` clamping directly onto an [`EngineModel`].
    pub fn apply_control_to_model(&self, model: &mut EngineModel) {
        if !self.control.preserve_xml_actuators {
            for act in &mut model.actuators {
                let Some(target) = act.target else {
                    continue;
                };
                let Some(joint) = model.joints.get_mut(target) else {
                    continue;
                };
                let ctrl = self.resolve_joint(&joint.name);
                // Torque motor -> position servo: migrate torque range to force range.
                if act.biastype == 0 && act.ctrllimited && !act.forcelimited {
                    act.forcerange = act.ctrlrange;
                    act.forcelimited = true;
                }
                act.dyntype = 0;
                act.gaintype = 0;
                act.biastype = 1;
                match ctrl.mode {
                    ActuatorMode::Position => {
                        act.gainprm = vec![ctrl.kp];
                        act.biasprm = vec![0.0, -ctrl.kp, -ctrl.kv];
                    }
                    ActuatorMode::Velocity => {
                        act.gainprm = vec![ctrl.kv];
                        act.biasprm = vec![0.0, 0.0, -ctrl.kv];
                    }
                }
                act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                if matches!(ctrl.mode, ActuatorMode::Position) && joint.limited {
                    act.ctrlrange = joint.range;
                    act.ctrllimited = true;
                } else {
                    act.ctrllimited = false;
                }
                if let Some(effort) = ctrl.effort {
                    act.forcerange = [-effort, effort];
                    act.forcelimited = true;
                    joint.actfrcrange = [-effort, effort];
                    joint.actfrclimited = true;
                }
                if let Some(armature) = ctrl.armature
                    && let Some(dof) = model.dofs.get_mut(joint.dofadr)
                {
                    dof.armature = armature;
                }
            }
        }
        if let Some(cap) = self.control.max_frictionloss {
            for dof in &mut model.dofs {
                let is_free = model
                    .joints
                    .get(dof.joint)
                    .is_some_and(|j| j.kind == JointType::Free);
                if !is_free && dof.frictionloss > cap {
                    dof.frictionloss = cap;
                }
            }
        }
    }

    pub fn apply_cameras_to_model(&self, model: &mut EngineModel) -> Result<()> {
        let resolve_body = |model: &EngineModel, name: &str| -> Option<usize> {
            model.body_id(name).or_else(|| {
                model
                    .bodies
                    .iter()
                    .position(|b| b.name.split('/').next_back() == Some(name))
            })
        };
        for cam in &self.cameras {
            let body = resolve_body(model, &cam.body).ok_or_else(|| {
                Error::Invalid(format!(
                    "camera `{}` references unknown body `{}`",
                    cam.name, cam.body
                ))
            })?;
            let target_body = match cam.target_body.as_deref() {
                None => None,
                Some(tname) => Some(resolve_body(model, tname).ok_or_else(|| {
                    Error::Invalid(format!(
                        "camera `{}` references unknown target body `{tname}`",
                        cam.name
                    ))
                })?),
            };
            let quat = cam.resolve_quat()?;
            model.mount_camera(Camera {
                name: cam.name.clone(),
                body,
                mode: cam.mode,
                target_body,
                pos: cam.pos,
                quat,
                fovy: cam.fovy,
                projection: cam.projection,
                resolution: cam.resolution,
                sensorsize: cam.sensorsize,
                intrinsic: cam.intrinsic,
                ipd: cam.ipd,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robots::KNOWN_ROBOTS;

    #[test]
    fn all_known_robot_toml_profiles_parse_and_validate() -> Result<()> {
        for &id in KNOWN_ROBOTS {
            let profile = RobotProfile::load_for_robot(id)?
                .ok_or_else(|| Error::Invalid(format!("missing configs/robots/{id}.toml")))?;
            assert_eq!(profile.robot.id, id);
            assert!(
                !profile.tracking.tracked_bodies.is_empty(),
                "{id} must declare tracked_bodies"
            );
            assert!(
                !profile.export.foot_geoms.is_empty(),
                "{id} must list foot_geoms"
            );
        }
        Ok(())
    }
}
