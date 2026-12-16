//! Built-in framework-general differentiable reward terms (`"lab::*"`).
//!
//! All built-in locomotion and regularization rewards return unscaled `[N]` tensors with
//! `scale_by_dt = true`, so [`crate::managers::reward_manager::RewardManager`] applies
//! `effective_weight * view.dt` consistently across every term while preserving full Burn
//! autodiff connectivity.

use crate::assets::model::Model;
use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{JointMask, RewardTermCfg};
use crate::envs::mdp::commands::{JumpCommand, UniformVelocityCommand};
use crate::envs::mdp::{
    relative_root_z, resolve_contact_reading, validate_contact_sensor, validate_opt_sensor_name,
};
use crate::error::{Error, Result};
use crate::managers::observation_manager::JointSelection;
use crate::managers::term_registry::{RewardFactory, parse_params, register_reward_term};
use crate::utils::geometry::{
    ChainStep, Kinematics, conjugate, gravity, part, rotate, unit_root, yaw,
};
use burn::tensor::{Device, Int, Tensor, TensorData, activation::relu};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Registry function ID for exponential horizontal linear velocity tracking.
pub const FUNC_TRACK_LIN_VEL_XY: &str = "lab::track_lin_vel_xy";
/// Registry function ID for exponential yaw angular velocity tracking.
pub const FUNC_TRACK_ANG_VEL_Z: &str = "lab::track_ang_vel_z";
/// Registry function ID for vertical linear velocity squared penalty.
pub const FUNC_LIN_VEL_Z_L2: &str = "lab::lin_vel_z_l2";
/// Registry function ID for roll/pitch angular velocity squared penalty.
pub const FUNC_ANG_VEL_XY_L2: &str = "lab::ang_vel_xy_l2";
/// Registry function ID for flat orientation (projected gravity XY squared) penalty.
pub const FUNC_FLAT_ORIENTATION_L2: &str = "lab::flat_orientation_l2";
/// Registry function ID for exponential base height target reward.
pub const FUNC_BASE_HEIGHT_TARGET: &str = "lab::base_height_target";
/// Registry function ID for setpoint-scaled mean-squared action rate penalty.
pub const FUNC_ACTION_RATE_L2: &str = "lab::action_rate_l2";
/// Registry function ID for raw sum-squared action rate penalty (`sum_j (a_t - a_{t-1})^2`).
pub const FUNC_ACTION_RATE_SUM_L2: &str = "lab::action_rate_sum_l2";
/// Registry function ID for mean-squared action magnitude penalty.
pub const FUNC_ACTION_L2: &str = "lab::action_l2";
/// Registry function ID for step-to-step action smoothness penalty.
pub const FUNC_ACTION_SMOOTHNESS_L2: &str = "lab::action_smoothness_l2";
/// Registry function ID for joint velocity L2 penalty.
pub const FUNC_JOINT_VEL_L2: &str = "lab::joint_vel_l2";
/// Registry function ID for joint acceleration L2 penalty.
pub const FUNC_JOINT_ACC_L2: &str = "lab::joint_acc_l2";
/// Registry function ID for soft joint position limit excess penalty.
pub const FUNC_JOINT_POS_LIMITS: &str = "lab::joint_pos_limits";
/// Registry function ID for mean-squared deviation from default joint pose.
pub const FUNC_JOINT_POS_DEFAULT_L2: &str = "lab::joint_pos_default_l2";
/// Registry function ID for actuator PD torque L2 penalty (differentiating through `view.ctrl`).
pub const FUNC_TORQUE_L2: &str = "lab::torque_l2";
/// Registry function ID for constant alive survival bonus.
pub const FUNC_ALIVE_BONUS: &str = "lab::alive_bonus";
/// Registry function ID for upper-body / torso floor clearance barrier penalty.
pub const FUNC_TORSO_CLEARANCE_PENALTY: &str = "lab::torso_clearance_penalty";
/// Registry function ID for time-localized zero-TO jump apex height reward.
pub const FUNC_JUMP_APEX_HEIGHT: &str = "lab::jump_apex_height";
/// Registry function ID for foot air-time gait reward.
pub const FUNC_FEET_AIR_TIME: &str = "lab::feet_air_time";
/// Registry function ID for grounded foot sliding penalty.
pub const FUNC_FEET_SLIDE: &str = "lab::feet_slide";
/// Registry function ID for undesired body contact force penalty.
pub const FUNC_UNDESIRED_CONTACTS: &str = "lab::undesired_contacts";

fn default_true() -> bool {
    true
}

fn default_height_std() -> f64 {
    0.15
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

/// Parameters for `"lab::track_lin_vel_xy"` and `"lab::track_ang_vel_z"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackVelParams {
    pub std: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

/// Parameters for `"lab::base_height_target"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseHeightTargetParams {
    /// Target root height above ground (`<= 0.0` auto-uses `model.nominal_standing_z()`).
    #[serde(default, alias = "target")]
    pub target_z: f64,
    #[serde(default = "default_height_std")]
    pub std: f64,
}

/// Parameters for `"lab::action_rate_l2"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRateParams {
    #[serde(default = "default_true")]
    pub normalize_by_dim: bool,
    #[serde(default = "default_true")]
    pub scale_by_action_scale: bool,
}

impl Default for ActionRateParams {
    fn default() -> Self {
        Self {
            normalize_by_dim: true,
            scale_by_action_scale: true,
        }
    }
}

/// Parameters for joint-masked rewards (`"lab::joint_vel_l2"`, `"lab::joint_pos_default_l2"`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointMaskParams {
    #[serde(default)]
    pub mask: JointMask,
}

/// Parameters for `"lab::torso_clearance_penalty"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TorsoClearanceParams {
    pub margin: f64,
    pub linear: f64,
    pub quadratic: f64,
}

/// Parameters for `"lab::jump_apex_height"`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JumpApexHeightParams {
    #[serde(default)]
    pub broad_std: Option<f64>,
    #[serde(default)]
    pub sharp_std: Option<f64>,
    #[serde(default)]
    pub std: Option<f64>,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl JumpApexHeightParams {
    fn resolve_stds(&self) -> Result<(f64, f64)> {
        for val in [self.broad_std, self.sharp_std, self.std]
            .into_iter()
            .flatten()
        {
            if !val.is_finite() || val <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "rewards.jump_apex_height",
                    reason: format!("std parameters must be finite and > 0, got {val}"),
                });
            }
        }
        let broad = self.broad_std.or(self.std).unwrap_or(0.28);
        let sharp = self.sharp_std.or(self.std).unwrap_or(0.09);
        Ok((broad, sharp))
    }
}

/// Parameters for `"lab::feet_air_time"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeetAirTimeParams {
    pub threshold: f64,
    #[serde(default)]
    pub sensor: Option<String>,
}

/// Parameters for `"lab::feet_slide"`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorRefParams {
    #[serde(default)]
    pub sensor: Option<String>,
}

/// Parameters for `"lab::undesired_contacts"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UndesiredContactsParams {
    pub force_threshold: f32,
    #[serde(default)]
    pub sensor: Option<String>,
}

// ---------------------------------------------------------------------------
// Internal compiled helpers
// ---------------------------------------------------------------------------

struct FootTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
}

fn compile_foot_targets(model: &Model, device: &Device) -> Vec<FootTarget> {
    model
        .feet()
        .iter()
        .map(|foot| {
            let mid = [
                (0.5 * (foot.points[0][0] + foot.points[1][0])) as f32,
                (0.5 * (foot.points[0][1] + foot.points[1][1])) as f32,
                (0.5 * (foot.points[0][2] + foot.points[1][2])) as f32,
            ];
            FootTarget {
                chain: Kinematics::chain(model, foot.body, device),
                mid: Tensor::from_data(TensorData::new(mid.to_vec(), [1, 3]), device),
                radius: foot.radius,
            }
        })
        .collect()
}

fn min_foot_clearance(view: &EnvView<'_>, foot_targets: &[FootTarget]) -> Option<Tensor<1>> {
    if foot_targets.is_empty() {
        return None;
    }
    let ground_z = view
        .terrain
        .map(|t| t.root_ground_z(&view.next.qpos).squeeze_dim::<1>(1));
    let mut min_z: Option<Tensor<1>> = None;
    for foot in foot_targets {
        let (pos, q) = Kinematics::eval_chain(&view.next.qpos, &foot.chain);
        let world_pt = pos + rotate(&q, &foot.mid);
        let mut clear = part(&world_pt, 2, 1).squeeze_dim::<1>(1) - foot.radius;
        if let Some(gz) = &ground_z {
            clear = clear - gz.clone();
        }
        min_z = Some(match min_z {
            Some(prev) => prev.min_pair(clear),
            None => clear,
        });
    }
    min_z
}

struct PdActuatorSpec {
    kp: Tensor<2>,
    kv: Tensor<2>,
    effort_limit: Tensor<2>,
    is_vel: Tensor<2>,
    is_pos: Tensor<2>,
    actuated_sel: JointSelection,
    ctrl_slots: Tensor<1, Int>,
}

fn param_row(xs: &[f64], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
        device,
    )
}

fn compile_pd_actuators(model: &Model, device: &Device) -> Result<Option<PdActuatorSpec>> {
    if model.actuated_joint_indices.is_empty() {
        return Ok(None);
    }
    let num_actuated = model.actuated_joint_indices.len();
    let mut kp_vals = Vec::with_capacity(num_actuated);
    let mut kv_vals = Vec::with_capacity(num_actuated);
    let mut effort_vals = Vec::with_capacity(num_actuated);
    let mut is_vel_vals = Vec::with_capacity(num_actuated);
    let mut is_pos_vals = Vec::with_capacity(num_actuated);
    for &j in &model.actuated_joint_indices {
        let link = &model.links[j + 1];
        let is_vel = model.velocity_joints[j];
        kp_vals.push(link.stiffness);
        kv_vals.push(link.damping);
        effort_vals.push(link.effort);
        is_vel_vals.push(if is_vel { 1.0 } else { 0.0 });
        is_pos_vals.push(if is_vel { 0.0 } else { 1.0 });
    }
    let slot_ids: Vec<i32> = model
        .actuator_slots
        .iter()
        .map(|&s| i32::try_from(s).map_err(Error::from))
        .collect::<Result<_>>()?;
    let ctrl_slots = Tensor::from_data(TensorData::new(slot_ids, [num_actuated]), device);
    Ok(Some(PdActuatorSpec {
        kp: param_row(&kp_vals, device),
        kv: param_row(&kv_vals, device),
        effort_limit: param_row(&effort_vals, device),
        is_vel: param_row(&is_vel_vals, device),
        is_pos: param_row(&is_pos_vals, device),
        actuated_sel: JointSelection::compile(&JointMask::ActuatedAll, model, device)?,
        ctrl_slots,
    }))
}

/// Mask that suppresses standing/locomotion posture penalties during active jump flight
/// (`phase < 0.80`), matching the zero-TO jump behavior.
fn jump_loco_mask(view: &EnvView<'_>) -> Option<Tensor<1>> {
    let jump = view.first_command::<JumpCommand>()?;
    let state = jump.jump_state();
    let active = part(state, 0, 1).squeeze_dim::<1>(1);
    let phase = part(state, 2, 1).squeeze_dim::<1>(1);
    let in_jump_flight = active.greater_elem(0.5).bool_and(phase.lower_elem(0.80));
    Some(in_jump_flight.bool_not().float())
}

fn resolve_vel_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> Result<&'a UniformVelocityCommand> {
    match command_name {
        Some(name) => view.command::<UniformVelocityCommand>(name),
        None => view
            .first_command::<UniformVelocityCommand>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: "velocity tracking reward requires a UniformVelocityCommand term".into(),
            }),
    }
}

fn resolve_jump_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> Result<&'a JumpCommand> {
    match command_name {
        Some(name) => view.command::<JumpCommand>(name),
        None => view
            .first_command::<JumpCommand>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: "jump apex reward requires a JumpCommand term".into(),
            }),
    }
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

/// Builds a [`RewardTermCfg`] for `"lab::track_lin_vel_xy"`.
#[must_use]
pub fn track_lin_vel_xy(
    name: impl Into<String>,
    weight: f64,
    std: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TRACK_LIN_VEL_XY,
        serde_json::json!({ "std": std, "command_name": command_name }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::track_ang_vel_z"`.
#[must_use]
pub fn track_ang_vel_z(
    name: impl Into<String>,
    weight: f64,
    std: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TRACK_ANG_VEL_Z,
        serde_json::json!({ "std": std, "command_name": command_name }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::lin_vel_z_l2"`.
#[must_use]
pub fn lin_vel_z_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_LIN_VEL_Z_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::ang_vel_xy_l2"`.
#[must_use]
pub fn ang_vel_xy_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ANG_VEL_XY_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::flat_orientation_l2"`.
#[must_use]
pub fn flat_orientation_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FLAT_ORIENTATION_L2,
        serde_json::json!({}),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::base_height_target"` (`target_z <= 0.0` auto-uses
/// `model.nominal_standing_z()`).
#[must_use]
pub fn base_height_target(
    name: impl Into<String>,
    weight: f64,
    target_z: f64,
    std: f64,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BASE_HEIGHT_TARGET,
        serde_json::json!({ "target_z": target_z, "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::action_rate_l2"`.
#[must_use]
pub fn action_rate_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ACTION_RATE_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::action_rate_sum_l2"`.
#[must_use]
pub fn action_rate_sum_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ACTION_RATE_SUM_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::action_l2"`.
#[must_use]
pub fn action_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ACTION_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::action_smoothness_l2"`.
#[must_use]
pub fn action_smoothness_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_ACTION_SMOOTHNESS_L2,
        serde_json::json!({}),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::joint_vel_l2"`.
#[must_use]
pub fn joint_vel_l2(name: impl Into<String>, weight: f64, mask: JointMask) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_JOINT_VEL_L2,
        serde_json::json!({ "mask": mask }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::joint_acc_l2"`.
#[must_use]
pub fn joint_acc_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_JOINT_ACC_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::joint_pos_limits"`.
#[must_use]
pub fn joint_pos_limits(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_JOINT_POS_LIMITS, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::joint_pos_default_l2"`.
#[must_use]
pub fn joint_pos_default_l2(
    name: impl Into<String>,
    weight: f64,
    mask: JointMask,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_JOINT_POS_DEFAULT_L2,
        serde_json::json!({ "mask": mask }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::torque_l2"`.
#[must_use]
pub fn torque_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_TORQUE_L2, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::alive_bonus"`.
#[must_use]
pub fn alive_bonus(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ALIVE_BONUS, serde_json::json!({}))
}

/// Builds a [`RewardTermCfg`] for `"lab::torso_clearance_penalty"`.
#[must_use]
pub fn torso_clearance_penalty(
    name: impl Into<String>,
    weight: f64,
    margin: f64,
    linear: f64,
    quadratic: f64,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TORSO_CLEARANCE_PENALTY,
        serde_json::json!({
            "margin": margin,
            "linear": linear,
            "quadratic": quadratic,
        }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::jump_apex_height"`.
#[must_use]
pub fn jump_apex_height(
    name: impl Into<String>,
    weight: f64,
    broad_std: f64,
    sharp_std: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_JUMP_APEX_HEIGHT,
        serde_json::json!({
            "broad_std": broad_std,
            "sharp_std": sharp_std,
            "command_name": command_name,
        }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::feet_air_time"`.
#[must_use]
pub fn feet_air_time(
    name: impl Into<String>,
    weight: f64,
    threshold: f64,
    sensor: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FEET_AIR_TIME,
        serde_json::json!({ "threshold": threshold, "sensor": sensor }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::feet_slide"`.
#[must_use]
pub fn feet_slide(name: impl Into<String>, weight: f64, sensor: Option<String>) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FEET_SLIDE,
        serde_json::json!({ "sensor": sensor }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::undesired_contacts"`.
#[must_use]
pub fn undesired_contacts(
    name: impl Into<String>,
    weight: f64,
    force_threshold: f32,
    sensor: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_UNDESIRED_CONTACTS,
        serde_json::json!({ "force_threshold": force_threshold, "sensor": sensor }),
    )
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

fn validate_track_vel(raw: &serde_json::Value, func: &str) -> Result<()> {
    let p: TrackVelParams = parse_params(func, raw)?;
    if !p.std.is_finite() || p.std <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "rewards.std",
            reason: format!("std must be finite and > 0 for `{func}` (got {})", p.std),
        });
    }
    if let Some(name) = &p.command_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field: "rewards.command_name",
            reason: format!("command_name must be non-empty when specified for `{func}`"),
        });
    }
    Ok(())
}

pub(crate) fn register_terms() {
    register_reward_term(
        FUNC_TRACK_LIN_VEL_XY,
        RewardFactory {
            validate: |raw| validate_track_vel(raw, FUNC_TRACK_LIN_VEL_XY),
            compile: Arc::new(|ctx, raw| {
                let p: TrackVelParams = parse_params(FUNC_TRACK_LIN_VEL_XY, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let inv_std_sq = 1.0 / (p.std * p.std);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let q_root = unit_root(&view.next.qpos);
                        let v_body =
                            rotate(&conjugate(&yaw(&q_root)), &part(&view.next.qvel, 0, 3));
                        let err_sq = (part(&v_body, 0, 2) - part(cmd.commands(), 0, 2))
                            .square()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok((err_sq * (-inv_std_sq)).exp())
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_TRACK_ANG_VEL_Z,
        RewardFactory {
            validate: |raw| validate_track_vel(raw, FUNC_TRACK_ANG_VEL_Z),
            compile: Arc::new(|ctx, raw| {
                let p: TrackVelParams = parse_params(FUNC_TRACK_ANG_VEL_Z, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let inv_std_sq = 1.0 / (p.std * p.std);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let err_sq = (part(&view.next.qvel, 5, 1) - part(cmd.commands(), 2, 1))
                            .square()
                            .squeeze_dim::<1>(1);
                        Ok((err_sq * (-inv_std_sq)).exp())
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_LIN_VEL_Z_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_LIN_VEL_Z_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        let raw = part(&view.next.qvel, 2, 1).square().squeeze_dim::<1>(1);
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * mask,
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ANG_VEL_XY_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ANG_VEL_XY_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        Ok(part(&view.next.qvel, 3, 2)
                            .square()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_FLAT_ORIENTATION_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_FLAT_ORIENTATION_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        let g = gravity(&unit_root(&view.next.qpos));
                        Ok(part(&g, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_BASE_HEIGHT_TARGET,
        RewardFactory {
            validate: |raw| {
                let p: BaseHeightTargetParams = parse_params(FUNC_BASE_HEIGHT_TARGET, raw)?;
                if !p.target_z.is_finite() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.base_height_target.target_z",
                        reason: format!("target_z must be finite, got {}", p.target_z),
                    });
                }
                if !p.std.is_finite() || p.std <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.std",
                        reason: format!("std must be finite and > 0, got {}", p.std),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: BaseHeightTargetParams = parse_params(FUNC_BASE_HEIGHT_TARGET, raw)?;
                let target_z = if p.target_z > 0.0 {
                    p.target_z
                } else {
                    ctx.model.nominal_standing_z()
                };
                let inv_std_sq = 1.0 / (p.std * p.std);
                Ok((
                    Arc::new(move |view| {
                        let err_sq = (relative_root_z(view) - target_z).square();
                        let raw = (err_sq * (-inv_std_sq)).exp();
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * mask,
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ACTION_RATE_L2,
        RewardFactory {
            validate: |raw| {
                let _: ActionRateParams = parse_params(FUNC_ACTION_RATE_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: ActionRateParams = parse_params(FUNC_ACTION_RATE_L2, raw)?;
                Ok((
                    Arc::new(move |view| {
                        if !p.scale_by_action_scale && !p.normalize_by_dim {
                            return Ok(view.action_rate_sq());
                        }
                        let diff = view.action.clone() - view.prev.previous.clone();
                        let scaled = if p.scale_by_action_scale {
                            let scale_row =
                                view.actions.action_scale_tensor().unsqueeze_dim::<2>(0);
                            diff * scale_row
                        } else {
                            diff
                        };
                        let sq = scaled.square();
                        if p.normalize_by_dim {
                            Ok(sq.mean_dim(1).squeeze_dim::<1>(1))
                        } else {
                            Ok(sq.sum_dim(1).squeeze_dim::<1>(1))
                        }
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ACTION_RATE_SUM_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ACTION_RATE_SUM_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| Ok((Arc::new(|view| Ok(view.action_rate_sq())), true))),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ACTION_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ACTION_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        Ok(view.action.clone().square().mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ACTION_SMOOTHNESS_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ACTION_SMOOTHNESS_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        let raw = (view.action.clone() - view.prev.previous.clone())
                            .square()
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * (mask * 0.85 + 0.15),
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JOINT_VEL_L2,
        RewardFactory {
            validate: |raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_VEL_L2, raw)?;
                if let JointMask::Entity(entity) = &p.mask {
                    entity.validate()?;
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_VEL_L2, raw)?;
                let sel = JointSelection::compile_for_entity(
                    &p.mask,
                    ctx.model,
                    ctx.active_entity_name,
                    ctx.device,
                )?;
                let nj = ctx.model.joints();
                Ok((
                    Arc::new(move |view| {
                        let qv = part(&view.next.qvel, 6, nj);
                        match sel.apply(&qv) {
                            Some(selected) => Ok(selected.square().mean_dim(1).squeeze_dim::<1>(1)),
                            None => Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device())),
                        }
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JOINT_ACC_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_JOINT_ACC_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let nj = ctx.model.joints();
                Ok((
                    Arc::new(move |view| {
                        Ok(
                            ((part(&view.next.qvel, 6, nj) - part(&view.prev.qvel, 6, nj))
                                / view.dt)
                                .square()
                                .mean_dim(1)
                                .squeeze_dim::<1>(1),
                        )
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JOINT_POS_LIMITS,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_JOINT_POS_LIMITS, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let nj = ctx.model.joints();
                let soft_lo = param_row(&ctx.model.soft[0], ctx.device);
                let soft_hi = param_row(&ctx.model.soft[1], ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let q_joints = part(&view.next.qpos, 7, nj);
                        Ok((relu(q_joints.clone() - soft_hi.clone())
                            + relu(soft_lo.clone() - q_joints))
                        .sum_dim(1)
                        .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JOINT_POS_DEFAULT_L2,
        RewardFactory {
            validate: |raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_DEFAULT_L2, raw)?;
                if let JointMask::Entity(entity) = &p.mask {
                    entity.validate()?;
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_DEFAULT_L2, raw)?;
                let sel = JointSelection::compile_for_entity(
                    &p.mask,
                    ctx.model,
                    ctx.active_entity_name,
                    ctx.device,
                )?;
                let nj = ctx.model.joints();
                let offset = param_row(&ctx.model.offset, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let diff = part(&view.next.qpos, 7, nj) - offset.clone();
                        let Some(selected) = sel.apply(&diff) else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let raw = selected.square().mean_dim(1).squeeze_dim::<1>(1);
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * mask,
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_TORQUE_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_TORQUE_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let nj = ctx.model.joints();
                let pd_opt = compile_pd_actuators(ctx.model, ctx.device)?;
                Ok((
                    Arc::new(move |view| {
                        let Some(pd) = &pd_opt else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let q_joints = part(&view.next.qpos, 7, nj);
                        let qv_joints = part(&view.next.qvel, 6, nj);
                        let (Some(q_act), Some(qd_act)) = (
                            pd.actuated_sel.apply(&q_joints),
                            pd.actuated_sel.apply(&qv_joints),
                        ) else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let target = view.ctrl.clone().select(1, pd.ctrl_slots.clone());
                        let tau_pos = pd.kp.clone() * (target.clone() - q_act)
                            - pd.kv.clone() * qd_act.clone();
                        let tau_vel = pd.kv.clone() * (target - qd_act);
                        let tau_raw = tau_pos * pd.is_pos.clone() + tau_vel * pd.is_vel.clone();
                        let tau = tau_raw
                            .max_pair(-pd.effort_limit.clone())
                            .min_pair(pd.effort_limit.clone());
                        Ok(tau.square().mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_ALIVE_BONUS,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ALIVE_BONUS, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| Ok(Tensor::ones([view.num_envs()], &view.next.qpos.device()))),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_TORSO_CLEARANCE_PENALTY,
        RewardFactory {
            validate: |raw| {
                let p: TorsoClearanceParams = parse_params(FUNC_TORSO_CLEARANCE_PENALTY, raw)?;
                if !p.margin.is_finite() || p.margin <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.torso_clearance.margin",
                        reason: format!("margin must be finite and > 0, got {}", p.margin),
                    });
                }
                if !p.linear.is_finite() || !p.quadratic.is_finite() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.torso_clearance",
                        reason: format!(
                            "linear and quadratic must be finite, got linear={}, quadratic={}",
                            p.linear, p.quadratic
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: TorsoClearanceParams = parse_params(FUNC_TORSO_CLEARANCE_PENALTY, raw)?;
                Ok((
                    Arc::new(move |view| {
                        let Some(clear) = view.torso_clearance() else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let violation =
                            relu(clear.mul_scalar(-1.0).add_scalar(p.margin)) / p.margin;
                        Ok(violation.clone() * p.linear + violation.square() * p.quadratic)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_JUMP_APEX_HEIGHT,
        RewardFactory {
            validate: |raw| {
                let p: JumpApexHeightParams = parse_params(FUNC_JUMP_APEX_HEIGHT, raw)?;
                let _ = p.resolve_stds()?;
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.jump_apex_height.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: JumpApexHeightParams = parse_params(FUNC_JUMP_APEX_HEIGHT, raw)?;
                let (broad_std, sharp_std) = p.resolve_stds()?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<JumpCommand>(name)?;
                } else if ctx.commands.first_of_type::<JumpCommand>().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.jump_apex_height",
                        reason: "reward `lab::jump_apex_height` requires a JumpCommand term".into(),
                    });
                }
                let inv_broad_sq = 1.0 / (broad_std * broad_std);
                let inv_sharp_sq = 1.0 / (sharp_std * sharp_std);
                let nominal_z = ctx.model.nominal_standing_z();
                let foot_targets = compile_foot_targets(ctx.model, ctx.device);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let jump = resolve_jump_cmd(view, cmd_name.as_deref())?;
                        let spec = jump.cfg();
                        let apex_phase = f64::from(spec.apex_phase);
                        let apex_phase_std = f64::from(spec.apex_phase_std);
                        let jstate = jump.jump_state();
                        let active = part(jstate, 0, 1).squeeze_dim::<1>(1);
                        let target_h = part(jstate, 1, 1).squeeze_dim::<1>(1);
                        let phase = part(jstate, 2, 1).squeeze_dim::<1>(1);

                        let w_apex = ((phase.clone() - apex_phase) / apex_phase_std)
                            .square()
                            .neg()
                            .exp();
                        let z_goal = target_h.clone() + nominal_z;
                        let err_sq = (relative_root_z(view) - z_goal).square();
                        let apex_score = (err_sq.clone() * (-inv_broad_sq)).exp() * 0.5
                            + (err_sq * (-inv_sharp_sq)).exp() * 0.5;
                        let clear_score =
                            if let Some(clear) = min_foot_clearance(view, &foot_targets) {
                                let target_clear = relu(target_h.clone() - 0.16) + 0.06;
                                let ratio = relu(clear) / target_clear;
                                (ratio * (-2.5)).exp().neg() + 1.0
                            } else {
                                Tensor::zeros([view.num_envs()], &view.next.qpos.device())
                            };
                        let launch_phase = (apex_phase - 0.18).max(0.20);
                        let w_launch = ((phase - launch_phase) / 0.08).square().neg().exp();
                        let vz = part(&view.next.qvel, 2, 1).squeeze_dim::<1>(1);
                        let v_goal = (relu(target_h - 0.12) * (2.0 * 9.81) + 0.5).sqrt();
                        let raw_launch = ((vz - v_goal.clone()) / 1.1).square().neg().exp();
                        let base_launch = (v_goal / 1.1).square().neg().exp();
                        let launch_score = relu(raw_launch - base_launch);
                        Ok(active
                            * (w_apex * (apex_score * 0.40 + clear_score * 0.35)
                                + w_launch * launch_score * 0.35))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_FEET_AIR_TIME,
        RewardFactory {
            validate: |raw| {
                let p: FeetAirTimeParams = parse_params(FUNC_FEET_AIR_TIME, raw)?;
                if !p.threshold.is_finite() || p.threshold < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.feet_air_time.threshold",
                        reason: format!("threshold must be finite and >= 0, got {}", p.threshold),
                    });
                }
                validate_opt_sensor_name(
                    "rewards.feet_air_time.sensor",
                    p.sensor.as_deref(),
                    FUNC_FEET_AIR_TIME,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: FeetAirTimeParams = parse_params(FUNC_FEET_AIR_TIME, raw)?;
                validate_contact_sensor(ctx.sensors, p.sensor.as_deref(), None)?;
                if !ctx.sensors.has_contact_air_time(p.sensor.as_deref()) {
                    return Err(Error::InvalidConfig {
                        field: "rewards.feet_air_time.sensor",
                        reason: format!(
                            "reward `{FUNC_FEET_AIR_TIME}` requires contact sensor `{}` with track_air_time = true",
                            p.sensor.as_deref().unwrap_or("contact_feet")
                        ),
                    });
                }
                let threshold = p.threshold;
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let Some(contact) =
                            resolve_contact_reading(view.sensors, sensor.as_deref(), None)
                        else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let air = relu(contact.air_time.clone() - threshold)
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        if let Some(vel_cmd) = view.first_command::<UniformVelocityCommand>() {
                            let moving = part(vel_cmd.commands(), 0, 2)
                                .square()
                                .sum_dim(1)
                                .squeeze_dim::<1>(1)
                                .greater_elem(0.0025)
                                .float();
                            Ok(air * moving)
                        } else {
                            Ok(air)
                        }
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_FEET_SLIDE,
        RewardFactory {
            validate: |raw| {
                let p: SensorRefParams = parse_params(FUNC_FEET_SLIDE, raw)?;
                validate_opt_sensor_name(
                    "rewards.feet_slide.sensor",
                    p.sensor.as_deref(),
                    FUNC_FEET_SLIDE,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: SensorRefParams = parse_params(FUNC_FEET_SLIDE, raw)?;
                validate_contact_sensor(ctx.sensors, p.sensor.as_deref(), None)?;
                let foot_targets = compile_foot_targets(ctx.model, ctx.device);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        if foot_targets.is_empty() {
                            return Ok(Tensor::zeros([n], &view.next.qpos.device()));
                        }
                        let contact_in =
                            resolve_contact_reading(view.sensors, sensor.as_deref(), None)
                                .filter(|c| c.in_contact.dims() == [n, foot_targets.len()]);
                        let mut slide_sum = Tensor::zeros([n], &view.next.qpos.device());
                        for (i, foot) in foot_targets.iter().enumerate() {
                            let (pos_next, q_next) =
                                Kinematics::eval_chain(&view.next.qpos, &foot.chain);
                            let world_next = pos_next + rotate(&q_next, &foot.mid);
                            let (pos_prev, q_prev) =
                                Kinematics::eval_chain(&view.prev.qpos, &foot.chain);
                            let world_prev = pos_prev + rotate(&q_prev, &foot.mid);
                            let v_xy_sq = ((part(&world_next, 0, 2) - part(&world_prev, 0, 2))
                                / view.dt)
                                .square()
                                .sum_dim(1)
                                .squeeze_dim::<1>(1);
                            let in_contact = match contact_in {
                                Some(c) => part(&c.in_contact, i, 1).squeeze_dim::<1>(1),
                                None => {
                                    let wz = part(&world_next, 2, 1);
                                    let clear = match view.terrain {
                                        Some(t) => {
                                            let wx = part(&world_next, 0, 1);
                                            let wy = part(&world_next, 1, 1);
                                            wz - t.sample_xy(wx, wy) - foot.radius
                                        }
                                        None => wz - foot.radius,
                                    };
                                    relu(
                                        clear.squeeze_dim::<1>(1).mul_scalar(-1.0).add_scalar(0.02)
                                            / 0.02,
                                    )
                                }
                            };
                            slide_sum = slide_sum + v_xy_sq * in_contact;
                        }
                        let num_feet = foot_targets.len() as f64;
                        Ok(slide_sum / num_feet)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_UNDESIRED_CONTACTS,
        RewardFactory {
            validate: |raw| {
                let p: UndesiredContactsParams = parse_params(FUNC_UNDESIRED_CONTACTS, raw)?;
                if !p.force_threshold.is_finite() || p.force_threshold < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.undesired_contacts.force_threshold",
                        reason: format!(
                            "force_threshold must be finite and >= 0, got {}",
                            p.force_threshold
                        ),
                    });
                }
                validate_opt_sensor_name(
                    "rewards.undesired_contacts.sensor",
                    p.sensor.as_deref(),
                    FUNC_UNDESIRED_CONTACTS,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: UndesiredContactsParams = parse_params(FUNC_UNDESIRED_CONTACTS, raw)?;
                validate_contact_sensor(ctx.sensors, p.sensor.as_deref(), Some("contact_illegal"))?;
                let threshold = f64::from(p.force_threshold);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let Some(contact) = resolve_contact_reading(
                            view.sensors,
                            sensor.as_deref(),
                            Some("contact_illegal"),
                        ) else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        Ok(relu(contact.forces.clone() - threshold)
                            .mean_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::env_state::EnvState;
    use crate::envs::mdp::commands::{UniformVelocityCommand, VelocityCommandParams};
    use crate::envs::vec_env::Mode;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::action_manager::ActionManager;
    use crate::managers::command_manager::CommandManager;
    use crate::managers::reward_manager::{CompiledRewardTerm, RewardManager};
    use crate::managers::term_registry::{CompileContext, TermRegistry};
    use crate::sensors::{SensorManager, SensorManagerCfg};
    use std::collections::BTreeMap;
    use surprise_random::Key;

    #[test]
    fn builtin_rewards_compile_and_evaluate_differentiably() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(
            &SensorManagerCfg::standard_locomotion(),
            &model,
            None,
            0.02,
            &d,
        )?;
        let mut commands = CommandManager::new();
        let mut vel = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.5, 0.5],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [0.0, 0.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        vel.set_commands(Tensor::from_data(
            TensorData::new(vec![0.5_f32, 0.0, 0.0, 0.5, 0.0, 0.0], [2, 3]),
            &d,
        ))?;
        commands.insert("base_velocity", Box::new(vel));

        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &commands,
            dt: 0.02,
            extras: &extras,
        };

        let specs = vec![
            track_lin_vel_xy("track_lin", 2.0, 0.5, None),
            flat_orientation_l2("flat", -2.0),
            alive_bonus("alive", 0.5),
            torque_l2("torque", -1e-4),
            joint_pos_limits("jlim", -2.0),
        ];
        let mut compiled = Vec::with_capacity(specs.len());
        for entry in &specs {
            let (func, scale_by_dt, _) =
                TermRegistry::compile_reward_term(&ctx, &entry.func, &entry.params)?;
            compiled.push(CompiledRewardTerm {
                name: entry.name.clone(),
                weight: entry.weight,
                scale_by_dt,
                func,
            });
        }
        let mgr = RewardManager::new(compiled)?;

        let mut qpos = vec![0.0f32; 2 * model.qpos()];
        for i in 0..2 {
            qpos[i * model.qpos() + 2] = 0.78;
            qpos[i * model.qpos() + 3] = 1.0;
        }
        let state = EnvState {
            qpos: Tensor::from_data(TensorData::new(qpos, [2, model.qpos()]), &d),
            qvel: Tensor::zeros([2, model.qvel()], &d),
            warm: Tensor::zeros([2, model.qvel()], &d),
            previous: Tensor::zeros([2, actions.action_dim()], &d),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, model.joints()], &d),
            terrain_tiles: vec![0, 0],
            steps: Tensor::zeros([2], &d),
        };
        let act = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([2, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            100,
            &state,
            &state,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(1),
            &[],
            None,
            None,
            &kin,
        );
        let out = mgr.compute(&view, None, true)?;
        assert_eq!(out.total.dims(), [2]);
        assert_eq!(out.breakdown.len(), 5);
        Ok(())
    }
}
