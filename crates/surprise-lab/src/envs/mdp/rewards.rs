//! Built-in framework-general differentiable reward terms (`"lab::*"`).
//!
//! All built-in locomotion and regularization rewards return unscaled `[N]` tensors with
//! `scale_by_dt = true`, so [`crate::managers::reward_manager::RewardManager`] applies
//! `effective_weight * view.dt` consistently across every term while preserving full Burn
//! autodiff connectivity.

use crate::assets::model::Model;
use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{JointMask, RewardTermCfg};
use crate::envs::mdp::commands::{GaitPhaseCommand, JumpCommand, UniformVelocityCommand};
use crate::envs::mdp::{
    relative_root_z, resolve_contact_reading, validate_contact_sensor, validate_opt_sensor_name,
};
use crate::error::{Error, Result};
use crate::managers::observation_manager::JointSelection;
use crate::managers::term_registry::{RewardFactory, parse_params, register_reward_term};
use crate::utils::geometry::{
    ChainStep, Kinematics, conjugate, cross, gravity, part, rotate, unit_root, yaw,
};
use burn::tensor::{
    Device, Int, Tensor, TensorData,
    activation::{relu, sigmoid},
};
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
/// Registry function ID for upper-body torso roll/pitch angular velocity squared penalty.
pub const FUNC_TORSO_ANG_VEL_XY_L2: &str = "lab::torso_ang_vel_xy_l2";
/// Registry function ID for flat orientation (projected gravity XY squared) penalty.
pub const FUNC_FLAT_ORIENTATION_L2: &str = "lab::flat_orientation_l2";
/// Registry function ID for upper-body torso projected gravity XY squared penalty.
pub const FUNC_TORSO_ORIENTATION_L2: &str = "lab::torso_orientation_l2";
/// Registry function ID for exponential base height target reward.
pub const FUNC_BASE_HEIGHT_TARGET: &str = "lab::base_height_target";
/// Registry function ID for support-foot-referenced exponential base height reward.
pub const FUNC_BASE_HEIGHT_ABOVE_SUPPORT: &str = "lab::base_height_above_support";
/// Registry function ID for smooth differentiable anti-idle / anti-freeze penalty.
pub const FUNC_IDLE_PENALTY: &str = "lab::idle_penalty";
/// Registry function ID for setpoint-scaled mean-squared action rate penalty.
pub const FUNC_ACTION_RATE_L2: &str = "lab::action_rate_l2";
/// Registry function ID for raw sum-squared action rate penalty (`sum_j (a_t - a_{t-1})^2`).
pub const FUNC_ACTION_RATE_SUM_L2: &str = "lab::action_rate_sum_l2";
/// Registry function ID for mean-squared action magnitude penalty.
pub const FUNC_ACTION_L2: &str = "lab::action_l2";
/// Registry function ID for step-to-step action smoothness penalty.
pub const FUNC_ACTION_SMOOTHNESS_L2: &str = "lab::action_smoothness_l2";
/// Registry function ID for second-order action acceleration penalty (`mean_j (a_t - 2 a_{t-1} + a_{t-2})^2`).
pub const FUNC_ACTION_ACC_L2: &str = "lab::action_acc_l2";
/// Registry function ID for joint velocity L2 penalty.
pub const FUNC_JOINT_VEL_L2: &str = "lab::joint_vel_l2";
/// Registry function ID for joint acceleration L2 penalty.
pub const FUNC_JOINT_ACC_L2: &str = "lab::joint_acc_l2";
/// Registry function ID for soft joint position limit excess penalty.
pub const FUNC_JOINT_POS_LIMITS: &str = "lab::joint_pos_limits";
/// Registry function ID for mean-squared deviation from default joint pose.
pub const FUNC_JOINT_POS_DEFAULT_L2: &str = "lab::joint_pos_default_l2";
pub const FUNC_JOINT_DEVIATION_L1: &str = "lab::joint_deviation_l1";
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
pub const FUNC_FOOT_CLEARANCE: &str = "lab::foot_clearance";
pub const FUNC_FOOT_UNSAFE_EDGE: &str = "lab::foot_unsafe_edge";
pub const FUNC_FOOT_ALTERNATION: &str = "lab::foot_alternation";
pub const FUNC_GAIT_PHASE_CLEARANCE: &str = "lab::gait_phase_clearance";
pub const FUNC_GAIT_PHASE_CONTACT: &str = "lab::gait_phase_contact";
pub const FUNC_GAIT_STEP_OVER: &str = "lab::gait_step_over";
pub const FUNC_FOOT_IMPACT_VEL: &str = "lab::foot_impact_vel";
pub const FUNC_FEET_TOO_NEAR: &str = "lab::feet_too_near";
pub const FUNC_FEET_ORIENTATION_L2: &str = "lab::feet_orientation_l2";
pub const FUNC_STAND_STILL: &str = "lab::stand_still";
/// Registry function ID for undesired body contact force penalty.
pub const FUNC_UNDESIRED_CONTACTS: &str = "lab::undesired_contacts";

fn default_true() -> bool {
    true
}

fn default_height_std() -> f64 {
    0.15
}

fn default_foot_clearance_max_vel() -> f64 {
    1.0
}

fn default_edge_sample_radius() -> f64 {
    0.08
}

fn default_edge_height_scale() -> f64 {
    0.03
}

fn default_alt_ground_scale() -> f64 {
    0.04
}

fn default_alt_air_weight() -> f64 {
    5.0
}

fn default_gait_flat_height() -> f64 {
    0.08
}

fn default_gait_stair_height() -> f64 {
    0.18
}

fn default_gait_terrain_probe_radius() -> f64 {
    0.24
}

fn default_gait_lower_margin() -> f64 {
    0.01
}

fn default_gait_upper_margin() -> f64 {
    0.03
}

fn default_gait_stance_weight() -> f64 {
    2.0
}

fn default_gait_upper_weight() -> f64 {
    0.5
}

fn default_gait_contact_height() -> f64 {
    0.025
}

fn default_gait_contact_temp() -> f64 {
    0.01
}

fn default_feet_min_dist() -> f64 {
    0.16
}

fn default_support_height_std() -> f64 {
    0.12
}

fn default_idle_cmd_threshold() -> f64 {
    0.20
}

fn default_idle_min_vel_ratio() -> f64 {
    0.50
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseHeightAboveSupportParams {
    #[serde(default, alias = "target")]
    pub target_z: f64,
    #[serde(default = "default_support_height_std")]
    pub std: f64,
    #[serde(default = "default_gait_contact_height")]
    pub contact_height: f64,
    #[serde(default = "default_gait_contact_temp")]
    pub contact_temp: f64,
}

impl Default for BaseHeightAboveSupportParams {
    fn default() -> Self {
        Self {
            target_z: 0.0,
            std: default_support_height_std(),
            contact_height: default_gait_contact_height(),
            contact_temp: default_gait_contact_temp(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IdlePenaltyParams {
    #[serde(default = "default_idle_cmd_threshold")]
    pub cmd_threshold: f64,
    #[serde(default = "default_idle_min_vel_ratio")]
    pub min_vel_ratio: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl Default for IdlePenaltyParams {
    fn default() -> Self {
        Self {
            cmd_threshold: default_idle_cmd_threshold(),
            min_vel_ratio: default_idle_min_vel_ratio(),
            command_name: None,
        }
    }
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootClearanceParams {
    pub target_height: f64,
    #[serde(default = "default_foot_clearance_max_vel")]
    pub max_vel: f64,
    #[serde(default = "default_true")]
    pub one_sided: bool,
    #[serde(default)]
    pub command_name: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootUnsafeEdgeParams {
    #[serde(default = "default_edge_sample_radius")]
    pub sample_radius: f64,
    #[serde(default = "default_edge_height_scale")]
    pub height_scale: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootAlternationParams {
    #[serde(default = "default_alt_ground_scale")]
    pub ground_scale: f64,
    #[serde(default = "default_alt_air_weight")]
    pub air_weight: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseClearanceParams {
    #[serde(default = "default_gait_flat_height")]
    pub flat_height: f64,
    #[serde(default = "default_gait_stair_height")]
    pub stair_height: f64,
    #[serde(default = "default_gait_terrain_probe_radius")]
    pub terrain_probe_radius: f64,
    #[serde(default = "default_gait_lower_margin")]
    pub lower_margin: f64,
    #[serde(default = "default_gait_upper_margin")]
    pub upper_margin: f64,
    #[serde(default = "default_gait_stance_weight")]
    pub stance_weight: f64,
    #[serde(default = "default_gait_upper_weight")]
    pub upper_weight: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitPhaseClearanceParams {
    fn default() -> Self {
        Self {
            flat_height: default_gait_flat_height(),
            stair_height: default_gait_stair_height(),
            terrain_probe_radius: default_gait_terrain_probe_radius(),
            lower_margin: default_gait_lower_margin(),
            upper_margin: default_gait_upper_margin(),
            stance_weight: default_gait_stance_weight(),
            upper_weight: default_gait_upper_weight(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandStillParams {
    #[serde(default)]
    pub command_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitPhaseContactParams {
    #[serde(default = "default_gait_contact_height")]
    pub contact_height: f64,
    #[serde(default = "default_gait_contact_temp")]
    pub contact_temp: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitPhaseContactParams {
    fn default() -> Self {
        Self {
            contact_height: default_gait_contact_height(),
            contact_temp: default_gait_contact_temp(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

fn default_step_over_min_cmd_speed() -> f64 {
    0.25
}

fn default_step_over_fraction() -> f64 {
    0.80
}

fn default_step_over_min_dist() -> f64 {
    0.18
}

fn default_step_over_max_dist() -> f64 {
    0.28
}

fn default_step_over_pre_span() -> f64 {
    0.15
}

fn default_step_over_post_span() -> f64 {
    0.08
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitStepOverParams {
    #[serde(default = "default_step_over_min_cmd_speed")]
    pub min_cmd_speed: f64,
    #[serde(default = "default_step_over_fraction")]
    pub step_fraction: f64,
    #[serde(default = "default_step_over_min_dist")]
    pub min_step_over: f64,
    #[serde(default = "default_step_over_max_dist")]
    pub max_step_over: f64,
    #[serde(default = "default_step_over_pre_span")]
    pub pre_touchdown_span: f64,
    #[serde(default = "default_step_over_post_span")]
    pub post_touchdown_span: f64,
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

impl Default for GaitStepOverParams {
    fn default() -> Self {
        Self {
            min_cmd_speed: default_step_over_min_cmd_speed(),
            step_fraction: default_step_over_fraction(),
            min_step_over: default_step_over_min_dist(),
            max_step_over: default_step_over_max_dist(),
            pre_touchdown_span: default_step_over_pre_span(),
            post_touchdown_span: default_step_over_post_span(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

fn default_impact_height_threshold() -> f64 {
    0.06
}

fn default_impact_height_temp() -> f64 {
    0.015
}

fn default_impact_vel_threshold() -> f64 {
    0.45
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootImpactVelParams {
    #[serde(default = "default_impact_height_threshold")]
    pub height_threshold: f64,
    #[serde(default = "default_impact_height_temp")]
    pub height_temp: f64,
    #[serde(default = "default_impact_vel_threshold")]
    pub vel_threshold: f64,
}

impl Default for FootImpactVelParams {
    fn default() -> Self {
        Self {
            height_threshold: default_impact_height_threshold(),
            height_temp: default_impact_height_temp(),
            vel_threshold: default_impact_vel_threshold(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeetTooNearParams {
    #[serde(default = "default_feet_min_dist")]
    pub min_dist: f64,
}

impl Default for FeetTooNearParams {
    fn default() -> Self {
        Self {
            min_dist: default_feet_min_dist(),
        }
    }
}

// ---------------------------------------------------------------------------
// Internal compiled helpers
// ---------------------------------------------------------------------------

struct FootBodySpec {
    chain: Vec<ChainStep>,
    sole_center: Tensor<2>,
    capsule_indices: Vec<usize>,
    endpoint_range: std::ops::Range<usize>,
    endpoints: Vec<(Tensor<2>, f64)>,
}

struct FootBodies {
    feet: Vec<FootBodySpec>,
    body_ids: Tensor<1, Int>,
    sole_centers: Tensor<3>,
    endpoint_foot_ids: Tensor<1, Int>,
    endpoint_offsets: Tensor<3>,
    endpoint_radii: Tensor<2>,
    num_capsules: usize,
}

#[derive(Clone)]
struct FootKinematicsCache {
    sole_xy: Tensor<3>,
    sole_v_xy: Tensor<3>,
    sole_v_z: Tensor<2>,
    foot_quats: Tensor<3>,
    z_terrain: Tensor<2>,
    clearance: Tensor<2>,
}

fn compile_foot_bodies(model: &Model, device: &Device) -> Option<FootBodies> {
    let raw_feet = model.feet();
    if raw_feet.is_empty() {
        return None;
    }
    let mut grouped: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (idx, cap) in raw_feet.iter().enumerate() {
        grouped.entry(cap.body).or_default().push(idx);
    }
    let mut feet = Vec::with_capacity(grouped.len());
    let mut body_ids_data = Vec::with_capacity(grouped.len());
    let mut sole_centers_data = Vec::with_capacity(grouped.len() * 3);
    let mut ep_foot_ids_data = Vec::new();
    let mut ep_offsets_data = Vec::new();
    let mut ep_radii_data = Vec::new();

    for (foot_idx, (body, cap_indices)) in grouped.into_iter().enumerate() {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_bot = f64::INFINITY;
        let ep_start = ep_foot_ids_data.len();
        let mut endpoints = Vec::new();
        for &ci in &cap_indices {
            let cap = &raw_feet[ci];
            for pt in cap.points {
                x_min = x_min.min(pt[0] - cap.radius);
                x_max = x_max.max(pt[0] + cap.radius);
                y_min = y_min.min(pt[1] - cap.radius);
                y_max = y_max.max(pt[1] + cap.radius);
                z_bot = z_bot.min(pt[2] - cap.radius);
            }
            let p0 = [
                cap.points[0][0] as f32,
                cap.points[0][1] as f32,
                cap.points[0][2] as f32,
            ];
            let p1 = [
                cap.points[1][0] as f32,
                cap.points[1][1] as f32,
                cap.points[1][2] as f32,
            ];
            let r = cap.radius as f32;
            ep_foot_ids_data.push(foot_idx as i64);
            ep_offsets_data.extend_from_slice(&p0);
            ep_radii_data.push(r);
            endpoints.push((
                Tensor::from_data(TensorData::new(p0.to_vec(), [1, 3]), device),
                cap.radius,
            ));
            if (p0[0] - p1[0]).abs() + (p0[1] - p1[1]).abs() + (p0[2] - p1[2]).abs() > 1e-6 {
                ep_foot_ids_data.push(foot_idx as i64);
                ep_offsets_data.extend_from_slice(&p1);
                ep_radii_data.push(r);
                endpoints.push((
                    Tensor::from_data(TensorData::new(p1.to_vec(), [1, 3]), device),
                    cap.radius,
                ));
            }
        }
        let ep_end = ep_foot_ids_data.len();
        let sole = [
            (0.5 * (x_min + x_max)) as f32,
            (0.5 * (y_min + y_max)) as f32,
            z_bot as f32,
        ];
        body_ids_data.push((body + 1) as i64);
        sole_centers_data.extend_from_slice(&sole);
        feet.push(FootBodySpec {
            chain: Kinematics::chain(model, body, device),
            sole_center: Tensor::from_data(TensorData::new(sole.to_vec(), [1, 3]), device),
            capsule_indices: cap_indices,
            endpoint_range: ep_start..ep_end,
            endpoints,
        });
    }

    let f_count = feet.len();
    let p_count = ep_foot_ids_data.len();
    Some(FootBodies {
        feet,
        body_ids: Tensor::from_data(TensorData::new(body_ids_data, [f_count]), device),
        sole_centers: Tensor::from_data(
            TensorData::new(sole_centers_data, [1, f_count, 3]),
            device,
        ),
        endpoint_foot_ids: Tensor::from_data(TensorData::new(ep_foot_ids_data, [p_count]), device),
        endpoint_offsets: Tensor::from_data(
            TensorData::new(ep_offsets_data, [1, p_count, 3]),
            device,
        ),
        endpoint_radii: Tensor::from_data(TensorData::new(ep_radii_data, [1, p_count]), device),
        num_capsules: raw_feet.len(),
    })
}

fn eval_foot_kinematics(view: &EnvView<'_>, spec: &FootBodies) -> Result<FootKinematicsCache> {
    view.get_or_try_cache::<FootKinematicsCache, _>(|| {
        let f_count = spec.feet.len();
        let (sole_xy, sole_v_xy, sole_v_z, foot_quats, z_min) =
            if let Some(fk) = view.kinematics_leaves()? {
                let root_com = fk.subtree_com.clone().slice_dim(1, 1..2);
                let pos = fk.xpos.clone().select(1, spec.body_ids.clone());
                let q = fk.xquat.clone().select(1, spec.body_ids.clone());
                let cvel = fk.cvel.clone().select(1, spec.body_ids.clone());
                let w = part(&cvel, 0, 3);
                let v_com = part(&cvel, 3, 3);
                let world_sole = pos.clone() + rotate(&q, &spec.sole_centers);
                let v_sole = v_com - cross(&(world_sole.clone() - root_com), &w);
                let ep_pos = pos.select(1, spec.endpoint_foot_ids.clone());
                let ep_q = q.clone().select(1, spec.endpoint_foot_ids.clone());
                let ep_world = ep_pos + rotate(&ep_q, &spec.endpoint_offsets);
                let ep_z = part(&ep_world, 2, 1).squeeze_dim::<2>(2) - spec.endpoint_radii.clone();
                let mut per_foot_z = Vec::with_capacity(f_count);
                for foot in &spec.feet {
                    let mut cur = ep_z
                        .clone()
                        .slice_dim(1, foot.endpoint_range.start..foot.endpoint_range.start + 1);
                    for k in (foot.endpoint_range.start + 1)..foot.endpoint_range.end {
                        cur = cur.min_pair(ep_z.clone().slice_dim(1, k..k + 1));
                    }
                    per_foot_z.push(cur);
                }
                (
                    part(&world_sole, 0, 2),
                    part(&v_sole, 0, 2),
                    part(&v_sole, 2, 1).squeeze_dim::<2>(2),
                    q,
                    Tensor::cat(per_foot_z, 1),
                )
            } else {
                let mut xy_list = Vec::with_capacity(f_count);
                let mut v_xy_list = Vec::with_capacity(f_count);
                let mut v_z_list = Vec::with_capacity(f_count);
                let mut q_list = Vec::with_capacity(f_count);
                let mut z_list = Vec::with_capacity(f_count);
                for foot in &spec.feet {
                    let (pos_next, q_next) = Kinematics::eval_chain(&view.next.qpos, &foot.chain);
                    let (pos_prev, q_prev) = Kinematics::eval_chain(&view.prev.qpos, &foot.chain);
                    let world_next = pos_next.clone() + rotate(&q_next, &foot.sole_center);
                    let world_prev = pos_prev + rotate(&q_prev, &foot.sole_center);
                    let v_xy = (part(&world_next, 0, 2) - part(&world_prev, 0, 2)) / view.dt;
                    let v_z = (part(&world_next, 2, 1) - part(&world_prev, 2, 1)) / view.dt;
                    let mut min_z: Option<Tensor<2>> = None;
                    for (offset, radius) in &foot.endpoints {
                        let pt_world = pos_next.clone() + rotate(&q_next, offset);
                        let pz = part(&pt_world, 2, 1) - *radius;
                        min_z = Some(match min_z {
                            Some(prev) => prev.min_pair(pz),
                            None => pz,
                        });
                    }
                    xy_list.push(part(&world_next, 0, 2).unsqueeze_dim::<3>(1));
                    v_xy_list.push(v_xy.unsqueeze_dim::<3>(1));
                    v_z_list.push(v_z);
                    q_list.push(q_next.unsqueeze_dim::<3>(1));
                    z_list.push(min_z.unwrap_or_else(|| part(&world_next, 2, 1)));
                }
                (
                    Tensor::cat(xy_list, 1),
                    Tensor::cat(v_xy_list, 1),
                    Tensor::cat(v_z_list, 1),
                    Tensor::cat(q_list, 1),
                    Tensor::cat(z_list, 1),
                )
            };
        let z_terrain = match view.terrain {
            Some(t) => {
                let sx = part(&sole_xy, 0, 1).squeeze_dim::<2>(2);
                let sy = part(&sole_xy, 1, 1).squeeze_dim::<2>(2);
                t.sample_xy(sx, sy)
            }
            None => z_min.zeros_like(),
        };
        let clearance = z_min - z_terrain.clone().detach();
        Ok(FootKinematicsCache {
            sole_xy,
            sole_v_xy,
            sole_v_z,
            foot_quats,
            z_terrain,
            clearance,
        })
    })
}

fn velocity_moving_mask(
    view: &EnvView<'_>,
    command_name: Option<&str>,
) -> Result<Option<Tensor<1>>> {
    let vel_cmd = match command_name {
        Some(name) => Some(view.command::<UniformVelocityCommand>(name)?),
        None => view.first_command::<UniformVelocityCommand>(),
    };
    Ok(vel_cmd.map(|c| {
        let cmd = c.commands();
        let lin_sq = part(cmd, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1);
        let ang_sq = part(cmd, 2, 1).square().squeeze_dim::<1>(1);
        (lin_sq + ang_sq * 0.25).greater_elem(0.01).float()
    }))
}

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

/// Builds a [`RewardTermCfg`] for `"lab::torso_ang_vel_xy_l2"`.
#[must_use]
pub fn torso_ang_vel_xy_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TORSO_ANG_VEL_XY_L2,
        serde_json::json!({}),
    )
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

/// Builds a [`RewardTermCfg`] for `"lab::torso_orientation_l2"`.
#[must_use]
pub fn torso_orientation_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TORSO_ORIENTATION_L2,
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

#[must_use]
pub fn base_height_above_support(
    name: impl Into<String>,
    weight: f64,
    params: BaseHeightAboveSupportParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BASE_HEIGHT_ABOVE_SUPPORT,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn idle_penalty(
    name: impl Into<String>,
    weight: f64,
    params: IdlePenaltyParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_IDLE_PENALTY,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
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

/// Builds a [`RewardTermCfg`] for `"lab::action_acc_l2"`.
#[must_use]
pub fn action_acc_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(name, weight, FUNC_ACTION_ACC_L2, serde_json::json!({}))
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

#[must_use]
pub fn joint_deviation_l1(name: impl Into<String>, weight: f64, mask: JointMask) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_JOINT_DEVIATION_L1,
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

#[must_use]
pub fn foot_clearance(
    name: impl Into<String>,
    weight: f64,
    params: FootClearanceParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_CLEARANCE,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn foot_unsafe_edge(
    name: impl Into<String>,
    weight: f64,
    params: FootUnsafeEdgeParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_UNSAFE_EDGE,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn foot_alternation(
    name: impl Into<String>,
    weight: f64,
    params: FootAlternationParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_ALTERNATION,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn gait_phase_clearance(
    name: impl Into<String>,
    weight: f64,
    params: GaitPhaseClearanceParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_GAIT_PHASE_CLEARANCE,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn stand_still(
    name: impl Into<String>,
    weight: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_STAND_STILL,
        serde_json::json!({ "command_name": command_name }),
    )
}

#[must_use]
pub fn gait_phase_contact(
    name: impl Into<String>,
    weight: f64,
    params: GaitPhaseContactParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_GAIT_PHASE_CONTACT,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn gait_step_over(
    name: impl Into<String>,
    weight: f64,
    params: GaitStepOverParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_GAIT_STEP_OVER,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn foot_impact_vel(
    name: impl Into<String>,
    weight: f64,
    params: FootImpactVelParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_IMPACT_VEL,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
    )
}

#[must_use]
pub fn feet_too_near(name: impl Into<String>, weight: f64, min_dist: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FEET_TOO_NEAR,
        serde_json::json!({ "min_dist": min_dist }),
    )
}

#[must_use]
pub fn feet_orientation_l2(name: impl Into<String>, weight: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FEET_ORIENTATION_L2,
        serde_json::json!({}),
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
        FUNC_TORSO_ANG_VEL_XY_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_TORSO_ANG_VEL_XY_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        let w = view.torso_ang_vel_body()?;
                        Ok(part(&w, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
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
        FUNC_TORSO_ORIENTATION_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_TORSO_ORIENTATION_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        let (_, q) = view.torso_pose()?;
                        let g = gravity(&q);
                        Ok(part(&g, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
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
        FUNC_BASE_HEIGHT_ABOVE_SUPPORT,
        RewardFactory {
            validate: |raw| {
                let p: BaseHeightAboveSupportParams =
                    parse_params(FUNC_BASE_HEIGHT_ABOVE_SUPPORT, raw)?;
                if !p.target_z.is_finite() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.base_height_above_support.target_z",
                        reason: format!("target_z must be finite, got {}", p.target_z),
                    });
                }
                if !p.std.is_finite() || p.std <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.base_height_above_support.std",
                        reason: format!("std must be finite and > 0, got {}", p.std),
                    });
                }
                if !p.contact_height.is_finite() || p.contact_height <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.base_height_above_support.contact_height",
                        reason: format!(
                            "contact_height must be finite and > 0, got {}",
                            p.contact_height
                        ),
                    });
                }
                if !p.contact_temp.is_finite() || p.contact_temp <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.base_height_above_support.contact_temp",
                        reason: format!(
                            "contact_temp must be finite and > 0, got {}",
                            p.contact_temp
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: BaseHeightAboveSupportParams =
                    parse_params(FUNC_BASE_HEIGHT_ABOVE_SUPPORT, raw)?;
                let target_z = if p.target_z > 0.0 {
                    p.target_z
                } else {
                    ctx.model.nominal_standing_z()
                };
                let inv_std_sq = 1.0 / (p.std * p.std);
                let contact_height = p.contact_height;
                let inv_temp = 1.0 / p.contact_temp;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let z_root = part(&view.next.qpos, 2, 1).squeeze_dim::<1>(1);
                        let h_rel = if let (Some(spec), Some(_)) =
                            (foot_bodies.as_ref(), view.terrain)
                        {
                            let cache = eval_foot_kinematics(view, spec)?;
                            let p_contact = sigmoid(
                                (cache.clearance.mul_scalar(-1.0).add_scalar(contact_height))
                                    * inv_temp,
                            );
                            let eps = 1e-4;
                            let z_max = cache.z_terrain.clone().max_dim(1).squeeze_dim::<1>(1);
                            let p_sum = p_contact.clone().sum_dim(1).squeeze_dim::<1>(1);
                            let z_weighted =
                                (p_contact * cache.z_terrain).sum_dim(1).squeeze_dim::<1>(1);
                            let z_support = ((z_weighted + z_max * eps) / (p_sum + eps)).detach();
                            z_root - z_support
                        } else {
                            z_root
                        };
                        let err_sq = (h_rel - target_z).square();
                        let raw = (err_sq * (-inv_std_sq)).exp();
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => raw * mask,
                            None => raw,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_IDLE_PENALTY,
        RewardFactory {
            validate: |raw| {
                let p: IdlePenaltyParams = parse_params(FUNC_IDLE_PENALTY, raw)?;
                if !p.cmd_threshold.is_finite() || p.cmd_threshold <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.idle_penalty.cmd_threshold",
                        reason: format!(
                            "cmd_threshold must be finite and > 0, got {}",
                            p.cmd_threshold
                        ),
                    });
                }
                if !p.min_vel_ratio.is_finite() || p.min_vel_ratio <= 0.0 || p.min_vel_ratio > 1.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.idle_penalty.min_vel_ratio",
                        reason: format!("min_vel_ratio must be in (0, 1], got {}", p.min_vel_ratio),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.idle_penalty.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: IdlePenaltyParams = parse_params(FUNC_IDLE_PENALTY, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let cmd_threshold = p.cmd_threshold;
                let min_vel_ratio = p.min_vel_ratio;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_vel_cmd(view, cmd_name.as_deref())?;
                        let cmd_xy = part(cmd.commands(), 0, 2);
                        let cmd_speed =
                            (cmd_xy.clone().square().sum_dim(1).squeeze_dim::<1>(1) + 1e-8).sqrt();
                        let active = cmd_speed.clone().greater_elem(cmd_threshold).float();
                        let cmd_dir =
                            cmd_xy / cmd_speed.clone().clamp_min(1e-4).unsqueeze_dim::<2>(1);
                        let q_root = unit_root(&view.next.qpos);
                        let v_body =
                            rotate(&conjugate(&yaw(&q_root)), &part(&view.next.qvel, 0, 3));
                        let v_along = (part(&v_body, 0, 2) * cmd_dir)
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                        let shortfall = relu(cmd_speed.clone() * min_vel_ratio - v_along)
                            / cmd_speed.clamp_min(cmd_threshold);
                        Ok(shortfall.square() * active)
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
        FUNC_ACTION_ACC_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ACTION_ACC_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| {
                Ok((
                    Arc::new(|view| {
                        Ok((view.action.clone() - view.prev.previous.clone() * 2.0
                            + view.prev.prev_previous.clone())
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1))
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
        FUNC_JOINT_DEVIATION_L1,
        RewardFactory {
            validate: |raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_DEVIATION_L1, raw)?;
                if let JointMask::Entity(entity) = &p.mask {
                    entity.validate()?;
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_DEVIATION_L1, raw)?;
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
                        let raw = selected
                            .square()
                            .add_scalar(1.0e-6)
                            .sqrt()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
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
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], &view.next.qpos.device()));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let v_xy_sq = cache.sole_v_xy.square().sum_dim(2).squeeze_dim::<2>(2);
                        let contact_in =
                            resolve_contact_reading(view.sensors, sensor.as_deref(), None)
                                .filter(|c| c.in_contact.dims() == [n, spec.num_capsules]);
                        let in_contact = match contact_in {
                            Some(c) => {
                                let mut cols = Vec::with_capacity(spec.feet.len());
                                for foot in &spec.feet {
                                    let mut cur = part(&c.in_contact, foot.capsule_indices[0], 1);
                                    for &ci in &foot.capsule_indices[1..] {
                                        cur = cur.max_pair(part(&c.in_contact, ci, 1));
                                    }
                                    cols.push(cur);
                                }
                                Tensor::cat(cols, 1)
                            }
                            None => relu(cache.clearance.mul_scalar(-1.0).add_scalar(0.02) / 0.02),
                        };
                        Ok((v_xy_sq * in_contact).mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_CLEARANCE,
        RewardFactory {
            validate: |raw| {
                let p: FootClearanceParams = parse_params(FUNC_FOOT_CLEARANCE, raw)?;
                if !p.target_height.is_finite() || p.target_height <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_clearance.target_height",
                        reason: format!(
                            "target_height must be finite and > 0, got {}",
                            p.target_height
                        ),
                    });
                }
                if !p.max_vel.is_finite() || p.max_vel <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_clearance.max_vel",
                        reason: format!("max_vel must be finite and > 0, got {}", p.max_vel),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_clearance.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootClearanceParams = parse_params(FUNC_FOOT_CLEARANCE, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let target_height = p.target_height;
                let max_vel = p.max_vel;
                let one_sided = p.one_sided;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], &view.next.qpos.device()));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let speed = (cache.sole_v_xy.square().sum_dim(2).squeeze_dim::<2>(2)
                            + 1e-4)
                            .sqrt()
                            .detach()
                            .clamp_max(max_vel);
                        let err = if one_sided {
                            relu(cache.clearance.mul_scalar(-1.0).add_scalar(target_height))
                        } else {
                            cache.clearance.sub_scalar(target_height)
                        };
                        let cost = (err.square() * speed).sum_dim(1).squeeze_dim::<1>(1);
                        Ok(match velocity_moving_mask(view, cmd_name.as_deref())? {
                            Some(moving) => cost * moving,
                            None => cost,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_UNSAFE_EDGE,
        RewardFactory {
            validate: |raw| {
                let p: FootUnsafeEdgeParams = parse_params(FUNC_FOOT_UNSAFE_EDGE, raw)?;
                if !p.sample_radius.is_finite() || p.sample_radius <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.sample_radius",
                        reason: format!(
                            "sample_radius must be finite and > 0, got {}",
                            p.sample_radius
                        ),
                    });
                }
                if !p.height_scale.is_finite() || p.height_scale <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.height_scale",
                        reason: format!(
                            "height_scale must be finite and > 0, got {}",
                            p.height_scale
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootUnsafeEdgeParams = parse_params(FUNC_FOOT_UNSAFE_EDGE, raw)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let radius = p.sample_radius;
                let height_scale = p.height_scale;
                let inv_temp = 2.0 / p.height_scale;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let (Some(spec), Some(terrain)) = (foot_bodies.as_ref(), view.terrain)
                        else {
                            return Ok(Tensor::zeros([n], &view.next.qpos.device()));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let sx = part(&cache.sole_xy, 0, 1).squeeze_dim::<2>(2);
                        let sy = part(&cache.sole_xy, 1, 1).squeeze_dim::<2>(2);
                        let xs = Tensor::cat(
                            vec![
                                sx.clone().add_scalar(radius),
                                sx.clone().sub_scalar(radius),
                                sx.clone(),
                                sx,
                            ],
                            1,
                        );
                        let ys = Tensor::cat(
                            vec![
                                sy.clone(),
                                sy.clone(),
                                sy.clone().add_scalar(radius),
                                sy.sub_scalar(radius),
                            ],
                            1,
                        );
                        let z_nb = terrain.sample_xy(xs, ys).reshape([n, 4, f_count]);
                        let z_c = cache.z_terrain.unsqueeze_dim::<3>(1);
                        let diff = z_nb - z_c;
                        let delta_z = ((diff.square() + 1e-6).sqrt() - 1e-3)
                            .clamp_min(0.0)
                            .mean_dim(1)
                            .squeeze_dim::<2>(1);
                        let w_low = sigmoid(
                            (cache.clearance.mul_scalar(-1.0).add_scalar(height_scale)) * inv_temp,
                        );
                        Ok((w_low * delta_z).sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_ALTERNATION,
        RewardFactory {
            validate: |raw| {
                let p: FootAlternationParams = parse_params(FUNC_FOOT_ALTERNATION, raw)?;
                if !p.ground_scale.is_finite() || p.ground_scale <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_alternation.ground_scale",
                        reason: format!(
                            "ground_scale must be finite and > 0, got {}",
                            p.ground_scale
                        ),
                    });
                }
                if !p.air_weight.is_finite() || p.air_weight < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_alternation.air_weight",
                        reason: format!("air_weight must be finite and >= 0, got {}", p.air_weight),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_alternation.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootAlternationParams = parse_params(FUNC_FOOT_ALTERNATION, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let ground_mid = 0.5 * p.ground_scale;
                let inv_ground_temp = 1.0 / (0.375 * p.ground_scale);
                let air_weight = p.air_weight;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let Some(spec) = foot_bodies.as_ref().filter(|s| s.feet.len() >= 2) else {
                            return Ok(Tensor::zeros([n], &view.next.qpos.device()));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let grounded_prob = sigmoid(
                            (cache
                                .clearance
                                .clone()
                                .mul_scalar(-1.0)
                                .add_scalar(ground_mid))
                                * inv_ground_temp,
                        );
                        let mut both_grounded = part(&grounded_prob, 0, 1).squeeze_dim::<1>(1);
                        for k in 1..f_count {
                            both_grounded =
                                both_grounded * part(&grounded_prob, k, 1).squeeze_dim::<1>(1);
                        }
                        let h_pos = relu(cache.clearance);
                        let mut h_min = part(&h_pos, 0, 1).squeeze_dim::<1>(1);
                        for k in 1..f_count {
                            let h_k = part(&h_pos, k, 1).squeeze_dim::<1>(1);
                            h_min = ((h_min.clone() + h_k.clone())
                                - ((h_min - h_k).square() + 1e-4).sqrt())
                            .mul_scalar(0.5)
                            .clamp_min(0.0);
                        }
                        let cost = both_grounded + h_min * air_weight;
                        Ok(match velocity_moving_mask(view, cmd_name.as_deref())? {
                            Some(moving) => cost * moving,
                            None => cost,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_GAIT_PHASE_CLEARANCE,
        RewardFactory {
            validate: |raw| {
                let p: GaitPhaseClearanceParams = parse_params(FUNC_GAIT_PHASE_CLEARANCE, raw)?;
                if !p.flat_height.is_finite() || p.flat_height <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.flat_height",
                        reason: format!(
                            "flat_height must be finite and > 0, got {}",
                            p.flat_height
                        ),
                    });
                }
                if !p.stair_height.is_finite() || p.stair_height < p.flat_height {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.stair_height",
                        reason: format!(
                            "stair_height must be finite and >= flat_height, got {}",
                            p.stair_height
                        ),
                    });
                }
                if !p.terrain_probe_radius.is_finite() || p.terrain_probe_radius <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.terrain_probe_radius",
                        reason: format!(
                            "terrain_probe_radius must be finite and > 0, got {}",
                            p.terrain_probe_radius
                        ),
                    });
                }
                if !p.lower_margin.is_finite()
                    || p.lower_margin < 0.0
                    || !p.upper_margin.is_finite()
                    || p.upper_margin < 0.0
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.margins",
                        reason: "lower_margin and upper_margin must be finite and >= 0".into(),
                    });
                }
                if !p.stance_weight.is_finite()
                    || p.stance_weight < 0.0
                    || !p.upper_weight.is_finite()
                    || p.upper_weight < 0.0
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.weights",
                        reason: "stance_weight and upper_weight must be finite and >= 0".into(),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance.velocity_command_name",
                        reason: "velocity_command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseClearanceParams = parse_params(FUNC_GAIT_PHASE_CLEARANCE, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<GaitPhaseCommand>(name)?;
                } else if ctx.commands.first_of_type::<GaitPhaseCommand>().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_clearance",
                        reason:
                            "reward `lab::gait_phase_clearance` requires a GaitPhaseCommand term"
                                .into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let flat_height = p.flat_height;
                let stair_height = p.stair_height;
                let probe_r = p.terrain_probe_radius;
                let lower_margin = p.lower_margin;
                let upper_margin = p.upper_margin;
                let stance_weight = p.stance_weight;
                let upper_weight = p.upper_weight;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = match cmd_name.as_deref() {
                            Some(name) => view.command::<GaitPhaseCommand>(name)?,
                            None => view.first_command::<GaitPhaseCommand>().ok_or_else(|| {
                                Error::InvalidConfig {
                                    field: "commands",
                                    reason: "gait_phase_clearance requires a GaitPhaseCommand term"
                                        .into(),
                                }
                            })?,
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let gait_params = gait_cmd.params();
                        let stance_ratio = gait_params.stance_ratio;
                        let swing_span = 1.0 - stance_ratio;
                        let phase_offset = gait_params.phase_offset;
                        let phi = gait_cmd.phase();
                        let moving = match velocity_moving_mask(view, vel_cmd_name.as_deref())? {
                            Some(m) => m,
                            None => Tensor::ones([n], dev),
                        };

                        let mut swing_cols = Vec::with_capacity(f_count);
                        let mut arc_cols = Vec::with_capacity(f_count);
                        for f in 0..f_count {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let in_swing_f = phi_f.clone().greater_equal_elem(stance_ratio).float()
                                * moving.clone();
                            let u_f = ((phi_f - stance_ratio) / swing_span).clamp(0.0, 1.0);
                            let arc_f = (u_f * std::f64::consts::PI).sin();
                            swing_cols.push(in_swing_f.unsqueeze_dim::<2>(1));
                            arc_cols.push(arc_f.unsqueeze_dim::<2>(1));
                        }
                        let in_swing = Tensor::cat(swing_cols, 1);
                        let in_stance = in_swing.clone().neg().add_scalar(1.0);
                        let arc = Tensor::cat(arc_cols, 1);

                        let h_peak = if let Some(terrain) = view.terrain
                            && stair_height > flat_height
                        {
                            let sx = part(&cache.sole_xy, 0, 1).squeeze_dim::<2>(2).detach();
                            let sy = part(&cache.sole_xy, 1, 1).squeeze_dim::<2>(2).detach();
                            let xs = Tensor::cat(
                                vec![
                                    sx.clone().add_scalar(probe_r),
                                    sx.clone().sub_scalar(probe_r),
                                    sx.clone(),
                                    sx,
                                ],
                                1,
                            );
                            let ys = Tensor::cat(
                                vec![
                                    sy.clone(),
                                    sy.clone(),
                                    sy.clone().add_scalar(probe_r),
                                    sy.sub_scalar(probe_r),
                                ],
                                1,
                            );
                            let z_nb = terrain.sample_xy(xs, ys).reshape([n, 4, f_count]);
                            let z_c = cache.z_terrain.clone().detach().unsqueeze_dim::<3>(1);
                            let span = (z_nb - z_c).abs().max_dim(1).squeeze_dim::<2>(1);
                            (span * 0.7 + flat_height).clamp(flat_height, stair_height)
                        } else {
                            Tensor::full([n, f_count], flat_height, dev)
                        };

                        let h_des = h_peak * arc * in_swing.clone();
                        let clearance = cache.clearance;
                        let stance_cost =
                            relu(clearance.clone()).square() * in_stance * stance_weight;
                        let low_err =
                            relu(h_des.clone().sub_scalar(lower_margin) - clearance.clone());
                        let high_err = relu(clearance - h_des.add_scalar(upper_margin));
                        let swing_cost =
                            (low_err.square() + high_err.square() * upper_weight) * in_swing;
                        Ok((stance_cost + swing_cost).sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_STAND_STILL,
        RewardFactory {
            validate: |raw| {
                let p: StandStillParams = parse_params(FUNC_STAND_STILL, raw)?;
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.stand_still.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: StandStillParams = parse_params(FUNC_STAND_STILL, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let nj = ctx.model.joints();
                let offset = param_row(&ctx.model.offset, ctx.device);
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let Some(moving) = velocity_moving_mask(view, cmd_name.as_deref())? else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let standing = moving.neg().add_scalar(1.0);
                        let qvel_sq = part(&view.next.qvel, 6, nj)
                            .square()
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        let qpos_sq = (part(&view.next.qpos, 7, nj) - offset.clone())
                            .square()
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        let root_v_xy_sq = part(&view.next.qvel, 0, 2)
                            .square()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok((qvel_sq + qpos_sq * 2.0 + root_v_xy_sq * 2.0) * standing)
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_GAIT_PHASE_CONTACT,
        RewardFactory {
            validate: |raw| {
                let p: GaitPhaseContactParams = parse_params(FUNC_GAIT_PHASE_CONTACT, raw)?;
                if !p.contact_height.is_finite() || p.contact_height <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_contact.contact_height",
                        reason: format!(
                            "contact_height must be finite and > 0, got {}",
                            p.contact_height
                        ),
                    });
                }
                if !p.contact_temp.is_finite() || p.contact_temp <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_contact.contact_temp",
                        reason: format!(
                            "contact_temp must be finite and > 0, got {}",
                            p.contact_temp
                        ),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_contact.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_contact.velocity_command_name",
                        reason: "velocity_command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseContactParams = parse_params(FUNC_GAIT_PHASE_CONTACT, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<GaitPhaseCommand>(name)?;
                } else if ctx.commands.first_of_type::<GaitPhaseCommand>().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_phase_contact",
                        reason: "reward `lab::gait_phase_contact` requires a GaitPhaseCommand term"
                            .into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let contact_height = p.contact_height;
                let inv_temp = 1.0 / p.contact_temp;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = match cmd_name.as_deref() {
                            Some(name) => view.command::<GaitPhaseCommand>(name)?,
                            None => view.first_command::<GaitPhaseCommand>().ok_or_else(|| {
                                Error::InvalidConfig {
                                    field: "commands",
                                    reason: "gait_phase_contact requires a GaitPhaseCommand term"
                                        .into(),
                                }
                            })?,
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let gait_params = gait_cmd.params();
                        let stance_ratio = gait_params.stance_ratio;
                        let phase_offset = gait_params.phase_offset;
                        let phi = gait_cmd.phase();
                        let moving = match velocity_moving_mask(view, vel_cmd_name.as_deref())? {
                            Some(m) => m,
                            None => Tensor::ones([n], dev),
                        };

                        let mut swing_cols = Vec::with_capacity(f_count);
                        for f in 0..f_count {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let in_swing_f =
                                phi_f.greater_equal_elem(stance_ratio).float() * moving.clone();
                            swing_cols.push(in_swing_f.unsqueeze_dim::<2>(1));
                        }
                        let in_swing = Tensor::cat(swing_cols, 1);
                        let in_stance = in_swing.clone().neg().add_scalar(1.0);
                        let p_contact = sigmoid(
                            (cache.clearance.mul_scalar(-1.0).add_scalar(contact_height))
                                * inv_temp,
                        );
                        let match_score = in_stance * p_contact.clone()
                            + in_swing * p_contact.neg().add_scalar(1.0);
                        Ok(match_score.mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_GAIT_STEP_OVER,
        RewardFactory {
            validate: |raw| {
                let p: GaitStepOverParams = parse_params(FUNC_GAIT_STEP_OVER, raw)?;
                if !p.min_cmd_speed.is_finite() || p.min_cmd_speed < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.min_cmd_speed",
                        reason: format!(
                            "min_cmd_speed must be finite and >= 0, got {}",
                            p.min_cmd_speed
                        ),
                    });
                }
                if !p.step_fraction.is_finite() || p.step_fraction <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.step_fraction",
                        reason: format!(
                            "step_fraction must be finite and > 0, got {}",
                            p.step_fraction
                        ),
                    });
                }
                if !p.min_step_over.is_finite() || p.min_step_over < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.min_step_over",
                        reason: format!(
                            "min_step_over must be finite and >= 0, got {}",
                            p.min_step_over
                        ),
                    });
                }
                if !p.max_step_over.is_finite() || p.max_step_over < p.min_step_over {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.max_step_over",
                        reason: format!(
                            "max_step_over ({}) must be finite and >= min_step_over ({})",
                            p.max_step_over, p.min_step_over
                        ),
                    });
                }
                if !p.pre_touchdown_span.is_finite()
                    || p.pre_touchdown_span <= 0.0
                    || !p.post_touchdown_span.is_finite()
                    || p.post_touchdown_span <= 0.0
                    || p.pre_touchdown_span + p.post_touchdown_span >= 1.0
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.touchdown_span",
                        reason: format!(
                            "pre_touchdown_span ({}) and post_touchdown_span ({}) must be > 0 with sum < 1",
                            p.pre_touchdown_span, p.post_touchdown_span
                        ),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.velocity_command_name",
                        reason: "velocity_command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitStepOverParams = parse_params(FUNC_GAIT_STEP_OVER, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<GaitPhaseCommand>(name)?;
                } else if ctx.commands.first_of_type::<GaitPhaseCommand>().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over",
                        reason: "reward `lab::gait_step_over` requires a GaitPhaseCommand term"
                            .into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                } else if ctx
                    .commands
                    .first_of_type::<UniformVelocityCommand>()
                    .is_none()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over",
                        reason:
                            "reward `lab::gait_step_over` requires a UniformVelocityCommand term"
                                .into(),
                    });
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let min_cmd_speed = p.min_cmd_speed;
                let step_fraction = p.step_fraction;
                let min_step_over = p.min_step_over;
                let max_step_over = p.max_step_over;
                let pre_span = p.pre_touchdown_span;
                let post_span = p.post_touchdown_span;
                let cmd_name = p.command_name;
                let vel_cmd_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref().filter(|s| s.feet.len() >= 2) else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let gait_cmd = match cmd_name.as_deref() {
                            Some(name) => view.command::<GaitPhaseCommand>(name)?,
                            None => view.first_command::<GaitPhaseCommand>().ok_or_else(|| {
                                Error::InvalidConfig {
                                    field: "commands",
                                    reason: "gait_step_over requires a GaitPhaseCommand term"
                                        .into(),
                                }
                            })?,
                        };
                        let vel_cmd = match vel_cmd_name.as_deref() {
                            Some(name) => view.command::<UniformVelocityCommand>(name)?,
                            None => {
                                view.first_command::<UniformVelocityCommand>()
                                    .ok_or_else(|| Error::InvalidConfig {
                                        field: "commands",
                                        reason:
                                            "gait_step_over requires a UniformVelocityCommand term"
                                                .into(),
                                    })?
                            }
                        };
                        let vel = vel_cmd.commands();
                        let v_xy = part(vel, 0, 2);
                        let v_lin = (v_xy.clone().square().sum_dim(1) + 1e-8)
                            .sqrt()
                            .squeeze_dim::<1>(1);
                        let gate_lo = (min_cmd_speed - 0.05).max(0.0);
                        let cmd_gate = ((v_lin.clone() - gate_lo) / 0.10).clamp(0.0, 1.0);

                        let inv_v = v_lin.clone().unsqueeze_dim::<2>(1).recip();
                        let u_body = Tensor::cat(vec![v_xy * inv_v, Tensor::zeros([n, 1], dev)], 1);
                        let root_q = part(&view.next.qpos, 3, 4).detach();
                        let u_world_xy = part(&rotate(&root_q, &u_body), 0, 2);
                        let u_w_norm = (u_world_xy.clone().square().sum_dim(1) + 1e-8).sqrt();
                        let heading_xy = u_world_xy / u_w_norm;

                        let freq = gait_cmd.effective_frequency(vel);
                        let d_min = ((v_lin / (freq * 2.0)) * step_fraction)
                            .clamp(min_step_over, max_step_over);

                        let cache = eval_foot_kinematics(view, spec)?;
                        let p0 = cache.sole_xy.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
                        let p1 = cache.sole_xy.slice_dim(1, 1..2).squeeze_dim::<2>(1);

                        let phase_offset = gait_cmd.params().phase_offset;
                        let phi = gait_cmd.phase();
                        let mut total = Tensor::zeros([n], dev);
                        for (f, (p_swing, p_stance)) in [(0usize, (&p0, &p1)), (1usize, (&p1, &p0))]
                        {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let pre =
                                ((phi_f.clone() - (1.0 - pre_span)) / pre_span).clamp(0.0, 1.0);
                            let post = (phi_f.neg() / post_span + 1.0).clamp(0.0, 1.0);
                            let w_td = pre + post;

                            let adv = ((p_swing.clone() - p_stance.clone().detach())
                                * heading_xy.clone())
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                            let deficit = relu(d_min.clone() - adv);
                            total = total + deficit.square() * w_td;
                        }
                        Ok(total * cmd_gate)
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_IMPACT_VEL,
        RewardFactory {
            validate: |raw| {
                let p: FootImpactVelParams = parse_params(FUNC_FOOT_IMPACT_VEL, raw)?;
                if !p.height_threshold.is_finite() || p.height_threshold <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_impact_vel.height_threshold",
                        reason: format!(
                            "height_threshold must be finite and > 0, got {}",
                            p.height_threshold
                        ),
                    });
                }
                if !p.height_temp.is_finite() || p.height_temp <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_impact_vel.height_temp",
                        reason: format!(
                            "height_temp must be finite and > 0, got {}",
                            p.height_temp
                        ),
                    });
                }
                if !p.vel_threshold.is_finite() || p.vel_threshold < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_impact_vel.vel_threshold",
                        reason: format!(
                            "vel_threshold must be finite and >= 0, got {}",
                            p.vel_threshold
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootImpactVelParams = parse_params(FUNC_FOOT_IMPACT_VEL, raw)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let h_thresh = p.height_threshold;
                let inv_temp = 1.0 / p.height_temp;
                let v_thresh = p.vel_threshold;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let near_ground = sigmoid(
                            (cache.clearance.clone().neg().add_scalar(h_thresh)) * inv_temp,
                        );
                        let excess = relu(cache.sole_v_z.neg().sub_scalar(v_thresh));
                        Ok((near_ground * excess.square())
                            .sum_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FEET_TOO_NEAR,
        RewardFactory {
            validate: |raw| {
                let p: FeetTooNearParams = parse_params(FUNC_FEET_TOO_NEAR, raw)?;
                if !p.min_dist.is_finite() || p.min_dist <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.feet_too_near.min_dist",
                        reason: format!("min_dist must be finite and > 0, got {}", p.min_dist),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: FeetTooNearParams = parse_params(FUNC_FEET_TOO_NEAR, raw)?;
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let min_dist = p.min_dist;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref().filter(|s| s.feet.len() >= 2) else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let p0 = cache.sole_xy.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
                        let p1 = cache.sole_xy.slice_dim(1, 1..2).squeeze_dim::<2>(1);
                        let dist = ((p0 - p1).square().sum_dim(1) + 1e-6)
                            .sqrt()
                            .squeeze_dim::<1>(1);
                        Ok(relu(dist.neg().add_scalar(min_dist)))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FEET_ORIENTATION_L2,
        RewardFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_FEET_ORIENTATION_L2, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let g = gravity(&cache.foot_quats);
                        Ok(part(&g, 0, 2)
                            .square()
                            .sum_dim(2)
                            .squeeze_dim::<2>(2)
                            .sum_dim(1)
                            .squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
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
    use crate::assets::model::Model;
    use crate::envs::env_state::EnvState;
    use crate::envs::env_view::EnvView;
    use crate::envs::mdp::commands::{
        GaitPhaseCommand, GaitPhaseCommandParams, UniformVelocityCommand, VelocityCommandParams,
    };
    use crate::envs::vec_env::Mode;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::action_manager::ActionManager;
    use crate::managers::command_manager::CommandManager;
    use crate::managers::reward_manager::{CompiledRewardTerm, RewardManager};
    use crate::managers::term_registry::{CompileContext, compile_reward_term};
    use crate::sensors::sensor_cfg::SensorManagerCfg;
    use crate::sensors::sensor_manager::{SensorManager, SensorReadings};
    use crate::utils::geometry::Kinematics;
    use burn::tensor::{Tensor, TensorData};
    use std::collections::BTreeMap;
    use surprise_random::Key;

    #[test]
    fn gait_step_over_and_foot_impact_vel_forward_and_bptt_gradients() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| Error::Invalid("missing left_hip_pitch_joint".into()))?;
        let r_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "right_hip_pitch_joint")
            .ok_or_else(|| Error::Invalid("missing right_hip_pitch_joint".into()))?;

        let mut commands = CommandManager::new();
        commands.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [-0.3, 1.0],
                    lin_vel_y: [-0.3, 0.3],
                    ang_vel_z: [-0.8, 0.8],
                    resample_prob: 0.0,
                    standing_prob: 0.0,
                },
                &d,
            )?),
        );
        commands.insert(
            "gait_phase",
            Box::new(GaitPhaseCommand::new(
                GaitPhaseCommandParams {
                    frequency: 0.85,
                    stance_ratio: 0.55,
                    phase_offset: 0.5,
                    adaptive_step_length: Some(0.33),
                    min_frequency: 0.65,
                    max_frequency: 1.15,
                },
                dt,
                &d,
            )?),
        );
        commands.reset_all(4, &model, Mode::Eval, 1.0, Key::seed(1), &d)?;
        // 4 worlds at phi = 0.0 (foot 0 = left foot touchdown, foot 1 = right foot stance):
        // w0: standing [0,0,0] -> gated off (0.0)
        // w1: pure yaw turn [0,0,0.6] -> gated off (0.0)
        // w2: walking forward [0.55,0,0], feet side-by-side (step-by-step) -> penalized (>0)
        // w3: walking forward [0.55,0,0], left leg swung far forward (step-over-step) -> 0.0
        let v_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, // w0
            0.0, 0.0, 0.6, // w1
            0.55, 0.0, 0.0, // w2
            0.55, 0.0, 0.0, // w3
        ];
        commands
            .get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(v_data, [4, 3]), &d))?;

        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &commands,
            dt,
            extras: &extras,
        };
        let (so_fn, so_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_STEP_OVER,
            &serde_json::to_value(GaitStepOverParams::default()).unwrap(),
        )?;
        let (imp_fn, imp_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_IMPACT_VEL,
            &serde_json::to_value(FootImpactVelParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![
            CompiledRewardTerm {
                name: "step_over".into(),
                weight: 1.0,
                scale_by_dt: so_dt,
                func: so_fn,
            },
            CompiledRewardTerm {
                name: "impact".into(),
                weight: 1.0,
                scale_by_dt: imp_dt,
                func: imp_fn,
            },
        ])?;

        let kin = Kinematics::new(&model, &d)?;
        let root_z = model.init_root_z.unwrap_or(0.755) as f32;
        let mut q_next_vec = Vec::with_capacity(4 * nq);
        for w in 0..4 {
            let mut row = vec![0.0_f32; nq];
            row[2] = root_z;
            row[3] = 1.0; // identity quat wxyz
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            if w == 3 {
                // Swing left leg well ahead of right leg (> 0.28 m step-over).
                row[7 + l_hip_idx] = -1.05;
                row[7 + r_hip_idx] = 0.25;
            }
            q_next_vec.extend_from_slice(&row);
        }
        // Build q_prev so w0/w1 are still, w2 drops gently (-0.2 m/s), w3 slams down (-1.6 m/s).
        let mut q_prev_vec = q_next_vec.clone();
        q_prev_vec[2 * nq + 2] += (0.20 * dt) as f32;
        q_prev_vec[3 * nq + 2] += (1.60 * dt) as f32;

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec, [4, nq]), &d);
        let q_next_base = Tensor::from_data(TensorData::new(q_next_vec.clone(), [4, nq]), &d);
        let v_zero = Tensor::zeros([4, nv], &d);
        let act_zero = Tensor::zeros([4, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([4, actions.num_actuators()], &d);
        let empty_readings = SensorReadings::default();

        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([4], &d),
            com: Tensor::zeros([4, 3], &d),
            bias: Tensor::zeros([4, nj], &d),
            terrain_tiles: vec![0; 4],
            steps: Tensor::zeros([4], &d),
        };

        let eval_terms = |q_next: Tensor<2>,
                          scales: Option<&BTreeMap<String, f64>>|
         -> Result<(Tensor<1>, Vec<Tensor<1>>)> {
            let prev_state = make_state(q_prev.clone());
            let next_state = make_state(q_next);
            let view = EnvView::new(
                &model,
                &d,
                Mode::Eval,
                dt,
                100,
                &prev_state,
                &next_state,
                &act_zero,
                &ctrl_zero,
                &actions,
                &commands,
                Some(&empty_readings),
                None,
                Key::seed(2),
                &[],
                None,
                None,
                &kin,
            );
            let out = rewards.compute(&view, scales, true)?;
            Ok((
                out.total,
                vec![out.breakdown[0].1.clone(), out.breakdown[1].1.clone()],
            ))
        };

        // 1. Forward behavior checks (RewardManager scales by dt).
        let (_, terms) = eval_terms(q_next_base.clone(), None)?;
        let step_over_vals = terms[0].clone().try_into_data()?.try_into_vec_as::<f32>()?;
        let impact_vals = terms[1].clone().try_into_data()?.try_into_vec_as::<f32>()?;

        assert!(step_over_vals[0].abs() < 1e-7, "standing must be 0");
        assert!(step_over_vals[1].abs() < 1e-7, "pure yaw turn must be 0");
        assert!(
            step_over_vals[2] > 1e-4,
            "side-by-side at touchdown must be penalized, got {}",
            step_over_vals[2]
        );
        assert!(
            step_over_vals[3].abs() < 1e-7,
            "step-over-step (>d_min) must have 0 penalty, got {}",
            step_over_vals[3]
        );

        assert!(impact_vals[0].abs() < 1e-7, "still foot must have 0 impact");
        assert!(
            impact_vals[2].abs() < 1e-7,
            "gentle -0.2 m/s descent below 0.45 m/s deadzone must have 0 impact, got {}",
            impact_vals[2]
        );
        assert!(
            impact_vals[3] > 1e-3,
            "hard -1.6 m/s impact near ground must be penalized, got {}",
            impact_vals[3]
        );

        // 2. Autodiff gradient check on step_over for w2 (landing foot 0 = left leg).
        let mut only_step_over = BTreeMap::new();
        only_step_over.insert("step_over".into(), 1.0);
        only_step_over.insert("impact".into(), 0.0);
        let q_leaf = q_next_base.clone().inner().autodiff().require_grad();
        let (so_total, _) = eval_terms(q_leaf.clone(), Some(&only_step_over))?;
        let grads = so_total.sum().backward();
        let g_q = q_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing step_over grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let ad_l_hip = g_q[2 * nq + 7 + l_hip_idx];
        let ad_r_hip = g_q[2 * nq + 7 + r_hip_idx];

        // Stance leg (right hip) must have EXACT zero gradient due to `.detach()`.
        assert!(
            ad_r_hip.abs() < 1e-7,
            "detached stance leg must have 0 gradient, got {ad_r_hip}"
        );
        // Landing swing leg (left hip_pitch: more negative -> swings foot forward +X, lowering cost -> positive d(cost)/d(q_l_hip)).
        assert!(
            ad_l_hip > 1e-4,
            "left_hip_pitch grad should be > 0 so -grad swings left foot forward, got {ad_l_hip}"
        );

        // Central finite-difference verification on left_hip_pitch of w2.
        let eps = 1e-3_f32;
        let mut qp = q_next_vec.clone();
        qp[2 * nq + 7 + l_hip_idx] += eps;
        let mut qm = q_next_vec.clone();
        qm[2 * nq + 7 + l_hip_idx] -= eps;
        let fp = eval_terms(
            Tensor::from_data(TensorData::new(qp, [4, nq]), &d),
            Some(&only_step_over),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[2];
        let fm = eval_terms(
            Tensor::from_data(TensorData::new(qm, [4, nq]), &d),
            Some(&only_step_over),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[2];
        let fd_l_hip = (fp - fm) / (2.0 * eps);
        assert!(
            (ad_l_hip - fd_l_hip).abs() < 2e-4,
            "step_over autodiff ({ad_l_hip}) != FD ({fd_l_hip})"
        );

        // 3. Autodiff vs FD check on foot_impact_vel for w3 root z.
        let mut only_impact = BTreeMap::new();
        only_impact.insert("step_over".into(), 0.0);
        only_impact.insert("impact".into(), 1.0);
        let q_leaf2 = q_next_base.inner().autodiff().require_grad();
        let (impact_t, _) = eval_terms(q_leaf2.clone(), Some(&only_impact))?;
        let g_imp = q_leaf2
            .grad(&impact_t.sum().backward())
            .ok_or_else(|| Error::Invalid("missing impact grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let ad_z = g_imp[3 * nq + 2];
        let mut qpz = q_next_vec.clone();
        qpz[3 * nq + 2] += eps;
        let mut qmz = q_next_vec;
        qmz[3 * nq + 2] -= eps;
        let fpz = eval_terms(
            Tensor::from_data(TensorData::new(qpz, [4, nq]), &d),
            Some(&only_impact),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[3];
        let fmz = eval_terms(
            Tensor::from_data(TensorData::new(qmz, [4, nq]), &d),
            Some(&only_impact),
        )?
        .0
        .try_into_data()?
        .try_into_vec_as::<f32>()?[3];
        let fd_z = (fpz - fmz) / (2.0 * eps);
        assert!(
            ad_z < -1e-2 && (ad_z - fd_z).abs() < 5e-3,
            "foot_impact_vel autodiff ({ad_z}) != FD ({fd_z})"
        );
        Ok(())
    }
}
