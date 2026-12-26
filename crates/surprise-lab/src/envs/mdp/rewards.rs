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
/// Registry function ID for integrated world-frame heading alignment penalty (`1 - <f_hat, h_ref>`).
pub const FUNC_TRACK_HEADING: &str = "lab::track_heading";
/// Registry function ID for forward-clamped world-frame virtual carrot progress & lateral drift penalty.
pub const FUNC_TRACK_CARROT: &str = "lab::track_carrot";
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
/// Registry function ID for differentiable 3D lower-limb and swinging-toe terrain clearance barrier.
pub const FUNC_LIMB_TERRAIN_CLEARANCE: &str = "lab::limb_terrain_clearance";

fn default_true() -> bool {
    true
}

fn default_height_std() -> f64 {
    0.15
}

fn default_foot_clearance_max_vel() -> f64 {
    1.0
}

fn default_edge_step_threshold() -> f64 {
    0.03
}

fn default_edge_kappa_max() -> f64 {
    0.4
}

fn default_edge_descent_clearance() -> f64 {
    0.04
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

fn default_carrot_fwd_weight() -> f64 {
    0.5
}

fn default_carrot_lat_weight() -> f64 {
    1.5
}

fn default_carrot_fwd_deadzone() -> f64 {
    0.15
}

/// Parameters for `"lab::track_heading"`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackHeadingParams {
    #[serde(default)]
    pub command_name: Option<String>,
}

/// Parameters for `"lab::track_carrot"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackCarrotParams {
    /// Weight on forward lag behind the integrated world-frame carrot (`relu(d_fwd - deadzone)^2`).
    #[serde(default = "default_carrot_fwd_weight")]
    pub fwd_weight: f64,
    /// Weight on lateral deviation perpendicular to the integrated reference heading (`d_lat^2`).
    #[serde(default = "default_carrot_lat_weight")]
    pub lat_weight: f64,
    /// Grace zone (meters) before forward lag starts incurring penalty.
    #[serde(default = "default_carrot_fwd_deadzone")]
    pub fwd_deadzone: f64,
    #[serde(default)]
    pub command_name: Option<String>,
}

impl Default for TrackCarrotParams {
    fn default() -> Self {
        Self {
            fwd_weight: default_carrot_fwd_weight(),
            lat_weight: default_carrot_lat_weight(),
            fwd_deadzone: default_carrot_fwd_deadzone(),
            command_name: None,
        }
    }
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

/// Parameters for `"lab::foot_unsafe_edge"` (SHADOW planar foothold cut-off + STE gradient).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootUnsafeEdgeParams {
    /// Height step threshold (m) between neighboring `5 x 3` sole grid samples that splits a line.
    #[serde(default = "default_edge_step_threshold")]
    pub step_threshold: f64,
    /// Cut-off saturation fraction (`kappa_max` in `min(kappa_tilde / kappa_max, 1)`).
    #[serde(default = "default_edge_kappa_max")]
    pub kappa_max: f64,
    /// Descending sole clearance threshold (m) activating the pre-touchdown gate (`eta_f`).
    #[serde(default = "default_edge_descent_clearance")]
    pub descent_clearance: f64,
    /// Optional contact sensor name for load-bearing gate `lambda_f` (defaults to `"contact_feet"`).
    #[serde(default)]
    pub sensor: Option<String>,
}

impl Default for FootUnsafeEdgeParams {
    fn default() -> Self {
        Self {
            step_threshold: default_edge_step_threshold(),
            kappa_max: default_edge_kappa_max(),
            descent_clearance: default_edge_descent_clearance(),
            sensor: None,
        }
    }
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

fn default_step_over_edge_step_threshold() -> Option<f64> {
    Some(0.03)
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
    /// Optional terrain step height threshold (m) used to yield `gait_step_over` whenever
    /// advancing the landing foot along `heading_xy` would hit a stair edge/riser.
    #[serde(default = "default_step_over_edge_step_threshold")]
    pub edge_step_threshold: Option<f64>,
    /// Cut-off scale (`kappa_max`) for the safe-advance gate `(1 - max(k_c, k_fwd) / kappa_max)`.
    #[serde(default = "default_edge_kappa_max")]
    pub edge_kappa_max: f64,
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
            edge_step_threshold: default_step_over_edge_step_threshold(),
            edge_kappa_max: default_edge_kappa_max(),
            command_name: None,
            velocity_command_name: None,
        }
    }
}

fn default_limb_clearance_margin() -> f64 {
    0.024
}

fn default_toe_riser_margin() -> f64 {
    0.035
}

fn default_riser_height_threshold() -> f64 {
    0.03
}

fn default_clearance_probe_spacing() -> f64 {
    0.035
}

/// Parameters for `"lab::limb_terrain_clearance"` (3D differentiable terrain-column distance
/// barrier for lower-leg capsules and rising-stair toe tips).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LimbTerrainClearanceParams {
    /// Clearance margin (m) around non-foot lower-limb capsules (shins, linkage braces, thighs).
    #[serde(default = "default_limb_clearance_margin")]
    pub limb_margin: f64,
    /// Clearance margin (m) around swinging foot front toe tips against rising stair risers.
    #[serde(default = "default_toe_riser_margin")]
    pub toe_margin: f64,
    /// Minimum height jump (m) above the foot's ground height for a column to count as a riser
    /// against the foot toe tip (keeps flat standing and flat walking strictly zero).
    #[serde(default = "default_riser_height_threshold")]
    pub riser_height_threshold: f64,
    /// Spacing (m) of the local `5 x 5` terrain column neighborhood around each probe point.
    #[serde(default = "default_clearance_probe_spacing")]
    pub probe_spacing: f64,
    /// When `true`, also penalize swinging foot front toe tips approaching rising stair risers.
    #[serde(default = "default_true")]
    pub include_toe_riser: bool,
}

impl Default for LimbTerrainClearanceParams {
    fn default() -> Self {
        Self {
            limb_margin: default_limb_clearance_margin(),
            toe_margin: default_toe_riser_margin(),
            riser_height_threshold: default_riser_height_threshold(),
            probe_spacing: default_clearance_probe_spacing(),
            include_toe_riser: true,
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
    toe_offset: Tensor<2>,
    capsule_indices: Vec<usize>,
    endpoint_range: std::ops::Range<usize>,
    endpoints: Vec<(Tensor<2>, f64)>,
}

struct FootBodies {
    feet: Vec<FootBodySpec>,
    body_ids: Tensor<1, Int>,
    sole_centers: Tensor<3>,
    /// Per-foot `(dx, dy)` spacing of the `5 x 3` sole grid (`[1, F, 2]`, non-autodiff).
    sole_grid_step_raw: Tensor<3>,
    /// Precomputed `7 x 5` sole-grid offsets on the non-autodiff device for `SoleEdgeCache`.
    sole_grid_rx_raw: Tensor<4>,
    sole_grid_cy_raw: Tensor<4>,
    /// Most-forward toe capsule center in foot local frame (`[1, F, 3]`) and radius (`[1, F]`).
    toe_offsets: Tensor<3>,
    toe_radii: Tensor<2>,
    endpoint_foot_ids: Tensor<1, Int>,
    endpoint_offsets: Tensor<3>,
    endpoint_radii: Tensor<2>,
    num_capsules: usize,
}

#[derive(Clone)]
struct FootTerrainZCache {
    z_terrain_raw: Tensor<2>,
}

#[derive(Clone)]
struct GaitClearancePeakCache {
    flat_height: f64,
    stair_height: f64,
    probe_r: f64,
    h_peak_raw: Tensor<2>,
    /// SHADOW Appendix A near-term lookahead ground height:
    /// `max(z_terrain(sole_xy), z_terrain(toe_xy), z_terrain(sole_xy + 0.08*v_xy), z_terrain(sole_xy + 0.16*v_xy))`.
    z_lookahead_raw: Tensor<2>,
}

#[derive(Clone)]
struct LimbClearanceDetachedCache {
    num_probes: usize,
    riser_thresh: f64,
    spacing: f32,
    qx_star: Tensor<2>,
    qy_star: Tensor<2>,
    z_star: Tensor<2>,
    z_center: Tensor<2>,
    inside: Tensor<2, burn::tensor::Bool>,
    inactive: Option<Tensor<2, burn::tensor::Bool>>,
}

struct ClearanceGridSpec {
    spacing: f32,
    ox_raw: Tensor<3>,
    oy_raw: Tensor<3>,
    ox_flat_raw: Tensor<1>,
    oy_flat_raw: Tensor<1>,
    r_xy_sq_raw: Tensor<3>,
}

#[derive(Clone)]
struct SoleEdgeCache {
    step_threshold: f64,
    k_c: Tensor<2>,
    k_px: Tensor<2>,
    k_mx: Tensor<2>,
    k_py: Tensor<2>,
    k_my: Tensor<2>,
    fwd_x: Tensor<3>,
    fwd_y: Tensor<3>,
    lat_x: Tensor<3>,
    lat_y: Tensor<3>,
}

fn match_device_f<const D: usize>(t: Tensor<D>, target: &Device) -> Tensor<D> {
    if t.device() == *target {
        t
    } else if t.device() == target.clone().without_autodiff() {
        t.autodiff()
    } else if t.device().without_autodiff() == *target {
        t.without_autodiff()
    } else {
        t.to_device(target)
    }
}

fn match_device_b<const D: usize>(
    t: Tensor<D, burn::tensor::Bool>,
    target: &Device,
) -> Tensor<D, burn::tensor::Bool> {
    if t.device() == *target {
        t
    } else if t.device() == target.clone().without_autodiff() {
        t.autodiff()
    } else if t.device().without_autodiff() == *target {
        t.without_autodiff()
    } else {
        t.to_device(target)
    }
}

#[derive(Clone)]
struct FootKinematicsCache {
    sole_xy: Tensor<3>,
    sole_v_xy: Tensor<3>,
    sole_v_z: Tensor<2>,
    toe_xyz: Tensor<3>,
    foot_quats: Tensor<3>,
    z_min: Tensor<2>,
    z_terrain: Tensor<2>,
    clearance: Tensor<2>,
}

struct LimbProbeSpec {
    body_ids: Tensor<1, Int>,
    offsets: Tensor<3>,
    radii: Tensor<2>,
    /// CPU fallback chains (one per unique leg link) plus per-probe `(chain_idx, local_offset)`.
    chains: Vec<Vec<ChainStep>>,
    cpu_probes: Vec<(usize, Tensor<2>)>,
}

fn compile_limb_probes(model: &Model, device: &Device) -> Option<LimbProbeSpec> {
    let raw = model.limb_capsules();
    if raw.is_empty() {
        return None;
    }
    // Evaluate nominal standing pose once at compile time so high hip / upper-thigh probes
    // (> 0.35 * height_scale above flat ground) that cannot contact stairs during walking are
    // pruned, keeping lower-leg / shin / linkage-brace / lower-thigh probes lean and fast.
    let mut q_nom = vec![0.0_f64; model.qpos()];
    q_nom[2] = model.nominal_standing_z();
    q_nom[3] = 1.0;
    for (j, &off) in model.offset.iter().enumerate() {
        q_nom[7 + j] = off;
    }
    let zeros_v = vec![0.0_f64; model.qvel()];
    let nom_bodies = model.bodies(&q_nom, &zeros_v);
    let max_probe_z = 0.35 * model.height_scale;

    let mut all_probes: Vec<(usize, [f64; 3], f64, bool)> = Vec::new();
    for cap in raw {
        let p0 = cap.points[0];
        let p1 = cap.points[1];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dz = p1[2] - p0[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let mut pts = vec![p0];
        if len > 1e-6 {
            if len > 2.0 * cap.radius.max(0.01) {
                pts.push([
                    0.5 * (p0[0] + p1[0]),
                    0.5 * (p0[1] + p1[1]),
                    0.5 * (p0[2] + p1[2]),
                ]);
            }
            pts.push(p1);
        }
        let body_pose = nom_bodies[cap.body];
        for pt in pts {
            let world_pt = body_pose.p + body_pose.q * nalgebra::Vector3::from(pt);
            let is_low = (world_pt.z - cap.radius) <= max_probe_z;
            all_probes.push((cap.body, pt, cap.radius, is_low));
        }
    }
    let any_low = all_probes.iter().any(|p| p.3);

    let mut chain_map: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    let mut chains = Vec::new();
    let mut body_ids_data = Vec::new();
    let mut offsets_data = Vec::new();
    let mut radii_data = Vec::new();
    let mut cpu_probes = Vec::new();

    for (body, pt, radius, is_low) in all_probes {
        if any_low && !is_low {
            continue;
        }
        let chain_idx = *chain_map.entry(body).or_insert_with(|| {
            let idx = chains.len();
            chains.push(Kinematics::chain(model, body, device));
            idx
        });
        let pf = [pt[0] as f32, pt[1] as f32, pt[2] as f32];
        body_ids_data.push((body + 1) as i64);
        offsets_data.extend_from_slice(&pf);
        radii_data.push(radius as f32);
        cpu_probes.push((
            chain_idx,
            Tensor::from_data(TensorData::new(pf.to_vec(), [1, 3]), device),
        ));
    }
    let p_count = radii_data.len();
    if p_count == 0 {
        return None;
    }
    Some(LimbProbeSpec {
        body_ids: Tensor::from_data(TensorData::new(body_ids_data, [p_count]), device),
        offsets: Tensor::from_data(TensorData::new(offsets_data, [1, p_count, 3]), device),
        radii: Tensor::from_data(TensorData::new(radii_data, [1, p_count]), device),
        chains,
        cpu_probes,
    })
}

fn compile_foot_bodies(model: &Model, device: &Device) -> Option<FootBodies> {
    const MIN_SOLE_GRID_STEP: f64 = 0.02;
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
    let mut sole_grid_step_data = Vec::with_capacity(grouped.len() * 2);
    let mut toe_offsets_data = Vec::with_capacity(grouped.len() * 3);
    let mut toe_radii_data = Vec::with_capacity(grouped.len());
    let mut ep_foot_ids_data = Vec::new();
    let mut ep_offsets_data = Vec::new();
    let mut ep_radii_data = Vec::new();

    for (foot_idx, (body, cap_indices)) in grouped.into_iter().enumerate() {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_bot = f64::INFINITY;
        let mut best_toe_reach = f64::NEG_INFINITY;
        let mut best_toe = [0.0_f32; 3];
        let mut best_toe_r = 0.0_f32;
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
                if pt[0] + cap.radius > best_toe_reach {
                    best_toe_reach = pt[0] + cap.radius;
                    best_toe = [pt[0] as f32, pt[1] as f32, pt[2] as f32];
                    best_toe_r = cap.radius as f32;
                }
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
        let step_x = ((x_max - x_min) / 4.0).max(MIN_SOLE_GRID_STEP) as f32;
        let step_y = ((y_max - y_min) / 2.0).max(MIN_SOLE_GRID_STEP) as f32;
        body_ids_data.push((body + 1) as i64);
        sole_centers_data.extend_from_slice(&sole);
        sole_grid_step_data.extend_from_slice(&[step_x, step_y]);
        toe_offsets_data.extend_from_slice(&best_toe);
        toe_radii_data.push(best_toe_r);
        feet.push(FootBodySpec {
            chain: Kinematics::chain(model, body, device),
            sole_center: Tensor::from_data(TensorData::new(sole.to_vec(), [1, 3]), device),
            toe_offset: Tensor::from_data(TensorData::new(best_toe.to_vec(), [1, 3]), device),
            capsule_indices: cap_indices,
            endpoint_range: ep_start..ep_end,
            endpoints,
        });
    }

    let f_count = feet.len();
    let p_count = ep_foot_ids_data.len();
    let raw_dev = device.clone().without_autodiff();
    Some(FootBodies {
        feet,
        body_ids: Tensor::from_data(TensorData::new(body_ids_data, [f_count]), device),
        sole_centers: Tensor::from_data(
            TensorData::new(sole_centers_data, [1, f_count, 3]),
            device,
        ),
        sole_grid_step_raw: Tensor::from_data(
            TensorData::new(sole_grid_step_data, [1, f_count, 2]),
            &raw_dev,
        ),
        sole_grid_rx_raw: Tensor::<4>::from_data(
            TensorData::new(vec![-3.0_f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], [1, 1, 7, 1]),
            &raw_dev,
        ),
        sole_grid_cy_raw: Tensor::<4>::from_data(
            TensorData::new(vec![-2.0_f32, -1.0, 0.0, 1.0, 2.0], [1, 1, 1, 5]),
            &raw_dev,
        ),
        toe_offsets: Tensor::from_data(TensorData::new(toe_offsets_data, [1, f_count, 3]), device),
        toe_radii: Tensor::from_data(TensorData::new(toe_radii_data, [1, f_count]), device),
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
        let (sole_xy, sole_v_xy, sole_v_z, toe_xyz, foot_quats, z_min) =
            if let Some(fk) = view.kinematics_leaves()? {
                let root_com = fk.subtree_com.clone().slice_dim(1, 1..2);
                let pos = fk.xpos.clone().select(1, spec.body_ids.clone());
                let q = fk.xquat.clone().select(1, spec.body_ids.clone());
                let cvel = fk.cvel.clone().select(1, spec.body_ids.clone());
                let w = part(&cvel, 0, 3);
                let v_com = part(&cvel, 3, 3);
                let world_sole = pos.clone() + rotate(&q, &spec.sole_centers);
                let world_toe = pos.clone() + rotate(&q, &spec.toe_offsets);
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
                    world_toe,
                    q,
                    Tensor::cat(per_foot_z, 1),
                )
            } else {
                let mut xy_list = Vec::with_capacity(f_count);
                let mut v_xy_list = Vec::with_capacity(f_count);
                let mut v_z_list = Vec::with_capacity(f_count);
                let mut toe_list = Vec::with_capacity(f_count);
                let mut q_list = Vec::with_capacity(f_count);
                let mut z_list = Vec::with_capacity(f_count);
                for foot in &spec.feet {
                    let (pos_next, q_next) = Kinematics::eval_chain(&view.next.qpos, &foot.chain);
                    let (pos_prev, q_prev) = Kinematics::eval_chain(&view.prev.qpos, &foot.chain);
                    let world_next = pos_next.clone() + rotate(&q_next, &foot.sole_center);
                    let world_toe = pos_next.clone() + rotate(&q_next, &foot.toe_offset);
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
                    toe_list.push(world_toe.unsqueeze_dim::<3>(1));
                    q_list.push(q_next.unsqueeze_dim::<3>(1));
                    z_list.push(min_z.unwrap_or_else(|| part(&world_next, 2, 1)));
                }
                (
                    Tensor::cat(xy_list, 1),
                    Tensor::cat(v_xy_list, 1),
                    Tensor::cat(v_z_list, 1),
                    Tensor::cat(toe_list, 1),
                    Tensor::cat(q_list, 1),
                    Tensor::cat(z_list, 1),
                )
            };
        let dev = z_min.device();
        let z_terrain = match view.terrain {
            Some(t) => {
                let cached = view.get_or_try_detached_cache::<FootTerrainZCache, _>(|| {
                    let sx = part(&sole_xy, 0, 1).squeeze_dim::<2>(2).without_autodiff();
                    let sy = part(&sole_xy, 1, 1).squeeze_dim::<2>(2).without_autodiff();
                    Ok(FootTerrainZCache {
                        z_terrain_raw: t.sample_xy_raw(sx, sy),
                    })
                })?;
                match_device_f(cached.z_terrain_raw, &dev)
            }
            None => z_min.zeros_like(),
        };
        let clearance = z_min.clone() - z_terrain.clone().detach();
        Ok(FootKinematicsCache {
            sole_xy,
            sole_v_xy,
            sole_v_z,
            toe_xyz,
            foot_quats,
            z_min,
            z_terrain,
            clearance,
        })
    })
}

/// Evaluates and caches the non-differentiable `7 x 5` sole-edge cut-off grid (`k_c, k_px, k_mx,
/// k_py, k_my`, and foot-aligned XY axes) strictly outside Burn's autodiff backend
/// so `foot_unsafe_edge` and `gait_step_over` share one terrain lookup per control step.
fn eval_sole_edge_cache(
    view: &EnvView<'_>,
    spec: &FootBodies,
    cache: &FootKinematicsCache,
    terrain: &crate::managers::observation_manager::TerrainSampler,
    step_threshold: f64,
) -> Result<SoleEdgeCache> {
    let compute = || -> SoleEdgeCache {
        let n = view.num_envs();
        let f_count = spec.feet.len();
        let nf = n * f_count;
        let q_raw = cache.foot_quats.clone().without_autodiff();
        let (fwd_x, fwd_y, lat_x, lat_y) = foot_xy_axes(&q_raw);
        let sole_xy_raw = cache.sole_xy.clone().without_autodiff();
        let dx = part(&spec.sole_grid_step_raw, 0, 1);
        let dy = part(&spec.sole_grid_step_raw, 1, 1);
        let sx = part(&sole_xy_raw, 0, 1).unsqueeze_dim::<4>(3);
        let sy = part(&sole_xy_raw, 1, 1).unsqueeze_dim::<4>(3);
        let step_fx = (dx.clone() * fwd_x.clone()).unsqueeze_dim::<4>(3);
        let step_fy = (dx * fwd_y.clone()).unsqueeze_dim::<4>(3);
        let step_lx = (dy.clone() * lat_x.clone()).unsqueeze_dim::<4>(3);
        let step_ly = (dy * lat_y.clone()).unsqueeze_dim::<4>(3);
        let px = (sx
            + step_fx * spec.sole_grid_rx_raw.clone()
            + step_lx * spec.sole_grid_cy_raw.clone())
        .reshape([n, f_count * 35]);
        let py = (sy
            + step_fy * spec.sole_grid_rx_raw.clone()
            + step_ly * spec.sole_grid_cy_raw.clone())
        .reshape([n, f_count * 35]);
        // Cap terrain heights strictly above the physical sole (`z_min + 0.65 * step_threshold`):
        // a step rising ABOVE the foot is an upcoming stair riser ahead, NOT an unsupported drop
        // underneath the sole. This eliminates spurious backward push-back when approaching an
        // upward stair/curb while preserving 100% of SHADOW drop-overhang detection (both heel
        // overhang on ascent and toe overhang on descent).
        let z_cap = (cache.z_min.clone().without_autodiff() + (step_threshold * 0.65))
            .unsqueeze_dim::<3>(2)
            .unsqueeze_dim::<4>(3)
            .expand([n, f_count, 7, 5]);
        let z_7x5 = terrain
            .sample_xy_nearest_raw(px, py)
            .reshape([n, f_count, 7, 5])
            .min_pair(z_cap);

        let z_c = z_7x5
            .clone()
            .slice_dim(2, 1..6)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_px = z_7x5
            .clone()
            .slice_dim(2, 2..7)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_mx = z_7x5
            .clone()
            .slice_dim(2, 0..5)
            .slice_dim(3, 1..4)
            .reshape([nf, 5, 3]);
        let z_py = z_7x5
            .clone()
            .slice_dim(2, 1..6)
            .slice_dim(3, 2..5)
            .reshape([nf, 5, 3]);
        let z_my = z_7x5
            .slice_dim(2, 1..6)
            .slice_dim(3, 0..3)
            .reshape([nf, 5, 3]);

        let z_5 = Tensor::cat(vec![z_c, z_px, z_mx, z_py, z_my], 0);
        let kappa_5 = sole_grid_cutoff(z_5, step_threshold).reshape([5, n, f_count]);

        SoleEdgeCache {
            step_threshold,
            k_c: kappa_5.clone().slice_dim(0, 0..1).squeeze_dim::<2>(0),
            k_px: kappa_5.clone().slice_dim(0, 1..2).squeeze_dim::<2>(0),
            k_mx: kappa_5.clone().slice_dim(0, 2..3).squeeze_dim::<2>(0),
            k_py: kappa_5.clone().slice_dim(0, 3..4).squeeze_dim::<2>(0),
            k_my: kappa_5.slice_dim(0, 4..5).squeeze_dim::<2>(0),
            fwd_x,
            fwd_y,
            lat_x,
            lat_y,
        }
    };
    let cached = view.get_or_try_detached_cache::<SoleEdgeCache, _>(|| Ok(compute()))?;
    if (cached.step_threshold - step_threshold).abs() < 1e-12 {
        Ok(cached)
    } else {
        Ok(compute())
    }
}

/// Computes detached orthonormal foot-heading XY axes `(fwd_x, fwd_y, lat_x, lat_y)`, each of
/// shape `[N, F, 1]`, from world-frame foot quaternions `[N, F, 4]`.
fn foot_xy_axes(foot_quats: &Tensor<3>) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
    let q_det = foot_quats.clone().detach();
    let qw = part(&q_det, 0, 1);
    let qx = part(&q_det, 1, 1);
    let qy = part(&q_det, 2, 1);
    let qz = part(&q_det, 3, 1);
    let raw_fx = (qy.clone().square() + qz.clone().square())
        .mul_scalar(-2.0)
        .add_scalar(1.0);
    let raw_fy = (qx * qy + qw * qz).mul_scalar(2.0);
    let f_norm_sq = raw_fx.clone().square() + raw_fy.clone().square();
    let degenerate = f_norm_sq.lower_elem(1e-6);
    let safe_fx = raw_fx.mask_fill(degenerate.clone(), 1.0);
    let safe_fy = raw_fy.mask_fill(degenerate, 0.0);
    let f_norm = (safe_fx.clone().square() + safe_fy.clone().square()).sqrt();
    let fwd_x = safe_fx / f_norm.clone();
    let fwd_y = safe_fy / f_norm;
    let lat_x = fwd_y.clone().neg();
    let lat_y = fwd_x.clone();
    (fwd_x, fwd_y, lat_x, lat_y)
}

/// Evaluates differentiable 3D terrain-column signed clearance `d_signed - radii` (`[N, P]`)
/// around batched 3D world points `points_w` (`[N, P, 3]`) using a local `5 x 5` (`K = 25`)
/// neighborhood of detached terrain columns `(qx, qy, z_q)`.
///
/// Phase 1 (5x5 nearest-neighbor terrain lookup + `argmin` winning column selection) runs strictly
/// outside Burn's autodiff backend and is cached in [`EnvView`]'s detached step cache so `step_vjp`
/// skips all detached terrain queries. Phase 2 tracks live Burn autodiff only on the single winning
/// column (`[N, P]`).
fn eval_3d_terrain_column_clearance<F>(
    view: &EnvView<'_>,
    points_w: &Tensor<3>,
    radii: &Tensor<2>,
    grid: &ClearanceGridSpec,
    terrain: &crate::managers::observation_manager::TerrainSampler,
    make_riser_floor_raw: F,
    riser_thresh_key: f64,
) -> Result<Tensor<2>>
where
    F: FnOnce() -> Option<Tensor<2>>,
{
    const CENTER_COL: usize = 12; // (0, 0) in 5 x 5 row-major grid
    const INACTIVE_DIST: f32 = 10.0;
    let dev = points_w.device();
    let [n, p, _] = points_w.dims();
    let [_, _, k] = grid.ox_raw.dims();

    let compute_phase1 = |make_floor: F| -> LimbClearanceDetachedCache {
        let riser_floor_raw = make_floor();
        let pts_raw = points_w.clone().without_autodiff();
        let px_r = part(&pts_raw, 0, 1); // [N, P, 1]
        let py_r = part(&pts_raw, 1, 1);
        let pz_r = part(&pts_raw, 2, 1);
        let qx_r = px_r.clone() + grid.ox_raw.clone(); // [N, P, K]
        let qy_r = py_r.clone() + grid.oy_raw.clone();
        let z_q_r = terrain
            .sample_xy_nearest_raw(qx_r.reshape([n, p * k]), qy_r.reshape([n, p * k]))
            .reshape([n, p, k]);
        let z_center = z_q_r
            .clone()
            .slice_dim(2, CENTER_COL..CENTER_COL + 1)
            .squeeze_dim::<2>(2);

        let dz_r = relu(pz_r.clone() - z_q_r.clone());
        let mut dist_sq_r = grid.r_xy_sq_raw.clone() + dz_r.square();

        let pz_2d_r = pz_r.squeeze_dim::<2>(2);
        let (inside, inactive) = if let Some(floor_r) = riser_floor_raw.as_ref() {
            let active_col = z_q_r.clone().greater(floor_r.clone().unsqueeze_dim::<3>(2));
            dist_sq_r =
                dist_sq_r.mask_fill(active_col.clone().bool_not(), INACTIVE_DIST * INACTIVE_DIST);
            let center_is_riser = z_center.clone().greater(floor_r.clone());
            let inactive_mask = active_col.any_dim(2).squeeze_dim::<2>(2).bool_not();
            (
                pz_2d_r.lower(z_center.clone()).bool_and(center_is_riser),
                Some(inactive_mask),
            )
        } else {
            (pz_2d_r.lower(z_center.clone()), None)
        };

        let best_idx = dist_sq_r.argmin(2); // [N, P, 1]
        let z_star = z_q_r.gather(2, best_idx.clone()).squeeze_dim::<2>(2);
        let idx_flat = best_idx.reshape([n * p]);
        let ox_star = grid
            .ox_flat_raw
            .clone()
            .select(0, idx_flat.clone())
            .reshape([n, p]);
        let oy_star = grid.oy_flat_raw.clone().select(0, idx_flat).reshape([n, p]);
        let qx_star = px_r.squeeze_dim::<2>(2) + ox_star;
        let qy_star = py_r.squeeze_dim::<2>(2) + oy_star;

        LimbClearanceDetachedCache {
            num_probes: p,
            riser_thresh: riser_thresh_key,
            spacing: grid.spacing,
            qx_star,
            qy_star,
            z_star,
            z_center,
            inside,
            inactive,
        }
    };

    let mut make_floor_opt = Some(make_riser_floor_raw);
    let cached = view.get_or_try_detached_cache::<LimbClearanceDetachedCache, _>(|| {
        let f = make_floor_opt
            .take()
            .ok_or_else(|| Error::Invalid("missing riser floor builder".into()))?;
        Ok(compute_phase1(f))
    })?;
    let phase1 = if cached.num_probes == p
        && (cached.riser_thresh - riser_thresh_key).abs() < 1e-12
        && (cached.spacing - grid.spacing).abs() < 1e-9
    {
        cached
    } else {
        let f = make_floor_opt
            .take()
            .ok_or_else(|| Error::Invalid("missing riser floor builder".into()))?;
        compute_phase1(f)
    };

    // Phase 2: Live Burn autodiff only on the single winning column [N, P].
    let px = part(points_w, 0, 1).squeeze_dim::<2>(2);
    let py = part(points_w, 1, 1).squeeze_dim::<2>(2);
    let pz = part(points_w, 2, 1).squeeze_dim::<2>(2);
    let dx = px - match_device_f(phase1.qx_star, &dev);
    let dy = py - match_device_f(phase1.qy_star, &dev);
    let dz = relu(pz.clone() - match_device_f(phase1.z_star, &dev));
    let mut d_out = (dx.square() + dy.square() + dz.square() + 1e-8).sqrt();
    if let Some(inactive) = phase1.inactive {
        d_out = d_out.mask_fill(match_device_b(inactive, &dev), INACTIVE_DIST);
    }
    let raw_in = pz - match_device_f(phase1.z_center, &dev);
    // Cap penetration depth at -6 cm for stability on tall stair risers while keeping live +z
    // extraction gradient via STE (direct clamp_min zeroes gradients below the cap).
    let d_in = raw_in.clone().clamp_min(-0.06).detach() + (raw_in.clone() - raw_in.detach());
    let d_signed = d_out.mask_where(match_device_b(phase1.inside, &dev), d_in);
    Ok(d_signed - match_device_f(radii.clone(), &dev))
}

/// Computes the cut-off fraction `kappa` in `[0, 1]` for a batch of `5 x 3` sole height grids
/// (`[B, 5, 3]`) following SHADOW (Appendix A): any adjacent height jump exceeding `step_threshold`
/// splits a grid line, and samples outside the longest contiguous segment count toward cut-off.
fn sole_grid_cutoff(z_grid: Tensor<3>, step_threshold: f64) -> Tensor<1> {
    // Longitudinal lines: 3 lines of length 5 (dim 1).
    let dz_long = (z_grid.clone().slice_dim(1, 1..5) - z_grid.clone().slice_dim(1, 0..4)).abs();
    let e_long = dz_long.lower_equal_elem(step_threshold).float();
    let e0 = e_long.clone().slice_dim(1, 0..1).squeeze_dim::<2>(1);
    let e1 = e_long.clone().slice_dim(1, 1..2).squeeze_dim::<2>(1);
    let e2 = e_long.clone().slice_dim(1, 2..3).squeeze_dim::<2>(1);
    let e3 = e_long.slice_dim(1, 3..4).squeeze_dim::<2>(1);
    let r1 = e0.add_scalar(1.0);
    let r2 = (e1 * r1.clone()).add_scalar(1.0);
    let r3 = (e2 * r2.clone()).add_scalar(1.0);
    let r4 = (e3 * r3.clone()).add_scalar(1.0);
    let max_long = r1.max_pair(r2).max_pair(r3).max_pair(r4);
    let kappa_long = (max_long.neg().add_scalar(5.0) / 5.0)
        .mean_dim(1)
        .squeeze_dim::<1>(1);

    // Lateral lines: 5 lines of length 3 (dim 2).
    let dz_lat = (z_grid.clone().slice_dim(2, 1..3) - z_grid.slice_dim(2, 0..2)).abs();
    let e_lat = dz_lat.lower_equal_elem(step_threshold).float();
    let f0 = e_lat.clone().slice_dim(2, 0..1).squeeze_dim::<2>(2);
    let f1 = e_lat.slice_dim(2, 1..2).squeeze_dim::<2>(2);
    let c1 = f0.add_scalar(1.0);
    let c2 = (f1 * c1.clone()).add_scalar(1.0);
    let max_lat = c1.max_pair(c2);
    let kappa_lat = (max_lat.neg().add_scalar(3.0) / 3.0)
        .mean_dim(1)
        .squeeze_dim::<1>(1);

    let safe_long = kappa_long.neg().add_scalar(1.0);
    let safe_lat = kappa_lat.neg().add_scalar(1.0);
    (safe_long * safe_lat).neg().add_scalar(1.0)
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

/// Builds a [`RewardTermCfg`] for `"lab::track_heading"`.
#[must_use]
pub fn track_heading(
    name: impl Into<String>,
    weight: f64,
    command_name: Option<String>,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TRACK_HEADING,
        serde_json::json!({ "command_name": command_name }),
    )
}

/// Builds a [`RewardTermCfg`] for `"lab::track_carrot"`.
#[must_use]
pub fn track_carrot(
    name: impl Into<String>,
    weight: f64,
    params: TrackCarrotParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TRACK_CARROT,
        serde_json::json!({
            "fwd_weight": params.fwd_weight,
            "lat_weight": params.lat_weight,
            "fwd_deadzone": params.fwd_deadzone,
            "command_name": params.command_name,
        }),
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

/// Builds a [`RewardTermCfg`] for `"lab::limb_terrain_clearance"`.
#[must_use]
pub fn limb_terrain_clearance(
    name: impl Into<String>,
    weight: f64,
    params: LimbTerrainClearanceParams,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_LIMB_TERRAIN_CLEARANCE,
        serde_json::to_value(params).unwrap_or_else(|_| serde_json::json!({})),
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
        FUNC_TRACK_HEADING,
        RewardFactory {
            validate: |raw| {
                let p: TrackHeadingParams = parse_params(FUNC_TRACK_HEADING, raw)?;
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_heading.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: TrackHeadingParams = parse_params(FUNC_TRACK_HEADING, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                } else if ctx
                    .commands
                    .first_of_type::<UniformVelocityCommand>()
                    .is_none()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_heading",
                        reason:
                            "reward `lab::track_heading` requires a UniformVelocityCommand term"
                                .into(),
                    });
                }
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let vel_cmd = match cmd_name.as_deref() {
                            Some(name) => view.command::<UniformVelocityCommand>(name)?,
                            None => {
                                view.first_command::<UniformVelocityCommand>()
                                    .ok_or_else(|| Error::InvalidConfig {
                                        field: "commands",
                                        reason:
                                            "track_heading requires a UniformVelocityCommand term"
                                                .into(),
                                    })?
                            }
                        };
                        let wz_dt = part(vel_cmd.commands(), 2, 1).detach() * view.dt;
                        let ref_h = vel_cmd.ref_heading().clone().detach();
                        let hx = part(&ref_h, 0, 1);
                        let hy = part(&ref_h, 1, 1);
                        let c = wz_dt.clone().cos();
                        let s = wz_dt.sin();
                        let thx = hx.clone() * c.clone() - hy.clone() * s.clone();
                        let thy = hx * s + hy * c;
                        let th_norm = (thx.clone().square() + thy.clone().square() + 1e-12).sqrt();
                        let thx = thx / th_norm.clone();
                        let thy = thy / th_norm;

                        // Differentiable world-frame robot forward XY unit vector from root quat.
                        let q = unit_root(&view.next.qpos);
                        let qw = part(&q, 0, 1);
                        let qx = part(&q, 1, 1);
                        let qy = part(&q, 2, 1);
                        let qz = part(&q, 3, 1);
                        let fx = (qy.clone().square() + qz.clone().square())
                            .mul_scalar(-2.0)
                            .add_scalar(1.0);
                        let fy = (qw * qz + qx * qy).mul_scalar(2.0);
                        let f_norm = (fx.clone().square() + fy.clone().square() + 1e-8).sqrt();
                        let dot =
                            ((fx / f_norm.clone()) * thx + (fy / f_norm) * thy).squeeze_dim::<1>(1);
                        let err = dot.neg().add_scalar(1.0);
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => err * mask,
                            None => err,
                        })
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_TRACK_CARROT,
        RewardFactory {
            validate: |raw| {
                let p: TrackCarrotParams = parse_params(FUNC_TRACK_CARROT, raw)?;
                if !p.fwd_weight.is_finite() || p.fwd_weight < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_carrot.fwd_weight",
                        reason: format!("fwd_weight must be finite and >= 0, got {}", p.fwd_weight),
                    });
                }
                if !p.lat_weight.is_finite() || p.lat_weight < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_carrot.lat_weight",
                        reason: format!("lat_weight must be finite and >= 0, got {}", p.lat_weight),
                    });
                }
                if !p.fwd_deadzone.is_finite() || p.fwd_deadzone < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_carrot.fwd_deadzone",
                        reason: format!(
                            "fwd_deadzone must be finite and >= 0, got {}",
                            p.fwd_deadzone
                        ),
                    });
                }
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_carrot.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: TrackCarrotParams = parse_params(FUNC_TRACK_CARROT, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                } else if ctx
                    .commands
                    .first_of_type::<UniformVelocityCommand>()
                    .is_none()
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.track_carrot",
                        reason: "reward `lab::track_carrot` requires a UniformVelocityCommand term"
                            .into(),
                    });
                }
                let fwd_w = p.fwd_weight;
                let lat_w = p.lat_weight;
                let deadzone = p.fwd_deadzone;
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let vel_cmd = match cmd_name.as_deref() {
                            Some(name) => view.command::<UniformVelocityCommand>(name)?,
                            None => {
                                view.first_command::<UniformVelocityCommand>()
                                    .ok_or_else(|| Error::InvalidConfig {
                                        field: "commands",
                                        reason:
                                            "track_carrot requires a UniformVelocityCommand term"
                                                .into(),
                                    })?
                            }
                        };
                        let cmds = vel_cmd.commands().clone().detach();
                        let vx_cmd = part(&cmds, 0, 1);
                        let vy_cmd = part(&cmds, 1, 1);
                        let wz_dt = part(&cmds, 2, 1) * view.dt;
                        let ref_h = vel_cmd.ref_heading().clone().detach();
                        let hx = part(&ref_h, 0, 1);
                        let hy = part(&ref_h, 1, 1);
                        let vx_w = hx.clone() * vx_cmd.clone() - hy.clone() * vy_cmd.clone();
                        let vy_w = hy.clone() * vx_cmd + hx.clone() * vy_cmd;
                        let p_tgt = vel_cmd.ref_xy().clone().detach()
                            + Tensor::cat(vec![vx_w, vy_w], 1) * view.dt;

                        let c = wz_dt.clone().cos();
                        let s = wz_dt.sin();
                        let thx = hx.clone() * c.clone() - hy.clone() * s.clone();
                        let thy = hx * s + hy * c;
                        let th_norm = (thx.clone().square() + thy.clone().square() + 1e-12).sqrt();
                        let thx = thx / th_norm.clone();
                        let thy = thy / th_norm;

                        // Differentiable world-frame robot root XY position from `view.next.qpos`.
                        let delta = p_tgt - part(&view.next.qpos, 0, 2);
                        let dx = part(&delta, 0, 1);
                        let dy = part(&delta, 1, 1);
                        let d_fwd = (dx.clone() * thx.clone() + dy.clone() * thy.clone())
                            .squeeze_dim::<1>(1);
                        let d_lat = (dy * thx - dx * thy).squeeze_dim::<1>(1);
                        let fwd_err = relu(d_fwd.sub_scalar(deadzone)).square() * fwd_w;
                        let lat_err = d_lat.square() * lat_w;
                        let cost = fwd_err + lat_err;
                        Ok(match jump_loco_mask(view) {
                            Some(mask) => cost * mask,
                            None => cost,
                        })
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
                        let dev = &view.next.qpos.device();
                        let Some(spec) = foot_bodies.as_ref() else {
                            return Ok(Tensor::zeros([n], dev));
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
                        }
                        .detach();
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
                if !p.step_threshold.is_finite() || p.step_threshold <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.step_threshold",
                        reason: format!(
                            "step_threshold must be finite and > 0, got {}",
                            p.step_threshold
                        ),
                    });
                }
                if !p.kappa_max.is_finite() || p.kappa_max <= 0.0 || p.kappa_max > 1.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.kappa_max",
                        reason: format!("kappa_max must be finite in (0, 1], got {}", p.kappa_max),
                    });
                }
                if !p.descent_clearance.is_finite() || p.descent_clearance <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.foot_unsafe_edge.descent_clearance",
                        reason: format!(
                            "descent_clearance must be finite and > 0, got {}",
                            p.descent_clearance
                        ),
                    });
                }
                validate_opt_sensor_name(
                    "rewards.foot_unsafe_edge.sensor",
                    p.sensor.as_deref(),
                    FUNC_FOOT_UNSAFE_EDGE,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: FootUnsafeEdgeParams = parse_params(FUNC_FOOT_UNSAFE_EDGE, raw)?;
                if let Some(name) = p.sensor.as_deref() {
                    validate_contact_sensor(ctx.sensors, Some(name), None)?;
                }
                let foot_bodies = compile_foot_bodies(ctx.model, ctx.device);
                let step_threshold = p.step_threshold;
                let kappa_max = p.kappa_max;
                let descent_clearance = p.descent_clearance;
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();
                        let (Some(spec), Some(terrain)) = (foot_bodies.as_ref(), view.terrain)
                        else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let cache = eval_foot_kinematics(view, spec)?;
                        let f_count = spec.feet.len();
                        let edge =
                            eval_sole_edge_cache(view, spec, &cache, terrain, step_threshold)?;

                        // SHADOW Eq. (6): central-difference planar surrogate gradient + STE
                        // (computed strictly on non-autodiff tensors, then attached to sole_xy).
                        let dx_2d = part(&spec.sole_grid_step_raw, 0, 1).squeeze_dim::<2>(2);
                        let dy_2d = part(&spec.sole_grid_step_raw, 1, 1).squeeze_dim::<2>(2);
                        let g_along = (edge.k_px - edge.k_mx) / (dx_2d * 2.0);
                        let g_across = (edge.k_py - edge.k_my) / (dy_2d * 2.0);
                        let gx = g_along.clone() * edge.fwd_x.squeeze_dim::<2>(2)
                            + g_across.clone() * edge.lat_x.squeeze_dim::<2>(2);
                        let gy = g_along * edge.fwd_y.squeeze_dim::<2>(2)
                            + g_across * edge.lat_y.squeeze_dim::<2>(2);
                        let grad_xy = match_device_f(
                            Tensor::cat(
                                vec![gx.unsqueeze_dim::<3>(2), gy.unsqueeze_dim::<3>(2)],
                                2,
                            ),
                            dev,
                        );
                        let sole_xy_det = cache.sole_xy.clone().detach();
                        let dx_ste = cache.sole_xy.clone() - sole_xy_det;
                        let ste_dot = (grad_xy * dx_ste).sum_dim(2).squeeze_dim::<2>(2);
                        // SHADOW Eq. (4) & Sec. III-C: saturate `min(kappa_tilde / kappa_max, 1)`
                        // so heavy overhangs (`k_c >= kappa_max`, e.g. straddling a stair riser)
                        // zero out the STE pull-back instead of fighting step-over ascent.
                        let kappa_tilde = match_device_f(edge.k_c, dev) + ste_dot;
                        let penalty = (kappa_tilde / kappa_max).clamp_max(1.0);

                        // SHADOW Eq. (4) & Appendix A: stop-gradient gate `sg[max(lambda_f, eta_f)]`.
                        // Measure `sole_clearance` above the sole-center terrain height (not
                        // `z_sole_max`) and require strict downward velocity (`sole_v_z < -0.02`)
                        // so lifting a foot up toward a higher stair tread never falsely fires
                        // `eta_f` and pulls the swing leg backward.
                        let sole_clearance = cache.z_min.clone().without_autodiff()
                            - cache.z_terrain.clone().without_autodiff();
                        let contact_in =
                            resolve_contact_reading(view.sensors, sensor.as_deref(), None)
                                .filter(|c| c.in_contact.dims() == [n, spec.num_capsules]);
                        let lambda_f = match contact_in {
                            Some(c) => {
                                let mut cols = Vec::with_capacity(f_count);
                                for foot in &spec.feet {
                                    let mut cur = part(&c.in_contact, foot.capsule_indices[0], 1)
                                        .without_autodiff();
                                    for &ci in &foot.capsule_indices[1..] {
                                        cur = cur.max_pair(
                                            part(&c.in_contact, ci, 1).without_autodiff(),
                                        );
                                    }
                                    cols.push(cur);
                                }
                                Tensor::cat(cols, 1)
                            }
                            None => sole_clearance.clone().lower_equal_elem(0.015).float(),
                        };
                        let near_ground =
                            sole_clearance.lower_equal_elem(descent_clearance).float();
                        let descending = cache
                            .sole_v_z
                            .clone()
                            .without_autodiff()
                            .lower_elem(-0.02)
                            .float();
                        let eta_f = near_ground * descending;
                        let gate = match_device_f(lambda_f.max_pair(eta_f), dev);

                        Ok((gate * penalty).sum_dim(1).squeeze_dim::<1>(1))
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
                        let mut lift_ramp_cols = Vec::with_capacity(f_count);
                        for f in 0..f_count {
                            let raw_f = phi.clone() + (f as f64) * phase_offset;
                            let phi_f = raw_f.clone() - raw_f.int().float();
                            let in_swing_f = phi_f.clone().greater_equal_elem(stance_ratio).float()
                                * moving.clone();
                            let u_f = ((phi_f - stance_ratio) / swing_span).clamp(0.0, 1.0);
                            let arc_f = (u_f.clone() * std::f64::consts::PI).sin();
                            // Ramp lookahead in during early lift (`u: 0 -> 0.20`) and fade it
                            // completely out during late descent (`u: 0.70 -> 0.90`) so fast
                            // `a1b2a3b4` two-riser swings get full ~80 ms advance lift while
                            // landing onto narrow (`0.26 m`) step `k+1` is never pulled up by `k+2`.
                            let rise_f = (u_f.clone() / 0.20).clamp(0.0, 1.0);
                            let fade_f = ((u_f.neg().add_scalar(0.90)) / 0.20).clamp(0.0, 1.0);
                            swing_cols.push(in_swing_f.unsqueeze_dim::<2>(1));
                            arc_cols.push(arc_f.unsqueeze_dim::<2>(1));
                            lift_ramp_cols.push((rise_f * fade_f).unsqueeze_dim::<2>(1));
                        }
                        let in_swing = Tensor::cat(swing_cols, 1);
                        let in_stance = in_swing.clone().neg().add_scalar(1.0);
                        let arc = Tensor::cat(arc_cols, 1);
                        let lookahead_gate = Tensor::cat(lift_ramp_cols, 1);

                        let (h_peak, z_lookahead) = if let Some(terrain) = view.terrain
                            && stair_height > flat_height
                        {
                            let compute_peak = || -> GaitClearancePeakCache {
                                let sx = part(&cache.sole_xy, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let sy = part(&cache.sole_xy, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let vx = part(&cache.sole_v_xy, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let vy = part(&cache.sole_v_xy, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let tx = part(&cache.toe_xyz, 0, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                let ty = part(&cache.toe_xyz, 1, 1)
                                    .squeeze_dim::<2>(2)
                                    .without_autodiff();
                                // SHADOW Appendix A velocity-proportional lookahead (`0.08 s` /
                                // `0.16 s`, capped at `0.24 m` from sole center ≈ `13 cm` ahead of
                                // toe tip) + toe tip: adapts naturally to slow 1-step and fast
                                // `a1b2a3b4` 2-riser swings, paired with `fade(0.70 -> 0.90)`.
                                let dx08 = (vx.clone() * 0.08).clamp(-0.18, 0.18);
                                let dy08 = (vy.clone() * 0.08).clamp(-0.18, 0.18);
                                let dx16 = (vx * 0.16).clamp(-0.24, 0.24);
                                let dy16 = (vy * 0.16).clamp(-0.24, 0.24);
                                let xs = Tensor::cat(
                                    vec![
                                        sx.clone().add_scalar(probe_r),
                                        sx.clone().sub_scalar(probe_r),
                                        sx.clone(),
                                        sx.clone(),
                                        tx,
                                        sx.clone() + dx08,
                                        sx + dx16,
                                    ],
                                    1,
                                );
                                let ys = Tensor::cat(
                                    vec![
                                        sy.clone(),
                                        sy.clone(),
                                        sy.clone().add_scalar(probe_r),
                                        sy.clone().sub_scalar(probe_r),
                                        ty,
                                        sy.clone() + dy08,
                                        sy + dy16,
                                    ],
                                    1,
                                );
                                let z_all = terrain
                                    .sample_xy_nearest_raw(xs, ys)
                                    .reshape([n, 7, f_count]);
                                let z_nb = z_all.clone().slice_dim(1, 0..4);
                                let z_ahead =
                                    z_all.slice_dim(1, 4..7).max_dim(1).squeeze_dim::<2>(1);
                                let z_c_2d = cache.z_terrain.clone().without_autodiff();
                                let z_c = z_c_2d.clone().unsqueeze_dim::<3>(1);
                                let span = (z_nb - z_c).abs().max_dim(1).squeeze_dim::<2>(1);
                                // Cap lookahead rise to at most one step (`+0.20 m`) above `z_c`.
                                let z_lookahead_raw =
                                    z_c_2d.clone() + (z_ahead - z_c_2d).clamp(0.0, 0.20);
                                GaitClearancePeakCache {
                                    flat_height,
                                    stair_height,
                                    probe_r,
                                    h_peak_raw: (span * 0.7 + flat_height)
                                        .clamp(flat_height, stair_height),
                                    z_lookahead_raw,
                                }
                            };
                            let cached = view
                                .get_or_try_detached_cache::<GaitClearancePeakCache, _>(|| {
                                    Ok(compute_peak())
                                })?;
                            let peak = if (cached.flat_height - flat_height).abs() < 1e-12
                                && (cached.stair_height - stair_height).abs() < 1e-12
                                && (cached.probe_r - probe_r).abs() < 1e-12
                            {
                                cached
                            } else {
                                compute_peak()
                            };
                            (
                                match_device_f(peak.h_peak_raw, dev),
                                Some(match_device_f(peak.z_lookahead_raw, dev)),
                            )
                        } else {
                            (Tensor::full([n, f_count], flat_height, dev), None)
                        };

                        let h_des = h_peak * arc * in_swing.clone();
                        let stance_clearance = cache.clearance;
                        let swing_clearance = match z_lookahead {
                            Some(z_ahead) => {
                                let z_c = cache.z_terrain.detach();
                                let z_eff = z_c.clone() + lookahead_gate * (z_ahead - z_c);
                                cache.z_min - z_eff
                            }
                            None => stance_clearance.clone(),
                        };
                        let stance_cost =
                            relu(stance_clearance).square() * in_stance * stance_weight;
                        let low_err =
                            relu(h_des.clone().sub_scalar(lower_margin) - swing_clearance.clone());
                        let high_err = relu(swing_clearance - h_des.add_scalar(upper_margin));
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
                if let Some(thresh) = p.edge_step_threshold
                    && (!thresh.is_finite() || thresh <= 0.0)
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.edge_step_threshold",
                        reason: format!("edge_step_threshold must be finite and > 0, got {thresh}"),
                    });
                }
                if !p.edge_kappa_max.is_finite()
                    || p.edge_kappa_max <= 0.0
                    || p.edge_kappa_max > 1.0
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.gait_step_over.edge_kappa_max",
                        reason: format!(
                            "edge_kappa_max must be finite in (0, 1], got {}",
                            p.edge_kappa_max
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
                let edge_step_threshold = p.edge_step_threshold;
                let edge_kappa_max = p.edge_kappa_max;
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
                        let safe_advance_gate = if let (Some(terrain), Some(step_thresh)) =
                            (view.terrain, edge_step_threshold)
                        {
                            let edge =
                                eval_sole_edge_cache(view, spec, &cache, terrain, step_thresh)?;
                            Some(match_device_f(
                                (edge.k_c / edge_kappa_max)
                                    .neg()
                                    .add_scalar(1.0)
                                    .clamp(0.0, 1.0),
                                dev,
                            ))
                        } else {
                            None
                        };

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
                            let post = if post_span > 0.0 {
                                (phi_f.neg() / post_span + 1.0).clamp(0.0, 1.0)
                            } else {
                                Tensor::zeros([n], dev)
                            };
                            let w_td = pre + post;

                            let adv = ((p_swing.clone() - p_stance.clone().detach())
                                * heading_xy.clone())
                            .sum_dim(1)
                            .squeeze_dim::<1>(1);
                            let deficit = relu(d_min.clone() - adv);
                            let step_cost = deficit.square() * w_td;
                            let step_cost = match &safe_advance_gate {
                                Some(g) => {
                                    step_cost * g.clone().slice_dim(1, f..f + 1).squeeze_dim::<1>(1)
                                }
                                None => step_cost,
                            };
                            total = total + step_cost;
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
                        )
                        .detach();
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

    register_reward_term(
        FUNC_LIMB_TERRAIN_CLEARANCE,
        RewardFactory {
            validate: |raw| {
                let p: LimbTerrainClearanceParams = parse_params(FUNC_LIMB_TERRAIN_CLEARANCE, raw)?;
                if !p.limb_margin.is_finite() || p.limb_margin <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.limb_terrain_clearance.limb_margin",
                        reason: format!(
                            "limb_margin must be finite and > 0, got {}",
                            p.limb_margin
                        ),
                    });
                }
                if !p.toe_margin.is_finite() || p.toe_margin <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.limb_terrain_clearance.toe_margin",
                        reason: format!("toe_margin must be finite and > 0, got {}", p.toe_margin),
                    });
                }
                if !p.riser_height_threshold.is_finite() || p.riser_height_threshold <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.limb_terrain_clearance.riser_height_threshold",
                        reason: format!(
                            "riser_height_threshold must be finite and > 0, got {}",
                            p.riser_height_threshold
                        ),
                    });
                }
                if !p.probe_spacing.is_finite() || p.probe_spacing <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "rewards.limb_terrain_clearance.probe_spacing",
                        reason: format!(
                            "probe_spacing must be finite and > 0, got {}",
                            p.probe_spacing
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: LimbTerrainClearanceParams = parse_params(FUNC_LIMB_TERRAIN_CLEARANCE, raw)?;
                let limb_probes = compile_limb_probes(ctx.model, ctx.device);
                let foot_bodies = p
                    .include_toe_riser
                    .then(|| compile_foot_bodies(ctx.model, ctx.device))
                    .flatten();
                let limb_margin = p.limb_margin;
                let toe_margin = p.toe_margin;
                let riser_thresh = p.riser_height_threshold;
                let spacing = p.probe_spacing as f32;
                let mut ox_data = Vec::with_capacity(25);
                let mut oy_data = Vec::with_capacity(25);
                let mut r_sq_data = Vec::with_capacity(25);
                for ix in -2..=2 {
                    for iy in -2..=2 {
                        let ox = (ix as f32) * spacing;
                        let oy = (iy as f32) * spacing;
                        ox_data.push(ox);
                        oy_data.push(oy);
                        r_sq_data.push(ox * ox + oy * oy);
                    }
                }
                let raw_dev = ctx.device.clone().without_autodiff();
                let grid = ClearanceGridSpec {
                    spacing,
                    ox_raw: Tensor::<3>::from_data(
                        TensorData::new(ox_data.clone(), [1, 1, 25]),
                        &raw_dev,
                    ),
                    oy_raw: Tensor::<3>::from_data(
                        TensorData::new(oy_data.clone(), [1, 1, 25]),
                        &raw_dev,
                    ),
                    ox_flat_raw: Tensor::<1>::from_data(TensorData::new(ox_data, [25]), &raw_dev),
                    oy_flat_raw: Tensor::<1>::from_data(TensorData::new(oy_data, [25]), &raw_dev),
                    r_xy_sq_raw: Tensor::<3>::from_data(
                        TensorData::new(r_sq_data, [1, 1, 25]),
                        &raw_dev,
                    ),
                };
                let n_limbs = limb_probes.as_ref().map_or(0, |l| l.radii.dims()[1]);
                let n_toes = foot_bodies.as_ref().map_or(0, |f| f.toe_radii.dims()[1]);
                let combined_radii = match (limb_probes.as_ref(), foot_bodies.as_ref()) {
                    (Some(l), Some(f)) => {
                        Some(Tensor::cat(vec![l.radii.clone(), f.toe_radii.clone()], 1))
                    }
                    (Some(l), None) => Some(l.radii.clone()),
                    (None, Some(f)) => Some(f.toe_radii.clone()),
                    (None, None) => None,
                };
                let combined_margins = if n_limbs + n_toes > 0 {
                    let mut m = Vec::with_capacity(n_limbs + n_toes);
                    m.resize(n_limbs, limb_margin as f32);
                    m.resize(n_limbs + n_toes, toe_margin as f32);
                    Some(Tensor::<2>::from_data(
                        TensorData::new(m, [1, n_limbs + n_toes]),
                        ctx.device,
                    ))
                } else {
                    None
                };
                Ok((
                    Arc::new(move |view| {
                        let n = view.num_envs();
                        let dev = &view.next.qpos.device();

                        let limb_pts = if let Some(limbs) = limb_probes.as_ref() {
                            Some(if let Some(fk) = view.kinematics_leaves()? {
                                let pos = fk.xpos.clone().select(1, limbs.body_ids.clone());
                                let q = fk.xquat.clone().select(1, limbs.body_ids.clone());
                                pos + rotate(&q, &limbs.offsets)
                            } else {
                                let mut link_poses = Vec::with_capacity(limbs.chains.len());
                                for chain in &limbs.chains {
                                    link_poses.push(Kinematics::eval_chain(&view.next.qpos, chain));
                                }
                                let mut pt_cols = Vec::with_capacity(limbs.cpu_probes.len());
                                for (chain_idx, offset) in &limbs.cpu_probes {
                                    let (p_link, q_link) = &link_poses[*chain_idx];
                                    pt_cols.push(
                                        (p_link.clone() + rotate(q_link, offset))
                                            .unsqueeze_dim::<3>(1),
                                    );
                                }
                                Tensor::cat(pt_cols, 1)
                            })
                        } else {
                            None
                        };

                        let Some(terrain) = view.terrain else {
                            let (Some(pts), Some(limbs)) = (limb_pts, limb_probes.as_ref()) else {
                                return Ok(Tensor::zeros([n], dev));
                            };
                            let clearance = part(&pts, 2, 1).squeeze_dim::<2>(2)
                                - match_device_f(limbs.radii.clone(), dev);
                            let viol = relu(clearance.neg().add_scalar(limb_margin));
                            return Ok(viol.square().sum_dim(1).squeeze_dim::<1>(1));
                        };

                        let foot_cache = match foot_bodies.as_ref() {
                            Some(feet) => Some(eval_foot_kinematics(view, feet)?),
                            None => None,
                        };
                        let (pts_all, radii_all, margins_all, z_terrain_for_toes) =
                            match (limb_pts, foot_cache) {
                                (Some(lp), Some(fc)) => (
                                    Tensor::cat(vec![lp, fc.toe_xyz], 1),
                                    combined_radii.as_ref(),
                                    combined_margins.as_ref(),
                                    Some((true, fc.z_terrain)),
                                ),
                                (Some(lp), None) => {
                                    (lp, combined_radii.as_ref(), combined_margins.as_ref(), None)
                                }
                                (None, Some(fc)) => (
                                    fc.toe_xyz,
                                    combined_radii.as_ref(),
                                    combined_margins.as_ref(),
                                    Some((false, fc.z_terrain)),
                                ),
                                (None, None) => return Ok(Tensor::zeros([n], dev)),
                            };
                        let (Some(radii), Some(margins)) = (radii_all, margins_all) else {
                            return Ok(Tensor::zeros([n], dev));
                        };
                        let clearance = eval_3d_terrain_column_clearance(
                            view,
                            &pts_all,
                            radii,
                            &grid,
                            terrain,
                            || {
                                z_terrain_for_toes.map(|(has_limbs, z_t)| {
                                    let z_raw = z_t.without_autodiff();
                                    let toe_floor = z_raw.add_scalar(riser_thresh);
                                    if has_limbs {
                                        let raw_d = toe_floor.device();
                                        Tensor::cat(
                                            vec![
                                                Tensor::full([n, n_limbs], -1e6_f32, &raw_d),
                                                toe_floor,
                                            ],
                                            1,
                                        )
                                    } else {
                                        toe_floor
                                    }
                                })
                            },
                            riser_thresh,
                        )?;
                        let viol = relu(match_device_f(margins.clone(), dev) - clearance);
                        Ok(viol.square().sum_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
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

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec.clone(), [4, nq]), &d);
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

        // 3. Autodiff check on foot_impact_vel for w3 root z:
        //    `near_ground` is detached (no vertical hovering cheat), so `d(cost)/d(q_next.z)` must
        //    equal pure velocity braking `-d(cost)/d(q_prev.z)` (since `q_prev.z` enters `sole_v_z`
        //    with `-1/dt` and does not enter `clearance`).
        let mut only_impact = BTreeMap::new();
        only_impact.insert("step_over".into(), 0.0);
        only_impact.insert("impact".into(), 1.0);
        let q_leaf2 = q_next_base.clone().inner().autodiff().require_grad();
        let (impact_t, _) = eval_terms(q_leaf2.clone(), Some(&only_impact))?;
        let g_imp = q_leaf2
            .grad(&impact_t.sum().backward())
            .ok_or_else(|| Error::Invalid("missing impact grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let ad_z = g_imp[3 * nq + 2];
        let eval_impact_with_prev = |q_prev_alt: Vec<f32>| -> Result<f32> {
            let prev_state =
                make_state(Tensor::from_data(TensorData::new(q_prev_alt, [4, nq]), &d));
            let next_state = make_state(q_next_base.clone());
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
            Ok(rewards
                .compute(&view, Some(&only_impact), false)?
                .total
                .try_into_data()?
                .try_into_vec_as::<f32>()?[3])
        };
        let mut qprev_p = q_prev_vec.clone();
        qprev_p[3 * nq + 2] += eps;
        let mut qprev_m = q_prev_vec;
        qprev_m[3 * nq + 2] -= eps;
        let fd_prev_z =
            (eval_impact_with_prev(qprev_p)? - eval_impact_with_prev(qprev_m)?) / (2.0 * eps);
        let expected_pure_vel_z = -fd_prev_z;
        assert!(
            ad_z < -1e-2 && (ad_z - expected_pure_vel_z).abs() < 2e-3,
            "foot_impact_vel ad_z ({ad_z}) must match pure velocity grad ({expected_pure_vel_z}) without clearance cheat"
        );
        Ok(())
    }

    #[test]
    fn feet_slide_soft_gate_brakes_pre_touchdown_without_lift_cheat() -> Result<()> {
        use crate::sensors::sensor_manager::ContactReading;

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(
            &SensorManagerCfg::standard_locomotion(),
            &model,
            None,
            dt,
            &d,
        )?;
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
        let (slide_fn, slide_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FEET_SLIDE,
            &serde_json::to_value(SensorRefParams { sensor: None }).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "feet_slide".into(),
            weight: 1.0,
            scale_by_dt: slide_dt,
            func: slide_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let kin = Kinematics::new(&model, &d)?;
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        // Find exact nominal foot bottom z so w1 sits cleanly at clearance = 0.01 m.
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let mut foot_z_min = f32::INFINITY;
        for (offset, radius) in &spec.feet[0].endpoints {
            let pz = part(&(p0.clone() + rotate(&q0, offset)), 2, 1)
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0]
                - *radius as f32;
            foot_z_min = foot_z_min.min(pz);
        }
        let z_ground = root_z_nominal - foot_z_min;

        // 3 worlds, all sliding horizontally at vx = +0.80 m/s:
        // w0: on ground with binary contact = 1.0 -> gate = 1.0
        // w1: descending at clearance = 0.005 m, binary contact = 0.0 -> soft pre-touchdown gate = sigmoid(1.0)
        // w2: ascending takeoff at clearance = 0.005 m (v_z = +0.5 m/s), binary contact = 0.0 -> gate = 0.0
        let vx = 0.80_f32;
        let mut q_next_vec = Vec::with_capacity(3 * nq);
        q_next_vec.extend(make_row(vx * dt as f32, z_ground));
        q_next_vec.extend(make_row(vx * dt as f32, z_ground + 0.005));
        q_next_vec.extend(make_row(vx * dt as f32, z_ground + 0.005));

        let mut q_prev_vec = Vec::with_capacity(3 * nq);
        q_prev_vec.extend(make_row(0.0, z_ground));
        q_prev_vec.extend(make_row(0.0, z_ground + 0.005));
        q_prev_vec.extend(make_row(0.0, z_ground + 0.005 - 0.5 * dt as f32));

        // Only w0 has binary sensor contact = 1.0; w1 and w2 have binary contact = 0.0.
        let mut contact_vec = vec![0.0_f32; 3 * spec.num_capsules];
        for c in &mut contact_vec[0..spec.num_capsules] {
            *c = 1.0;
        }
        let in_contact =
            Tensor::from_data(TensorData::new(contact_vec, [3, spec.num_capsules]), &d);
        let mut readings = SensorReadings::default();
        readings.contacts.insert(
            "contact_feet".into(),
            ContactReading {
                forces: in_contact.clone() * 50.0,
                in_contact,
                air_time: Tensor::zeros([3, spec.num_capsules], &d),
                contact_time: Tensor::zeros([3, spec.num_capsules], &d),
            },
        );

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec, [3, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next_vec, [3, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_zero = Tensor::zeros([3, nv], &d);
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_prev);
        let next_state = make_state(q_leaf.clone());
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
            Some(&readings),
            None,
            Key::seed(11),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing feet_slide grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let exp_w0 = (f64::from(vx) * f64::from(vx) * dt) as f32;
        assert!(
            (vals[0] - exp_w0).abs() < 1e-4,
            "w0 contact slide expected {exp_w0}, got {}",
            vals[0]
        );
        assert!(
            vals[1] < 1e-6 && vals[2] < 1e-6,
            "non-contact feet must not incur feet_slide penalty, got w1={}, w2={}",
            vals[1],
            vals[2]
        );

        // Horizontal braking gradient d(v_x^2 * in_contact * dt)/d(x_next) = 2 * v_x * in_contact.
        let exp_gx_w0 = (2.0 * f64::from(vx)) as f32;
        assert!(
            (g_q[0] - exp_gx_w0).abs() < 1e-3,
            "w0 horizontal braking grad expected {exp_gx_w0}, got {}",
            g_q[0]
        );
        assert!(
            g_q[nq].abs() < 1e-6 && g_q[2 * nq].abs() < 1e-6,
            "non-contact feet must have 0 horizontal braking grad, got w1={}, w2={}",
            g_q[nq],
            g_q[2 * nq]
        );
        // Detached gate must produce ZERO vertical lifting cheat gradient on z.
        assert!(
            g_q[2].abs() < 1e-6 && g_q[nq + 2].abs() < 1e-6,
            "feet_slide gate must be detached (0 z-grad), got w0={}, w1={}",
            g_q[2],
            g_q[nq + 2]
        );
        Ok(())
    }

    #[test]
    fn sole_grid_cutoff_matches_shadow_line_splitting() -> Result<()> {
        let d = Device::flex();
        let make_grid = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(15);
            for r in 0..5 {
                for c in 0..3 {
                    v.push(f(r, c));
                }
            }
            v
        };
        let mut data = Vec::with_capacity(6 * 15);
        // 0: flat tread -> 0.0
        data.extend(make_grid(&|_, _| 0.16));
        // 1: gentle slope (+0.02 per cell < 0.03 threshold) -> 0.0
        data.extend(make_grid(&|r, _| 0.02 * r as f32));
        // 2: 1 toe row drops by 0.16 -> 1/5 = 0.2
        data.extend(make_grid(&|r, _| if r == 4 { 0.0 } else { 0.16 }));
        // 3: 2 toe rows drop by 0.16 -> 2/5 = 0.4
        data.extend(make_grid(&|r, _| if r >= 3 { 0.0 } else { 0.16 }));
        // 4: 1 lateral column drops by 0.16 -> 1/3
        data.extend(make_grid(&|_, c| if c == 2 { 0.0 } else { 0.16 }));
        // 5: 90-deg stair corner (row 4 and col 2 drop):
        //    kappa_long = (1/5 + 1/5 + 0)/3 = 2/15, kappa_lat = (4*(1/3) + 0)/5 = 4/15
        //    combined = 1 - (1 - 2/15) * (1 - 4/15) = 82/225
        data.extend(make_grid(&|r, c| if r == 4 || c == 2 { 0.0 } else { 0.16 }));

        let z_grid = Tensor::<3>::from_data(TensorData::new(data, [6, 5, 3]), &d);
        let kappa = sole_grid_cutoff(z_grid, 0.03)
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let expected = [0.0_f32, 0.0, 0.2, 0.4, 1.0 / 3.0, 82.0 / 225.0];
        for (i, (&got, &exp)) in kappa.iter().zip(&expected).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "case {i}: expected kappa {exp}, got {got}"
            );
        }
        Ok(())
    }

    #[test]
    fn foot_unsafe_edge_planar_foothold_ste_and_gate() -> Result<()> {
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| Error::Invalid("missing left_hip_pitch_joint".into()))?;

        // Sharp 16 cm 90-deg stair riser at x = 0.0: upper tread for x in [-2.0, 0.0], drop for x > 0.0.
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, 0.0, 0.08],
                        half_extents: [1.0, 2.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, 0.0, 0.16]],
            },
            &d,
        )?;

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let params = FootUnsafeEdgeParams::default();
        let (edge_fn, edge_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&params).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: edge_dt,
            func: edge_fn,
        }])?;

        // Read actual nominal foot sole x and grid step_x on this model.
        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let grid_steps = spec
            .sole_grid_step_raw
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let step_x = f64::from(grid_steps[0]);
        let kin = Kinematics::new(&model, &d)?;

        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0; // identity quat wxyz
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p_foot0, q_foot0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p_foot0 + rotate(&q_foot0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let sole_x_offset = f64::from(sole0[0]);
        let root_z_on_tread = root_z_nominal + 0.16;

        // 5 worlds relative to the x = 0.0 riser (both feet have identical x in nominal pose):
        // w0: safely on upper tread (-0.60) -> kappa = 0, grad = 0
        // w1: 0% cut-off at center (sole_x = -2.5 * step_x), but +dx hangs 1 row over edge ->
        //     forward == 0.0, yet STE planar grad steers both feet toward -X (d(cost)/d(root_x) > 0)!
        // w2: 1 toe row overhanging edge (sole_x = -1.5 * step_x) -> kappa = 0.2, unsaturated ->
        //     forward == 2 * (0.2 / 0.4) * dt, STE planar grad == 2 * ((0.4 - 0.0) / (2 * step_x)) / 0.4 * dt
        // w3: same XY as w2, lifted 0.15 m in air (clearance > 0.04) -> gated off (0.0, grad = 0.0)
        // w4: same XY as w2, clearance = 0.025 m, lifting off (sole_v_z = +0.5 m/s > 0.05) -> gated off (0.0)
        let x_w0 = (-0.60 - sole_x_offset) as f32;
        let x_w1 = (-2.5 * step_x - sole_x_offset) as f32;
        let x_w2 = (-1.5 * step_x - sole_x_offset) as f32;

        let mut q_next_vec = Vec::with_capacity(5 * nq);
        q_next_vec.extend(make_row(x_w0, root_z_on_tread));
        q_next_vec.extend(make_row(x_w1, root_z_on_tread));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread + 0.15));
        q_next_vec.extend(make_row(x_w2, root_z_on_tread + 0.025));

        let mut q_prev_vec = q_next_vec.clone();
        // Make w4 lift off upward at +0.5 m/s so sole_v_z > 0.05 disables eta_f.
        q_prev_vec[4 * nq + 2] -= (0.50 * dt) as f32;

        let q_prev = Tensor::from_data(TensorData::new(q_prev_vec, [5, nq]), &d);
        let q_next_base = Tensor::from_data(TensorData::new(q_next_vec, [5, nq]), &d);
        let v_zero = Tensor::zeros([5, nv], &d);
        let act_zero = Tensor::zeros([5, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([5, actions.num_actuators()], &d);
        let empty_readings = SensorReadings::default();

        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([5], &d),
            com: Tensor::zeros([5, 3], &d),
            bias: Tensor::zeros([5, nj], &d),
            terrain_tiles: vec![0; 5],
            steps: Tensor::zeros([5], &d),
        };

        let q_leaf = q_next_base.inner().autodiff().require_grad();
        let prev_state = make_state(q_prev);
        let next_state = make_state(q_leaf.clone());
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
            Some(&terrain),
            Key::seed(7),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing foot_unsafe_edge grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // Forward assertions (RewardManager scales by dt).
        let exp_w2 = (2.0 * (0.2 / params.kappa_max) * dt) as f32;
        assert!(
            vals[0].abs() < 1e-6,
            "w0 safe tread must be 0, got {}",
            vals[0]
        );
        assert!(
            vals[1].abs() < 1e-6,
            "w1 pre-edge zero-cutoff must have 0 forward cost, got {}",
            vals[1]
        );
        assert!(
            (vals[2] - exp_w2).abs() < 1e-5,
            "w2 1-row overhang expected {exp_w2}, got {}",
            vals[2]
        );
        assert!(
            vals[3].abs() < 1e-6,
            "w3 high swing must be gated off, got {}",
            vals[3]
        );
        assert!(
            vals[4].abs() < 1e-6,
            "w4 rising liftoff must be gated off, got {}",
            vals[4]
        );

        // STE planar gradient assertions (SHADOW Proposition 2).
        let exp_gx_w1 = (2.0 * (0.2 / (2.0 * step_x)) / params.kappa_max * dt) as f32;
        let exp_gx_w2 = (2.0 * (0.4 / (2.0 * step_x)) / params.kappa_max * dt) as f32;
        assert!(
            g_q[0].abs() < 1e-6,
            "w0 safe tread must have 0 x-grad, got {}",
            g_q[0]
        );
        assert!(
            (g_q[nq] - exp_gx_w1).abs() < 1e-4,
            "w1 pre-edge STE x-grad expected {exp_gx_w1}, got {}",
            g_q[nq]
        );
        assert!(
            (g_q[2 * nq] - exp_gx_w2).abs() < 1e-4,
            "w2 overhang STE x-grad expected {exp_gx_w2}, got {}",
            g_q[2 * nq]
        );
        assert!(
            g_q[3 * nq].abs() < 1e-6,
            "w3 gated-off must have 0 x-grad, got {}",
            g_q[3 * nq]
        );
        assert!(
            g_q[4 * nq].abs() < 1e-6,
            "w4 liftoff must have 0 x-grad, got {}",
            g_q[4 * nq]
        );

        // Stop-gradient gate sg[max(lambda_f, eta_f)] must block vertical cheating gradient.
        assert!(
            g_q[nq + 2].abs() < 1e-6 && g_q[2 * nq + 2].abs() < 1e-6,
            "sg[gate] must give exact 0 z-grad, got w1={}, w2={}",
            g_q[nq + 2],
            g_q[2 * nq + 2]
        );
        // Link gradient must flow through FK to left_hip_pitch_joint (more negative q swings foot
        // forward into the drop, raising cost -> negative d(cost)/d(q_l_hip)).
        let g_l_hip_w2 = g_q[2 * nq + 7 + l_hip_idx];
        assert!(
            g_l_hip_w2 < -1e-4,
            "FK link grad to left_hip_pitch must be < 0 so -grad pulls foot back, got {g_l_hip_w2}"
        );

        // Parameter validation checks.
        for bad in [
            serde_json::json!({"step_threshold": 0.0}),
            serde_json::json!({"kappa_max": 1.5}),
            serde_json::json!({"descent_clearance": -0.01}),
            serde_json::json!({"sensor": "   "}),
        ] {
            assert!(
                compile_reward_term(&ctx, FUNC_FOOT_UNSAFE_EDGE, &bad).is_err(),
                "expected invalid params {bad} to fail validation"
            );
        }
        Ok(())
    }

    #[test]
    fn foot_unsafe_edge_saturated_overhang_preserves_ste_gradient() -> Result<()> {
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        // 90-deg stair corner: upper tread on x in [-2.0, 0.0], y in [-2.0, 0.0]; drop elsewhere.
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, -1.0, 0.08],
                        half_extents: [1.0, 1.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, -1.0, 0.16]],
            },
            &d,
        )?;

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let params = FootUnsafeEdgeParams::default(); // kappa_max = 0.4
        let (edge_fn, edge_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&params).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: edge_dt,
            func: edge_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let grid_steps = spec
            .sole_grid_step_raw
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let step_x = f64::from(grid_steps[0]);
        let step_y = f64::from(grid_steps[1]);
        let kin = Kinematics::new(&model, &d)?;

        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let mut probe_row = vec![0.0_f32; nq];
        probe_row[2] = root_z_nominal;
        probe_row[3] = 1.0;
        for (j, &off) in model.offset.iter().enumerate() {
            probe_row[7 + j] = off as f32;
        }
        let probe_q = Tensor::from_data(TensorData::new(probe_row.clone(), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p0 + rotate(&q0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // Place foot 0 (left foot) at the 90-deg corner with 2 rows + 1 col overhanging:
        // k_c = 1 - (11/15)*(12/15) = 93/225 = 0.4133 > kappa_max = 0.4 (saturated!),
        // while foot 1 (right foot, lower y) only overhangs 2 rows (k_c = 0.4).
        // Shifting foot 0 by -step_x reduces k_c to 82/225 = 0.3644, while +step_x gives 93/225,
        // and shifting by -step_y gives 0.4 vs +step_y (lower tread majority), yielding a non-zero
        // planar pull-back gradient even though forward penalty is saturated at 1.0.
        probe_row[0] = (-0.5 * step_x - f64::from(sole0[0])) as f32;
        probe_row[1] = (-0.5 * step_y - f64::from(sole0[1])) as f32;
        probe_row[2] = root_z_nominal + 0.16;

        let q_base = Tensor::from_data(TensorData::new(probe_row, [1, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([1, nv], &d);
        let act_zero = Tensor::zeros([1, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([1, actions.num_actuators()], &d);
        let empty_readings = SensorReadings::default();
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([1], &d),
            com: Tensor::zeros([1, 3], &d),
            bias: Tensor::zeros([1, nj], &d),
            terrain_tiles: vec![0],
            steps: Tensor::zeros([1], &d),
        };
        let prev_state = make_state(q_base.clone());
        let next_state = make_state(q_leaf.clone());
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
            Some(&terrain),
            Key::seed(9),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let val = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?[0];
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing saturated foothold grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // Forward must stay capped at 1.0 per foot -> 2.0 * dt total.
        let exp_val = (2.0 * dt) as f32;
        assert!(
            (val - exp_val).abs() < 1e-5,
            "saturated forward penalty must stay capped at {exp_val}, got {val}"
        );
        // SHADOW Eq. (4) & Sec. III-C: `(kappa_tilde / kappa_max).clamp_max(1.0)` saturates
        // strictly above `kappa_max = 0.4` so a foot straddling a stair riser (`k_c > 0.4`) gets
        // zero STE pull-back instead of fighting step-over ascent.
        // Foot 0 sits at the 90-deg corner (`k_c = 93/225 = 0.4133 > 0.4`), so its y-grad is 0.
        assert!(
            g_q[1].abs() < 1e-6,
            "saturated corner overhang (k_c=0.4133 > 0.4) must zero STE y-grad per SHADOW Eq. (4), got {}",
            g_q[1]
        );
        // With `kappa_max = 0.3 < k_c = 0.4` on both feet, both feet saturate and yield exact 0 STE.
        let tight_params = FootUnsafeEdgeParams {
            kappa_max: 0.3,
            ..FootUnsafeEdgeParams::default()
        };
        let (tight_fn, tight_dt, _) = compile_reward_term(
            &ctx,
            FUNC_FOOT_UNSAFE_EDGE,
            &serde_json::to_value(&tight_params).unwrap(),
        )?;
        let tight_rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "foot_unsafe_edge".into(),
            weight: 1.0,
            scale_by_dt: tight_dt,
            func: tight_fn,
        }])?;
        let q_leaf2 = q_base.clone().inner().autodiff().require_grad();
        let prev_state2 = make_state(q_base);
        let next_state2 = make_state(q_leaf2.clone());
        let view2 = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state2,
            &next_state2,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(10),
            &[],
            None,
            None,
            &kin,
        );
        let out2 = tight_rewards.compute(&view2, None, false)?;
        let g_q2 = q_leaf2
            .grad(&out2.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing tight saturated foothold grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            g_q2[0].abs() < 1e-6 && g_q2[1].abs() < 1e-6,
            "saturated overhang (k_c=0.4 > kappa_max=0.3) must zero STE grads per SHADOW Eq. (4), got gx={}, gy={}",
            g_q2[0],
            g_q2[1]
        );
        Ok(())
    }

    #[test]
    fn gait_step_over_yields_ahead_of_stair_edge() -> Result<()> {
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| Error::Invalid("missing left_hip_pitch_joint".into()))?;

        // 16 cm drop at x = 0.0: upper tread on x in [-2.0, 0.0], lower tread on x > 0.0.
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [-1.0, 0.0, 0.08],
                        half_extents: [1.0, 2.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, 0.0, 0.16]],
            },
            &d,
        )?;

        let mut commands = CommandManager::new();
        commands.insert(
            "base_velocity",
            Box::new(UniformVelocityCommand::new(
                VelocityCommandParams {
                    lin_vel_x: [0.0, 1.0],
                    lin_vel_y: [0.0, 0.0],
                    ang_vel_z: [0.0, 0.0],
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
        commands.reset_all(3, &model, Mode::Eval, 1.0, Key::seed(3), &d)?;
        let vel_data = vec![0.55_f32, 0.0, 0.0, 0.55, 0.0, 0.0, 0.55, 0.0, 0.0];
        commands
            .get_mut::<UniformVelocityCommand>("base_velocity")?
            .set_commands(Tensor::from_data(TensorData::new(vel_data, [3, 3]), &d))?;

        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let (so_fn, so_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_STEP_OVER,
            &serde_json::to_value(GaitStepOverParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "gait_step_over".into(),
            weight: 1.0,
            scale_by_dt: so_dt,
            func: so_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let step_x = f64::from(
            spec.sole_grid_step_raw
                .clone()
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );
        let kin = Kinematics::new(&model, &d)?;
        let root_z_nominal = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole_x_off = f64::from(
            (p0 + rotate(&q0, &spec.feet[0].sole_center))
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );

        // 3 worlds at phi = 0 (left foot touchdown, feet side-by-side so adv = 0 < d_min):
        // w0: open tread far from edge (k_c = 0 -> safe_gate = 1.0)
        // w1: partial overhang (sole_x = -1.5 * step_x: k_c = 0.2 -> safe_gate = 0.5)
        // w2: severe overhang (sole_x = -0.5 * step_x: k_c = 0.4 -> safe_gate = 0.0)
        let mut q_vec = Vec::with_capacity(3 * nq);
        q_vec.extend(make_row((-0.60 - sole_x_off) as f32, root_z_nominal + 0.16));
        q_vec.extend(make_row(
            (-1.5 * step_x - sole_x_off) as f32,
            root_z_nominal + 0.16,
        ));
        q_vec.extend(make_row(
            (-0.5 * step_x - sole_x_off) as f32,
            root_z_nominal + 0.16,
        ));

        let q_base = Tensor::from_data(TensorData::new(q_vec, [3, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([3, nv], &d);
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let empty_readings = SensorReadings::default();
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_base);
        let next_state = make_state(q_leaf.clone());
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
            Some(&terrain),
            Key::seed(4),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing gated gait_step_over grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            vals[0] > 1e-4,
            "w0 open tread must stay penalized, got {}",
            vals[0]
        );
        assert!(
            (vals[1] - 0.5 * vals[0]).abs() < 1e-5,
            "w1 pre-edge (k_fwd=0.2) must scale to 0.5x of w0 ({}), got {}",
            0.5 * vals[0],
            vals[1]
        );
        assert!(
            vals[2].abs() < 1e-6,
            "w2 overhanging edge (k_fwd=0.4) must yield completely (0.0), got {}",
            vals[2]
        );
        let g_w0 = g_q[7 + l_hip_idx];
        let g_w1 = g_q[nq + 7 + l_hip_idx];
        let g_w2 = g_q[2 * nq + 7 + l_hip_idx];
        assert!(g_w0 > 1e-4, "w0 l_hip grad should be > 0, got {g_w0}");
        assert!(
            (g_w1 - 0.5 * g_w0).abs() < 1e-4,
            "w1 l_hip grad expected {} (0.5x w0), got {g_w1}",
            0.5 * g_w0
        );
        assert!(
            g_w2.abs() < 1e-6,
            "w2 overhanging edge must have 0 l_hip grad so it never fights foot_unsafe_edge, got {g_w2}"
        );
        Ok(())
    }

    #[test]
    fn limb_terrain_clearance_3d_riser_nosing_and_flat_zero() -> Result<()> {
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();
        let l_hip_idx = (0..nj)
            .find(|&j| model.joint_name(j) == "left_hip_pitch_joint")
            .ok_or_else(|| Error::Invalid("missing left_hip_pitch_joint".into()))?;

        // Rising 16 cm 90-deg stair at x = 0.0: lower tread on x < 0.0 (z=0), upper tread on x in [0, 2] (z=0.16).
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![TerrainBox {
                        pos: [1.0, 0.0, 0.08],
                        half_extents: [1.0, 2.0, 0.08],
                    }],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.16,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-1.0, 0.0, 0.0]],
            },
            &d,
        )?;

        let commands = CommandManager::new();
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let params = LimbTerrainClearanceParams::default();
        let (clr_fn, clr_dt, _) = compile_reward_term(
            &ctx,
            FUNC_LIMB_TERRAIN_CLEARANCE,
            &serde_json::to_value(params).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "limb_terrain_clearance".into(),
            weight: 1.0,
            scale_by_dt: clr_dt,
            func: clr_fn,
        }])?;

        // Also compile a limb-only variant (no toe riser) to isolate pure shin/brace riser repulsion.
        let (limb_only_fn, limb_only_dt, _) = compile_reward_term(
            &ctx,
            FUNC_LIMB_TERRAIN_CLEARANCE,
            &serde_json::to_value(LimbTerrainClearanceParams {
                include_toe_riser: false,
                ..params
            })
            .unwrap(),
        )?;
        let limb_only_rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "limb_only".into(),
            weight: 1.0,
            scale_by_dt: limb_only_dt,
            func: limb_only_fn,
        }])?;

        let foot_spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let limb_spec = compile_limb_probes(&model, &d)
            .ok_or_else(|| Error::Invalid("expected limb probes".into()))?;
        let kin = Kinematics::new(&model, &d)?;
        let root_z_nominal = model.nominal_standing_z() as f32;
        let make_row = |root_x: f32, root_z: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = root_x;
            row[2] = root_z;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q =
            Tensor::from_data(TensorData::new(make_row(0.0, root_z_nominal), [1, nq]), &d);
        let (pf, qf) = Kinematics::eval_chain(&probe_q, &foot_spec.feet[0].chain);
        let toe_pos = (pf + rotate(&qf, &foot_spec.feet[0].toe_offset))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let toe_x_off = toe_pos[0];

        // Locate the lower shin / linkage_brace probe x & z in nominal standing pose.
        let shin_chain = Kinematics::chain(&model, 4, &d);
        let (ps, qs) = Kinematics::eval_chain(&probe_q, &shin_chain);
        let brace_bot_local =
            Tensor::<2>::from_data(TensorData::new(vec![0.01_f32, 0.0, -0.28], [1, 3]), &d);
        let brace_pos = (ps + rotate(&qs, &brace_bot_local))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let brace_x_off = brace_pos[0];
        let brace_z_off = brace_pos[2];
        assert!(!limb_spec.cpu_probes.is_empty());

        // 4 worlds:
        // w0: standing on flat lower tread far from riser (x = -0.60) -> strictly 0.0!
        // w1: toe tip 3 cm in front of 16 cm rising stair (r_toe = 0.02 -> clearance = 0.01 < 0.035)
        // w2: linkage_brace 4 cm in front of 16 cm riser (r_brace = 0.03 -> clearance = 0.01 < 0.03)
        // w3: linkage_brace diagonally 2.5 cm in front of AND 2.5 cm above 16 cm nosing ->
        //     3D distance = 0.0354 m, clearance = 0.0054 < 0.03 -> BOTH gx > 0 (-X) AND gz < 0 (+Z)!
        let mut q_vec = Vec::with_capacity(4 * nq);
        q_vec.extend(make_row(-0.60, root_z_nominal));
        q_vec.extend(make_row(-0.03 - toe_x_off, root_z_nominal));
        q_vec.extend(make_row(-0.04 - brace_x_off, root_z_nominal));
        let z_lift_nosing = root_z_nominal + (0.16 + 0.025 - brace_z_off);
        q_vec.extend(make_row(-0.025 - brace_x_off, z_lift_nosing));

        let q_base = Tensor::from_data(TensorData::new(q_vec.clone(), [4, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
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
        let prev_state = make_state(q_base.clone());
        let next_state = make_state(q_leaf.clone());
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
            Some(&terrain),
            Key::seed(12),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing limb_terrain_clearance grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // w0: flat standing must have ZERO false positives (both limbs & toes).
        assert!(
            vals[0].abs() < 1e-7 && g_q[0].abs() < 1e-7 && g_q[2].abs() < 1e-7,
            "w0 flat standing must have 0 cost and 0 grad, got val={}, gx={}, gz={}",
            vals[0],
            g_q[0],
            g_q[2]
        );
        // w1: toe tip 3 cm in front of rising stair -> positive cost, gx > 0 (-X pullback), l_hip < 0.
        assert!(
            vals[1] > 1e-6,
            "w1 toe near riser must be penalized, got {}",
            vals[1]
        );
        assert!(
            g_q[nq] > 1e-4,
            "w1 toe near riser must have gx > 0 so -grad pulls back (-X), got {}",
            g_q[nq]
        );
        assert!(
            g_q[nq + 7 + l_hip_idx] < -1e-4,
            "w1 toe near riser must have l_hip grad < 0 so -grad pulls leg back, got {}",
            g_q[nq + 7 + l_hip_idx]
        );

        // Verify pure limb-only riser repulsion (w2) and diagonal nosing lift+pullback (w3).
        let q_leaf2 = q_base.clone().inner().autodiff().require_grad();
        let prev_state2 = make_state(q_base);
        let next_state2 = make_state(q_leaf2.clone());
        let view2 = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            100,
            &prev_state2,
            &next_state2,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            Some(&empty_readings),
            Some(&terrain),
            Key::seed(13),
            &[],
            None,
            None,
            &kin,
        );
        let out2 = limb_only_rewards.compute(&view2, None, false)?;
        let vals2 = out2
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q2 = q_leaf2
            .grad(&out2.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing limb_only grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            vals2[0].abs() < 1e-7,
            "w0 limb-only flat must be 0, got {}",
            vals2[0]
        );
        assert!(
            vals2[2] > 1e-6 && g_q2[2 * nq] > 1e-4,
            "w2 brace near vertical riser must push back (-X): val={}, gx={}",
            vals2[2],
            g_q2[2 * nq]
        );
        assert!(
            vals2[3] > 1e-6 && g_q2[3 * nq] > 1e-4 && g_q2[3 * nq + 2] < -1e-4,
            "w3 brace near stair nosing must simultaneously push back (-X) and lift (+Z): val={}, gx={}, gz={}",
            vals2[3],
            g_q2[3 * nq],
            g_q2[3 * nq + 2]
        );

        // Parameter validation checks.
        for bad in [
            serde_json::json!({"limb_margin": 0.0}),
            serde_json::json!({"toe_margin": -0.01}),
            serde_json::json!({"riser_height_threshold": 0.0}),
            serde_json::json!({"probe_spacing": -0.02}),
        ] {
            assert!(
                compile_reward_term(&ctx, FUNC_LIMB_TERRAIN_CLEARANCE, &bad).is_err(),
                "expected invalid params {bad} to fail validation"
            );
        }
        Ok(())
    }

    #[test]
    fn track_heading_and_carrot_integration_clamping_and_bptt_gradients() -> Result<()> {
        use crate::envs::mdp::commands::{UniformVelocityCommand, VelocityCommandParams};
        use crate::managers::command_manager::CommandTerm;
        use burn::tensor::Bool;

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        // 4 worlds:
        // w0: aligned straight walk matching carrot exactly -> heading=0, carrot=0
        // w1: turned +90 deg sideways (yaw=+pi/2) and drifted +1.2 m laterally (+Y), stalled in X
        // w2: straight facing +X but stalled at x=0 for 100 steps (2.0 s @ 0.8 m/s = 1.6 m) ->
        //     carrot forward lead MUST clamp to +0.80 m (never run away to 1.6 m!)
        // w3: pure yaw turn command (vx=0, vy=0, wz=+0.5 rad/s) matched by robot quat -> err=0
        let mut vel_cmd = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.0, 1.0],
                lin_vel_y: [-0.3, 0.3],
                ang_vel_z: [-1.0, 1.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        vel_cmd.set_commands(Tensor::from_data(
            TensorData::new(
                vec![
                    0.6_f32, 0.0, 0.0, // w0
                    0.6, 0.0, 0.0, // w1
                    0.8, 0.0, 0.0, // w2
                    0.0, 0.0, 0.5, // w3
                ],
                [4, 3],
            ),
            &d,
        ))?;

        let make_pose = |x: f32, y: f32, yaw_rad: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = x;
            row[1] = y;
            row[2] = 0.75;
            row[3] = (0.5 * yaw_rad).cos();
            row[6] = (0.5 * yaw_rad).sin();
            row
        };
        let mut q_init = Vec::with_capacity(4 * nq);
        for _ in 0..4 {
            q_init.extend(make_pose(0.0, 0.0, 0.0));
        }
        let q_init_t = Tensor::from_data(TensorData::new(q_init, [4, nq]), &d);
        vel_cmd.sync_reference(&q_init_t, None)?;

        let done_none: Tensor<1, Bool> =
            Tensor::from_data(TensorData::new(vec![false; 4], [4]), &d);
        let empty_peers = BTreeMap::new();
        // Advance 100 steps (2.0 s).
        for step in 1..=100 {
            let t = (step as f32) * (dt as f32);
            let mut q_step = Vec::with_capacity(4 * nq);
            q_step.extend(make_pose(0.6 * t, 0.0, 0.0)); // w0: tracks exactly
            q_step.extend(make_pose(0.0, 0.6 * t, std::f32::consts::FRAC_PI_2)); // w1: 90 deg sideways!
            q_step.extend(make_pose(0.0, 0.0, 0.0)); // w2: stalled at origin
            q_step.extend(make_pose(0.0, 0.0, 0.5 * t)); // w3: matches yaw turn
            let q_step_t = Tensor::from_data(TensorData::new(q_step, [4, nq]), &d);
            vel_cmd.step_with_state(
                &done_none,
                Mode::Train,
                1.0,
                Key::seed(step as u64),
                &d,
                &empty_peers,
                &q_step_t,
                dt,
            )?;
        }

        // Verify forward clamp on w2 (+0.80 m max) and un-forgiven lateral drift on w1 (ref_y == 0).
        let ref_xy = vel_cmd
            .ref_xy()
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            (ref_xy[0] - 1.2).abs() < 1e-3 && ref_xy[1].abs() < 1e-4,
            "w0 carrot should track (1.2, 0.0), got ({}, {})",
            ref_xy[0],
            ref_xy[1]
        );
        assert!(
            (ref_xy[2] - 0.80).abs() < 1e-3 && ref_xy[3].abs() < 1e-4,
            "w1 sideways escape carrot must clamp x to +0.80 and keep y=0.0 (not follow robot to y=1.2!), got ({}, {})",
            ref_xy[2],
            ref_xy[3]
        );
        assert!(
            (ref_xy[4] - 0.80).abs() < 1e-3 && ref_xy[5].abs() < 1e-4,
            "w2 stalled carrot must clamp forward lead to +0.80 m (not 1.60 m), got ({}, {})",
            ref_xy[4],
            ref_xy[5]
        );

        let mut commands = CommandManager::new();
        commands.insert("base_velocity", Box::new(vel_cmd));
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
        let (hdg_fn, hdg_dt, _) =
            compile_reward_term(&ctx, FUNC_TRACK_HEADING, &serde_json::json!({}))?;
        let (crt_fn, crt_dt, _) = compile_reward_term(
            &ctx,
            FUNC_TRACK_CARROT,
            &serde_json::to_value(TrackCarrotParams::default()).unwrap(),
        )?;
        let rewards = RewardManager::new(vec![
            CompiledRewardTerm {
                name: "track_heading".into(),
                weight: -1.5,
                scale_by_dt: hdg_dt,
                func: hdg_fn,
            },
            CompiledRewardTerm {
                name: "track_carrot".into(),
                weight: -1.5,
                scale_by_dt: crt_dt,
                func: crt_fn,
            },
        ])?;

        // Next state at step 101 (t = 2.02 s).
        let t101 = 101.0 * (dt as f32);
        let mut q_next = Vec::with_capacity(4 * nq);
        q_next.extend(make_pose(0.6 * t101, 0.0, 0.0));
        q_next.extend(make_pose(0.0, 1.2, std::f32::consts::FRAC_PI_2));
        q_next.extend(make_pose(0.0, 0.0, 0.0));
        q_next.extend(make_pose(0.0, 0.0, 0.5 * t101));
        let q_base = Tensor::from_data(TensorData::new(q_next.clone(), [4, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([4, nv], &d);
        let act_zero = Tensor::zeros([4, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([4, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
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
        let prev_state = make_state(q_base.clone());
        let next_state = make_state(q_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            101,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            None,
            None,
            Key::seed(21),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing heading/carrot grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // w0 (perfect straight) and w3 (perfect yaw turn) must incur ~0 cost.
        assert!(
            vals[0].abs() < 1e-5,
            "w0 aligned must be ~0, got {}",
            vals[0]
        );
        assert!(
            vals[3].abs() < 1e-5,
            "w3 matched turn must be ~0, got {}",
            vals[3]
        );
        // w1 (90 deg sideways + 1.2 m lateral drift + 0.8 m fwd lag) must get strong negative reward
        // AND gradients pulling +X (forward), -Y (back to line), and -qz (rotate yaw back toward 0).
        assert!(
            vals[1] < -0.09,
            "w1 90-deg sideways escape must incur strong penalty, got {}",
            vals[1]
        );
        assert!(
            g_q[nq] > 1e-3 && g_q[nq + 1] < -1e-2 && g_q[nq + 6] < -1e-3,
            "w1 grad must push +x ({}), -y ({}), -qz ({})",
            g_q[nq],
            g_q[nq + 1],
            g_q[nq + 6]
        );
        // Check exact finite-difference match on w1 (x, y, qz).
        let eps = 1e-3_f32;
        for &coord in &[0usize, 1, 6] {
            let mut qp = q_next.clone();
            let mut qm = q_next.clone();
            qp[nq + coord] += eps;
            qm[nq + coord] -= eps;
            let eval_at = |qv: Vec<f32>| -> Result<f32> {
                let st = make_state(Tensor::from_data(TensorData::new(qv, [4, nq]), &d));
                let vw = EnvView::new(
                    &model,
                    &d,
                    Mode::Eval,
                    dt,
                    101,
                    &prev_state,
                    &st,
                    &act_zero,
                    &ctrl_zero,
                    &actions,
                    &commands,
                    None,
                    None,
                    Key::seed(21),
                    &[],
                    None,
                    None,
                    &kin,
                );
                Ok(rewards
                    .compute(&vw, None, false)?
                    .total
                    .try_into_data()?
                    .try_into_vec_as::<f32>()?[1])
            };
            let fd = (eval_at(qp)? - eval_at(qm)?) / (2.0 * eps);
            let ad = g_q[nq + coord];
            assert!(
                (ad - fd).abs() < 5e-4,
                "w1 coord {coord} autodiff {ad} != FD {fd}"
            );
        }
        Ok(())
    }

    #[test]
    fn gait_phase_clearance_lookahead_lifts_early_and_fades_before_landing() -> Result<()> {
        use crate::envs::mdp::commands::{
            GaitPhaseCommand, GaitPhaseCommandParams, UniformVelocityCommand, VelocityCommandParams,
        };
        use crate::managers::command_manager::{CommandSnapshot, CommandTerm};
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};

        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        // Narrow 0.26 m stairs with 0.18 m risers:
        // Step 0: x < 0.00 (z = 0.00)
        // Step 1: x in [0.00, 0.26] (z = 0.18)
        // Step 2: x in [0.26, 0.52] (z = 0.36)
        // Step 3: x in [0.52, 2.00] (z = 0.54)
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![
                        TerrainBox {
                            pos: [-1.0, 0.0, -0.10],
                            half_extents: [1.0, 1.5, 0.10],
                        },
                        TerrainBox {
                            pos: [0.13, 0.0, 0.09],
                            half_extents: [0.13, 1.5, 0.09],
                        },
                        TerrainBox {
                            pos: [0.39, 0.0, 0.18],
                            half_extents: [0.13, 1.5, 0.18],
                        },
                        TerrainBox {
                            pos: [1.26, 0.0, 0.27],
                            half_extents: [0.74, 1.5, 0.27],
                        },
                    ],
                    half_extents_xy: [2.0, 1.5],
                    min_z: 0.0,
                    max_z: 0.54,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-0.5, 0.0, 0.0]],
            },
            &d,
        )?;

        let mut vel_cmd = UniformVelocityCommand::new(
            VelocityCommandParams {
                lin_vel_x: [0.0, 1.0],
                lin_vel_y: [0.0, 0.0],
                ang_vel_z: [0.0, 0.0],
                resample_prob: 0.0,
                standing_prob: 0.0,
            },
            &d,
        )?;
        vel_cmd.set_commands(Tensor::from_data(
            TensorData::new(vec![0.65_f32, 0.0, 0.0, 0.65, 0.0, 0.0], [2, 3]),
            &d,
        ))?;

        // Two worlds with different swing phases for foot 0 (stance_ratio=0.55, swing_span=0.45):
        // w0: u = 0.45 -> phi = 0.55 + 0.45*0.45 = 0.7525 (mid-swing over Step 1 approaching Step 2)
        // w1: u = 0.92 -> phi = 0.55 + 0.92*0.45 = 0.9640 (late landing onto Step 2 near Step 3)
        let gait_base = GaitPhaseCommand::new(
            GaitPhaseCommandParams {
                frequency: 0.95,
                stance_ratio: 0.55,
                phase_offset: 0.5,
                adaptive_step_length: None,
                min_frequency: 0.65,
                max_frequency: 1.15,
            },
            dt,
            &d,
        )?;
        let phase_snap: CommandSnapshot = Box::new(
            Tensor::<1>::from_data(TensorData::new(vec![0.7525_f32, 0.9640], [2]), &d).inner(),
        );
        let gait_cmd = gait_base.clone_with_snapshot(&phase_snap)?;

        let mut commands = CommandManager::new();
        commands.insert("base_velocity", Box::new(vel_cmd));
        commands.insert("gait_phase", gait_cmd);
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, dt, &d)?;
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let (clr_fn, clr_dt, _) = compile_reward_term(
            &ctx,
            FUNC_GAIT_PHASE_CLEARANCE,
            &serde_json::to_value(GaitPhaseClearanceParams {
                flat_height: 0.06,
                stair_height: 0.11,
                terrain_probe_radius: 0.24,
                lower_margin: 0.01,
                upper_margin: 0.03,
                stance_weight: 0.0, // isolate swing foot 0
                upper_weight: 0.5,
                command_name: None,
                velocity_command_name: None,
            })
            .unwrap(),
        )?;
        let rewards = RewardManager::new(vec![CompiledRewardTerm {
            name: "gait_phase_clearance".into(),
            weight: -40.0,
            scale_by_dt: clr_dt,
            func: clr_fn,
        }])?;

        let spec = compile_foot_bodies(&model, &d)
            .ok_or_else(|| Error::Invalid("expected foot bodies".into()))?;
        let root_z_nom = model.init_root_z.unwrap_or(0.755) as f32;
        let make_row = |rx: f32, rz: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = rx;
            row[2] = rz;
            row[3] = 1.0;
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let probe_q = Tensor::from_data(TensorData::new(make_row(0.0, root_z_nom), [1, nq]), &d);
        let (p0, q0) = Kinematics::eval_chain(&probe_q, &spec.feet[0].chain);
        let sole0 = (p0 + rotate(&q0, &spec.feet[0].sole_center))
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let sx_off = sole0[0];

        // w0: sole_x = 0.10 (Step 1 z=0.18), moving fast (+1.5 m/s) toward Step 2 (x=0.26, z=0.36);
        //     foot height = 0.28 m (10 cm above Step 1, still 8 cm BELOW Step 2!) ->
        //     lookahead MUST see Step 2 and generate a pure +Z upward lift gradient (d(rew)/d(z) > 0, d(rew)/d(x) == 0)!
        // w1: sole_x = 0.42 (Step 2 z=0.36), moving +1.0 m/s near Step 3 (x=0.52, z=0.54),
        //     u = 0.92 (fade == 0!), foot at exact nominal arc height z = 0.36 + 0.027 = 0.387 m ->
        //     Step 3 (+0.54 m) MUST NOT pull it up (cost == 0, zero upward tug)!
        let mut q_next = Vec::with_capacity(2 * nq);
        q_next.extend(make_row(0.10 - sx_off, root_z_nom + 0.28));
        q_next.extend(make_row(0.42 - sx_off, root_z_nom + 0.387));
        let mut q_prev = q_next.clone();
        q_prev[0] -= (1.50 * dt) as f32; // w0 vx = +1.50 m/s
        q_prev[nq] -= (1.00 * dt) as f32; // w1 vx = +1.00 m/s

        let q_prev_t = Tensor::from_data(TensorData::new(q_prev, [2, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next, [2, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_zero = Tensor::zeros([2, nv], &d);
        let act_zero = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([2, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let make_state = |qpos: Tensor<2>| EnvState {
            qpos,
            qvel: v_zero.clone(),
            warm: v_zero.clone(),
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, nj], &d),
            terrain_tiles: vec![0; 2],
            steps: Tensor::zeros([2], &d),
        };
        let prev_state = make_state(q_prev_t);
        let next_state = make_state(q_leaf.clone());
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
            None,
            Some(&terrain),
            Key::seed(22),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, false)?;
        let vals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_q = q_leaf
            .grad(&out.total.sum().backward())
            .ok_or_else(|| Error::Invalid("missing clearance lookahead grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        // w0 must penalize being below Step 2 + h_des and give pure +Z lift gradient (zero horizontal push-back!).
        assert!(
            vals[0] < -1e-2 && g_q[2] > 0.1 && g_q[0].abs() < 1e-6,
            "w0 mid-swing before Step 2 must lift +Z with zero -X push: val={}, gx={}, gz={}",
            vals[0],
            g_q[0],
            g_q[2]
        );
        // w1 late landing on Step 2 (u=0.92, fade=0) must NOT be tugged up by Step 3!
        assert!(
            vals[1].abs() < 1e-5 && g_q[nq + 2].abs() < 1e-5,
            "w1 late landing on Step 2 must ignore Step 3 (fade=0): val={}, gz={}",
            vals[1],
            g_q[nq + 2]
        );
        Ok(())
    }

    #[test]
    fn stairs_perceptive_full_reward_audit_and_bptt_proof() -> Result<()> {
        use crate::envs::ManagerBasedRlEnvCfg;
        use crate::envs::mdp::commands::{GaitPhaseCommand, UniformVelocityCommand};
        use crate::managers::command_manager::{CommandSnapshot, CommandTerm};
        use crate::managers::observation_manager::TerrainSampler;
        use crate::terrains::{GeneratedTerrain, TerrainBox, TerrainGeometry};
        use burn::tensor::Bool;

        let d = Device::flex();
        let env_cfg = ManagerBasedRlEnvCfg::stairs_perceptive();
        env_cfg.validate()?;
        let model = Model::new()?;
        let dt = env_cfg.sim.control_dt;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        // Narrow 0.26 m stairs with 0.18 m risers (hardest upward stairs in our 8x10 arena).
        let terrain = TerrainSampler::from_generated(
            &GeneratedTerrain {
                geometry: TerrainGeometry::Boxes {
                    boxes: vec![
                        TerrainBox {
                            pos: [-1.0, 0.0, -0.10],
                            half_extents: [1.0, 2.0, 0.10],
                        },
                        TerrainBox {
                            pos: [0.13, 0.0, 0.09],
                            half_extents: [0.13, 2.0, 0.09],
                        },
                        TerrainBox {
                            pos: [0.39, 0.0, 0.18],
                            half_extents: [0.13, 2.0, 0.18],
                        },
                        TerrainBox {
                            pos: [1.26, 0.0, 0.27],
                            half_extents: [0.74, 2.0, 0.27],
                        },
                    ],
                    half_extents_xy: [2.0, 2.0],
                    min_z: 0.0,
                    max_z: 0.54,
                    sampler_resolution: 0.02,
                },
                spawns: vec![[-0.5, 0.0, 0.0]],
            },
            &d,
        )?;

        use crate::managers::term_registry::compile_command_term;
        let actions = ActionManager::compile(&env_cfg.actions, &model, &d)?;
        let sensors =
            SensorManager::compile(&env_cfg.sensors, &model, Some(terrain.clone()), dt, &d)?;
        let extras = BTreeMap::new();
        let mut commands = CommandManager::new();
        for entry in &env_cfg.commands.terms {
            let cmd_ctx = CompileContext {
                model: &model,
                device: &d,
                active_entity_name: "robot",
                actions: &actions,
                sensors: &sensors,
                terrain: Some(&terrain),
                commands: &commands,
                dt,
                extras: &extras,
            };
            let compiled = compile_command_term(&cmd_ctx, &entry.func, &entry.params)?;
            commands.insert(entry.name.clone(), compiled);
        }
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: Some(&terrain),
            commands: &commands,
            dt,
            extras: &extras,
        };
        let mut compiled_rewards = Vec::with_capacity(env_cfg.rewards.terms.len());
        for entry in &env_cfg.rewards.terms {
            let (func, scale_by_dt, _) = compile_reward_term(&ctx, &entry.func, &entry.params)?;
            compiled_rewards.push(CompiledRewardTerm {
                name: entry.name.clone(),
                weight: entry.weight,
                scale_by_dt,
                func,
            });
        }
        let rewards = RewardManager::new(compiled_rewards)?;

        // Build 3 worlds, all commanded forward vx=0.65, vy=0, wz=0 for 2.0 s (100 steps):
        // w0: Clean forward climbing up Step 1 -> Step 2 (x=+1.30, y=0, yaw=0, vx=+0.65, vz=+0.40)
        // w1: 90-deg sideways escape along flat step (x=0, y=+1.20, yaw=+pi/2, body_vx=+0.65, vz=0)
        // w2: Stalled in front of Step 1 riser (x=-0.10, y=0, yaw=0, vx=0.0, vz=0)
        let make_pose = |x: f32, y: f32, z: f32, yaw_rad: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nq];
            row[0] = x;
            row[1] = y;
            row[2] = z;
            row[3] = (0.5 * yaw_rad).cos();
            row[6] = (0.5 * yaw_rad).sin();
            for (j, &off) in model.offset.iter().enumerate() {
                row[7 + j] = off as f32;
            }
            row
        };
        let make_vel = |vx: f32, vy: f32, vz: f32| -> Vec<f32> {
            let mut row = vec![0.0_f32; nv];
            row[0] = vx;
            row[1] = vy;
            row[2] = vz;
            row
        };
        let root_z_nom = model.init_root_z.unwrap_or(0.755) as f32;

        // Initialize commands on 3 worlds and step reference 100 steps (2.0 s).
        {
            let (_, vel_cmd) = commands
                .first_of_type_mut::<UniformVelocityCommand>()
                .ok_or_else(|| Error::Invalid("missing vel cmd".into()))?;
            vel_cmd.set_commands(Tensor::from_data(
                TensorData::new(
                    vec![0.65_f32, 0.0, 0.0, 0.65, 0.0, 0.0, 0.65, 0.0, 0.0],
                    [3, 3],
                ),
                &d,
            ))?;
            let mut q0 = Vec::with_capacity(3 * nq);
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            q0.extend(make_pose(-0.5, 0.0, root_z_nom, 0.0));
            vel_cmd.sync_reference(&Tensor::from_data(TensorData::new(q0, [3, nq]), &d), None)?;
            let done_none: Tensor<1, Bool> =
                Tensor::from_data(TensorData::new(vec![false; 3], [3]), &d);
            let empty_peers = BTreeMap::new();
            for step in 1..=100 {
                let t = (step as f32) * (dt as f32);
                let mut qs = Vec::with_capacity(3 * nq);
                qs.extend(make_pose(-0.5 + 0.65 * t, 0.0, root_z_nom + 0.54, 0.0));
                qs.extend(make_pose(
                    -0.5,
                    0.65 * t,
                    root_z_nom,
                    std::f32::consts::FRAC_PI_2,
                ));
                qs.extend(make_pose(-0.10, 0.0, root_z_nom, 0.0));
                vel_cmd.step_with_state(
                    &done_none,
                    Mode::Eval,
                    1.0,
                    Key::seed(step as u64),
                    &d,
                    &empty_peers,
                    &Tensor::from_data(TensorData::new(qs, [3, nq]), &d),
                    dt,
                )?;
            }
        }
        // Set gait phase on 3 worlds (mid-swing u=0.50 -> phi=0.775).
        {
            let (_, gait) = commands
                .first_of_type_mut::<GaitPhaseCommand>()
                .ok_or_else(|| Error::Invalid("missing gait cmd".into()))?;
            let snap: CommandSnapshot = Box::new(
                Tensor::<1>::from_data(TensorData::new(vec![0.775_f32; 3], [3]), &d).inner(),
            );
            let new_gait = gait.clone_with_snapshot(&snap)?;
            commands.insert("gait_phase", new_gait);
        }

        let t101 = 101.0 * (dt as f32);
        let mut q_next = Vec::with_capacity(3 * nq);
        q_next.extend(make_pose(-0.5 + 0.65 * t101, 0.0, root_z_nom + 0.54, 0.0)); // w0: climbed to Step 3!
        q_next.extend(make_pose(
            -0.5,
            0.65 * t101,
            root_z_nom,
            std::f32::consts::FRAC_PI_2,
        )); // w1: turned 90 deg sideways!
        q_next.extend(make_pose(-0.10, 0.0, root_z_nom, 0.0)); // w2: stalled in front of Step 1!

        let mut q_prev = q_next.clone();
        q_prev[0] -= (0.65 * dt) as f32;
        q_prev[nq + 1] -= (0.65 * dt) as f32;

        let mut v_next = Vec::with_capacity(3 * nv);
        v_next.extend(make_vel(0.65, 0.0, 0.40)); // w0: world +X climbing at 0.65 m/s, vz=+0.40 m/s
        v_next.extend(make_vel(0.0, 0.65, 0.0)); // w1: body +X = world +Y (0.65 m/s sideways), vz=0
        v_next.extend(make_vel(0.0, 0.0, 0.0)); // w2: stalled

        let q_prev_t = Tensor::from_data(TensorData::new(q_prev, [3, nq]), &d);
        let q_leaf = Tensor::from_data(TensorData::new(q_next, [3, nq]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let v_leaf = Tensor::from_data(TensorData::new(v_next, [3, nv]), &d)
            .inner()
            .autodiff()
            .require_grad();
        let act_zero = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([3, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let make_state = |qpos: Tensor<2>, qvel: Tensor<2>| EnvState {
            qpos,
            qvel: qvel.clone(),
            warm: qvel,
            previous: act_zero.clone(),
            prev_previous: act_zero.clone(),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, nj], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::zeros([3], &d),
        };
        let prev_state = make_state(q_prev_t, Tensor::zeros([3, nv], &d));
        let next_state = make_state(q_leaf.clone(), v_leaf.clone());
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            dt,
            101,
            &prev_state,
            &next_state,
            &act_zero,
            &ctrl_zero,
            &actions,
            &commands,
            None,
            Some(&terrain),
            Key::seed(31),
            &[],
            None,
            None,
            &kin,
        );
        let out = rewards.compute(&view, None, true)?;
        let totals = out
            .total
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let grads = out.total.sum().backward();
        let g_q = q_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing full audit q grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_v = v_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing full audit v grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        assert!(
            totals.iter().all(|v| v.is_finite())
                && g_q.iter().all(|v| v.is_finite())
                && g_v.iter().all(|v| v.is_finite()),
            "all 28 reward terms and gradients must be finite"
        );

        println!(
            "\n=== Surprise-Stairs-Perceptive-v0 Full Reward Audit ({} terms) ===",
            out.breakdown.len()
        );
        println!(
            "{:<26} {:>11} {:>11} {:>11}",
            "term", "w0:climb", "w1:side90", "w2:stall"
        );
        for (name, t) in &out.breakdown {
            let v = t.clone().try_into_data()?.try_into_vec_as::<f32>()?;
            assert!(
                v.iter().all(|x| x.is_finite()),
                "non-finite term `{name}`: {v:?}"
            );
            println!(
                "{:<26} {:>+11.5} {:>+11.5} {:>+11.5}",
                name, v[0], v[1], v[2]
            );
        }
        println!(
            "{:<26} {:>+11.5} {:>+11.5} {:>+11.5}",
            "TOTAL (per step * dt)", totals[0], totals[1], totals[2]
        );
        println!(
            "BPTT grads w1 (sideways): dR/dx={:+.5} dR/dy={:+.5} dR/dqz={:+.5}",
            g_q[nq],
            g_q[nq + 1],
            g_q[nq + 6]
        );
        println!(
            "BPTT grads w2 (stalled):  dR/dx={:+.5} dR/dvx={:+.5}",
            g_q[2 * nq],
            g_v[2 * nv]
        );

        // 1. Clean climbing MUST beat BOTH 90-deg sideways escape AND stalling by a decisive margin!
        assert!(
            totals[0] > totals[1] + 0.05,
            "clean climbing ({}) must strongly beat 90-deg sideways escape ({})",
            totals[0],
            totals[1]
        );
        assert!(
            totals[0] > totals[2] + 0.05,
            "clean climbing ({}) must strongly beat stalling ({})",
            totals[0],
            totals[2]
        );
        // 2. Sideways escape must receive strong corrective BPTT gradients: +X (advance), -Y (recenter), -qz (face forward).
        assert!(
            g_q[nq] > 1e-3 && g_q[nq + 1] < -1e-2 && g_q[nq + 6] < -1e-3,
            "sideways escape BPTT gradients must steer +x, -y, -qz"
        );
        // 3. Stalled robot in front of 18cm riser must receive positive +X and +vx push (NO backward repulsive wall!).
        assert!(
            g_q[2 * nq] > 1e-3 && g_v[2 * nv] > 1e-3,
            "stalled robot at riser must be pushed forward (+x={}, +vx={}), never repelled backward!",
            g_q[2 * nq],
            g_v[2 * nv]
        );
        Ok(())
    }
}
