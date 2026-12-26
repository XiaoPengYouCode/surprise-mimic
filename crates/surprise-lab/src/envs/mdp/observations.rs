//! Built-in framework-general differentiable observation terms (`"lab::*"`).
//!
//! Each term registers an [`crate::managers::term_registry::ObsFactory`] with [`crate::managers::term_registry`]
//! and exposes a typed config builder returning [`crate::envs::manager_based_rl_env_cfg::ObsTermCfg`].

use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{JointMask, ObsTermCfg};
use crate::envs::mdp::commands::{GaitPhaseCommand, JumpCommand, UniformVelocityCommand};
use crate::envs::mdp::{relative_root_z, validate_opt_sensor_name};
use crate::error::{Error, Result};
use crate::managers::observation_manager::JointSelection;
use crate::managers::term_registry::{ObsFactory, parse_params, register_obs_term};
use crate::sensors::sensor_manager::HeightScanGrid;
use crate::utils::geometry::{cat, conjugate, gravity, part, rotate, unit_root, yaw};
use burn::tensor::{Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Registry function ID for body-frame root angular velocity observation.
pub const FUNC_BASE_ANG_VEL: &str = "lab::base_ang_vel";
/// Registry function ID for body-heading-frame root linear velocity observation.
pub const FUNC_BASE_LIN_VEL: &str = "lab::base_lin_vel";
/// Registry function ID for projected gravity vector observation.
pub const FUNC_PROJECTED_GRAVITY: &str = "lab::projected_gravity";
/// Registry function ID for active 2D velocity command `[vx, vy, wz]` observation.
pub const FUNC_VELOCITY_COMMAND: &str = "lab::velocity_command";
/// Registry function ID for active 4-dim jump command observation.
pub const FUNC_JUMP_COMMAND: &str = "lab::jump_command";
/// Registry function ID for 2-dim gait clock `[sin(2*pi*phi)*m, cos(2*pi*phi)*m]` observation.
pub const FUNC_GAIT_PHASE: &str = "lab::gait_phase";
/// Registry function ID for relative joint positions (`q - q_default + bias`).
pub const FUNC_JOINT_POS_REL: &str = "lab::joint_pos_rel";
/// Registry function ID for continuous 360-degree `[sin(q), cos(q)]` joint encoding.
pub const FUNC_JOINT_POS_SIN_COS: &str = "lab::joint_pos_sin_cos";
/// Registry function ID for scaled joint velocities.
pub const FUNC_JOINT_VEL: &str = "lab::joint_vel";
/// Registry function ID for previous policy action vector.
pub const FUNC_LAST_ACTION: &str = "lab::last_action";
/// Registry function ID for root height above local terrain surface (1 dim).
pub const FUNC_ROOT_HEIGHT: &str = "lab::root_height";
/// Registry function ID for privileged domain-randomization context `[friction, com, bias]`.
pub const FUNC_DOMAIN_CONTEXT: &str = "lab::domain_context";
/// Registry function ID for body-heading-aligned terrain height scan grid.
pub const FUNC_HEIGHT_SCAN: &str = "lab::height_scan";
/// Registry function ID for scaled normal contact force magnitudes.
pub const FUNC_CONTACT_FORCES: &str = "lab::contact_forces";
/// Registry function ID for binary contact indicator mask `{0, 1}`.
pub const FUNC_CONTACT_MASK: &str = "lab::contact_mask";
/// Registry function ID for continuous foot air time (seconds).
pub const FUNC_FEET_AIR_TIME: &str = "lab::feet_air_time";
/// Registry function ID for scaled virtual IMU body-frame linear acceleration.
pub const FUNC_IMU_LIN_ACC: &str = "lab::imu_lin_acc";
/// Registry function ID for scaled virtual IMU body-frame angular velocity.
pub const FUNC_IMU_ANG_VEL: &str = "lab::imu_ang_vel";
/// Registry function ID for virtual IMU projected gravity vector.
pub const FUNC_IMU_PROJECTED_GRAVITY: &str = "lab::imu_projected_gravity";
/// Registry function ID for sensor-backed terrain height scan readout.
pub const FUNC_SENSOR_HEIGHT_SCAN: &str = "lab::sensor_height_scan";
pub const FUNC_RAY_CASTER_DISTANCES: &str = "lab::ray_caster_distances";
pub const FUNC_RAY_CASTER_HEIGHT_SCAN: &str = "lab::ray_caster_height_scan";
pub const FUNC_RAY_CASTER_CAMERA_DEPTH: &str = "lab::ray_caster_camera_depth";

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

/// Parameters for scaled vector observations (`"lab::base_ang_vel"`, `"lab::base_lin_vel"`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleParams {
    #[serde(default = "default_one")]
    pub scale: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GaitPhaseObsParams {
    #[serde(default)]
    pub command_name: Option<String>,
    #[serde(default)]
    pub velocity_command_name: Option<String>,
}

/// Parameters for observations referencing a named command term.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRefParams {
    #[serde(default)]
    pub command_name: Option<String>,
}

/// Parameters for joint-masked position observations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointMaskParams {
    #[serde(default)]
    pub mask: JointMask,
}

/// Parameters for scaled, joint-masked velocity observations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointVelParams {
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default)]
    pub mask: JointMask,
}

/// Parameters for `"lab::height_scan"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightScanParams {
    #[serde(alias = "size")]
    pub size_xy: [f32; 2],
    pub resolution: f32,
    #[serde(default)]
    pub offset: f32,
    #[serde(default = "default_true")]
    pub yaw_only: bool,
}

/// Parameters for unscaled sensor observations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorRefParams {
    #[serde(default)]
    pub sensor: Option<String>,
}

/// Parameters for scaled sensor observations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaledSensorParams {
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default)]
    pub sensor: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RayCasterDistancesParams {
    #[serde(default)]
    pub sensor: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RayCasterHeightScanParams {
    #[serde(default)]
    pub sensor: Option<String>,
    #[serde(default)]
    pub offset: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RayCasterCameraDepthParams {
    #[serde(default)]
    pub sensor: Option<String>,
    #[serde(default)]
    pub use_distance_to_camera: bool,
}

// ---------------------------------------------------------------------------
// Standalone differentiable evaluation functions
// ---------------------------------------------------------------------------

/// Projected gravity unit vector in the robot root frame `[N, 3]`.
pub fn eval_projected_gravity(view: &EnvView<'_>) -> Result<Tensor<2>> {
    Ok(gravity(&unit_root(&view.next.qpos)))
}

/// Root angular velocity in body frame scaled by `scale` (`[N, 3]`).
pub fn eval_base_ang_vel(view: &EnvView<'_>, scale: f32) -> Result<Tensor<2>> {
    Ok(part(&view.next.qvel, 3, 3) * f64::from(scale))
}

/// Root linear velocity rotated into body heading frame scaled by `scale` (`[N, 3]`).
pub fn eval_base_lin_vel(view: &EnvView<'_>, scale: f32) -> Result<Tensor<2>> {
    let q_root = unit_root(&view.next.qpos);
    Ok(rotate(&conjugate(&yaw(&q_root)), &part(&view.next.qvel, 0, 3)) * f64::from(scale))
}

/// Previous normalized policy action `[N, action_dim]`.
pub fn eval_last_action(view: &EnvView<'_>) -> Result<Tensor<2>> {
    Ok(view.next.previous.clone())
}

/// Root height relative to local terrain surface `[N, 1]`.
pub fn eval_root_height(view: &EnvView<'_>) -> Result<Tensor<2>> {
    Ok(relative_root_z(view).unsqueeze_dim::<2>(1))
}

/// Privileged domain-randomization context `[friction_norm(1), com*20(3), bias*100(nj)]`.
pub fn eval_domain_context(view: &EnvView<'_>) -> Result<Tensor<2>> {
    let friction_norm = (view.next.friction.clone().unsqueeze_dim::<2>(1) - 0.75) * 2.0;
    let com_scaled = view.next.com.clone() * 20.0;
    let bias_scaled = view.next.bias.clone() * 100.0;
    Ok(cat(vec![friction_norm, com_scaled, bias_scaled]))
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

/// Builds an [`ObsTermCfg`] for `"lab::projected_gravity"`.
#[must_use]
pub fn projected_gravity(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_PROJECTED_GRAVITY, serde_json::json!({}))
}

/// Builds an [`ObsTermCfg`] for `"lab::base_ang_vel"`.
#[must_use]
pub fn base_ang_vel(name: impl Into<String>, scale: f32) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_BASE_ANG_VEL,
        serde_json::json!({ "scale": scale }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::base_lin_vel"`.
#[must_use]
pub fn base_lin_vel(name: impl Into<String>, scale: f32) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_BASE_LIN_VEL,
        serde_json::json!({ "scale": scale }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::velocity_command"`.
#[must_use]
pub fn velocity_command(name: impl Into<String>, command_name: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_VELOCITY_COMMAND,
        serde_json::json!({ "command_name": command_name }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::jump_command"`.
#[must_use]
pub fn jump_command(name: impl Into<String>, command_name: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_JUMP_COMMAND,
        serde_json::json!({ "command_name": command_name }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::joint_pos_rel"`.
#[must_use]
pub fn joint_pos_rel(name: impl Into<String>, mask: JointMask) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_JOINT_POS_REL,
        serde_json::json!({ "mask": mask }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::joint_pos_sin_cos"`.
#[must_use]
pub fn joint_pos_sin_cos(name: impl Into<String>, mask: JointMask) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_JOINT_POS_SIN_COS,
        serde_json::json!({ "mask": mask }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::joint_vel"`.
#[must_use]
pub fn joint_vel(name: impl Into<String>, scale: f32, mask: JointMask) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_JOINT_VEL,
        serde_json::json!({ "scale": scale, "mask": mask }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::last_action"`.
#[must_use]
pub fn last_action(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_LAST_ACTION, serde_json::json!({}))
}

/// Builds an [`ObsTermCfg`] for `"lab::root_height"`.
#[must_use]
pub fn root_height(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_ROOT_HEIGHT, serde_json::json!({}))
}

/// Builds an [`ObsTermCfg`] for `"lab::domain_context"`.
#[must_use]
pub fn domain_context(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_DOMAIN_CONTEXT, serde_json::json!({}))
}

/// Builds an [`ObsTermCfg`] for `"lab::height_scan"`.
#[must_use]
pub fn height_scan(
    name: impl Into<String>,
    size_xy: [f32; 2],
    resolution: f32,
    offset: f32,
    yaw_only: bool,
) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_HEIGHT_SCAN,
        serde_json::json!({
            "size_xy": size_xy,
            "resolution": resolution,
            "offset": offset,
            "yaw_only": yaw_only,
        }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::contact_forces"`.
#[must_use]
pub fn contact_forces(name: impl Into<String>, scale: f32, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_CONTACT_FORCES,
        serde_json::json!({ "scale": scale, "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::contact_mask"`.
#[must_use]
pub fn contact_mask(name: impl Into<String>, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_CONTACT_MASK,
        serde_json::json!({ "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::feet_air_time"`.
#[must_use]
pub fn feet_air_time(name: impl Into<String>, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_FEET_AIR_TIME,
        serde_json::json!({ "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::imu_lin_acc"`.
#[must_use]
pub fn imu_lin_acc(name: impl Into<String>, scale: f32, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_IMU_LIN_ACC,
        serde_json::json!({ "scale": scale, "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::imu_ang_vel"`.
#[must_use]
pub fn imu_ang_vel(name: impl Into<String>, scale: f32, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_IMU_ANG_VEL,
        serde_json::json!({ "scale": scale, "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::imu_projected_gravity"`.
#[must_use]
pub fn imu_projected_gravity(name: impl Into<String>, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_IMU_PROJECTED_GRAVITY,
        serde_json::json!({ "sensor": sensor }),
    )
}

/// Builds an [`ObsTermCfg`] for `"lab::sensor_height_scan"`.
#[must_use]
pub fn sensor_height_scan(name: impl Into<String>, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_SENSOR_HEIGHT_SCAN,
        serde_json::json!({ "sensor": sensor }),
    )
}

#[must_use]
pub fn gait_phase(
    name: impl Into<String>,
    command_name: Option<String>,
    velocity_command_name: Option<String>,
) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_GAIT_PHASE,
        serde_json::json!({
            "command_name": command_name,
            "velocity_command_name": velocity_command_name,
        }),
    )
}

#[must_use]
pub fn ray_caster_distances(name: impl Into<String>, sensor: Option<String>) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_RAY_CASTER_DISTANCES,
        serde_json::json!({ "sensor": sensor }),
    )
}

#[must_use]
pub fn ray_caster_height_scan(
    name: impl Into<String>,
    offset: f32,
    sensor: Option<String>,
) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_RAY_CASTER_HEIGHT_SCAN,
        serde_json::json!({ "sensor": sensor, "offset": offset }),
    )
}

#[must_use]
pub fn ray_caster_camera_depth(
    name: impl Into<String>,
    use_distance_to_camera: bool,
    sensor: Option<String>,
) -> ObsTermCfg {
    ObsTermCfg::new(
        name,
        FUNC_RAY_CASTER_CAMERA_DEPTH,
        serde_json::json!({
            "sensor": sensor,
            "use_distance_to_camera": use_distance_to_camera,
        }),
    )
}

// ---------------------------------------------------------------------------
// Validation & registration
// ---------------------------------------------------------------------------

fn validate_finite_scale(scale: f32, func: &str) -> Result<()> {
    if !scale.is_finite() {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.scale",
            reason: format!("inner scale must be finite for `{func}` (got {scale})"),
        });
    }
    Ok(())
}

fn validate_mask(mask: &JointMask) -> Result<()> {
    if let JointMask::Entity(entity) = mask {
        entity.validate()?;
    }
    Ok(())
}

fn validate_command_ref(params: &CommandRefParams, func: &str) -> Result<()> {
    if let Some(name) = &params.command_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.command_name",
            reason: format!("command_name must be non-empty when specified for `{func}`"),
        });
    }
    Ok(())
}

pub(crate) fn register_terms() {
    register_obs_term(
        FUNC_PROJECTED_GRAVITY,
        ObsFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_PROJECTED_GRAVITY, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| Ok((Arc::new(eval_projected_gravity), 3))),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_BASE_ANG_VEL,
        ObsFactory {
            validate: |raw| {
                let p: ScaleParams = parse_params(FUNC_BASE_ANG_VEL, raw)?;
                validate_finite_scale(p.scale, FUNC_BASE_ANG_VEL)
            },
            compile: Arc::new(|_ctx, raw| {
                let p: ScaleParams = parse_params(FUNC_BASE_ANG_VEL, raw)?;
                let scale = p.scale;
                Ok((Arc::new(move |view| eval_base_ang_vel(view, scale)), 3))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_BASE_LIN_VEL,
        ObsFactory {
            validate: |raw| {
                let p: ScaleParams = parse_params(FUNC_BASE_LIN_VEL, raw)?;
                validate_finite_scale(p.scale, FUNC_BASE_LIN_VEL)
            },
            compile: Arc::new(|_ctx, raw| {
                let p: ScaleParams = parse_params(FUNC_BASE_LIN_VEL, raw)?;
                let scale = p.scale;
                Ok((Arc::new(move |view| eval_base_lin_vel(view, scale)), 3))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_VELOCITY_COMMAND,
        ObsFactory {
            validate: |raw| {
                let p: CommandRefParams = parse_params(FUNC_VELOCITY_COMMAND, raw)?;
                validate_command_ref(&p, FUNC_VELOCITY_COMMAND)
            },
            compile: Arc::new(|ctx, raw| {
                let p: CommandRefParams = parse_params(FUNC_VELOCITY_COMMAND, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| match &cmd_name {
                        Some(name) => Ok(view
                            .command::<UniformVelocityCommand>(name)?
                            .commands()
                            .clone()),
                        None => Ok(view.first_command::<UniformVelocityCommand>().map_or_else(
                            || Tensor::zeros([view.num_envs(), 3], view.device),
                            |c| c.commands().clone(),
                        )),
                    }),
                    3,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_JUMP_COMMAND,
        ObsFactory {
            validate: |raw| {
                let p: CommandRefParams = parse_params(FUNC_JUMP_COMMAND, raw)?;
                validate_command_ref(&p, FUNC_JUMP_COMMAND)
            },
            compile: Arc::new(|ctx, raw| {
                let p: CommandRefParams = parse_params(FUNC_JUMP_COMMAND, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<JumpCommand>(name)?;
                } else if ctx.commands.first_of_type::<JumpCommand>().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms",
                        reason: "observation `lab::jump_command` requires a JumpCommand term"
                            .into(),
                    });
                }
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| match &cmd_name {
                        Some(name) => Ok(view.command::<JumpCommand>(name)?.obs_features()),
                        None => view
                            .first_command::<JumpCommand>()
                            .map(JumpCommand::obs_features)
                            .ok_or_else(|| Error::InvalidConfig {
                                field: "commands",
                                reason: "missing JumpCommand for `lab::jump_command`".into(),
                            }),
                    }),
                    4,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_JOINT_POS_REL,
        ObsFactory {
            validate: |raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_REL, raw)?;
                validate_mask(&p.mask)
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_REL, raw)?;
                let sel = JointSelection::compile_for_entity(
                    &p.mask,
                    ctx.model,
                    ctx.active_entity_name,
                    ctx.device,
                )?;
                let nj = ctx.model.joints();
                let dim = sel.len();
                let offset = Tensor::from_data(
                    TensorData::new(
                        ctx.model.offset.iter().map(|&v| v as f32).collect(),
                        [1, nj],
                    ),
                    ctx.device,
                );
                Ok((
                    Arc::new(move |view| {
                        let q_rel =
                            part(&view.next.qpos, 7, nj) + view.next.bias.clone() - offset.clone();
                        sel.apply(&q_rel).ok_or_else(|| Error::InvalidConfig {
                            field: "observations.groups.terms",
                            reason: "lab::joint_pos_rel selected zero joints".into(),
                        })
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_JOINT_POS_SIN_COS,
        ObsFactory {
            validate: |raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_SIN_COS, raw)?;
                validate_mask(&p.mask)
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointMaskParams = parse_params(FUNC_JOINT_POS_SIN_COS, raw)?;
                let sel = JointSelection::compile_for_entity(
                    &p.mask,
                    ctx.model,
                    ctx.active_entity_name,
                    ctx.device,
                )?;
                let nj = ctx.model.joints();
                let dim = sel.len() * 2;
                Ok((
                    Arc::new(move |view| {
                        let q_meas = part(&view.next.qpos, 7, nj) + view.next.bias.clone();
                        let selected = sel.apply(&q_meas).ok_or_else(|| Error::InvalidConfig {
                            field: "observations.groups.terms",
                            reason: "lab::joint_pos_sin_cos selected zero joints".into(),
                        })?;
                        Ok(cat(vec![selected.clone().sin(), selected.cos()]))
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_JOINT_VEL,
        ObsFactory {
            validate: |raw| {
                let p: JointVelParams = parse_params(FUNC_JOINT_VEL, raw)?;
                validate_finite_scale(p.scale, FUNC_JOINT_VEL)?;
                validate_mask(&p.mask)
            },
            compile: Arc::new(|ctx, raw| {
                let p: JointVelParams = parse_params(FUNC_JOINT_VEL, raw)?;
                let sel = JointSelection::compile_for_entity(
                    &p.mask,
                    ctx.model,
                    ctx.active_entity_name,
                    ctx.device,
                )?;
                let nj = ctx.model.joints();
                let dim = sel.len();
                let scale = f64::from(p.scale);
                Ok((
                    Arc::new(move |view| {
                        let qv = part(&view.next.qvel, 6, nj);
                        let selected = sel.apply(&qv).ok_or_else(|| Error::InvalidConfig {
                            field: "observations.groups.terms",
                            reason: "lab::joint_vel selected zero joints".into(),
                        })?;
                        Ok(selected * scale)
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_LAST_ACTION,
        ObsFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_LAST_ACTION, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let dim = ctx.actions.action_dim();
                Ok((Arc::new(eval_last_action), dim))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_ROOT_HEIGHT,
        ObsFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_ROOT_HEIGHT, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| Ok((Arc::new(eval_root_height), 1))),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_DOMAIN_CONTEXT,
        ObsFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_DOMAIN_CONTEXT, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                let dim = 4 + ctx.model.joints();
                Ok((Arc::new(eval_domain_context), dim))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_HEIGHT_SCAN,
        ObsFactory {
            validate: |raw| {
                let p: HeightScanParams = parse_params(FUNC_HEIGHT_SCAN, raw)?;
                if !p.size_xy[0].is_finite()
                    || !p.size_xy[1].is_finite()
                    || p.size_xy[0] <= 0.0
                    || p.size_xy[1] <= 0.0
                    || !p.resolution.is_finite()
                    || p.resolution <= 0.0
                    || !p.offset.is_finite()
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.height_scan",
                        reason: format!(
                            "invalid HeightScan params: size_xy={:?} resolution={} offset={}",
                            p.size_xy, p.resolution, p.offset
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: HeightScanParams = parse_params(FUNC_HEIGHT_SCAN, raw)?;
                let grid = HeightScanGrid::compile(p.size_xy, p.resolution, p.offset, ctx.device);
                let dim = grid.dim();
                Ok((
                    Arc::new(move |view| Ok(grid.eval(&view.next.qpos, view.terrain))),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_CONTACT_FORCES,
        ObsFactory {
            validate: |raw| {
                let p: ScaledSensorParams = parse_params(FUNC_CONTACT_FORCES, raw)?;
                validate_finite_scale(p.scale, FUNC_CONTACT_FORCES)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_CONTACT_FORCES,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: ScaledSensorParams = parse_params(FUNC_CONTACT_FORCES, raw)?;
                if !ctx.sensors.has_contact(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "contact sensor",
                        name: p.sensor.unwrap_or_else(|| "contact_feet".into()),
                    });
                }
                let dim = ctx.sensors.contact_dim(p.sensor.as_deref());
                let scale = f64::from(p.scale);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let c = view.sensor_contact(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "contact_feet".into()),
                                consumer: FUNC_CONTACT_FORCES,
                            }
                        })?;
                        Ok(c.forces.clone() * scale)
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_CONTACT_MASK,
        ObsFactory {
            validate: |raw| {
                let p: SensorRefParams = parse_params(FUNC_CONTACT_MASK, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_CONTACT_MASK,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: SensorRefParams = parse_params(FUNC_CONTACT_MASK, raw)?;
                if !ctx.sensors.has_contact(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "contact sensor",
                        name: p.sensor.unwrap_or_else(|| "contact_feet".into()),
                    });
                }
                let dim = ctx.sensors.contact_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let c = view.sensor_contact(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "contact_feet".into()),
                                consumer: FUNC_CONTACT_MASK,
                            }
                        })?;
                        Ok(c.in_contact.clone())
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_FEET_AIR_TIME,
        ObsFactory {
            validate: |raw| {
                let p: SensorRefParams = parse_params(FUNC_FEET_AIR_TIME, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_FEET_AIR_TIME,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: SensorRefParams = parse_params(FUNC_FEET_AIR_TIME, raw)?;
                if !ctx.sensors.has_contact(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "contact sensor",
                        name: p.sensor.unwrap_or_else(|| "contact_feet".into()),
                    });
                }
                if !ctx.sensors.has_contact_air_time(p.sensor.as_deref()) {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.sensor",
                        reason: format!(
                            "observation `{FUNC_FEET_AIR_TIME}` requires contact sensor `{}` with track_air_time = true",
                            p.sensor.as_deref().unwrap_or("contact_feet")
                        ),
                    });
                }
                let dim = ctx.sensors.contact_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let c = view.sensor_contact(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "contact_feet".into()),
                                consumer: FUNC_FEET_AIR_TIME,
                            }
                        })?;
                        Ok(c.air_time.clone())
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_IMU_LIN_ACC,
        ObsFactory {
            validate: |raw| {
                let p: ScaledSensorParams = parse_params(FUNC_IMU_LIN_ACC, raw)?;
                validate_finite_scale(p.scale, FUNC_IMU_LIN_ACC)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_IMU_LIN_ACC,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: ScaledSensorParams = parse_params(FUNC_IMU_LIN_ACC, raw)?;
                if !ctx.sensors.has_imu(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "imu sensor",
                        name: p.sensor.unwrap_or_else(|| "imu".into()),
                    });
                }
                let scale = f64::from(p.scale);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let imu = view.sensor_imu(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "imu".into()),
                                consumer: FUNC_IMU_LIN_ACC,
                            }
                        })?;
                        Ok(imu.lin_acc.clone() * scale)
                    }),
                    3,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_IMU_ANG_VEL,
        ObsFactory {
            validate: |raw| {
                let p: ScaledSensorParams = parse_params(FUNC_IMU_ANG_VEL, raw)?;
                validate_finite_scale(p.scale, FUNC_IMU_ANG_VEL)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_IMU_ANG_VEL,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: ScaledSensorParams = parse_params(FUNC_IMU_ANG_VEL, raw)?;
                if !ctx.sensors.has_imu(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "imu sensor",
                        name: p.sensor.unwrap_or_else(|| "imu".into()),
                    });
                }
                let scale = f64::from(p.scale);
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let imu = view.sensor_imu(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "imu".into()),
                                consumer: FUNC_IMU_ANG_VEL,
                            }
                        })?;
                        Ok(imu.ang_vel.clone() * scale)
                    }),
                    3,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_IMU_PROJECTED_GRAVITY,
        ObsFactory {
            validate: |raw| {
                let p: SensorRefParams = parse_params(FUNC_IMU_PROJECTED_GRAVITY, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_IMU_PROJECTED_GRAVITY,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: SensorRefParams = parse_params(FUNC_IMU_PROJECTED_GRAVITY, raw)?;
                if !ctx.sensors.has_imu(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "imu sensor",
                        name: p.sensor.unwrap_or_else(|| "imu".into()),
                    });
                }
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let imu = view.sensor_imu(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "imu".into()),
                                consumer: FUNC_IMU_PROJECTED_GRAVITY,
                            }
                        })?;
                        Ok(imu.projected_gravity.clone())
                    }),
                    3,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_SENSOR_HEIGHT_SCAN,
        ObsFactory {
            validate: |raw| {
                let p: SensorRefParams = parse_params(FUNC_SENSOR_HEIGHT_SCAN, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_SENSOR_HEIGHT_SCAN,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: SensorRefParams = parse_params(FUNC_SENSOR_HEIGHT_SCAN, raw)?;
                if !ctx.sensors.has_height_scan(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "height_scan sensor",
                        name: p.sensor.unwrap_or_else(|| "height_scan".into()),
                    });
                }
                let dim = ctx.sensors.height_scan_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let hs = view.sensor_height_scan(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "height_scan".into()),
                                consumer: FUNC_SENSOR_HEIGHT_SCAN,
                            }
                        })?;
                        Ok(hs.clone())
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_RAY_CASTER_DISTANCES,
        ObsFactory {
            validate: |raw| {
                let p: RayCasterDistancesParams = parse_params(FUNC_RAY_CASTER_DISTANCES, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_RAY_CASTER_DISTANCES,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: RayCasterDistancesParams = parse_params(FUNC_RAY_CASTER_DISTANCES, raw)?;
                if !ctx.sensors.has_ray_caster(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "ray_caster sensor",
                        name: p.sensor.unwrap_or_else(|| "ray_caster".into()),
                    });
                }
                let dim = ctx.sensors.ray_caster_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                Ok((
                    Arc::new(move |view| {
                        let rc = view.sensor_ray_caster(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "ray_caster".into()),
                                consumer: FUNC_RAY_CASTER_DISTANCES,
                            }
                        })?;
                        Ok(rc.distances.clone())
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_RAY_CASTER_HEIGHT_SCAN,
        ObsFactory {
            validate: |raw| {
                let p: RayCasterHeightScanParams = parse_params(FUNC_RAY_CASTER_HEIGHT_SCAN, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_RAY_CASTER_HEIGHT_SCAN,
                )?;
                if !p.offset.is_finite() {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.offset",
                        reason: format!("offset must be finite, got {}", p.offset),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: RayCasterHeightScanParams = parse_params(FUNC_RAY_CASTER_HEIGHT_SCAN, raw)?;
                if !ctx.sensors.has_ray_caster(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "ray_caster sensor",
                        name: p.sensor.unwrap_or_else(|| "ray_caster".into()),
                    });
                }
                let dim = ctx.sensors.ray_caster_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                let offset = f64::from(p.offset);
                Ok((
                    Arc::new(move |view| {
                        let rc = view.sensor_ray_caster(sensor.as_deref()).ok_or_else(|| {
                            Error::MissingSensorReading {
                                sensor: sensor.clone().unwrap_or_else(|| "ray_caster".into()),
                                consumer: FUNC_RAY_CASTER_HEIGHT_SCAN,
                            }
                        })?;
                        let pos_z = part(&rc.pos_w, 2, 1).detach();
                        let root_z = part(&view.next.qpos, 2, 1);
                        let live_pos_z = pos_z + (root_z.clone() - root_z.detach());
                        let hits_z = part(&rc.ray_hits_w, 2, 1).squeeze_dim::<2>(2).detach();
                        Ok(live_pos_z - hits_z - offset)
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_GAIT_PHASE,
        ObsFactory {
            validate: |raw| {
                let p: GaitPhaseObsParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                if let Some(name) = &p.command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.gait_phase.command_name",
                        reason: "command_name must be non-empty when specified".into(),
                    });
                }
                if let Some(name) = &p.velocity_command_name
                    && name.trim().is_empty()
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.gait_phase.velocity_command_name",
                        reason: "velocity_command_name must be non-empty when specified".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let p: GaitPhaseObsParams = parse_params(FUNC_GAIT_PHASE, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<GaitPhaseCommand>(name)?;
                }
                if let Some(name) = &p.velocity_command_name {
                    let _ = ctx.commands.get::<UniformVelocityCommand>(name)?;
                }
                let cmd_name = p.command_name;
                let vel_name = p.velocity_command_name;
                Ok((
                    Arc::new(move |view| {
                        let gait = match cmd_name.as_deref() {
                            Some(name) => Some(view.command::<GaitPhaseCommand>(name)?),
                            None => view.first_command::<GaitPhaseCommand>(),
                        };
                        let Some(gait) = gait else {
                            return Ok(Tensor::zeros([view.num_envs(), 2], view.device));
                        };
                        let vel_cmd = match vel_name.as_deref() {
                            Some(name) => Some(view.command::<UniformVelocityCommand>(name)?),
                            None => view.first_command::<UniformVelocityCommand>(),
                        };
                        let moving = match vel_cmd {
                            Some(vc) => {
                                let cmd = vc.commands();
                                let lin_sq = part(cmd, 0, 2).square().sum_dim(1);
                                let ang_sq = part(cmd, 2, 1).square();
                                (lin_sq + ang_sq * 0.25).greater_elem(0.01).float()
                            }
                            None => Tensor::ones([view.num_envs(), 1], view.device),
                        };
                        let angle = gait
                            .phase()
                            .clone()
                            .unsqueeze_dim::<2>(1)
                            .mul_scalar(std::f64::consts::TAU);
                        let s = angle.clone().sin() * moving.clone();
                        let c = angle.cos() * moving;
                        Ok(cat(vec![s, c]))
                    }),
                    2,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term(
        FUNC_RAY_CASTER_CAMERA_DEPTH,
        ObsFactory {
            validate: |raw| {
                let p: RayCasterCameraDepthParams =
                    parse_params(FUNC_RAY_CASTER_CAMERA_DEPTH, raw)?;
                validate_opt_sensor_name(
                    "observations.groups.terms.sensor",
                    p.sensor.as_deref(),
                    FUNC_RAY_CASTER_CAMERA_DEPTH,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: RayCasterCameraDepthParams =
                    parse_params(FUNC_RAY_CASTER_CAMERA_DEPTH, raw)?;
                if !ctx.sensors.has_ray_caster_camera(p.sensor.as_deref()) {
                    return Err(Error::UnknownSensor {
                        kind: "ray_caster_camera sensor",
                        name: p.sensor.unwrap_or_else(|| "ray_caster_camera".into()),
                    });
                }
                if !ctx
                    .sensors
                    .ray_caster_camera_has_depth(p.sensor.as_deref(), p.use_distance_to_camera)
                {
                    let modality = if p.use_distance_to_camera {
                        "distance_to_camera"
                    } else {
                        "distance_to_image_plane or distance_to_camera"
                    };
                    return Err(Error::Invalid(format!(
                        "ray_caster_camera `{}` does not enable {modality} required by `{FUNC_RAY_CASTER_CAMERA_DEPTH}`",
                        p.sensor.as_deref().unwrap_or("ray_caster_camera")
                    )));
                }
                let dim = ctx.sensors.ray_caster_camera_dim(p.sensor.as_deref());
                let sensor = p.sensor;
                let use_dist_to_cam = p.use_distance_to_camera;
                Ok((
                    Arc::new(move |view| {
                        let cam = view
                            .sensor_ray_caster_camera(sensor.as_deref())
                            .ok_or_else(|| Error::MissingSensorReading {
                                sensor: sensor
                                    .clone()
                                    .unwrap_or_else(|| "ray_caster_camera".into()),
                                consumer: FUNC_RAY_CASTER_CAMERA_DEPTH,
                            })?;
                        let depth = if use_dist_to_cam {
                            cam.distance_to_camera.as_ref()
                        } else {
                            cam.depth()
                        }
                        .ok_or_else(|| Error::MissingSensorReading {
                            sensor: sensor.clone().unwrap_or_else(|| "ray_caster_camera".into()),
                            consumer: FUNC_RAY_CASTER_CAMERA_DEPTH,
                        })?;
                        let [n, h, w] = depth.dims();
                        Ok(depth.clone().reshape([n, h * w]))
                    }),
                    dim,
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
    use crate::envs::vec_env::Mode;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::action_manager::ActionManager;
    use crate::managers::command_manager::CommandManager;
    use crate::managers::term_registry::{CompileContext, compile_obs_term};
    use crate::sensors::{
        GridOrdering, GridPatternCfg, OffsetCfg, RayAlignment, RayCasterCfg, RayCasterData,
        RayCasterTarget, RayPatternCfg, SensorManager, SensorManagerCfg, SensorReadings,
    };
    use crate::utils::geometry::Kinematics;
    use burn::tensor::{Device, Tensor, TensorData};
    use std::collections::BTreeMap;
    use surprise_kernel::random::Key;

    #[test]
    fn ray_caster_height_scan_propagates_root_z_grad_and_detaches_hits() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let dt = 0.02_f64;
        let nj = model.joints();
        let nq = model.qpos();
        let nv = model.qvel();

        let sensor_cfg = SensorManagerCfg::default().ray_caster(
            "terrain_scan",
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::Yaw,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 0.2,
                    size: [0.4, 0.2],
                    direction: [0.0, 0.0, -1.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 5.0,
                drift_range: [0.0, 0.0],
                update_period: 0.0,
                exclude_self_body: true,
                compute_normals: false,
                target: RayCasterTarget::TerrainAndStatic,
            },
        );
        let sensors = SensorManager::compile(&sensor_cfg, &model, None, dt, &d)?;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let commands = CommandManager::new();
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
        let (obs_fn, dim, _) = compile_obs_term(
            &ctx,
            FUNC_RAY_CASTER_HEIGHT_SCAN,
            &serde_json::json!({"sensor": "terrain_scan", "offset": 0.75}),
        )?;
        assert_eq!(dim, 6);

        let mut row = vec![0.0_f32; nq];
        row[2] = 0.85;
        row[3] = 1.0;
        let q_base = Tensor::from_data(TensorData::new(row, [1, nq]), &d);
        let q_leaf = q_base.clone().inner().autodiff().require_grad();
        let v_zero = Tensor::zeros([1, nv], &d);
        let act_zero = Tensor::zeros([1, actions.action_dim()], &d);
        let ctrl_zero = Tensor::zeros([1, actions.num_actuators()], &d);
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
        // Simulated ray caster reading with an explicit 0.05 m sensor offset (pos_w.z = 0.90)
        // and stair hits at z = [0.0, 0.0, 0.0, 0.16, 0.16, 0.16].
        let mut hits = vec![0.0_f32; dim * 3];
        for r in 3..dim {
            hits[r * 3 + 2] = 0.16;
        }
        let mut readings = SensorReadings::default();
        readings.ray_casters.insert(
            "terrain_scan".into(),
            RayCasterData {
                pos_w: Tensor::from_data(TensorData::new(vec![0.0_f32, 0.0, 0.90], [1, 3]), &d),
                quat_w: Tensor::from_data(
                    TensorData::new(vec![1.0_f32, 0.0, 0.0, 0.0], [1, 4]),
                    &d,
                ),
                ray_hits_w: Tensor::from_data(TensorData::new(hits, [1, dim, 3]), &d),
                distances: Tensor::zeros([1, dim], &d),
                normals_w: None,
            },
        );
        let kin = Kinematics::new(&model, &d)?;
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
            Some(&readings),
            None,
            Key::seed(1),
            &[],
            None,
            None,
            &kin,
        );
        let scan = obs_fn(&view)?;
        let vals = scan.clone().try_into_data()?.try_into_vec_as::<f32>()?;
        // Forward preserves exact sensor offset pos_w.z (0.90) - hits_z - 0.75.
        for (i, &v) in vals.iter().enumerate() {
            let exp = if i < 3 { 0.15_f32 } else { -0.01_f32 };
            assert!((v - exp).abs() < 1e-5, "ray {i}: expected {exp}, got {v}");
        }
        let g_q = q_leaf
            .grad(&scan.sum().backward())
            .ok_or_else(|| Error::Invalid("missing ray_caster_height_scan grad".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        // Sum over `dim` rays gives exact `dim` gradient on root_z, and 0 on x, y, yaw.
        assert!(
            (g_q[2] - dim as f32).abs() < 1e-5,
            "root_z grad expected {dim}, got {}",
            g_q[2]
        );
        assert!(
            g_q[0].abs() < 1e-6 && g_q[1].abs() < 1e-6 && g_q[6].abs() < 1e-6,
            "x/y/yaw grads must stay 0, got x={}, y={}, qz={}",
            g_q[0],
            g_q[1],
            g_q[6]
        );
        Ok(())
    }
}
