//! Motion-tracking reward MDP terms (`"mimic::*"`).
//!
//! Action-rate (`"lab::action_rate_sum_l2"`), soft joint limits (`"lab::joint_pos_limits"`),
//! and torso floor clearance penalties (`"lab::torso_clearance_penalty"`) are reused directly
//! from `surprise_lab::envs::mdp::rewards` without duplication.

use crate::tracking::mdp::commands::{MotionCommand, rotation_error};
use burn::tensor::{
    Device, Int, Tensor, TensorData,
    activation::{relu, sigmoid},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use surprise_lab::envs::mdp::rewards as lab_rewards;
use surprise_lab::envs::{EnvView, RewardTermCfg};
use surprise_lab::managers::{
    CompileContext, FusedRewardEvaluator, FusedRewardVjp, RewardFactory, RewardOutput,
    parse_params, register_fused_reward_compiler, register_reward_term,
};
use surprise_lab::utils::geometry::part;
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for yaw-aligned tracked body position tracking reward.
pub const FUNC_BODY_POS: &str = "mimic::body_pos";
/// Registry function ID for yaw-aligned tracked body orientation tracking reward.
pub const FUNC_BODY_ORI: &str = "mimic::body_ori";
/// Registry function ID for tracked body linear velocity tracking reward.
pub const FUNC_BODY_LIN_VEL: &str = "mimic::body_lin_vel";
/// Registry function ID for tracked body angular velocity tracking reward.
pub const FUNC_BODY_ANG_VEL: &str = "mimic::body_ang_vel";
/// Registry function ID for torso/root position tracking reward.
pub const FUNC_ROOT_POS: &str = "mimic::root_pos";
/// Registry function ID for torso/root orientation tracking reward.
pub const FUNC_ROOT_ORI: &str = "mimic::root_ori";
/// Registry function ID for yaw-aligned pelvis orientation tracking reward.
pub const FUNC_PELVIS_ORI: &str = "mimic::pelvis_ori";
/// Registry function ID for yaw-aligned foot position tracking reward.
pub const FUNC_FOOT_POS: &str = "mimic::foot_pos";
/// Registry function ID for yaw-aligned foot orientation tracking reward.
pub const FUNC_FOOT_ORI: &str = "mimic::foot_ori";
/// Registry function ID for near-ground downward foot impact velocity penalty.
pub const FUNC_FOOT_LANDING_IMPACT: &str = "mimic::foot_landing_impact";
/// Registry function ID for smooth quadratic height/tilt termination barrier penalty.
pub const FUNC_TERM_BARRIER: &str = "mimic::term_barrier";
/// Registry function ID for post-jump soft-landing absorption and leg-speed shaping.
pub const FUNC_SOFT_LANDING_ABSORPTION: &str = "mimic::soft_landing_absorption";

/// Single-Gaussian kernel width parameter (`std > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StdParams {
    pub std: f64,
}

/// Parameters for `"mimic::foot_landing_impact"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootLandingImpactParams {
    pub height: f64,
    pub height_scale: f64,
    pub vel_tol: f64,
}

impl Default for FootLandingImpactParams {
    fn default() -> Self {
        Self {
            height: 0.06,
            height_scale: 0.015,
            vel_tol: 0.15,
        }
    }
}

/// Parameters for `"mimic::term_barrier"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TermBarrierParams {
    pub height_margin: f64,
    pub height_scale: f64,
    pub tilt_margin: f64,
    pub tilt_scale: f64,
}

impl Default for TermBarrierParams {
    fn default() -> Self {
        Self {
            height_margin: 0.08,
            height_scale: 0.17,
            tilt_margin: 0.10,
            tilt_scale: 0.70,
        }
    }
}

/// Parameters for `"mimic::soft_landing_absorption"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoftLandingAbsorptionParams {
    pub rebound_v: f64,
    pub rebound_std: f64,
    pub rebound_w: f64,
    pub overshoot_z: f64,
    pub overshoot_std: f64,
    pub overshoot_w: f64,
    pub calm_std: f64,
    pub calm_w: f64,
    pub leg_speed_limit: f64,
    pub leg_speed_scale: f64,
    pub leg_speed_w: f64,
}

impl Default for SoftLandingAbsorptionParams {
    fn default() -> Self {
        Self {
            rebound_v: 0.05,
            rebound_std: 0.25,
            rebound_w: 0.025,
            overshoot_z: 0.118,
            overshoot_std: 0.020,
            overshoot_w: 0.020,
            calm_std: 0.35,
            calm_w: 0.015,
            leg_speed_limit: 28.0,
            leg_speed_scale: 12.0,
            leg_speed_w: -0.008,
        }
    }
}

fn validate_std(func: &str, raw: &serde_json::Value) -> LabResult<()> {
    let p: StdParams = parse_params(func, raw)?;
    if !p.std.is_finite() || p.std <= 0.0 {
        return Err(LabError::InvalidConfig {
            field: "rewards.std",
            reason: format!("std must be finite and > 0 for `{func}` (got {})", p.std),
        });
    }
    Ok(())
}

fn resolve_motion_cmd<'a>(view: &'a EnvView<'_>, func: &str) -> LabResult<&'a MotionCommand> {
    view.first_command::<MotionCommand>()
        .ok_or_else(|| LabError::InvalidConfig {
            field: "commands",
            reason: format!("reward `{func}` requires a MotionCommand term"),
        })
}

fn ensure_motion_cmd<'a>(ctx: &'a CompileContext<'_>, func: &str) -> LabResult<&'a MotionCommand> {
    ctx.commands
        .first_of_type::<MotionCommand>()
        .map(|(_, cmd)| cmd)
        .ok_or_else(|| LabError::InvalidConfig {
            field: "commands",
            reason: format!("reward `{func}` requires a MotionCommand term"),
        })
}

fn compile_foot_ids(cmd: &MotionCommand, device: &Device) -> LabResult<Option<Tensor<1, Int>>> {
    let feet = cmd.foot_tracked();
    if feet.is_empty() {
        return Ok(None);
    }
    let ids = feet
        .iter()
        .map(|&(fi, _)| i32::try_from(fi))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Some(Tensor::from_data(
        TensorData::new(ids, [feet.len()]),
        device,
    )))
}

fn body_pos_err_sq(view: &EnvView<'_>, cmd: &MotionCommand) -> LabResult<Tensor<2>> {
    #[derive(Clone)]
    struct CachedBodyPosErrSq(Tensor<2>);

    let cached = view.get_or_try_cache(|| {
        let bk = cmd.anchor_aligned_bodies(view)?;
        Ok(CachedBodyPosErrSq(
            (bk.ap - bk.pos).square().sum_dim(2).squeeze_dim::<2>(2),
        ))
    })?;
    Ok(cached.0)
}

fn body_ori_err_sq(view: &EnvView<'_>, cmd: &MotionCommand) -> LabResult<Tensor<2>> {
    #[derive(Clone)]
    struct CachedBodyOriErrSq(Tensor<2>);

    let cached = view.get_or_try_cache(|| {
        let bk = cmd.anchor_aligned_bodies(view)?;
        Ok(CachedBodyOriErrSq(
            rotation_error(view, &bk.rot, &bk.aq)?.squeeze_dim::<2>(2),
        ))
    })?;
    Ok(cached.0)
}

fn err_1d(a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
    (a - b)
        .square()
        .sum_dim(2)
        .mean_dim(1)
        .squeeze_dim::<2>(2)
        .squeeze_dim::<1>(1)
}

fn exp_kernel(x: Tensor<1>, std: f64) -> Tensor<1> {
    (x * (-1.0 / (std * std))).exp()
}

fn canonical_params(value: serde_json::Value) -> serde_json::Value {
    serde_json::to_string(&value)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(value)
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

/// Builds a [`RewardTermCfg`] for `"mimic::body_pos"`.
#[must_use]
pub fn body_pos(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BODY_POS,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::body_ori"`.
#[must_use]
pub fn body_ori(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BODY_ORI,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::body_lin_vel"`.
#[must_use]
pub fn body_lin_vel(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BODY_LIN_VEL,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::body_ang_vel"`.
#[must_use]
pub fn body_ang_vel(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_BODY_ANG_VEL,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::root_pos"`.
#[must_use]
pub fn root_pos(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_ROOT_POS,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::root_ori"`.
#[must_use]
pub fn root_ori(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_ROOT_ORI,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::pelvis_ori"`.
#[must_use]
pub fn pelvis_ori(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_PELVIS_ORI,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::foot_pos"`.
#[must_use]
pub fn foot_pos(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_POS,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::foot_ori"`.
#[must_use]
pub fn foot_ori(name: impl Into<String>, weight: f64, std: f64) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_ORI,
        serde_json::json!({ "std": std }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::foot_landing_impact"`.
#[must_use]
pub fn foot_landing_impact(
    name: impl Into<String>,
    weight: f64,
    height: f64,
    height_scale: f64,
    vel_tol: f64,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_FOOT_LANDING_IMPACT,
        serde_json::json!({
            "height": height,
            "height_scale": height_scale,
            "vel_tol": vel_tol,
        }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::term_barrier"`.
#[must_use]
pub fn term_barrier(
    name: impl Into<String>,
    weight: f64,
    height_margin: f64,
    height_scale: f64,
    tilt_margin: f64,
    tilt_scale: f64,
) -> RewardTermCfg {
    RewardTermCfg::new(
        name,
        weight,
        FUNC_TERM_BARRIER,
        serde_json::json!({
            "height_margin": height_margin,
            "height_scale": height_scale,
            "tilt_margin": tilt_margin,
            "tilt_scale": tilt_scale,
        }),
    )
}

/// Builds a [`RewardTermCfg`] for `"mimic::soft_landing_absorption"`.
#[must_use]
pub fn soft_landing_absorption(
    name: impl Into<String>,
    weight: f64,
    params: SoftLandingAbsorptionParams,
) -> RewardTermCfg {
    let raw = serde_json::to_value(params).unwrap_or(serde_json::Value::Null);
    RewardTermCfg::new(
        name,
        weight,
        FUNC_SOFT_LANDING_ABSORPTION,
        canonical_params(raw),
    )
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

pub(crate) fn register_terms() {
    register_reward_term(
        FUNC_BODY_POS,
        RewardFactory {
            validate: |raw| validate_std(FUNC_BODY_POS, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_BODY_POS)?;
                let p: StdParams = parse_params(FUNC_BODY_POS, raw)?;
                let pos_std = p.std * ctx.model.height_scale.sqrt().max(0.35);
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_BODY_POS)?;
                        let pos_err = body_pos_err_sq(view, cmd)?.mean_dim(1).squeeze_dim::<1>(1);
                        Ok(exp_kernel(pos_err, pos_std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_BODY_ORI,
        RewardFactory {
            validate: |raw| validate_std(FUNC_BODY_ORI, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_BODY_ORI)?;
                let p: StdParams = parse_params(FUNC_BODY_ORI, raw)?;
                let std = p.std;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_BODY_ORI)?;
                        let ori_err = body_ori_err_sq(view, cmd)?.mean_dim(1).squeeze_dim::<1>(1);
                        Ok(exp_kernel(ori_err, std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_BODY_LIN_VEL,
        RewardFactory {
            validate: |raw| validate_std(FUNC_BODY_LIN_VEL, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_BODY_LIN_VEL)?;
                let p: StdParams = parse_params(FUNC_BODY_LIN_VEL, raw)?;
                let vel_std = p.std * ctx.model.height_scale.sqrt().max(0.45);
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_BODY_LIN_VEL)?;
                        let bk = cmd.anchor_aligned_bodies(view)?;
                        Ok(exp_kernel(err_1d(bk.av, bk.rv), vel_std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_BODY_ANG_VEL,
        RewardFactory {
            validate: |raw| validate_std(FUNC_BODY_ANG_VEL, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_BODY_ANG_VEL)?;
                let p: StdParams = parse_params(FUNC_BODY_ANG_VEL, raw)?;
                let std = p.std;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_BODY_ANG_VEL)?;
                        let bk = cmd.anchor_aligned_bodies(view)?;
                        Ok(exp_kernel(
                            err_1d(part(&bk.actual, 10, 3), part(&bk.reference, 10, 3)),
                            std,
                        ))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_ROOT_POS,
        RewardFactory {
            validate: |raw| validate_std(FUNC_ROOT_POS, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_ROOT_POS)?;
                let p: StdParams = parse_params(FUNC_ROOT_POS, raw)?;
                let std = p.std;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_ROOT_POS)?;
                        let bk = cmd.anchor_aligned_bodies(view)?;
                        Ok(exp_kernel(err_1d(bk.pa, bk.pr), std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_ROOT_ORI,
        RewardFactory {
            validate: |raw| validate_std(FUNC_ROOT_ORI, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_ROOT_ORI)?;
                let p: StdParams = parse_params(FUNC_ROOT_ORI, raw)?;
                let std = p.std;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_ROOT_ORI)?;
                        let bk = cmd.anchor_aligned_bodies(view)?;
                        let root_ori_err = rotation_error(view, &bk.qa, &bk.qr)?
                            .squeeze_dim::<2>(2)
                            .squeeze_dim::<1>(1);
                        Ok(exp_kernel(root_ori_err, std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_PELVIS_ORI,
        RewardFactory {
            validate: |raw| validate_std(FUNC_PELVIS_ORI, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_PELVIS_ORI)?;
                let p: StdParams = parse_params(FUNC_PELVIS_ORI, raw)?;
                let std = p.std;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_PELVIS_ORI)?;
                        let Some(pi) = cmd.pelvis_tracked() else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let pel_err = body_ori_err_sq(view, cmd)?
                            .slice_dim(1, pi..pi + 1)
                            .squeeze_dim::<1>(1);
                        Ok(exp_kernel(pel_err, std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_POS,
        RewardFactory {
            validate: |raw| validate_std(FUNC_FOOT_POS, raw),
            compile: Arc::new(|ctx, raw| {
                let cmd = ensure_motion_cmd(ctx, FUNC_FOOT_POS)?;
                let p: StdParams = parse_params(FUNC_FOOT_POS, raw)?;
                let f_std = p.std * ctx.model.height_scale.sqrt().max(0.35);
                let foot_ids = compile_foot_ids(cmd, ctx.device)?;
                Ok((
                    Arc::new(move |view| {
                        let Some(foot_ids) = &foot_ids else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let cmd = resolve_motion_cmd(view, FUNC_FOOT_POS)?;
                        let foot_err = body_pos_err_sq(view, cmd)?
                            .select(1, foot_ids.clone())
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok(exp_kernel(foot_err, f_std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_ORI,
        RewardFactory {
            validate: |raw| validate_std(FUNC_FOOT_ORI, raw),
            compile: Arc::new(|ctx, raw| {
                let cmd = ensure_motion_cmd(ctx, FUNC_FOOT_ORI)?;
                let p: StdParams = parse_params(FUNC_FOOT_ORI, raw)?;
                let std = p.std;
                let foot_ids = compile_foot_ids(cmd, ctx.device)?;
                Ok((
                    Arc::new(move |view| {
                        let Some(foot_ids) = &foot_ids else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let cmd = resolve_motion_cmd(view, FUNC_FOOT_ORI)?;
                        let foot_err = body_ori_err_sq(view, cmd)?
                            .select(1, foot_ids.clone())
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        Ok(exp_kernel(foot_err, std))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_FOOT_LANDING_IMPACT,
        RewardFactory {
            validate: |raw| {
                let p: FootLandingImpactParams = parse_params(FUNC_FOOT_LANDING_IMPACT, raw)?;
                if !p.height.is_finite() || p.height < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_landing_impact.height",
                        reason: format!("height must be finite and >= 0, got {}", p.height),
                    });
                }
                if !p.height_scale.is_finite() || p.height_scale <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_landing_impact.height_scale",
                        reason: format!(
                            "height_scale must be finite and > 0, got {}",
                            p.height_scale
                        ),
                    });
                }
                if !p.vel_tol.is_finite() || p.vel_tol < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.foot_landing_impact.vel_tol",
                        reason: format!("vel_tol must be finite and >= 0, got {}", p.vel_tol),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                let cmd = ensure_motion_cmd(ctx, FUNC_FOOT_LANDING_IMPACT)?;
                let p: FootLandingImpactParams = parse_params(FUNC_FOOT_LANDING_IMPACT, raw)?;
                let compiled_feet = compile_foot_ids(cmd, ctx.device)?.map(|foot_ids| {
                    let offsets: Vec<f32> = cmd
                        .foot_tracked()
                        .iter()
                        .map(|&(_, sole_offset)| sole_offset)
                        .collect();
                    let sole_offsets = Tensor::<2>::from_data(
                        TensorData::new(offsets, [1, cmd.foot_tracked().len()]),
                        ctx.device,
                    );
                    (foot_ids, sole_offsets)
                });
                Ok((
                    Arc::new(move |view| {
                        let Some((foot_ids, sole_offsets)) = &compiled_feet else {
                            return Ok(Tensor::zeros([view.num_envs()], &view.next.qpos.device()));
                        };
                        let cmd = resolve_motion_cmd(view, FUNC_FOOT_LANDING_IMPACT)?;
                        let bk = cmd.anchor_aligned_bodies(view)?;
                        let z_sole: Tensor<2> = bk
                            .ap
                            .slice_dim(2, 2..3)
                            .squeeze_dim::<2>(2)
                            .select(1, foot_ids.clone())
                            - sole_offsets.clone();
                        let vz_act: Tensor<2> = bk
                            .av
                            .slice_dim(2, 2..3)
                            .squeeze_dim::<2>(2)
                            .select(1, foot_ids.clone());
                        let vz_ref: Tensor<2> = bk
                            .rv
                            .slice_dim(2, 2..3)
                            .squeeze_dim::<2>(2)
                            .select(1, foot_ids.clone());
                        let prox = sigmoid((z_sole.neg() + p.height) / p.height_scale);
                        let excess = relu(vz_act.neg() - relu(vz_ref.neg()) - p.vel_tol);
                        Ok((prox * excess.square()).mean_dim(1).squeeze_dim::<1>(1))
                    }),
                    true,
                ))
            }),
            needs_kinematics: true,
        },
    );

    register_reward_term(
        FUNC_TERM_BARRIER,
        RewardFactory {
            validate: |raw| {
                let p: TermBarrierParams = parse_params(FUNC_TERM_BARRIER, raw)?;
                if !p.height_margin.is_finite() || p.height_margin < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.term_barrier.height_margin",
                        reason: format!(
                            "height_margin must be finite and >= 0, got {}",
                            p.height_margin
                        ),
                    });
                }
                if !p.height_scale.is_finite() || p.height_scale <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.term_barrier.height_scale",
                        reason: format!(
                            "height_scale must be finite and > 0, got {}",
                            p.height_scale
                        ),
                    });
                }
                if !p.tilt_margin.is_finite() || p.tilt_margin < 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.term_barrier.tilt_margin",
                        reason: format!(
                            "tilt_margin must be finite and >= 0, got {}",
                            p.tilt_margin
                        ),
                    });
                }
                if !p.tilt_scale.is_finite() || p.tilt_scale <= 0.0 {
                    return Err(LabError::InvalidConfig {
                        field: "rewards.term_barrier.tilt_scale",
                        reason: format!("tilt_scale must be finite and > 0, got {}", p.tilt_scale),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_TERM_BARRIER)?;
                let p: TermBarrierParams = parse_params(FUNC_TERM_BARRIER, raw)?;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_TERM_BARRIER)?;
                        let (z, tilt) = cmd.term_errors(view)?;
                        Ok((relu(z - p.height_margin) / p.height_scale).square()
                            + (relu(tilt - p.tilt_margin) / p.tilt_scale).square())
                    }),
                    true,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_reward_term(
        FUNC_SOFT_LANDING_ABSORPTION,
        RewardFactory {
            validate: |raw| {
                let p: SoftLandingAbsorptionParams =
                    parse_params(FUNC_SOFT_LANDING_ABSORPTION, raw)?;
                for (field, val) in [
                    ("rewards.soft_landing.rebound_std", p.rebound_std),
                    ("rewards.soft_landing.overshoot_std", p.overshoot_std),
                    ("rewards.soft_landing.calm_std", p.calm_std),
                    ("rewards.soft_landing.leg_speed_scale", p.leg_speed_scale),
                ] {
                    if !val.is_finite() || val <= 0.0 {
                        return Err(LabError::InvalidConfig {
                            field,
                            reason: format!("expected finite value > 0, got {val}"),
                        });
                    }
                }
                for (field, val) in [
                    ("rewards.soft_landing.rebound_v", p.rebound_v),
                    ("rewards.soft_landing.rebound_w", p.rebound_w),
                    ("rewards.soft_landing.overshoot_z", p.overshoot_z),
                    ("rewards.soft_landing.overshoot_w", p.overshoot_w),
                    ("rewards.soft_landing.calm_w", p.calm_w),
                    ("rewards.soft_landing.leg_speed_limit", p.leg_speed_limit),
                    ("rewards.soft_landing.leg_speed_w", p.leg_speed_w),
                ] {
                    if !val.is_finite() {
                        return Err(LabError::InvalidConfig {
                            field,
                            reason: format!("expected finite value, got {val}"),
                        });
                    }
                }
                Ok(())
            },
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_SOFT_LANDING_ABSORPTION)?;
                let p: SoftLandingAbsorptionParams =
                    parse_params(FUNC_SOFT_LANDING_ABSORPTION, raw)?;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, FUNC_SOFT_LANDING_ABSORPTION)?;
                        let target_frames = cmd.target_frames_tensor_for_view(view);
                        let settle = cmd.settle_mask_at_tensor(&target_frames);
                        let vz = part(&view.next.qvel, 2, 1).squeeze_dim::<1>(1);
                        let actual_z = part(&view.next.qpos, 2, 1).squeeze_dim::<1>(1);
                        let soft_rebound = (relu(vz.clone() - p.rebound_v).square()
                            * (-1.0 / (p.rebound_std * p.rebound_std)))
                            .exp()
                            * p.rebound_w;
                        let soft_overshoot = (relu(actual_z - p.overshoot_z).square()
                            * (-1.0 / (p.overshoot_std * p.overshoot_std)))
                            .exp()
                            * p.overshoot_w;
                        let soft_calm =
                            (vz.square() * (-1.0 / (p.calm_std * p.calm_std))).exp() * p.calm_w;
                        let leg_qv =
                            part(&view.next.qvel, 6, cmd.model_joints()) * cmd.pos_mask().clone();
                        let speed_excess = (relu(leg_qv.abs() - p.leg_speed_limit)
                            / p.leg_speed_scale)
                            .square()
                            .sum_dim(1)
                            .squeeze_dim::<1>(1)
                            * p.leg_speed_w;
                        Ok((soft_rebound + soft_overshoot + soft_calm) * settle + speed_excess)
                    }),
                    false,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_fused_reward_compiler(Arc::new(try_compile_fused_tracking_reward));
}

// ---------------------------------------------------------------------------
// Fused Metal tracking reward evaluator + analytical VJP
// ---------------------------------------------------------------------------

struct FusedTrackingReward {
    terms: Vec<(String, usize, f64)>,
    inv_std2: [f32; 9],
    fli_params: [f32; 3],
    tb_params: [f32; 4],
    foot_sole_offsets: Vec<f32>,
    soft_lo: Vec<f32>,
    soft_hi: Vec<f32>,
    meta_i32: Tensor<1, Int>,
    num_tracked: usize,
    num_feet: usize,
    torso_tracked: usize,
    pelvis_tracked: Option<usize>,
    device: Device,
    meta_f32_cache: Mutex<Option<([u32; surprise_engine::TRACKING_REWARD_SLOTS], Tensor<1>)>>,
}

impl FusedTrackingReward {
    fn meta_f32_for_step(
        &self,
        dt: f64,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
    ) -> LabResult<Tensor<1>> {
        let mut fac = [0.0f32; surprise_engine::TRACKING_REWARD_SLOTS];
        for (name, slot, weight) in &self.terms {
            let scale = curriculum_scales
                .and_then(|scales| scales.get(name).copied())
                .unwrap_or(1.0);
            if !scale.is_finite() {
                return Err(LabError::InvalidConfig {
                    field: "rewards.curriculum_scale",
                    reason: format!("non-finite curriculum scale {scale} for reward term `{name}`"),
                });
            }
            let effective_weight = *weight * scale;
            if effective_weight == 0.0 {
                continue;
            }
            if *slot == surprise_engine::SLOT_PELVIS_ORI && self.pelvis_tracked.is_none() {
                continue;
            }
            if matches!(
                *slot,
                surprise_engine::SLOT_FOOT_POS
                    | surprise_engine::SLOT_FOOT_ORI
                    | surprise_engine::SLOT_FOOT_LANDING_IMPACT
            ) && self.num_feet == 0
            {
                continue;
            }
            fac[*slot] = (effective_weight * dt) as f32;
        }

        let key = fac.map(f32::to_bits);
        {
            let guard = self
                .meta_f32_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some((cached_key, cached_tensor)) = guard.as_ref()
                && *cached_key == key
            {
                return Ok(cached_tensor.clone());
            }
        }

        let total_len = surprise_engine::TRACKING_REWARD_HEADER_LEN
            + self.foot_sole_offsets.len()
            + self.soft_lo.len()
            + self.soft_hi.len();
        let mut data = Vec::with_capacity(total_len);
        data.extend_from_slice(&fac);
        data.extend_from_slice(&self.inv_std2);
        data.extend_from_slice(&self.fli_params);
        data.extend_from_slice(&self.tb_params);
        data.extend_from_slice(&[0.0f32; 3]);
        debug_assert_eq!(data.len(), surprise_engine::TRACKING_REWARD_HEADER_LEN);
        data.extend_from_slice(&self.foot_sole_offsets);
        data.extend_from_slice(&self.soft_lo);
        data.extend_from_slice(&self.soft_hi);

        let tensor = Tensor::from_data(TensorData::new(data, [total_len]), &self.device);
        let mut guard = self
            .meta_f32_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = Some((key, tensor.clone()));
        Ok(tensor)
    }

    fn dims(&self, is_post_step: bool) -> surprise_engine::TrackingRewardDims {
        surprise_engine::TrackingRewardDims {
            num_tracked: self.num_tracked,
            num_feet: self.num_feet,
            torso_tracked: self.torso_tracked,
            pelvis_tracked: self.pelvis_tracked,
            is_post_step,
        }
    }
}

impl FusedRewardEvaluator for FusedTrackingReward {
    fn compute(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        collect_breakdown: bool,
    ) -> LabResult<Option<RewardOutput>> {
        let Some(fk) = view.kinematics_leaves()? else {
            return Ok(None);
        };
        let cmd = resolve_motion_cmd(view, "fused_tracking_reward")?;
        let meta_f32 = self.meta_f32_for_step(view.dt, curriculum_scales)?;
        let inputs = surprise_engine::TrackingRewardInputs {
            xpos: &fk.xpos,
            xquat: &fk.xquat,
            cvel: &fk.cvel,
            subtree_com: &fk.subtree_com,
            qpos: &view.next.qpos,
            action: view.action,
            prev_action: &view.prev.previous,
            ref_bodies_lib: &cmd.library().bodies,
            ref_qpos_lib: &cmd.library().qpos,
            frames: cmd.frames_gpu(),
            clip_end: cmd.clip_end_table(),
            mirrored: cmd.mirrored_gpu(),
            meta_i32: &self.meta_i32,
            meta_f32: &meta_f32,
        };
        let Some(out) = surprise_engine::tracking_reward_forward(
            &inputs,
            &self.dims(view.is_post_step),
            collect_breakdown,
        ) else {
            return Ok(None);
        };

        let breakdown = if let Some(bd) = out.breakdown {
            self.terms
                .iter()
                .map(|(name, slot, _)| {
                    let row = bd
                        .clone()
                        .slice_dim(0, *slot..*slot + 1)
                        .squeeze_dim::<1>(0)
                        .inner();
                    (name.clone(), row)
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok(Some(RewardOutput {
            total: out.total,
            breakdown,
        }))
    }

    fn vjp(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        d_reward: &Tensor<1>,
    ) -> LabResult<Option<FusedRewardVjp>> {
        let Some(fk) = view.kinematics_leaves()? else {
            return Ok(None);
        };
        let cmd = resolve_motion_cmd(view, "fused_tracking_reward")?;
        let meta_f32 = self.meta_f32_for_step(view.dt, curriculum_scales)?;
        let inputs = surprise_engine::TrackingRewardInputs {
            xpos: &fk.xpos,
            xquat: &fk.xquat,
            cvel: &fk.cvel,
            subtree_com: &fk.subtree_com,
            qpos: &view.next.qpos,
            action: view.action,
            prev_action: &view.prev.previous,
            ref_bodies_lib: &cmd.library().bodies,
            ref_qpos_lib: &cmd.library().qpos,
            frames: cmd.frames_gpu(),
            clip_end: cmd.clip_end_table(),
            mirrored: cmd.mirrored_gpu(),
            meta_i32: &self.meta_i32,
            meta_f32: &meta_f32,
        };
        let Some(out) =
            surprise_engine::tracking_reward_vjp(&inputs, &self.dims(view.is_post_step), d_reward)
        else {
            return Ok(None);
        };

        Ok(Some(FusedRewardVjp {
            d_xpos: out.d_xpos,
            d_xquat: out.d_xquat,
            d_cvel: out.d_cvel,
            d_subtree_com: out.d_subtree_com,
            d_qpos: out.d_qpos,
            d_action: out.d_action,
            d_prev_action: out.d_prev_action,
        }))
    }
}

fn try_compile_fused_tracking_reward(
    ctx: &CompileContext<'_>,
    entries: &[RewardTermCfg],
) -> LabResult<Option<Arc<dyn FusedRewardEvaluator>>> {
    if entries.is_empty() || ctx.model.tracked.is_empty() {
        return Ok(None);
    }
    let Some(cmd) = ctx
        .commands
        .first_of_type::<MotionCommand>()
        .map(|(_, c)| c)
    else {
        return Ok(None);
    };
    let nj = ctx.model.joints();
    if nj == 0 || ctx.model.soft[0].len() != nj || ctx.model.soft[1].len() != nj {
        return Ok(None);
    }

    let mut seen = [false; surprise_engine::TRACKING_REWARD_SLOTS];
    let mut terms = Vec::with_capacity(entries.len());
    let mut inv_std2 = [0.0f32; 9];
    let mut fli_params = [0.0f32; 3];
    let mut tb_params = [0.0f32; 4];

    for entry in entries {
        let slot = match entry.func.as_str() {
            FUNC_BODY_POS => {
                let p: StdParams = parse_params(FUNC_BODY_POS, &entry.params)?;
                let pos_std = p.std * ctx.model.height_scale.sqrt().max(0.35);
                inv_std2[0] = (1.0 / (pos_std * pos_std)) as f32;
                surprise_engine::SLOT_BODY_POS
            }
            FUNC_BODY_ORI => {
                let p: StdParams = parse_params(FUNC_BODY_ORI, &entry.params)?;
                inv_std2[1] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_BODY_ORI
            }
            FUNC_BODY_LIN_VEL => {
                let p: StdParams = parse_params(FUNC_BODY_LIN_VEL, &entry.params)?;
                let vel_std = p.std * ctx.model.height_scale.sqrt().max(0.45);
                inv_std2[2] = (1.0 / (vel_std * vel_std)) as f32;
                surprise_engine::SLOT_BODY_LIN_VEL
            }
            FUNC_BODY_ANG_VEL => {
                let p: StdParams = parse_params(FUNC_BODY_ANG_VEL, &entry.params)?;
                inv_std2[3] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_BODY_ANG_VEL
            }
            FUNC_ROOT_POS => {
                let p: StdParams = parse_params(FUNC_ROOT_POS, &entry.params)?;
                inv_std2[4] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_ROOT_POS
            }
            FUNC_ROOT_ORI => {
                let p: StdParams = parse_params(FUNC_ROOT_ORI, &entry.params)?;
                inv_std2[5] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_ROOT_ORI
            }
            FUNC_PELVIS_ORI => {
                let p: StdParams = parse_params(FUNC_PELVIS_ORI, &entry.params)?;
                inv_std2[6] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_PELVIS_ORI
            }
            FUNC_FOOT_POS => {
                let p: StdParams = parse_params(FUNC_FOOT_POS, &entry.params)?;
                let f_std = p.std * ctx.model.height_scale.sqrt().max(0.35);
                inv_std2[7] = (1.0 / (f_std * f_std)) as f32;
                surprise_engine::SLOT_FOOT_POS
            }
            FUNC_FOOT_ORI => {
                let p: StdParams = parse_params(FUNC_FOOT_ORI, &entry.params)?;
                inv_std2[8] = (1.0 / (p.std * p.std)) as f32;
                surprise_engine::SLOT_FOOT_ORI
            }
            FUNC_FOOT_LANDING_IMPACT => {
                let p: FootLandingImpactParams =
                    parse_params(FUNC_FOOT_LANDING_IMPACT, &entry.params)?;
                fli_params = [
                    p.height as f32,
                    (1.0 / p.height_scale) as f32,
                    p.vel_tol as f32,
                ];
                surprise_engine::SLOT_FOOT_LANDING_IMPACT
            }
            FUNC_TERM_BARRIER => {
                let p: TermBarrierParams = parse_params(FUNC_TERM_BARRIER, &entry.params)?;
                tb_params = [
                    p.height_margin as f32,
                    (1.0 / p.height_scale) as f32,
                    p.tilt_margin as f32,
                    (1.0 / p.tilt_scale) as f32,
                ];
                surprise_engine::SLOT_TERM_BARRIER
            }
            lab_rewards::FUNC_ACTION_RATE_SUM_L2 => surprise_engine::SLOT_ACTION_RATE_SUM_L2,
            lab_rewards::FUNC_JOINT_POS_LIMITS => surprise_engine::SLOT_JOINT_POS_LIMITS,
            _ => return Ok(None),
        };
        if seen[slot] {
            return Ok(None);
        }
        seen[slot] = true;
        terms.push((entry.name.clone(), slot, entry.weight));
    }

    let num_tracked = ctx.model.tracked.len();
    let num_feet = cmd.foot_tracked().len();
    let mut meta_i32_vals = Vec::with_capacity(2 * num_tracked + num_feet);
    for &body_id in &ctx.model.tracked {
        meta_i32_vals.push(i32::try_from(body_id + 1)?);
    }
    let mut foot_sole_offsets = Vec::with_capacity(num_feet);
    for &(ti, sole_offset) in cmd.foot_tracked() {
        meta_i32_vals.push(i32::try_from(ti)?);
        foot_sole_offsets.push(sole_offset);
    }
    if let Some(tables) = cmd.mirror_tables() {
        for &mb in tables.body_perm_host() {
            meta_i32_vals.push(i32::try_from(mb)?);
        }
    } else {
        for b in 0..num_tracked {
            meta_i32_vals.push(i32::try_from(b)?);
        }
    }
    let meta_i32_len = meta_i32_vals.len();
    let meta_i32 = Tensor::from_data(TensorData::new(meta_i32_vals, [meta_i32_len]), ctx.device);

    let soft_lo: Vec<f32> = ctx.model.soft[0].iter().map(|&v| v as f32).collect();
    let soft_hi: Vec<f32> = ctx.model.soft[1].iter().map(|&v| v as f32).collect();

    Ok(Some(Arc::new(FusedTrackingReward {
        terms,
        inv_std2,
        fli_params,
        tb_params,
        foot_sole_offsets,
        soft_lo,
        soft_hi,
        meta_i32,
        num_tracked,
        num_feet,
        torso_tracked: cmd.torso_tracked(),
        pelvis_tracked: cmd.pelvis_tracked(),
        device: ctx.device.clone(),
        meta_f32_cache: Mutex::new(None),
    })))
}
