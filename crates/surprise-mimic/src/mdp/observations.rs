//! Motion-tracking observation MDP terms (`"mimic::proprio"`, `"mimic::motion_goal"`,
//! `"mimic::motion_critic"`).

use crate::mdp::commands::MotionCommand;
use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use surprise_lab::envs::{EnvView, Mode, ObsTermCfg};
use surprise_lab::managers::{
    ObsFactory, parse_params, register_obs_term, register_obs_term_with_vjp_dot,
};
use surprise_lab::utils::geometry::{cat, conjugate, gravity, part, rotate, yaw};
use surprise_lab::utils::randomization::sensor_noise;
use surprise_lab::{Error as LabError, Result as LabResult};
use surprise_random::Keys;

/// Registry function ID for single-frame proprioceptive actor observation (`"history"` group).
pub const FUNC_PROPRIO: &str = "mimic::proprio";
/// Registry function ID for 10-frame reference motion goal + torso anchor orientation (`"goal"` group).
pub const FUNC_MOTION_GOAL: &str = "mimic::motion_goal";
/// Registry function ID for privileged asymmetric motion-tracking critic observation (`"critic"` group).
pub const FUNC_MOTION_CRITIC: &str = "mimic::motion_critic";

/// Optional parameters referencing a named [`MotionCommand`] term.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionObsParams {
    #[serde(default)]
    pub command_name: Option<String>,
}

fn validate_params(func: &str, raw: &serde_json::Value) -> LabResult<()> {
    let p: MotionObsParams = parse_params(func, raw)?;
    if let Some(name) = &p.command_name
        && name.trim().is_empty()
    {
        return Err(LabError::InvalidConfig {
            field: "observations.command_name",
            reason: format!("command_name must be non-empty when specified for `{func}`"),
        });
    }
    Ok(())
}

fn resolve_motion_cmd<'a>(
    view: &'a EnvView<'_>,
    command_name: Option<&str>,
) -> LabResult<&'a MotionCommand> {
    match command_name {
        Some(name) => view.command::<MotionCommand>(name),
        None => view
            .first_command::<MotionCommand>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands",
                reason: "motion observation requires a MotionCommand term".into(),
            }),
    }
}

fn param_row(xs: &[f64], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
        device,
    )
}

fn proprio_frame(
    view: &EnvView<'_>,
    cmd: &MotionCommand,
    offset: &Tensor<2>,
    torso: Option<(&Tensor<2>, &Tensor<2>)>,
) -> LabResult<Tensor<2>> {
    let joints = cmd.model_joints();
    let q_rel = part(&view.next.qpos, 7, joints) - offset.clone() + view.next.bias.clone();
    let q_rel = if cmd.has_vel_joints() {
        // Repurpose the two unbounded wheel-angle slots to carry torso-frame (dx, dz)
        // spatial offset to the reference trajectory (giving wall-approach distance
        // feedback without changing checkpoint tensor shapes or affecting non-wheeled robots).
        let reference = cmd
            .reference_bodies(view.device)
            .slice_dim(1, cmd.torso_tracked()..cmd.torso_tracked() + 1)
            .squeeze_dim::<2>(1);
        let (position, orientation) = match torso {
            Some((pos, ori)) => (pos.clone(), ori.clone()),
            None => view.torso_pose()?,
        };
        let rel_pos = rotate(
            &conjugate(&orientation),
            &(part(&reference, 0, 3) - position),
        );
        let dx = (part(&rel_pos, 0, 1) * 2.0).clamp(-2.0, 2.0);
        let dz = (part(&rel_pos, 2, 1) * 2.0).clamp(-2.0, 2.0);
        q_rel * cmd.pos_mask().clone() + dx * cmd.vel_slot0().clone() + dz * cmd.vel_slot1().clone()
    } else {
        q_rel
    };
    Ok(cat(vec![
        q_rel,
        part(&view.next.qvel, 6, joints) * 0.2,
        part(&view.next.qvel, 3, 3) * 0.5,
        gravity(&part(&view.next.qpos, 3, 4)),
        view.next.previous.clone(),
    ]))
}

/// Builds a declarative [`ObsTermCfg`] for `"mimic::proprio"`.
#[must_use]
pub fn proprio(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_PROPRIO, serde_json::json!({}))
}

/// Builds a declarative [`ObsTermCfg`] for `"mimic::motion_goal"`.
#[must_use]
pub fn motion_goal(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_MOTION_GOAL, serde_json::json!({}))
}

/// Builds a declarative [`ObsTermCfg`] for `"mimic::motion_critic"`.
#[must_use]
pub fn motion_critic(name: impl Into<String>) -> ObsTermCfg {
    ObsTermCfg::new(name, FUNC_MOTION_CRITIC, serde_json::json!({}))
}

pub(crate) fn register_terms() {
    register_obs_term(
        FUNC_PROPRIO,
        ObsFactory {
            validate: |raw| validate_params(FUNC_PROPRIO, raw),
            compile: Arc::new(|ctx, raw| {
                let p: MotionObsParams = parse_params(FUNC_PROPRIO, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<MotionCommand>(name)?;
                } else if ctx.commands.first_of_type::<MotionCommand>().is_none() {
                    return Err(LabError::InvalidConfig {
                        field: "observations.proprio",
                        reason: "observation `mimic::proprio` requires a MotionCommand term".into(),
                    });
                }
                let offset = param_row(&ctx.model.offset, ctx.device);
                let dim = ctx.model.proprio_channels();
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, cmd_name.as_deref())?;
                        let mut reading = proprio_frame(view, cmd, &offset, None)?;
                        if view.mode == Mode::Train {
                            let sn = cmd.sensor_noise();
                            if sn.joint_pos > 0.0
                                || sn.joint_vel_and_ang_vel > 0.0
                                || sn.gravity > 0.0
                                || sn.previous_action > 0.0
                            {
                                let n = view.num_envs();
                                let noise_keys = if cmd.noise_keys().len() == n {
                                    cmd.noise_keys().child(1)?
                                } else {
                                    Keys::root(view.obs_key, view.device).split(n)?.child(1)?
                                };
                                reading =
                                    reading + sensor_noise(&noise_keys, cmd.model_joints(), sn)?;
                            }
                        }
                        Ok(reading)
                    }),
                    dim,
                ))
            }),
            needs_kinematics: false,
        },
    );

    register_obs_term_with_vjp_dot(
        FUNC_MOTION_GOAL,
        ObsFactory {
            validate: |raw| validate_params(FUNC_MOTION_GOAL, raw),
            compile: Arc::new(|ctx, raw| {
                let p: MotionObsParams = parse_params(FUNC_MOTION_GOAL, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<MotionCommand>(name)?;
                } else if ctx.commands.first_of_type::<MotionCommand>().is_none() {
                    return Err(LabError::InvalidConfig {
                        field: "observations.motion_goal",
                        reason: "observation `mimic::motion_goal` requires a MotionCommand term"
                            .into(),
                    });
                }
                let dim = ctx.model.goal_dim();
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, cmd_name.as_deref())?;
                        let (_pos, ori) = view.torso_pose()?;
                        let reference = cmd.static_actor_goal(view.device)?;
                        let mut orientation = cmd.anchor_ori_from_torso(&ori);
                        let half = f64::from(cmd.anchor_ori_noise());
                        if view.mode == Mode::Train && half > 0.0 {
                            let keys = Keys::root(view.obs_key, view.device)
                                .split(orientation.dims()[0])?;
                            orientation = orientation + (keys.uniform(6)? * 2.0 - 1.0) * half;
                        }
                        Ok(cat(vec![reference, orientation]))
                    }),
                    dim,
                ))
            }),
            needs_kinematics: true,
        },
        Arc::new(|ctx, raw| {
            let p: MotionObsParams = parse_params(FUNC_MOTION_GOAL, raw)?;
            if let Some(name) = &p.command_name {
                let _ = ctx.commands.get::<MotionCommand>(name)?;
            } else if ctx.commands.first_of_type::<MotionCommand>().is_none() {
                return Err(LabError::InvalidConfig {
                    field: "observations.motion_goal",
                    reason: "observation `mimic::motion_goal` requires a MotionCommand term".into(),
                });
            }
            let dim = ctx.model.goal_dim();
            let static_dim = dim.checked_sub(6).ok_or_else(|| LabError::InvalidConfig {
                field: "observations.motion_goal",
                reason: format!("motion_goal dim must be >= 6, got {dim}"),
            })?;
            let cmd_name = p.command_name;
            Ok(Arc::new(move |view, d_term| {
                let cmd = resolve_motion_cmd(view, cmd_name.as_deref())?;
                let (_pos, ori) = view.torso_pose()?;
                let orientation = cmd.anchor_ori_from_torso(&ori);
                let d_ori = d_term.slice_dim(1, static_dim..dim);
                Ok((orientation * d_ori).sum())
            }))
        }),
    );

    register_obs_term(
        FUNC_MOTION_CRITIC,
        ObsFactory {
            validate: |raw| validate_params(FUNC_MOTION_CRITIC, raw),
            compile: Arc::new(|ctx, raw| {
                let p: MotionObsParams = parse_params(FUNC_MOTION_CRITIC, raw)?;
                if let Some(name) = &p.command_name {
                    let _ = ctx.commands.get::<MotionCommand>(name)?;
                } else if ctx.commands.first_of_type::<MotionCommand>().is_none() {
                    return Err(LabError::InvalidConfig {
                        field: "observations.motion_critic",
                        reason: "observation `mimic::motion_critic` requires a MotionCommand term"
                            .into(),
                    });
                }
                let offset = param_row(&ctx.model.offset, ctx.device);
                let dim = ctx.model.critic_dim();
                let cmd_name = p.command_name;
                Ok((
                    Arc::new(move |view| {
                        let cmd = resolve_motion_cmd(view, cmd_name.as_deref())?;
                        let actual = view.tracked_bodies(cmd.tracked_ids())?;
                        let (pos, ori) = cmd.torso_pose_from_bodies(&actual);
                        let anchor = cmd.anchor_from_torso(pos.clone(), ori.clone(), view.device);
                        let reference_goal = cmd.static_actor_goal(view.device)?;
                        let goal = cat(vec![reference_goal, part(&anchor, 3, 6)]);
                        let proprio = proprio_frame(view, cmd, &offset, Some((&pos, &ori)))?;
                        let reference_qpos = cmd.reference_qpos(view.device);
                        let linear = rotate(
                            &conjugate(&yaw(&part(&view.next.qpos, 3, 4))),
                            &part(&view.next.qvel, 0, 3),
                        );
                        Ok(cat(vec![
                            proprio,
                            goal,
                            part(&view.next.qpos, 2, 1) - part(&reference_qpos, 2, 1),
                            linear,
                            anchor,
                            (view.next.friction.clone().unsqueeze_dim(1) - 0.75) / 0.45,
                            view.next.bias.clone() * 100.0,
                            view.next.com.clone() * 20.0,
                        ]))
                    }),
                    dim,
                ))
            }),
            needs_kinematics: true,
        },
    );
}
