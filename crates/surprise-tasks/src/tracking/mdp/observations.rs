//! Motion-tracking observation MDP terms (`"mimic::proprio"`, `"mimic::motion_goal"`,
//! `"mimic::motion_critic"`).

use crate::tracking::mdp::commands::MotionCommand;
use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};
use surprise_lab::envs::{EnvView, Mode, ObsTermCfg, ObservationManagerCfg};
use surprise_lab::managers::{
    CompileContext, FusedObsEvaluator, FusedObsVjp, ObsFactory, parse_params,
    register_fused_obs_compiler, register_obs_term, register_obs_term_with_vjp_dot,
};
use surprise_lab::utils::geometry::{cat, conjugate, gravity, part, rotate, yaw};
use surprise_lab::utils::randomization::sensor_noise;
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for single-frame proprioceptive actor observation (`"history"` group).
pub const FUNC_PROPRIO: &str = "mimic::proprio";
/// Registry function ID for 4-knot reference motion goal (`[0, 3, 6, 9]`) + torso anchor orientation (`"goal"` group).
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

    register_fused_obs_compiler(Arc::new(try_compile_fused_tracking_obs));
}

struct FusedTrackingObs {
    history_group: Option<String>,
    goal_group: Option<String>,
    critic_group: Option<String>,
    command_name: Option<String>,
    joint_offset: Tensor<1>,
    torso_chain: Option<Tensor<2>>,
    nj: usize,
    torso_body_id: usize,
    torso_tracked: usize,
}

impl FusedObsEvaluator for FusedTrackingObs {
    fn compute_filtered(
        &self,
        view: &EnvView<'_>,
        _key: Key,
        skip_group: Option<&str>,
    ) -> LabResult<Option<BTreeMap<String, Tensor<2>>>> {
        let Some(fk) = view.kinematics_leaves()? else {
            return Ok(None);
        };
        let cmd = resolve_motion_cmd(view, self.command_name.as_deref())?;
        if cmd.has_vel_joints() {
            return Ok(None);
        }
        let want_history = self
            .history_group
            .as_deref()
            .is_some_and(|name| skip_group != Some(name));
        let want_goal = self
            .goal_group
            .as_deref()
            .is_some_and(|name| skip_group != Some(name));
        let want_critic = self
            .critic_group
            .as_deref()
            .is_some_and(|name| skip_group != Some(name));

        let sn = cmd.sensor_noise();
        let mirror_tables = cmd.mirror_tables();
        let torso_mirror_tracked =
            mirror_tables.map_or(self.torso_tracked, |t| t.torso_mirror_tracked());
        let inputs = surprise_engine::TrackingObsInputs {
            qpos: &view.next.qpos,
            qvel: &view.next.qvel,
            previous: &view.next.previous,
            bias: &view.next.bias,
            com: &view.next.com,
            friction: &view.next.friction,
            xpos: &fk.xpos,
            xquat: &fk.xquat,
            joint_offset: &self.joint_offset,
            ref_bodies_lib: &cmd.library().bodies,
            ref_qpos_lib: &cmd.library().qpos,
            ref_goal_lib: &cmd.library().goal,
            frames: cmd.frames_gpu(),
            clip_end: cmd.clip_end_table(),
            noise_keys: Some(cmd.noise_keys().as_u32_tensor()),
            mirrored: cmd.mirrored_gpu(),
            mirror_goal_perm: mirror_tables.map(|t| t.goal_perm()),
            mirror_goal_sign: mirror_tables.map(|t| t.goal_sign()),
            mirror_goal_bias: mirror_tables.map(|t| t.goal_bias()),
        };
        let cfg = surprise_engine::TrackingObsConfig {
            nj: self.nj,
            torso_body_id: self.torso_body_id,
            torso_tracked: self.torso_tracked,
            torso_mirror_tracked,
            goal_knots: 4,
            goal_stride: 3,
            obs_key: view.obs_key.words(),
            apply_train_noise: view.mode == Mode::Train,
            sn_joint_pos: sn.joint_pos,
            sn_joint_vel_ang_vel: sn.joint_vel_and_ang_vel,
            sn_gravity: sn.gravity,
            sn_prev_action: sn.previous_action,
            anchor_ori_noise: cmd.anchor_ori_noise(),
            want_history,
            want_goal,
            want_critic,
        };
        let Some(out) = surprise_engine::tracking_obs_forward(&inputs, &cfg) else {
            return Ok(None);
        };

        let mut batch = BTreeMap::new();
        if let (Some(name), Some(t)) = (&self.history_group, out.history) {
            batch.insert(name.clone(), t);
        }
        if let (Some(name), Some(t)) = (&self.goal_group, out.goal) {
            batch.insert(name.clone(), t);
        }
        if let (Some(name), Some(t)) = (&self.critic_group, out.critic) {
            batch.insert(name.clone(), t);
        }
        Ok(Some(batch))
    }

    fn vjp(
        &self,
        view: &EnvView<'_>,
        d_frames: &BTreeMap<String, Tensor<2>>,
    ) -> LabResult<Option<FusedObsVjp>> {
        if d_frames.is_empty() {
            return Ok(None);
        }
        let cmd = resolve_motion_cmd(view, self.command_name.as_deref())?;
        if cmd.has_vel_joints() {
            return Ok(None);
        }
        let mut d_history: Option<&Tensor<2>> = None;
        let mut d_goal: Option<&Tensor<2>> = None;
        for (name, grad) in d_frames {
            if self.history_group.as_deref() == Some(name.as_str()) {
                d_history = Some(grad);
            } else if self.goal_group.as_deref() == Some(name.as_str()) {
                d_goal = Some(grad);
            } else {
                // Critic or unrecognized group falls back cleanly to Burn autodiff.
                return Ok(None);
            }
        }
        let torso_mirror_tracked = cmd
            .mirror_tables()
            .map_or(self.torso_tracked, |t| t.torso_mirror_tracked());
        let inputs = surprise_engine::TrackingObsVjpInputs {
            qpos: &view.next.qpos,
            torso_chain: self.torso_chain.as_ref(),
            ref_bodies_lib: &cmd.library().bodies,
            frames: cmd.frames_gpu(),
            mirrored: cmd.mirrored_gpu(),
            d_history,
            d_goal,
            nj: self.nj,
            torso_tracked: self.torso_tracked,
            torso_mirror_tracked,
        };
        let Some(out) = surprise_engine::tracking_obs_vjp(&inputs) else {
            return Ok(None);
        };
        Ok(Some(FusedObsVjp {
            d_qpos: out.d_qpos,
            d_qvel: out.d_qvel,
            d_previous: out.d_previous,
            d_xpos: None,
            d_xquat: None,
            d_cvel: None,
            d_subtree_com: None,
        }))
    }
}

fn try_compile_fused_tracking_obs(
    ctx: &CompileContext<'_>,
    cfg: &ObservationManagerCfg,
) -> LabResult<Option<Arc<dyn FusedObsEvaluator>>> {
    if cfg.groups.is_empty() || ctx.model.tracked.is_empty() {
        return Ok(None);
    }
    let nj = ctx.model.joints();
    if nj == 0 || ctx.model.offset.len() != nj {
        return Ok(None);
    }

    let mut history_group: Option<String> = None;
    let mut goal_group: Option<String> = None;
    let mut critic_group: Option<String> = None;
    let mut command_name: Option<String> = None;
    let mut first_cmd_set = false;

    for grp in &cfg.groups {
        if grp.terms.len() != 1 {
            return Ok(None);
        }
        let term = &grp.terms[0];
        if term.noise != 0.0 || (term.scale - 1.0).abs() > 1e-6 || term.clip.is_some() {
            return Ok(None);
        }
        let p: MotionObsParams = match term.func.as_str() {
            FUNC_PROPRIO => {
                if history_group.is_some() {
                    return Ok(None);
                }
                history_group = Some(grp.name.clone());
                parse_params(FUNC_PROPRIO, &term.params)?
            }
            FUNC_MOTION_GOAL => {
                if goal_group.is_some() {
                    return Ok(None);
                }
                goal_group = Some(grp.name.clone());
                parse_params(FUNC_MOTION_GOAL, &term.params)?
            }
            FUNC_MOTION_CRITIC => {
                if critic_group.is_some() {
                    return Ok(None);
                }
                critic_group = Some(grp.name.clone());
                parse_params(FUNC_MOTION_CRITIC, &term.params)?
            }
            _ => return Ok(None),
        };
        if !first_cmd_set {
            command_name = p.command_name;
            first_cmd_set = true;
        } else if command_name != p.command_name {
            return Ok(None);
        }
    }

    let cmd = match command_name.as_deref() {
        Some(name) => ctx.commands.get::<MotionCommand>(name)?,
        None => match ctx.commands.first_of_type::<MotionCommand>() {
            Some((_, c)) => c,
            None => return Ok(None),
        },
    };
    if cmd.has_vel_joints() {
        return Ok(None);
    }
    if ctx.model.tracked.get(cmd.torso_tracked()) != Some(&ctx.model.torso) {
        return Ok(None);
    }

    let offset_vals: Vec<f32> = ctx.model.offset.iter().map(|&x| x as f32).collect();
    let joint_offset = Tensor::from_data(TensorData::new(offset_vals, [nj]), ctx.device);

    // Pack the short root-to-torso kinematic chain `[chain_len, 8]` so `tracking_obs_vjp`
    // folds torso orientation gradients directly into `d_qpos` without launching full-body
    // `kinematics_vjp`.
    let mut chain_ids = Vec::new();
    let mut cur = ctx.model.torso;
    while cur != 0 {
        chain_ids.push(cur);
        cur = ctx.model.links[cur].parent;
    }
    chain_ids.reverse();
    let torso_chain = if chain_ids.is_empty() {
        None
    } else {
        let mut chain_vals = Vec::with_capacity(chain_ids.len() * 8);
        for &id in &chain_ids {
            let link = &ctx.model.links[id];
            let rnorm = link
                .rotation
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let anorm = link
                .axis
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            chain_vals.push((id + 6) as f32);
            for v in link.rotation {
                chain_vals.push((v / rnorm) as f32);
            }
            for v in link.axis {
                chain_vals.push((v / anorm) as f32);
            }
        }
        Some(Tensor::from_data(
            TensorData::new(chain_vals, [chain_ids.len(), 8]),
            ctx.device,
        ))
    };

    Ok(Some(Arc::new(FusedTrackingObs {
        history_group,
        goal_group,
        critic_group,
        command_name,
        joint_offset,
        torso_chain,
        nj,
        torso_body_id: ctx.model.torso + 1,
        torso_tracked: cmd.torso_tracked(),
    })))
}
