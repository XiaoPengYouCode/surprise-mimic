//! High-level task workflows (`train_task`, `evaluate_task`, `record_task`) composing
//! [`surprise_lab::runtime`], [`surprise_rl::runner::OnPolicyRunner`], and task-specific hooks
//! or evaluation schedules.

use crate::registry::{ResolvedTask, ensure_terms_registered, resolve_task};
use crate::tracking::base_policy::BeniOnnxBase;
use crate::tracking::hooks::{
    TrackingHooks, disable_timeout_for_clip_eval, is_motion_tracking_cfg,
};
use crate::tracking::mdp::commands::{FUNC_MOTION, MotionCommand, MotionCommandParams};
use crate::tracking::motion::{Clip, MotionLibrary};
use crate::tracking::tracking_env_cfg::build_mimic_env_options;
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_kernel::random::Key;
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::commands::{
    JumpCommand, UniformVelocityCommand, VelocityCommandParams,
};
use surprise_lab::envs::{
    EnvBuildOptions, EnvState, ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, PhysicsBackend,
    VecEnv,
};
use surprise_lab::managers::{CustomTerms, TerrainSampler};
use surprise_lab::runtime::{RobotLoadSpec, SharedRuntime, build_shared_runtime};
use surprise_lab::terrains::TerrainCfg;
use surprise_lab::utils::geometry::{Kinematics, conjugate, part, rotate, unit_root, yaw};
use surprise_rl::collector::{BpttRolloutCollector, eval_act_step, init_hidden_opt};
use surprise_rl::config::{
    Dimensions, RunnerOverrides, TrainSchedule, policy_arch_label, policy_spec_for_env,
};
use surprise_rl::io::put_json;
use surprise_rl::runner::{BackendInfo, NoopHooks, OnPolicyRunner, TrainingHooks};
use surprise_rl::{Checkpoint, Learner, RobotMetadata};

/// Robot and task selection for training, evaluation, and recording.
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotConfig<'a> {
    pub task: Option<&'a str>,
    pub robot: Option<&'a str>,
    pub model_json: Option<&'a Path>,
    pub robot_config: Option<&'a Path>,
    pub base_policy: Option<&'a Path>,
    pub runner_overrides: RunnerOverrides,
}

impl RobotConfig<'_> {
    #[must_use]
    pub fn robot_name(&self) -> &str {
        self.robot.unwrap_or("g1")
    }

    #[must_use]
    pub fn load_spec(&self) -> RobotLoadSpec<'_> {
        RobotLoadSpec {
            robot: self.robot,
            model_json: self.model_json,
            robot_config: self.robot_config,
        }
    }
}

/// Training schedule plus robot/task selection used by [`train_task`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Schedule<'a> {
    pub seed: u64,
    pub chunk_rows: Option<usize>,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
    pub robot: RobotConfig<'a>,
}

impl Schedule<'_> {
    #[must_use]
    pub fn train_schedule(&self) -> TrainSchedule<'_> {
        TrainSchedule {
            seed: self.seed,
            chunk_rows: self.chunk_rows,
            resume: self.resume,
            init_policy: self.init_policy,
            until_update: self.until_update,
            worlds: self.worlds,
            horizon: self.horizon,
            regression_rows: self.regression_rows,
        }
    }
}

/// Applies `--mirror` / `--mirror-prob` overrides onto any `"mimic::motion"` command terms.
pub fn apply_mirror_override(
    overrides: &RunnerOverrides,
    env_cfg: &mut ManagerBasedRlEnvCfg,
) -> Result<()> {
    let Some(prob) = overrides.mirror_prob else {
        return Ok(());
    };
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(Error::Invalid(format!(
            "mirror_prob must be finite and within [0.0, 1.0], got {prob}"
        )));
    }
    let mut applied = false;
    for term in &mut env_cfg.commands.terms {
        if term.func == FUNC_MOTION {
            let mut params: MotionCommandParams =
                serde_json::from_value(term.params.clone()).unwrap_or_default();
            params.mirror_prob = prob;
            term.params = serde_json::to_value(&params)?;
            applied = true;
        }
    }
    if !applied {
        return Err(Error::Invalid(
            "--mirror / --mirror-prob requires a motion-tracking task with a `mimic::motion` command term"
                .into(),
        ));
    }
    Ok(())
}

fn forest_backend_info(forest: &ForestEngine) -> BackendInfo {
    BackendInfo {
        label: format!("SurpriseEngine Forest CubeCL Metal ({})", forest.robot_id()),
        robot_metadata: RobotMetadata {
            robot_id: forest.robot_id().to_owned(),
            model_hash: forest.model_hash().to_owned(),
            layout_hash: forest.layout_hash().to_owned(),
            substeps: forest.substeps(),
        },
    }
}

struct MotionEvalRuntime {
    device: Device,
    shared: SharedRuntime,
    library: Arc<MotionLibrary>,
    base_policy: Option<Arc<BeniOnnxBase>>,
}

impl MotionEvalRuntime {
    fn build_env(
        self,
        num_envs: usize,
        seed: u64,
        custom: CustomTerms,
    ) -> Result<(
        Device,
        ManagerBasedRlEnv<Arc<ForestEngine>>,
        Arc<MotionLibrary>,
    )> {
        let mut options = build_mimic_env_options(
            Arc::clone(&self.library),
            &self.shared.model,
            &self.device,
            self.base_policy,
            Some(self.shared.forest.clone()),
        )?;
        options.custom = custom;
        let env = ManagerBasedRlEnv::with_options(
            self.shared.forest,
            self.shared.model,
            self.shared.env_cfg,
            num_envs,
            Mode::Eval,
            seed,
            &self.device,
            options,
        )?;
        Ok((self.device, env, self.library))
    }
}

fn load_motion_eval_runtime(
    data: Option<&Path>,
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
) -> Result<MotionEvalRuntime> {
    ensure_terms_registered();
    let shared = build_shared_runtime(robot.load_spec(), env_cfg, true, |cfg| {
        apply_mirror_override(&robot.runner_overrides, cfg)
            .map_err(|e| surprise_lab::Error::Invalid(e.to_string()))
    })?;
    let data_dir = data.ok_or_else(|| {
        Error::Invalid(format!(
            "motion-tracking task `{}` requires a motion data directory (--data)",
            shared.env_cfg.task_id
        ))
    })?;
    let library = Arc::new(MotionLibrary::load_for_model(
        data_dir,
        &shared.model,
        &shared.device,
    )?);
    let base_policy = if let Some(onnx_path) = robot.base_policy {
        Some(Arc::new(BeniOnnxBase::load(
            onnx_path,
            &shared.model,
            &shared.engine_model,
            &shared.device,
        )?))
    } else {
        None
    };
    let device = shared.device.clone();
    Ok(MotionEvalRuntime {
        device,
        shared,
        library,
        base_policy,
    })
}

fn build_env_runtime_with_base(
    data: Option<&Path>,
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    num_envs: usize,
    mode: Mode,
    seed: u64,
    custom: CustomTerms,
) -> Result<(
    Device,
    ManagerBasedRlEnv<Arc<ForestEngine>>,
    Option<Arc<BeniOnnxBase>>,
)> {
    ensure_terms_registered();
    let play = mode == Mode::Eval;
    let shared = build_shared_runtime(robot.load_spec(), env_cfg, play, |cfg| {
        apply_mirror_override(&robot.runner_overrides, cfg)
            .map_err(|e| surprise_lab::Error::Invalid(e.to_string()))
    })?;
    let (options, base_policy) = if is_motion_tracking_cfg(&shared.env_cfg) {
        let data_dir = data.ok_or_else(|| {
            Error::Invalid(format!(
                "motion-tracking task `{}` requires a motion data directory (--data)",
                shared.env_cfg.task_id
            ))
        })?;
        let library = MotionLibrary::load_for_model(data_dir, &shared.model, &shared.device)?;
        let base_policy = if let Some(onnx_path) = robot.base_policy {
            Some(Arc::new(BeniOnnxBase::load(
                onnx_path,
                &shared.model,
                &shared.engine_model,
                &shared.device,
            )?))
        } else {
            None
        };
        let mut options = build_mimic_env_options(
            Arc::new(library),
            &shared.model,
            &shared.device,
            base_policy.clone(),
            Some(shared.forest.clone()),
        )?;
        options.custom = custom;
        (options, base_policy)
    } else {
        (
            EnvBuildOptions {
                forest: Some(shared.forest.clone()),
                custom,
                ..EnvBuildOptions::default()
            },
            None,
        )
    };
    let device = shared.device;
    let env = ManagerBasedRlEnv::with_options(
        shared.forest,
        shared.model,
        shared.env_cfg,
        num_envs,
        mode,
        seed,
        &device,
        options,
    )?;
    Ok((device, env, base_policy))
}

fn velocity_command_params(env_cfg: &ManagerBasedRlEnvCfg) -> Option<VelocityCommandParams> {
    env_cfg
        .commands
        .terms
        .iter()
        .find(|c| c.func == surprise_lab::envs::mdp::commands::FUNC_VELOCITY_2D)
        .and_then(|c| serde_json::from_value(c.params.clone()).ok())
}

fn command_funcs(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<String> {
    env_cfg
        .commands
        .terms
        .iter()
        .map(|c| c.func.clone())
        .collect()
}

fn base_velocity_2d(state: &EnvState) -> (Tensor<2>, Tensor<1>) {
    let q_root = unit_root(&state.qpos);
    let v_body = rotate(&conjugate(&yaw(&q_root)), &part(&state.qvel, 0, 3));
    let v_xy = part(&v_body, 0, 2);
    let wz = part(&state.qvel, 5, 1).squeeze_dim::<1>(1);
    (v_xy, wz)
}

fn root_height_above_ground(qpos: &Tensor<2>, terrain: Option<&TerrainSampler>) -> Tensor<1> {
    let z = part(qpos, 2, 1);
    match terrain {
        Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
        None => z.squeeze_dim::<1>(1),
    }
}

fn compute_min_foot_clearance(
    qpos: &Tensor<2>,
    model: &Model,
    terrain: Option<&TerrainSampler>,
    device: &Device,
) -> Option<Tensor<1>> {
    if model.feet().is_empty() {
        return None;
    }
    let ground_z = terrain.map(|t| t.root_ground_z(qpos).squeeze_dim::<1>(1));
    let mut min_z: Option<Tensor<1>> = None;
    for foot in model.feet() {
        let mid = [
            (0.5 * (foot.points[0][0] + foot.points[1][0])) as f32,
            (0.5 * (foot.points[0][1] + foot.points[1][1])) as f32,
            (0.5 * (foot.points[0][2] + foot.points[1][2])) as f32,
        ];
        let chain = Kinematics::chain(model, foot.body, device);
        let mid_t = Tensor::from_data(TensorData::new(mid.to_vec(), [1, 3]), device);
        let (pos, q) = Kinematics::eval_chain(qpos, &chain);
        let world_pt = pos + rotate(&q, &mid_t);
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

fn trigger_jump<B: PhysicsBackend>(env: &mut ManagerBasedRlEnv<B>, target_h: f32) -> Result<()> {
    let n = env.num_envs();
    let device = env.device().clone();
    let (_, jump) = env
        .commands_mut()
        .first_of_type_mut::<JumpCommand>()
        .ok_or_else(|| Error::Invalid("missing JumpCommand in jump environment".into()))?;
    let active = Tensor::<1, Bool>::from_data(TensorData::new(vec![true; n], [n]), &device);
    let target = Tensor::<1>::from_data(TensorData::new(vec![target_h; n], [n]), &device);
    jump.set_trigger(active, target)?;
    Ok(())
}

/// Trains or resumes a policy for any registered task.
pub fn train_task(
    data: Option<&Path>,
    output_root: Option<&Path>,
    schedule: Schedule<'_>,
) -> Result<()> {
    let resolved = resolve_task(
        schedule.robot.task,
        schedule.robot.robot_name(),
        false,
        schedule.init_policy.is_some(),
        schedule.until_update,
    )?;
    let default_robot = resolved.default_robot.clone();
    let resolved_output = output_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| resolved.runner_cfg.default_output_root(&resolved.task_id));
    let resolved_data = resolved.runner_cfg.resolve_data_dir(data);
    let schedule = Schedule {
        robot: RobotConfig {
            robot: schedule.robot.robot.or(Some(default_robot.as_str())),
            ..schedule.robot
        },
        ..schedule
    };
    train_impl(
        Some(&resolved_data),
        &resolved_output,
        schedule,
        resolved,
        CustomTerms::default(),
    )
}

/// Trains or resumes a policy using an already-resolved [`ResolvedTask`] and optional [`CustomTerms`].
pub fn train_with_custom_task(
    output_root: &Path,
    schedule: Schedule<'_>,
    resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    train_impl(None, output_root, schedule, resolved, custom)
}

fn train_impl(
    data: Option<&Path>,
    output_root: &Path,
    schedule: Schedule<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    if is_motion {
        if !schedule.robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
    } else {
        schedule
            .robot
            .runner_overrides
            .apply(&mut resolved.runner_cfg);
    }
    apply_mirror_override(&schedule.robot.runner_overrides, &mut resolved.env_cfg)?;

    let chunk_rows = schedule
        .chunk_rows
        .unwrap_or(resolved.runner_cfg.chunk_rows);
    if !(1..=16384).contains(&chunk_rows) {
        return Err(Error::InvalidSchedule {
            field: "chunk_rows",
            reason: "must be in 1..=16384".into(),
        });
    }

    let train_sched = schedule.train_schedule();
    let default_dims = Dimensions {
        worlds: resolved.runner_cfg.worlds,
        horizon: resolved.runner_cfg.horizon,
        regression_rows: resolved.runner_cfg.regression_rows,
    };
    let dims = if is_motion && let Some(resume_path) = schedule.resume {
        let ckpt = Checkpoint::open(resume_path)?;
        let ckpt_dims = Dimensions {
            worlds: ckpt.scalar("worlds")?,
            horizon: ckpt.scalar("horizon")?,
            regression_rows: ckpt.scalar("regression_rows")?,
        };
        if train_sched.dimensions(ckpt_dims)? != ckpt_dims {
            return Err(Error::InvalidSchedule {
                field: "resume",
                reason: "requires the checkpoint window and actor regression dimensions".into(),
            });
        }
        ckpt_dims
    } else {
        train_sched.dimensions(default_dims)?
    };
    resolved.env_cfg.scene.num_envs = dims.worlds;

    let (device, mut env, base_policy) = build_env_runtime_with_base(
        data,
        schedule.robot,
        resolved.env_cfg,
        dims.worlds,
        Mode::Train,
        schedule.seed,
        custom,
    )?;
    let backend_info = forest_backend_info(env.backend());

    let mut hooks: Box<dyn TrainingHooks<Arc<ForestEngine>>> =
        if env.commands().first_of_type::<MotionCommand>().is_some() {
            Box::new(TrackingHooks::from_env(&env, schedule.seed, base_policy)?)
        } else {
            Box::new(NoopHooks)
        };

    OnPolicyRunner::run(
        &mut env,
        &resolved.task_id,
        &resolved.runner_cfg,
        &train_sched,
        dims,
        chunk_rows,
        &backend_info,
        output_root,
        &device,
        hooks.as_mut(),
        |forest| forest.drop_work_scratch(),
        |forest| forest.release_scratch(),
    )?;
    Ok(())
}

fn eval_command_grid(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<(&'static str, [f32; 3])> {
    let Some(params) = velocity_command_params(env_cfg) else {
        return [
            "nominal_0",
            "nominal_1",
            "nominal_2",
            "nominal_3",
            "nominal_4",
            "nominal_5",
            "nominal_6",
            "nominal_7",
        ]
        .into_iter()
        .map(|name| (name, [0.0, 0.0, 0.0]))
        .collect();
    };
    let vx = params.lin_vel_x;
    let vy = params.lin_vel_y;
    let wz = params.ang_vel_z;
    let mut cmds = vec![
        ("stand", [0.0, 0.0, 0.0]),
        ("fwd_slow", [vx[1] * 0.4, 0.0, 0.0]),
        ("fwd_fast", [vx[1] * 0.75, 0.0, 0.0]),
        ("backward", [vx[0] * 0.5, 0.0, 0.0]),
        ("turn_left", [0.0, 0.0, wz[1] * 0.6]),
        ("turn_right", [0.0, 0.0, wz[0] * 0.6]),
        ("arc_left", [vx[1] * 0.5, 0.0, wz[1] * 0.5]),
        ("arc_right", [vx[1] * 0.5, 0.0, wz[0] * 0.5]),
    ];
    if (vy[1] - vy[0]).abs() > 1e-3 {
        cmds.push(("strafe_left", [0.0, vy[1] * 0.6, 0.0]));
        cmds.push(("strafe_right", [0.0, vy[0] * 0.6, 0.0]));
    }
    cmds
}

/// Evaluates a saved policy for any registered task.
pub fn evaluate_task(
    data: Option<&Path>,
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
) -> Result<()> {
    let resolved = resolve_task(robot.task, robot.robot_name(), true, false, None)?;
    let default_robot = resolved.default_robot.clone();
    let resolved_data = resolved.runner_cfg.resolve_data_dir(data);
    let robot = RobotConfig {
        robot: robot.robot.or(Some(default_robot.as_str())),
        ..robot
    };
    evaluate_impl(
        Some(&resolved_data),
        checkpoint,
        output,
        robot,
        resolved,
        CustomTerms::default(),
    )
}

fn evaluate_impl(
    data: Option<&Path>,
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    apply_mirror_override(&robot.runner_overrides, &mut resolved.env_cfg)?;
    if is_motion {
        if !robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
        disable_timeout_for_clip_eval(&mut resolved.env_cfg);
        let runtime = load_motion_eval_runtime(data, robot, resolved.env_cfg)?;
        let clips = runtime.library.clips.clone();
        if clips.is_empty() {
            return Err(Error::Invalid(
                "no motion clips available for evaluation".into(),
            ));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid(
                "motion clips contain no evaluation steps".into(),
            ));
        }
        let (device, mut env, _library) = runtime.build_env(starts.len(), 1, custom)?;
        env.set_auto_reset(false);
        env.set_skip_critic_obs(true);
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                Error::Invalid("missing MotionCommand in motion-tracking eval env".into())
            })?;
        let eval_mirrored = mc.mirror_prob() >= 1.0;
        if eval_mirrored {
            let n = starts.len();
            mc.set_starts_with_mirror(starts, vec![true; n])?;
        } else {
            mc.set_starts(starts)?;
        }

        let spec = policy_spec_for_env(&env, &resolved.runner_cfg)?;
        let info = forest_backend_info(env.backend());
        let meta = info.robot_metadata;
        let backend_label = info.label;
        let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
        learner.load_policy(checkpoint)?;
        let mut hidden = init_hidden_opt(&learner, env.num_envs(), &device)?;

        let collector = BpttRolloutCollector::new(horizon_usize)?;
        let summary =
            collector.eval_episode(&mut env, |obs| eval_act_step(&learner, obs, &mut hidden))?;

        let per_clip: Vec<_> = clips
            .iter()
            .zip(&summary.world_steps)
            .zip(&summary.world_terminated)
            .zip(&summary.world_returns)
            .map(|(((clip, &steps), &terminated), &ret)| {
                let reference_steps = clip.frames.saturating_sub(1);
                let survived = !terminated;
                let alive_frac = f64::from(steps) / f64::from(reference_steps.max(1));
                json!({
                    "clip": clip.name,
                    "steps": steps,
                    "reference_steps": reference_steps,
                    "alive_frac": alive_frac,
                    "survived": survived,
                    "return": ret,
                })
            })
            .collect();

        return Ok(put_json(
            output,
            &json!({
                "backend": backend_label,
                "device": "metal",
                "task_id": env.env_cfg().task_id,
                "mirrored": eval_mirrored,
                "commands": command_funcs(env.env_cfg()),
                "policy_arch": policy_arch_label(learner.spec().arch()),
                "robot_id": meta.robot_id,
                "model_hash": meta.model_hash,
                "layout_hash": meta.layout_hash,
                "substeps": meta.substeps,
                "horizon": horizon_usize,
                "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
                "summary": {
                    "clips": clips.len(),
                    "survival_rate": summary.survival_rate,
                    "mean_episode_return": summary.mean_episode_return,
                    "mean_step_reward": summary.mean_step_reward,
                    "terminated_count": summary.terminated_count,
                    "truncated_count": summary.truncated_count,
                },
                "survival_rate": summary.survival_rate,
                "mean_episode_return": summary.mean_episode_return,
                "mean_step_reward": summary.mean_step_reward,
                "terminated_count": summary.terminated_count,
                "truncated_count": summary.truncated_count,
                "metrics": summary.metrics,
                "per_clip": per_clip,
            }),
        )?);
    }

    robot.runner_overrides.apply(&mut resolved.runner_cfg);
    let grid = eval_command_grid(&resolved.env_cfg);
    let n = grid.len();
    let (device, mut env, _) = build_env_runtime_with_base(
        data,
        robot,
        resolved.env_cfg,
        n,
        Mode::Eval,
        1,
        custom.clone(),
    )?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let spec = policy_spec_for_env(&env, &resolved.runner_cfg)?;
    let info = forest_backend_info(env.backend());
    let meta = info.robot_metadata;
    let backend_label = info.label;
    let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
    learner.load_policy(checkpoint)?;

    let has_vel = env
        .commands()
        .first_of_type::<UniformVelocityCommand>()
        .is_some();
    let has_jump = env.commands().first_of_type::<JumpCommand>().is_some();

    if let TerrainCfg::Generator(gen_cfg) = &env.env_cfg().terrain
        && gen_cfg.curriculum
        && gen_cfg.num_rows > 1
    {
        env.set_terrain_level_all(gen_cfg.num_rows - 1);
    }
    let init_obs = if has_vel {
        let flat: Vec<f32> = grid.iter().flat_map(|(_, c)| *c).collect();
        let cmd_tensor = Tensor::from_data(TensorData::new(flat, [n, 3]), &device);
        env.reset_with_velocity_commands(cmd_tensor, None)?
    } else {
        env.reset(None)?
    };
    let mut hidden = init_hidden_opt(&learner, n, &device)?;

    let horizon = env.env_cfg().sim.resolved_eval_horizon();
    let mut lin_sq_sum = vec![0.0f64; n];
    let mut ang_sq_sum = vec![0.0f64; n];
    let collector = BpttRolloutCollector::new(horizon)?;
    let summary = collector.eval_from_obs_with_hook(
        &mut env,
        init_obs,
        |obs| eval_act_step(&learner, obs, &mut hidden),
        |env_ref, live| {
            let (v_xy, wz) = base_velocity_2d(env_ref.state());
            let vel = Tensor::cat(vec![v_xy, wz.unsqueeze_dim::<2>(1)], 1)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            if vel.len() != n * 3 {
                return Err(surprise_rl::Error::Invalid(format!(
                    "velocity eval readback length mismatch for {n} envs"
                )));
            }
            for i in 0..n {
                if !live[i] {
                    continue;
                }
                let cmd = grid[i].1;
                let dx = f64::from(vel[3 * i] - cmd[0]);
                let dy = f64::from(vel[3 * i + 1] - cmd[1]);
                let dw = f64::from(vel[3 * i + 2] - cmd[2]);
                lin_sq_sum[i] += dx * dx + dy * dy;
                ang_sq_sum[i] += dw * dw;
            }
            Ok(())
        },
    )?;

    let per_command: Vec<_> = (0..n)
        .map(|i| {
            let steps_i = usize::try_from(summary.world_steps[i]).unwrap_or(0);
            let denom = steps_i.max(1) as f64;
            json!({
                "name": grid[i].0,
                "command": grid[i].1,
                "steps": steps_i,
                "fell": summary.world_terminated[i],
                "mean_step_reward": summary.world_returns[i] / denom,
                "lin_vel_rmse": (lin_sq_sum[i] / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum[i] / denom).sqrt(),
            })
        })
        .collect();
    let survived = n.saturating_sub(summary.terminated_count);
    let total_steps: u64 = summary.world_steps.iter().map(|&s| u64::from(s)).sum();
    let denom = total_steps.max(1) as f64;
    let task_id = env.env_cfg().task_id.clone();
    let cmds = command_funcs(env.env_cfg());

    let jump_eval = if has_jump {
        let scenarios: [(&str, [f32; 3], usize, f32, usize); 4] = [
            ("stand_jump_025", [0.0, 0.0, 0.0], 25, 0.25, 120),
            ("stand_jump_038", [0.0, 0.0, 0.0], 25, 0.38, 120),
            ("run_jump_032", [0.70, 0.0, 0.0], 40, 0.32, 140),
            ("back_jump_025", [-0.50, 0.0, 0.0], 40, 0.25, 140),
        ];
        let mut results = Vec::with_capacity(scenarios.len());
        let dur = env
            .commands()
            .first_of_type::<JumpCommand>()
            .map_or(50, |(_, j)| j.cfg().active_steps as usize);
        let nominal_z = env.nominal_z();
        let terrain_sampler = env
            .generated_terrain()
            .map(|t| TerrainSampler::from_generated(t, &device))
            .transpose()?;
        let mut j_env = ManagerBasedRlEnv::with_options(
            env.backend().clone(),
            env.model().clone(),
            env.env_cfg().clone(),
            1,
            Mode::Eval,
            7,
            &device,
            EnvBuildOptions {
                forest: Some(env.backend().clone()),
                custom,
                ..EnvBuildOptions::default()
            },
        )?
        .with_auto_reset(false);
        j_env.set_skip_critic_obs(true);
        for (name, cmd, trigger_step, target_h, total_h) in scenarios {
            let mut j_obs = if has_vel {
                let cmd_t = Tensor::from_data(TensorData::new(cmd.to_vec(), [1, 3]), &device);
                j_env.reset_with_velocity_commands(cmd_t, None)?
            } else {
                j_env.reset(None)?
            };
            let mut j_hidden = init_hidden_opt(&learner, 1, &device)?;
            let mut min_crouch_z = f64::INFINITY;
            let mut peak_z = f64::NEG_INFINITY;
            let mut max_foot_clear = f64::NEG_INFINITY;
            let mut airborne_steps = 0usize;
            let mut post_z_sum = 0.0f64;
            let mut post_z_cnt = 0usize;
            let mut did_fall = false;
            for step in 0..total_h {
                if step == trigger_step {
                    trigger_jump(&mut j_env, target_h)?;
                    j_obs = j_env.refresh_current_obs(Key::seed(step as u64))?;
                }
                let act = eval_act_step(&learner, &j_obs, &mut j_hidden)?;
                let out = j_env.step(&act)?;
                let rel_z = root_height_above_ground(&j_env.state().qpos, terrain_sampler.as_ref());
                let clear_opt = if step >= trigger_step && step < trigger_step + dur {
                    compute_min_foot_clearance(
                        &j_env.state().qpos,
                        j_env.model(),
                        terrain_sampler.as_ref(),
                        &device,
                    )
                } else {
                    None
                };
                let mut parts = vec![rel_z, out.terminated.float()];
                let has_clear = if let Some(clear_t) = clear_opt {
                    parts.push(clear_t);
                    true
                } else {
                    false
                };
                let expected_len = if has_clear { 3 } else { 2 };
                let packed = Tensor::cat(parts, 0)
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                if packed.len() != expected_len {
                    return Err(Error::Invalid(format!(
                        "jump eval step readback length mismatch: expected {expected_len}, got {}",
                        packed.len()
                    )));
                }
                let z = f64::from(packed[0]);
                if step >= trigger_step && step < trigger_step + (dur * 2 / 5) {
                    min_crouch_z = min_crouch_z.min(z);
                }
                if step >= trigger_step && step < trigger_step + dur {
                    peak_z = peak_z.max(z);
                    if has_clear {
                        let c = f64::from(packed[2]);
                        max_foot_clear = max_foot_clear.max(c);
                        if c > 0.015 {
                            airborne_steps += 1;
                        }
                    }
                }
                if step >= trigger_step + dur + 15 {
                    post_z_sum += z;
                    post_z_cnt += 1;
                }
                if packed[1] > 0.5 {
                    did_fall = true;
                    break;
                }
                j_obs = out.obs;
            }
            let target_z = nominal_z + f64::from(target_h);
            results.push(json!({
                "name": name,
                "command": cmd,
                "target_height": target_h,
                "target_z": target_z,
                "pre_crouch_min_z": if min_crouch_z.is_finite() { min_crouch_z } else { 0.0 },
                "peak_z": if peak_z.is_finite() { peak_z } else { 0.0 },
                "max_foot_clearance_m": if max_foot_clear.is_finite() { max_foot_clear } else { 0.0 },
                "airborne_steps": airborne_steps,
                "apex_z_err": if peak_z.is_finite() { (peak_z - target_z).abs() } else { target_z },
                "post_land_z": if post_z_cnt > 0 { post_z_sum / post_z_cnt as f64 } else { 0.0 },
                "fell": did_fall,
            }));
        }
        Some(results)
    } else {
        None
    };

    let mut report = json!({
        "backend": backend_label,
        "device": "metal",
        "task_id": task_id,
        "commands": cmds,
        "policy_arch": policy_arch_label(learner.spec().arch()),
        "robot_id": meta.robot_id,
        "model_hash": meta.model_hash,
        "layout_hash": meta.layout_hash,
        "substeps": meta.substeps,
        "horizon": horizon,
        "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
        "summary": {
            "commands": n,
            "survived": survived,
            "alive_frac": summary.survival_rate,
            "mean_steps": total_steps as f64 / n as f64,
            "mean_episode_return": summary.mean_episode_return,
            "mean_step_reward": summary.mean_step_reward,
            "lin_vel_rmse": (lin_sq_sum.iter().sum::<f64>() / denom).sqrt(),
            "ang_vel_rmse": (ang_sq_sum.iter().sum::<f64>() / denom).sqrt(),
        },
        "per_command": per_command,
        "metrics": summary.metrics,
    });
    if let Some(jumps) = jump_eval {
        report["jump_eval"] = json!(jumps);
    }
    Ok(put_json(output, &report)?)
}

fn jump_showcase_schedule() -> (Vec<[f32; 3]>, Vec<Option<f32>>) {
    let mut cmds = Vec::with_capacity(695);
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 325));
    cmds.extend(std::iter::repeat_n([0.75, 0.0, 0.0], 160));
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 210));
    let mut triggers = vec![None; cmds.len()];
    triggers[75] = Some(0.25);
    triggers[200] = Some(0.38);
    triggers[400] = Some(0.32);
    triggers[550] = Some(0.30);
    (cmds, triggers)
}

fn single_command_clip_schedule(cmd: [f32; 3], total_horizon: usize) -> Vec<[f32; 3]> {
    let total = total_horizon.max(1);
    let active_steps = (total.saturating_mul(3) / 5).clamp(1, total);
    let brake_steps = total.saturating_sub(active_steps);
    let mut cmds = Vec::with_capacity(total);
    cmds.extend(std::iter::repeat_n(cmd, active_steps));
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], brake_steps));
    cmds
}

fn showcase_schedule(env_cfg: &ManagerBasedRlEnvCfg) -> Vec<(&'static str, usize, [f32; 3])> {
    let Some(params) = velocity_command_params(env_cfg) else {
        let horizon = env_cfg.sim.resolved_eval_horizon();
        return vec![("nominal", horizon, [0.0, 0.0, 0.0])];
    };
    let vx = params.lin_vel_x;
    let wz = params.ang_vel_z;
    vec![
        ("stand_init", 100, [0.0, 0.0, 0.0]),
        ("fwd_fast", 175, [vx[1] * 0.75, 0.0, 0.0]),
        ("brake_stand", 100, [0.0, 0.0, 0.0]),
        ("backward", 150, [vx[0] * 0.55, 0.0, 0.0]),
        ("turn_left", 100, [0.0, 0.0, wz[1] * 0.75]),
        ("turn_right", 100, [0.0, 0.0, wz[0] * 0.75]),
        ("arc_left", 175, [vx[1] * 0.60, 0.0, wz[1] * 0.60]),
        ("arc_right", 175, [vx[1] * 0.60, 0.0, wz[0] * 0.60]),
        ("final_brake_tail", 100, [0.0, 0.0, 0.0]),
    ]
}

type RecordSeq = (String, Vec<[f32; 3]>, Option<usize>, Vec<Option<f32>>);

fn expand_rough_columns(
    terrain: &TerrainCfg,
    cmds: Vec<[f32; 3]>,
    triggers: Vec<Option<f32>>,
) -> Vec<RecordSeq> {
    let TerrainCfg::Generator(gen_cfg) = terrain else {
        return vec![("01_flat".into(), cmds, None, triggers)];
    };
    let last_row = gen_cfg.num_rows.saturating_sub(1);
    let total_prop: f32 = gen_cfg.sub_terrains.iter().map(|s| s.proportion).sum();
    (0..gen_cfg.num_cols)
        .map(|col| {
            let frac = (col as f32 + 0.5) / (gen_cfg.num_cols as f32);
            let mut acc = 0.0f32;
            let mut label = gen_cfg.sub_terrains[0].name.as_str();
            for entry in &gen_cfg.sub_terrains {
                acc += entry.proportion / total_prop;
                if frac <= acc + 1e-6 {
                    label = entry.name.as_str();
                    break;
                }
            }
            let tile_idx = last_row * gen_cfg.num_cols + col;
            (
                format!("{:02}_{label}", col + 1),
                cmds.clone(),
                Some(tile_idx),
                triggers.clone(),
            )
        })
        .collect()
}

/// Records reference and policy poses for selected clips across any registered task.
pub fn record_task(
    data: Option<&Path>,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
) -> Result<()> {
    let resolved = resolve_task(robot.task, robot.robot_name(), true, false, None)?;
    let default_robot = resolved.default_robot.clone();
    let resolved_data = resolved.runner_cfg.resolve_data_dir(data);
    let robot = RobotConfig {
        robot: robot.robot.or(Some(default_robot.as_str())),
        ..robot
    };
    record_impl(
        Some(&resolved_data),
        checkpoint,
        names,
        output,
        follow,
        robot,
        resolved,
        CustomTerms::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn record_impl(
    data: Option<&Path>,
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
    mut resolved: ResolvedTask,
    custom: CustomTerms,
) -> Result<()> {
    let is_motion = is_motion_tracking_cfg(&resolved.env_cfg);
    apply_mirror_override(&robot.runner_overrides, &mut resolved.env_cfg)?;
    if is_motion {
        if !robot.runner_overrides.is_empty() {
            return Err(Error::UnsupportedRunnerOverride {
                task_id: resolved.task_id,
            });
        }
        disable_timeout_for_clip_eval(&mut resolved.env_cfg);
        let runtime = load_motion_eval_runtime(data, robot, resolved.env_cfg)?;
        let mut clips = Vec::new();
        for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let clip = runtime
                .library
                .clips
                .iter()
                .find(|clip| clip.name == name)
                .ok_or_else(|| Error::Invalid(format!("unknown clip {name}")))?;
            if clips.iter().any(|other: &Clip| other.name == name) {
                return Err(Error::Invalid(format!("duplicate clip {name}")));
            }
            clips.push(clip.clone());
        }
        if clips.is_empty() {
            return Err(Error::Invalid("empty clip list".into()));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let clip_frames: Vec<usize> = clips
            .iter()
            .map(|c| usize::try_from(c.frames))
            .collect::<std::result::Result<_, _>>()?;
        let horizon = clips
            .iter()
            .map(|c| c.frames.saturating_sub(1))
            .max()
            .unwrap_or(0);
        let horizon_usize = usize::try_from(horizon)?;
        if horizon_usize == 0 {
            return Err(Error::Invalid("empty recording horizon".into()));
        }
        let num_clips = starts.len();
        let (device, mut env, library) = runtime.build_env(num_clips, 1, custom)?;
        let nq = env.model().qpos();
        env.set_auto_reset(false);
        env.set_skip_critic_obs(true);
        let spec = policy_spec_for_env(&env, &resolved.runner_cfg)?;
        let meta = forest_backend_info(env.backend()).robot_metadata;
        let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
        learner.load_policy(checkpoint)?;
        let hz = (1.0 / env.env_cfg().sim.control_dt).round().max(1.0) as u64;
        let task_id = env.env_cfg().task_id.clone();
        fs::create_dir_all(output)?;

        let (record_mirrored, mirror_tables) = {
            let (_, mc) = env
                .commands_mut()
                .first_of_type_mut::<MotionCommand>()
                .ok_or_else(|| {
                    Error::Invalid("missing MotionCommand in motion-tracking record env".into())
                })?;
            let mirrored = mc.mirror_prob() >= 1.0;
            if mirrored {
                let n = starts.len();
                mc.set_starts_with_mirror(starts, vec![true; n])?;
            } else {
                mc.set_starts(starts)?;
            }
            (
                mirrored,
                mirrored.then(|| mc.mirror_tables().cloned()).flatten(),
            )
        };
        let mut obs = env.reset(None)?;
        let _ = env.drain_metrics();
        let mut hidden = init_hidden_opt(&learner, num_clips, &device)?;

        let mut actual: Vec<Vec<Vec<f32>>> = clip_frames
            .iter()
            .map(|&frames| Vec::with_capacity(frames.max(1)))
            .collect();
        let mut live: Vec<bool> = clips.iter().map(|c| c.frames > 1).collect();
        let mut steps = vec![0u32; num_clips];
        let mut terminated = vec![false; num_clips];
        let mut returns = vec![0.0_f64; num_clips];

        let expected_qpos_len = num_clips
            .checked_mul(nq)
            .ok_or_else(|| Error::Invalid("recording qpos buffer size overflow".into()))?;
        let initial_qpos = env
            .current_qpos()
            .clone()
            .try_into_data()?
            .try_into_vec::<f32>()?;
        if initial_qpos.len() != expected_qpos_len {
            return Err(Error::Invalid(format!(
                "expected {expected_qpos_len} initial qpos entries for {num_clips} clips, got {}",
                initial_qpos.len()
            )));
        }
        for (poses, row) in actual.iter_mut().zip(initial_qpos.chunks_exact(nq)) {
            poses.push(row.to_vec());
        }

        let stride = nq
            .checked_add(3)
            .ok_or_else(|| Error::Invalid("recording step stride overflow".into()))?;
        let expected_packed_len = num_clips
            .checked_mul(stride)
            .ok_or_else(|| Error::Invalid("recording step buffer size overflow".into()))?;

        for _ in 0..horizon_usize {
            let action = eval_act_step(&learner, &obs, &mut hidden)?;
            let out = env.step(&action)?;
            if out.reward.dims() != [num_clips]
                || out.terminated.dims() != [num_clips]
                || out.truncated.dims() != [num_clips]
                || env.current_qpos().dims() != [num_clips, nq]
            {
                return Err(Error::Invalid(format!(
                    "batched ManagerBasedRlEnv step output shape mismatch for {num_clips} clips"
                )));
            }
            let packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                    out.truncated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != expected_packed_len {
                return Err(Error::Invalid(format!(
                    "expected {expected_packed_len} packed step entries for {num_clips} clips, got {}",
                    packed.len()
                )));
            }
            for (i, row) in packed.chunks_exact(stride).enumerate() {
                let qpos_row = &row[..nq];
                let rew = row[nq];
                let term = row[nq + 1] > 0.5;
                let trunc = row[nq + 2] > 0.5;
                if (follow && actual[i].len() < clip_frames[i]) || live[i] {
                    actual[i].push(qpos_row.to_vec());
                }
                if live[i] {
                    steps[i] += 1;
                    returns[i] += f64::from(rew);
                    if term {
                        terminated[i] = true;
                        live[i] = false;
                    } else if trunc {
                        live[i] = false;
                    }
                }
            }
            obs = out.obs;
            if !follow && !live.iter().any(|&v| v) {
                break;
            }
        }

        let batch_metrics = env.drain_metrics();
        for (i, clip) in clips.iter().enumerate() {
            let clip_len = clip_frames[i];
            let reference_steps = clip.frames.saturating_sub(1);
            if follow {
                actual[i].truncate(clip_len);
            } else if actual[i].len() != usize::try_from(steps[i])? + 1 {
                return Err(Error::Invalid("missing recorded pose".into()));
            }
            let start = usize::try_from(clip.start)?;
            let ref_len = actual[i].len().min(clip_len);
            let mut ref_tensor = library.qpos.clone().slice_dim(0, start..start + ref_len);
            if let Some(tables) = &mirror_tables {
                let all_mir: Tensor<1, burn::tensor::Int> = Tensor::ones([ref_len], &device);
                ref_tensor = tables.apply_qpos(ref_tensor, &all_mir);
            }
            let reference = ref_tensor.try_into_data()?.try_into_vec::<f32>()?;
            let reference: Vec<&[f32]> = reference.chunks_exact(nq).collect();
            let actual_slices: Vec<&[f32]> = actual[i].iter().map(Vec::as_slice).collect();
            let alive_frac = f64::from(steps[i]) / f64::from(reference_steps.max(1));
            put_json(
                &output.join(format!("{}.json", clip.name)),
                &json!({
                    "hz": hz,
                    "task_id": task_id,
                    "robot_id": meta.robot_id,
                    "mirrored": record_mirrored,
                    "summary": {
                        "clip": clip.name,
                        "mirrored": record_mirrored,
                        "steps": steps[i],
                        "reference_steps": reference_steps,
                        "alive_frac": alive_frac,
                        "survived": !terminated[i],
                        "return": returns[i],
                    },
                    "metrics": &batch_metrics,
                    "reference": reference,
                    "actual": actual_slices,
                }),
            )?;
        }
        return Ok(());
    }

    robot.runner_overrides.apply(&mut resolved.runner_cfg);
    let (device, mut env, _) =
        build_env_runtime_with_base(data, robot, resolved.env_cfg, 1, Mode::Eval, 1, custom)?;
    env.set_auto_reset(false);
    env.set_skip_critic_obs(true);
    let spec = policy_spec_for_env(&env, &resolved.runner_cfg)?;
    let meta = forest_backend_info(env.backend()).robot_metadata;
    let mut learner = Learner::with_spec(0, spec, &device)?.with_robot_metadata(meta.clone());
    learner.load_policy(checkpoint)?;

    let hz = (1.0 / env.env_cfg().sim.control_dt).round().max(1.0) as u64;
    let task_id = env.env_cfg().task_id.clone();
    let nq = env.model().qpos();
    let frame_len = nq
        .checked_add(6)
        .ok_or_else(|| Error::Invalid("recording frame width overflow".into()))?;
    let step_len = nq
        .checked_add(8)
        .ok_or_else(|| Error::Invalid("recording step width overflow".into()))?;
    let zero_jump: Tensor<2> = Tensor::zeros([1, 3], &device);
    fs::create_dir_all(output)?;

    let grid = eval_command_grid(env.env_cfg());
    let has_vel = env
        .commands()
        .first_of_type::<UniformVelocityCommand>()
        .is_some();
    let has_jump = env.commands().first_of_type::<JumpCommand>().is_some();

    let mut sequences: Vec<RecordSeq> = Vec::new();
    for raw in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("showcase") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(env.env_cfg()) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            let tile_override = match &env.env_cfg().terrain {
                TerrainCfg::Generator(gen_cfg) => {
                    Some(gen_cfg.num_rows.saturating_sub(1) * gen_cfg.num_cols)
                }
                _ => None,
            };
            sequences.push(("showcase".into(), cmds, tile_override, triggers));
        } else if raw.eq_ignore_ascii_case("jump_showcase") {
            let (cmds, triggers) = jump_showcase_schedule();
            sequences.push(("jump_showcase".into(), cmds, None, triggers));
        } else if raw.eq_ignore_ascii_case("rough_jump_all") {
            let (cmds, triggers) = jump_showcase_schedule();
            sequences.extend(expand_rough_columns(&env.env_cfg().terrain, cmds, triggers));
        } else if raw.eq_ignore_ascii_case("rough_all") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(env.env_cfg()) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            sequences.extend(expand_rough_columns(&env.env_cfg().terrain, cmds, triggers));
        } else if raw.eq_ignore_ascii_case("fwd_climb") {
            let vx = velocity_command_params(env.env_cfg())
                .map_or(0.55, |p| (p.lin_vel_x[1] * 0.55).max(0.4));
            let mut cmds = Vec::with_capacity(600);
            cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 50));
            cmds.extend(std::iter::repeat_n([vx, 0.0, 0.0], 450));
            cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 100));
            let triggers = vec![None; cmds.len()];
            sequences.extend(expand_rough_columns(&env.env_cfg().terrain, cmds, triggers));
        } else if let Some((_, cmd)) = grid.iter().find(|(n, _)| n.eq_ignore_ascii_case(raw)) {
            let total_horizon = env.env_cfg().sim.resolved_eval_horizon();
            let cmds = single_command_clip_schedule(*cmd, total_horizon);
            let triggers = vec![None; cmds.len()];
            sequences.push((raw.to_owned(), cmds, None, triggers));
        } else if raw.eq_ignore_ascii_case("nominal") && !has_vel {
            let total_horizon = env.env_cfg().sim.resolved_eval_horizon();
            let cmds = vec![[0.0, 0.0, 0.0]; total_horizon];
            let triggers = vec![None; cmds.len()];
            sequences.push((raw.to_owned(), cmds, None, triggers));
        } else {
            let available: Vec<&str> = ["showcase", "jump_showcase", "rough_all", "rough_jump_all"]
                .into_iter()
                .chain(grid.iter().map(|(n, _)| *n))
                .collect();
            return Err(Error::Invalid(format!(
                "unknown clip `{raw}`; expected one of {available:?}"
            )));
        }
    }
    if sequences.is_empty() {
        return Err(Error::Invalid("empty clip list".into()));
    }

    if let Some(terrain) = env.generated_terrain() {
        let terrain_json = match &terrain.geometry {
            surprise_lab::terrains::TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => json!({
                "kind": "hfield",
                "nrow": nrow,
                "ncol": ncol,
                "size": size,
                "pos": pos,
                "spawns": terrain.spawns,
                "data": data,
            }),
            surprise_lab::terrains::TerrainGeometry::Boxes {
                boxes,
                half_extents_xy,
                min_z,
                max_z,
                ..
            } => {
                let packed: Vec<[f64; 6]> = boxes
                    .iter()
                    .map(|b| {
                        [
                            b.pos[0],
                            b.pos[1],
                            b.pos[2],
                            b.half_extents[0],
                            b.half_extents[1],
                            b.half_extents[2],
                        ]
                    })
                    .collect();
                json!({
                    "kind": "boxes",
                    "boxes": packed,
                    "half_extents_xy": half_extents_xy,
                    "base_z": min_z - 0.5,
                    "min_z": min_z,
                    "max_z": max_z,
                    "spawns": terrain.spawns,
                })
            }
        };
        put_json(&output.join("terrain.json"), &terrain_json)?;
    }

    for (clip_name, cmds, tile_override, triggers) in sequences {
        let horizon = cmds.len();
        let mut obs = if has_vel {
            let init_cmd = Tensor::from_data(TensorData::new(cmds[0].to_vec(), [1, 3]), &device);
            env.reset_with_velocity_commands(init_cmd, tile_override)?
        } else {
            env.reset(None)?
        };
        let _ = env.drain_metrics();
        let mut prev_cmd = cmds[0];
        let mut hidden = init_hidden_opt(&learner, 1, &device)?;
        let mut actual_poses = Vec::with_capacity(horizon + 1);
        let mut recorded_cmds = Vec::with_capacity(horizon + 1);
        let mut recorded_vels = Vec::with_capacity(horizon + 1);
        let mut recorded_jumps = Vec::with_capacity(horizon + 1);

        let push_packed_frame = |packed: &[f32],
                                 cmd: [f32; 3],
                                 poses: &mut Vec<Vec<f32>>,
                                 cs: &mut Vec<[f32; 3]>,
                                 vs: &mut Vec<[f32; 3]>,
                                 js: &mut Vec<[f32; 3]>|
         -> Result<[f32; 3]> {
            if packed.len() < frame_len {
                return Err(Error::Invalid(format!(
                    "expected at least {frame_len} packed frame entries, got {}",
                    packed.len()
                )));
            }
            let vel = [packed[nq], packed[nq + 1], packed[nq + 2]];
            let jump = [packed[nq + 3], packed[nq + 4], packed[nq + 5]];
            poses.push(packed[..nq].to_vec());
            cs.push(cmd);
            vs.push(vel);
            js.push(jump);
            Ok(vel)
        };

        if env.current_qpos().dims() != [1, nq] {
            return Err(Error::Invalid(format!(
                "expected [1, {nq}] qpos for single-env recording, got {:?}",
                env.current_qpos().dims()
            )));
        }
        let (init_v_xy, init_wz) = base_velocity_2d(env.state());
        let init_jump = match env.commands().first_of_type::<JumpCommand>() {
            Some((_, jump)) => jump.jump_state().clone(),
            None => zero_jump.clone(),
        };
        let init_packed = Tensor::cat(
            vec![
                env.current_qpos().clone(),
                init_v_xy,
                init_wz.unsqueeze_dim::<2>(1),
                init_jump,
            ],
            1,
        )
        .try_into_data()?
        .try_into_vec::<f32>()?;
        if init_packed.len() != frame_len {
            return Err(Error::Invalid(format!(
                "expected {frame_len} initial packed frame entries, got {}",
                init_packed.len()
            )));
        }
        let _ = push_packed_frame(
            &init_packed,
            cmds[0],
            &mut actual_poses,
            &mut recorded_cmds,
            &mut recorded_vels,
            &mut recorded_jumps,
        )?;
        let mut fell = false;
        let mut steps_completed = 0usize;
        let mut reward_sum = 0.0f64;
        let mut lin_sq_sum = 0.0f64;
        let mut ang_sq_sum = 0.0f64;

        for (step, &cmd) in cmds.iter().enumerate() {
            let mut mutated = false;
            if has_vel && cmd != prev_cmd {
                env.set_velocity_commands(Tensor::from_data(
                    TensorData::new(cmd.to_vec(), [1, 3]),
                    &device,
                ))?;
                prev_cmd = cmd;
                mutated = true;
            }
            if has_jump && let Some(target_h) = triggers[step] {
                trigger_jump(&mut env, target_h)?;
                mutated = true;
            }
            if mutated {
                obs = env.refresh_current_obs(Key::seed(step as u64))?;
            }
            let action = eval_act_step(&learner, &obs, &mut hidden)?;
            let out = env.step(&action)?;
            if out.reward.dims() != [1]
                || out.terminated.dims() != [1]
                || env.current_qpos().dims() != [1, nq]
            {
                return Err(Error::Invalid(
                    "single-env ManagerBasedRlEnv step output shape mismatch".into(),
                ));
            }
            let (v_xy, wz) = base_velocity_2d(env.state());
            let jump_state = match env.commands().first_of_type::<JumpCommand>() {
                Some((_, jump)) => jump.jump_state().clone(),
                None => zero_jump.clone(),
            };
            let packed = Tensor::cat(
                vec![
                    env.current_qpos().clone(),
                    v_xy,
                    wz.unsqueeze_dim::<2>(1),
                    jump_state,
                    out.reward.unsqueeze_dim::<2>(1),
                    out.terminated.float().unsqueeze_dim::<2>(1),
                ],
                1,
            )
            .try_into_data()?
            .try_into_vec::<f32>()?;
            if packed.len() != step_len {
                return Err(Error::Invalid(format!(
                    "expected {step_len} packed step entries, got {}",
                    packed.len()
                )));
            }
            let v = push_packed_frame(
                &packed,
                cmd,
                &mut actual_poses,
                &mut recorded_cmds,
                &mut recorded_vels,
                &mut recorded_jumps,
            )?;
            let rew = packed[nq + 6];
            let did_fall = packed[nq + 7] > 0.5;
            steps_completed += 1;
            reward_sum += f64::from(rew);
            let dx = f64::from(v[0] - cmd[0]);
            let dy = f64::from(v[1] - cmd[1]);
            let dw = f64::from(v[2] - cmd[2]);
            lin_sq_sum += dx * dx + dy * dy;
            ang_sq_sum += dw * dw;
            obs = out.obs;
            if did_fall {
                fell = true;
                if !follow {
                    break;
                }
            }
        }
        let clip_metrics = env.drain_metrics();
        let denom = steps_completed.max(1) as f64;
        let mut payload = json!({
            "hz": hz,
            "task_id": task_id,
            "robot_id": meta.robot_id,
            "nominal_z": env.nominal_z(),
            "summary": {
                "steps": steps_completed,
                "fell": fell,
                "mean_step_reward": reward_sum / denom,
                "lin_vel_rmse": (lin_sq_sum / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum / denom).sqrt(),
            },
            "metrics": clip_metrics,
            "commands": recorded_cmds,
            "velocity": recorded_vels,
            "actual": actual_poses,
        });
        if has_jump {
            payload["jump_state"] = json!(recorded_jumps);
        }
        put_json(&output.join(format!("{clip_name}.json")), &payload)?;
    }
    Ok(())
}
