//! Task-agnostic on-policy differentiable BPTT runner (`OnPolicyRunner`) built on
//! [`surprise_lab::envs::ManagerBasedRlEnv`], [`crate::collector::BpttRolloutCollector`],
//! and [`crate::Learner`].
//!
//! Task-specific lifecycle extensions (such as adaptive motion-frame sampling, periodic clip
//! probes, and periodic full-dataset evaluation) are injected through [`TrainingHooks`], keeping
//! `surprise-rl` decoupled from concrete task implementations.

use crate::collector::{BpttRolloutCollector, RolloutBatch, init_hidden_opt};
use crate::config::{
    Dimensions, RunnerCfg, TrainSchedule, action_groups_json, action_layout_for_env,
    policy_arch_label, policy_spec_for_env,
};
use crate::io::put_json;
use crate::tracker::{CurriculumMetrics, TrackerConfig, TrainingTracker, UpdateMetrics};
use crate::{ActionKind, Checkpoint, Error, Learner, Result, RobotMetadata, UPDATES, Update};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::Device;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use surprise_kernel::random::Key;
use surprise_lab::envs::{ManagerBasedRlEnv, PhysicsBackend, VecEnv};
use surprise_lab::managers::CurriculumState;

/// Default periodic evaluation interval (in updates) passed to [`TrainingHooks::on_periodic_eval`].
pub const PERIODIC_EVAL_EVERY: usize = 1000;

/// Returns the JSON curriculum sidecar path associated with a `.bpk` checkpoint.
#[must_use]
pub fn curriculum_sidecar_path(ckpt_path: &Path) -> PathBuf {
    if ckpt_path.extension().and_then(|ext| ext.to_str()) == Some("bpk") {
        ckpt_path.with_extension("curriculum.json")
    } else {
        let mut os = ckpt_path.as_os_str().to_os_string();
        os.push(".curriculum.json");
        PathBuf::from(os)
    }
}

/// Optional periodic evaluation summary returned by [`TrainingHooks::on_periodic_eval`].
#[derive(Clone, Debug)]
pub struct HookEvalReport {
    pub survived_clips: usize,
    pub total_clips: usize,
    pub survival_rate: f64,
    pub mean_alive_frac: f64,
    pub mean_episode_return: f64,
    pub mean_step_reward: f64,
    pub eval_s: f64,
    pub metrics: BTreeMap<String, f64>,
    pub tracker_scalars: BTreeMap<String, f64>,
}

/// Optional task-specific callbacks injected into [`OnPolicyRunner::run`].
pub trait TrainingHooks<B: PhysicsBackend> {
    /// Restores task-specific state (such as adaptive sampler bins and cumulative seconds)
    /// from a resumed [`Checkpoint`]. Returns restored cumulative training seconds when stored.
    fn restore_checkpoint(
        &mut self,
        _ckpt: &Checkpoint,
        _dims: Dimensions,
        _env: &mut ManagerBasedRlEnv<B>,
        _iteration: usize,
    ) -> Result<f64> {
        Ok(0.0)
    }

    /// Writes any task-specific resolved config artifacts into the run output directory.
    fn write_run_artifacts(&self, _out_dir: &Path, _seed: u64, _dims: Dimensions) -> Result<()> {
        Ok(())
    }

    /// Runs once before the training loop begins (e.g., draws initial frames and resets env).
    fn before_start(
        &mut self,
        _env: &mut ManagerBasedRlEnv<B>,
        _dims: Dimensions,
        _kr_init: Key,
        _device: &Device,
    ) -> Result<()> {
        Ok(())
    }

    /// Runs before each rollout window (e.g., prepares task-specific reset samples).
    /// Returns `true` if the hook already called `env.prepare_reset_pool(...)`.
    fn prepare_step(
        &mut self,
        _env: &mut ManagerBasedRlEnv<B>,
        _dims: Dimensions,
        _step_key: Key,
        _device: &Device,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Runs immediately after [`BpttRolloutCollector::collect_bptt`] and before the learner update.
    fn after_collect(&mut self, _env: &mut ManagerBasedRlEnv<B>) -> Result<()> {
        Ok(())
    }

    /// Runs after [`Learner`] update; may update adaptive samplers and run periodic probes.
    /// Returns optional probe wall time in seconds.
    fn after_update(
        &mut self,
        _update_idx: usize,
        _until: usize,
        _dims: Dimensions,
        _update: &Update,
        _env: &mut ManagerBasedRlEnv<B>,
        _learner: &Learner,
    ) -> Result<Option<f64>> {
        Ok(None)
    }

    /// Extra tensors to pack into checkpoints alongside policy/critic weights.
    fn checkpoint_tensors(&self) -> Vec<PackTensor> {
        Vec::new()
    }

    /// Whether to record `training_seconds`, `worlds`, `horizon`, `regression_rows` scalars
    /// in the checkpoint for strict resume validation.
    fn persist_run_scalars(&self) -> bool {
        false
    }

    /// Runs every [`PERIODIC_EVAL_EVERY`] updates when supported by the task.
    fn on_periodic_eval(
        &mut self,
        _env: &mut ManagerBasedRlEnv<B>,
        _learner: &Learner,
    ) -> Result<Option<HookEvalReport>> {
        Ok(None)
    }
}

/// Default no-op hooks for tasks without custom adaptive sampling or periodic clip probes.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopHooks;

impl<B: PhysicsBackend> TrainingHooks<B> for NoopHooks {}

/// Static metadata about the active environment backend recorded in `run.json` and checkpoints.
#[derive(Clone, Debug)]
pub struct BackendInfo {
    pub label: String,
    pub robot_metadata: RobotMetadata,
}

/// Generic on-policy differentiable BPTT training runner.
pub struct OnPolicyRunner;

impl OnPolicyRunner {
    /// Executes a complete training or resume run over an already-constructed
    /// [`ManagerBasedRlEnv`], returning once `until_update` is reached or an error/interrupt
    /// occurs.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: PhysicsBackend>(
        env: &mut ManagerBasedRlEnv<B>,
        task_id: &str,
        runner_cfg: &RunnerCfg,
        schedule: &TrainSchedule<'_>,
        dims: Dimensions,
        chunk_rows: usize,
        backend_info: &BackendInfo,
        output_root: &Path,
        device: &Device,
        hooks: &mut dyn TrainingHooks<B>,
        drop_work_scratch: impl Fn(&B),
        release_scratch: impl Fn(&B),
    ) -> Result<()> {
        let _signal_guard = crate::signal::install();
        let started = chrono::Local::now();

        let policy_spec = policy_spec_for_env(env, runner_cfg)?;
        let action_layout = action_layout_for_env(env)?;
        let policy_arch = policy_arch_label(policy_spec.arch());
        let num_actuators = env.model().num_actuators();
        let nominal_z = env.nominal_z();
        let policy_history_len = env
            .obs()
            .group("policy")
            .or_else(|| env.obs().group("history"))
            .map_or(1, |g| g.history_len);

        let (mut learner, mut cumulative_seconds) = if let Some(path) = schedule.resume {
            let ckpt = Checkpoint::open(path)?;
            let learner = Learner::from_checkpoint_for_robot(
                &ckpt,
                policy_spec,
                Some(&backend_info.robot_metadata),
                device,
            )?;
            let restored_it = usize::try_from(learner.iteration())?;
            let secs = hooks.restore_checkpoint(&ckpt, dims, env, restored_it)?;
            (learner, secs)
        } else {
            let mut learner = Learner::with_spec(schedule.seed, policy_spec, device)?
                .with_robot_metadata(backend_info.robot_metadata.clone());
            if let Some(policy) = schedule.init_policy {
                learner
                    .load_policy(policy)
                    .map_err(|source| Error::file("loading initial policy", policy, source))?;
            }
            (learner, 0.0)
        };
        learner.set_action_layout(action_layout.clone())?;
        learner.set_lr_schedule(runner_cfg.lr_schedule)?;

        let seed = learner.seed();
        let start_update = usize::try_from(learner.iteration())?;
        let until = schedule.until_update.unwrap_or(runner_cfg.updates);
        if until <= start_update || until > UPDATES {
            return Err(Error::InvalidSchedule {
                field: "until_update",
                reason: format!(
                    "must follow the checkpoint ({start_update}) and be at most {UPDATES}"
                ),
            });
        }

        let cmds: Vec<String> = env
            .env_cfg()
            .commands
            .terms
            .iter()
            .map(|c| c.func.clone())
            .collect();
        let checkpoints = output_root.join("ckpt");
        fs::create_dir_all(&checkpoints)?;
        let out = checkpoints.join(started.format("%Y%m%d_%H%M%S").to_string());
        fs::create_dir(&out)
            .map_err(|source| Error::file("creating training run", &out, source))?;

        let depth_banner = if policy_spec.has_depth_cnn() {
            format!(
                ", depth_cnn: {}x{}->{}",
                policy_spec.depth_shape[0],
                policy_spec.depth_shape[1],
                policy_spec.depth_latent_dim
            )
        } else {
            String::new()
        };
        eprintln!(
            "Training run: {} (task: {}, commands: {:?}, policy_arch: {}, obs_norm: {}, obs: {}/{}/{}, actions={}/{}{})",
            out.display(),
            task_id,
            cmds,
            policy_arch,
            policy_spec.obs_norm,
            policy_spec.history_dim,
            policy_spec.goal_dim,
            policy_spec.critic_dim,
            policy_spec.joints,
            num_actuators,
            depth_banner,
        );
        let groups_json = action_groups_json(&action_layout);
        if action_layout.groups().len() > 1 {
            let summary = action_layout
                .groups()
                .iter()
                .map(|g| {
                    let kind = match g.kind() {
                        ActionKind::Position => "position",
                        ActionKind::Velocity => "velocity",
                    };
                    format!("{kind}={:?} (delta={:.4})", g.indices(), g.delta())
                })
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!("Action groups: {summary}");
        }

        hooks.write_run_artifacts(&out, seed, dims)?;
        put_json(&out.join("env_cfg.resolved.json"), env.env_cfg())?;
        let run_meta = json!({
            "seed": seed,
            "task_id": task_id,
            "commands": cmds,
            "policy_arch": policy_arch,
            "obs_normalization": policy_spec.obs_norm,
            "actor_hidden": policy_spec.actor_hidden,
            "critic_hidden": policy_spec.critic_hidden,
            "recurrent_hidden": policy_spec.recurrent_hidden,
            "depth_shape": policy_spec.depth_shape,
            "depth_latent_dim": policy_spec.depth_latent_dim,
            "policy_history_len": policy_history_len,
            "robot_id": backend_info.robot_metadata.robot_id,
            "model_hash": backend_info.robot_metadata.model_hash,
            "layout_hash": backend_info.robot_metadata.layout_hash,
            "substeps": backend_info.robot_metadata.substeps,
            "joints": policy_spec.joints,
            "history_dim": policy_spec.history_dim,
            "goal_dim": policy_spec.goal_dim,
            "critic_dim": policy_spec.critic_dim,
            "nominal_z": nominal_z,
            "training_physics": backend_info.label,
            "learner": "Burn",
            "updates": until,
            "worlds": dims.worlds,
            "horizon": dims.horizon,
            "regression_rows": dims.regression_rows,
            "chunk_rows": chunk_rows,
            "resume_at_update": start_update,
            "linear_frames": cfg!(feature = "linear-frames"),
            "init_policy": schedule.init_policy,
            "lr_schedule": runner_cfg.lr_schedule,
            "action_groups": groups_json,
        });
        put_json(&out.join("run.json"), &run_meta)?;

        let default_exp_name = output_root
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|name| !name.is_empty() && *name != "logs" && *name != ".")
            .map(ToOwned::to_owned)
            .or_else(|| runner_cfg.experiment_name.clone())
            .unwrap_or_else(|| {
                out.file_name()
                    .and_then(|s| s.to_str())
                    .map(|stamp| {
                        format!(
                            "{}-{}-{stamp}",
                            backend_info.robot_metadata.robot_id, task_id
                        )
                    })
                    .unwrap_or_else(|| {
                        format!("{}-{}", backend_info.robot_metadata.robot_id, task_id)
                    })
            });
        crate::signal::check_interrupted()?;
        let tracker = TrainingTracker::start(
            &TrackerConfig::default(),
            &default_exp_name,
            &out,
            &run_meta,
        )?;

        let train_result: Result<()> = (|| {
            let has_curriculum = !env.env_cfg().curriculum.terms.is_empty();
            if let Some(resume_path) = schedule.resume
                && has_curriculum
            {
                let sidecar = curriculum_sidecar_path(resume_path);
                if sidecar.exists() {
                    let text = fs::read_to_string(&sidecar).map_err(|source| {
                        Error::file("reading curriculum state", &sidecar, source)
                    })?;
                    let curr_state: CurriculumState =
                        serde_json::from_str(&text).map_err(|source| {
                            Error::file("parsing curriculum state", &sidecar, source)
                        })?;
                    env.load_curriculum_state(&curr_state)?;
                } else if start_update > 0 {
                    eprintln!(
                        "Warning: curriculum sidecar `{}` not found when resuming at update {start_update}; advancing update-based curriculum schedules from empty metrics",
                        sidecar.display(),
                    );
                    let _ = env.update_curriculum(
                        u64::try_from(start_update.saturating_sub(1))?,
                        &BTreeMap::new(),
                    );
                    let _ = env.reset(None)?;
                }
            }

            let kr_init = Key::seed(seed).child(0).child(0).child(1);
            hooks.before_start(env, dims, kr_init, device)?;
            env.randomize_episode_lengths(kr_init.child(1))?;
            let mut obs = env.current_obs();
            let mut hidden = init_hidden_opt(&learner, dims.worlds, device)?;
            let scale = env.action_scale();
            let collector = BpttRolloutCollector::new(dims.horizon)?;
            let mut log = File::create(out.join("training.jsonl"))?;

            for it in start_update..until {
                crate::signal::check_interrupted()?;
                let start = Instant::now();
                let key = learner.actor_step_key();
                if !hooks.prepare_step(env, dims, key, device)? {
                    env.prepare_reset_pool(key.child(0))?;
                }

                let rollout =
                    collector.collect_bptt(env, &mut obs, &learner, &mut hidden, key.child(1))?;
                crate::signal::check_interrupted()?;
                hooks.after_collect(env)?;

                drop_work_scratch(env.backend());
                let opt_start = Instant::now();
                let reward_mean_t = rollout.batch.reward().clone().mean();
                let update = match rollout.batch {
                    RolloutBatch::FeedForward(batch) => learner.update_feedforward(
                        &batch,
                        &scale,
                        chunk_rows,
                        dims.regression_rows,
                    )?,
                    RolloutBatch::Recurrent(batch) => learner.update_recurrent(
                        &batch,
                        &scale,
                        chunk_rows,
                        dims.regression_rows,
                    )?,
                    RolloutBatch::DualStream(batch) => learner.update_with_regression_rows(
                        &batch,
                        &scale,
                        chunk_rows,
                        dims.regression_rows,
                    )?,
                };
                let reward = reward_mean_t.into_scalar::<f32>();
                let optimizer_s = opt_start.elapsed().as_secs_f64();

                for (metric, value) in [
                    ("rollout_loss", rollout.loss),
                    ("actor_loss", update.actor_loss),
                    ("critic_loss", update.critic_loss),
                    ("reward", reward),
                ] {
                    if !value.is_finite() {
                        return Err(Error::NonFiniteMetric { update: it, metric });
                    }
                }

                let probe_s = hooks.after_update(it, until, dims, &update, env, &learner)?;

                let curr_snap = if has_curriculum {
                    let mean_lin_err = rollout
                        .metrics
                        .get("vel/lin_err")
                        .copied()
                        .unwrap_or_else(|| f64::from(env.last_lin_vel_err()));
                    let mut curr_metrics = rollout.metrics.clone();
                    curr_metrics
                        .entry("vel/lin_err".into())
                        .or_insert(mean_lin_err);
                    Some(env.update_curriculum(u64::try_from(it)?, &curr_metrics))
                } else {
                    None
                };

                let wall_step_s = start.elapsed().as_secs_f64();
                let step_s = (wall_step_s - probe_s.unwrap_or(0.0)).max(0.0);
                cumulative_seconds += wall_step_s;
                let elapsed_s = cumulative_seconds;

                let mut record = json!({
                    "update": it,
                    "loss": rollout.loss,
                    "actor_loss": update.actor_loss,
                    "critic_loss": update.critic_loss,
                    "reward": reward,
                    "done_frac": rollout.done_frac,
                    "step_s": step_s,
                    "elapsed_s": elapsed_s,
                    "forward_s": rollout.forward_s,
                    "backward_s": rollout.backward_s,
                    "optimizer_s": optimizer_s,
                    "env_steps": learner.env_steps(),
                    "metrics": rollout.metrics,
                });
                if let Some(ps) = probe_s {
                    record["probe_s"] = json!(ps);
                }
                if let Some(snap) = curr_snap {
                    record["curriculum"] = json!({
                        "mean_terrain_level": snap.mean_terrain_level,
                        "max_terrain_level": snap.max_terrain_level,
                        "command_vel_scale": snap.command_vel_scale,
                        "dr_scale": snap.dr_scale,
                    });
                }
                writeln!(log, "{record}")?;
                log.flush()?;

                tracker.log_update(&UpdateMetrics {
                    update: it,
                    reward: f64::from(reward),
                    loss: f64::from(rollout.loss),
                    actor_loss: f64::from(update.actor_loss),
                    critic_loss: f64::from(update.critic_loss),
                    done_frac: f64::from(rollout.done_frac),
                    env_steps: learner.env_steps(),
                    step_s,
                    elapsed_s,
                    forward_s: rollout.forward_s,
                    backward_s: rollout.backward_s,
                    optimizer_s,
                    probe_s,
                    window_env_steps: dims.worlds * dims.horizon,
                    rollout_metrics: &rollout.metrics,
                    curriculum: curr_snap.map(|snap| CurriculumMetrics {
                        mean_terrain_level: snap.mean_terrain_level,
                        max_terrain_level: snap.max_terrain_level as f64,
                        command_vel_scale: snap.command_vel_scale,
                        dr_scale: snap.dr_scale,
                    }),
                });

                if it == start_update || (it + 1).is_multiple_of(10) || it + 1 == until {
                    let summary_line = format!(
                        "upd {:4}/{:<4} rew={:+.4} loss={:+.4} done={:.3} act_l={:.4} crit_l={:.4} ({:.2}s)",
                        it + 1,
                        until,
                        reward,
                        rollout.loss,
                        rollout.done_frac,
                        update.actor_loss,
                        update.critic_loss,
                        step_s,
                    );
                    eprintln!("{summary_line}");
                }
                if it == 0 || (it + 1).is_multiple_of(500) || it + 1 == until {
                    let ckpt_path = out.join(format!("model_{it}.bpk"));
                    let mut ckpt = learner.checkpoint(hooks.checkpoint_tensors());
                    if hooks.persist_run_scalars() {
                        ckpt = ckpt
                            .with_scalar("training_seconds", cumulative_seconds.into())
                            .with_scalar("worlds", dims.worlds.into())
                            .with_scalar("horizon", dims.horizon.into())
                            .with_scalar("regression_rows", dims.regression_rows.into());
                    }
                    ckpt.into_writer()
                        .write_to_file(&ckpt_path)
                        .map_err(|source| Error::file("saving checkpoint", &ckpt_path, source))?;
                    if has_curriculum && let Some(curr_state) = env.curriculum_state() {
                        put_json(&curriculum_sidecar_path(&ckpt_path), &curr_state)?;
                    }
                }
                if (it + 1).is_multiple_of(PERIODIC_EVAL_EVERY)
                    && let Some(report) = hooks.on_periodic_eval(env, &learner)?
                {
                    release_scratch(env.backend());
                    tracker.log_eval(it, elapsed_s, learner.env_steps(), &report.tracker_scalars);
                    let jnt_err = report
                        .metrics
                        .get("tracking/joint_abs_err")
                        .copied()
                        .unwrap_or(f64::NAN);
                    let eval_line = format!(
                        "eval upd {:4}/{:<4} surv={}/{} ({:.1}%) alive={:.3} ret={:.2} rew={:+.4} jnt_err={:.4} ({:.2}s)",
                        it + 1,
                        until,
                        report.survived_clips,
                        report.total_clips,
                        report.survival_rate * 100.0,
                        report.mean_alive_frac,
                        report.mean_episode_return,
                        report.mean_step_reward,
                        jnt_err,
                        report.eval_s,
                    );
                    eprintln!("{eval_line}");
                    let mut eval_log = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(out.join("eval_history.jsonl"))?;
                    writeln!(
                        eval_log,
                        "{}",
                        json!({
                            "update": it,
                            "env_steps": learner.env_steps(),
                            "survived_clips": report.survived_clips,
                            "total_clips": report.total_clips,
                            "survival_rate": report.survival_rate,
                            "mean_alive_frac": report.mean_alive_frac,
                            "mean_episode_return": report.mean_episode_return,
                            "mean_step_reward": report.mean_step_reward,
                            "eval_s": report.eval_s,
                            "metrics": report.metrics,
                        })
                    )?;
                    eval_log.flush()?;
                }
            }

            if usize::try_from(learner.iteration())? == UPDATES {
                put_json(
                    &out.join("complete.json"),
                    &json!({"updates": learner.iteration(), "training_s": cumulative_seconds}),
                )?;
            }
            Ok(())
        })();

        tracker.finish_for_result(&train_result);
        train_result
    }
}
