//! Motion-tracking [`TrainingHooks`] implementation, adaptive failure sampler integration,
//! persistent 150-update probe sweeps, and periodic full-dataset clip evaluation.

use crate::tracking::base_policy::BeniOnnxBase;
use crate::tracking::mdp::commands::{FUNC_MOTION, MotionCommand, MotionCommandParams};
use crate::tracking::mdp::rewards::{FUNC_SOFT_LANDING_ABSORPTION, SoftLandingAbsorptionParams};
use crate::tracking::motion::Clip;
use crate::tracking::sampler::{ProbeSchedule, ProbeStart, SAMPLER_BIN_FRAMES, Sampler};
use crate::tracking::tracking_env_cfg::build_mimic_env_options;
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use surprise_engine::ForestEngine;
use surprise_kernel::random::Key;
use surprise_lab::envs::{ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, VecEnv};
use surprise_rl::collector::{BpttRolloutCollector, eval_act_step, init_hidden_opt, required_obs};
use surprise_rl::config::Dimensions;
use surprise_rl::runner::{HookEvalReport, TrainingHooks};
use surprise_rl::{
    ACTOR_HIDDEN, Checkpoint, Error as RlError, Learner, Result as RlResult, Update,
};

/// Returns `true` when `cfg` configures a `"mimic::motion"` command term.
#[must_use]
pub fn is_motion_tracking_cfg(cfg: &ManagerBasedRlEnvCfg) -> bool {
    cfg.commands.terms.iter().any(|c| c.func == FUNC_MOTION)
}

const GAMMA: f64 = 0.99;

/// Computes the per-step maximum reward normalization constant used by the adaptive frame sampler.
#[must_use]
pub fn motion_tracking_gmax(env_cfg: &ManagerBasedRlEnvCfg) -> f64 {
    let dt = env_cfg.sim.control_dt;
    let mut dt_scaled_weights = 0.0_f64;
    let mut unscaled_step_reward = 0.0_f64;
    for entry in &env_cfg.rewards.terms {
        if entry.weight <= 0.0 {
            continue;
        }
        if entry.func == FUNC_SOFT_LANDING_ABSORPTION {
            if let Ok(p) =
                serde_json::from_value::<SoftLandingAbsorptionParams>(entry.params.clone())
            {
                let inner = p.rebound_w.max(0.0) + p.overshoot_w.max(0.0) + p.calm_w.max(0.0);
                unscaled_step_reward += entry.weight * inner;
            }
        } else {
            dt_scaled_weights += entry.weight;
        }
    }
    let max_step_reward = dt_scaled_weights * dt + unscaled_step_reward;
    let max_steps = env_cfg
        .terminations
        .max_episode_steps()
        .unwrap_or(env_cfg.sim.episode_max_steps);
    let steps = i32::try_from(max_steps).unwrap_or(i32::MAX);
    let gmax = max_step_reward * (1.0 - GAMMA.powi(steps)) / (1.0 - GAMMA);
    if gmax > 0.0 { gmax } else { 1.0 }
}

/// Disables `time_out` terminations for deterministic clip-length evaluation / recording.
pub fn disable_timeout_for_clip_eval(env_cfg: &mut ManagerBasedRlEnvCfg) {
    env_cfg.sim.episode_max_steps = u32::MAX;
    for entry in &mut env_cfg.terminations.terms {
        if entry.func == surprise_lab::envs::mdp::terminations::FUNC_TIME_OUT {
            entry.params = json!({ "max_steps": u32::MAX });
        }
    }
}

/// Clears `mirror_prob` on `"mimic::motion"` commands for unmirrored periodic clip evaluation.
pub fn disable_mirror_for_eval(env_cfg: &mut ManagerBasedRlEnvCfg) {
    for entry in &mut env_cfg.commands.terms {
        if entry.func == FUNC_MOTION {
            let mut params: MotionCommandParams =
                serde_json::from_value(entry.params.clone()).unwrap_or_default();
            params.mirror_prob = 0.0;
            if let Ok(v) = serde_json::to_value(&params) {
                entry.params = v;
            }
        }
    }
}

/// Persistent, reward-free motion probe environment reused across 150-update failure sweeps.
pub struct PersistentMotionProbeEnv {
    env: ManagerBasedRlEnv<Arc<ForestEngine>>,
    worlds: usize,
}

impl PersistentMotionProbeEnv {
    pub fn new(
        train_env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
        base_policy: Option<Arc<BeniOnnxBase>>,
        worlds: usize,
    ) -> RlResult<Self> {
        if worlds == 0 {
            return Err(RlError::Invalid(
                "probe environment requires at least 1 world".into(),
            ));
        }
        let (_, motion_cmd) = train_env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| RlError::Invalid("missing MotionCommand for probe rollout".into()))?;
        let mirror_enabled = motion_cmd.mirror_enabled();
        let library = motion_cmd.library().clone();
        let mut probe_cfg = train_env.env_cfg().clone().into_play();
        if mirror_enabled {
            for entry in &mut probe_cfg.commands.terms {
                if entry.func == FUNC_MOTION
                    && let Some(obj) = entry.params.as_object_mut()
                {
                    obj.insert("mirror_prob".into(), json!(0.5));
                }
            }
        }
        disable_timeout_for_clip_eval(&mut probe_cfg);
        probe_cfg.metrics.terms.clear();
        let options = build_mimic_env_options(
            library,
            train_env.model(),
            train_env.device(),
            base_policy,
            Some(train_env.backend().clone()),
        )
        .map_err(|e| RlError::Invalid(e.to_string()))?;
        let env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            probe_cfg,
            worlds,
            Mode::Eval,
            0,
            train_env.device(),
            options,
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true)
        .with_skip_rewards(true);
        Ok(Self { env, worlds })
    }

    pub fn run(
        &mut self,
        learner: &Learner,
        drawn: &[ProbeStart],
    ) -> RlResult<(Vec<u32>, Vec<bool>)> {
        let n = drawn.len();
        if n == 0 {
            return Err(RlError::Invalid("no probe starts provided".into()));
        }
        if n != self.worlds {
            return Err(RlError::Invalid(format!(
                "PersistentMotionProbeEnv::run expected {} probe starts, got {n}",
                self.worlds
            )));
        }
        let horizon = drawn
            .iter()
            .map(|p| usize::try_from(p.stop_steps))
            .try_fold(0usize, |acc, res| res.map(|v| acc.max(v)))?;
        if horizon == 0 {
            return Err(RlError::Invalid("no probe steps".into()));
        }
        let starts: Vec<u32> = drawn.iter().map(|p| p.start).collect();
        let mirrored: Vec<bool> = drawn.iter().map(|p| p.mirrored).collect();
        let (_, probe_mc) = self
            .env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| RlError::Invalid("missing MotionCommand on probe environment".into()))?;
        probe_mc.set_starts_with_mirror(starts, mirrored)?;
        let mut obs = self.env.reset(None)?;

        let device = self.env.device().clone();
        let stop_steps_gpu = Tensor::<1>::from_data(
            TensorData::new(
                drawn
                    .iter()
                    .map(|p| p.stop_steps as f32)
                    .collect::<Vec<_>>(),
                [n],
            ),
            &device,
        );
        let mut live = Tensor::<1, Bool>::from_data(TensorData::new(vec![true; n], [n]), &device);
        let mut world_steps = Tensor::<1>::zeros([n], &device);
        let mut world_terminated =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), &device);

        for step in 0..horizon {
            surprise_rl::signal::check_interrupted()?;
            let actions =
                learner.ema_act(required_obs(&obs, "history")?, required_obs(&obs, "goal")?)?;
            let out = self.env.step(&actions)?;
            if out.terminated.dims() != [n] || out.truncated.dims() != [n] {
                return Err(RlError::Invalid(format!(
                    "probe VecEnv step output length mismatch for {n} envs"
                )));
            }
            world_steps = world_steps + live.clone().float();
            let newly_term = live.clone().bool_and(out.terminated.clone());
            world_terminated = world_terminated.bool_or(newly_term);
            let reached_stop = world_steps.clone().greater_equal(stop_steps_gpu.clone());
            let done_step = out.terminated.bool_or(out.truncated).bool_or(reached_stop);
            live = live.bool_and(done_step.bool_not());
            obs = out.obs;
            if (step + 1).is_multiple_of(64)
                && step + 1 < horizon
                && !live.clone().any().into_scalar::<bool>()
            {
                break;
            }
        }
        let packed = Tensor::cat(
            vec![
                world_steps.unsqueeze_dim::<2>(1),
                world_terminated.float().unsqueeze_dim::<2>(1),
            ],
            1,
        )
        .try_into_data()?
        .try_into_vec::<f32>()?;
        if packed.len() != n * 2 {
            return Err(RlError::Invalid(format!(
                "probe VecEnv output length mismatch for {n} envs"
            )));
        }
        let mut steps_out = Vec::with_capacity(n);
        let mut terminated_out = Vec::with_capacity(n);
        for i in 0..n {
            steps_out.push(packed[2 * i].round() as u32);
            terminated_out.push(packed[2 * i + 1] > 0.5);
        }
        Ok((steps_out, terminated_out))
    }
}

/// Persistent full-clip deterministic evaluation environment reused every periodic eval interval.
pub struct PeriodicMotionEvalEnv {
    env: ManagerBasedRlEnv<Arc<ForestEngine>>,
    clips: Vec<Clip>,
    horizon: usize,
}

impl PeriodicMotionEvalEnv {
    pub fn new(
        train_env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
        base_policy: Option<Arc<BeniOnnxBase>>,
    ) -> RlResult<Self> {
        let (_, motion_cmd) = train_env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| RlError::Invalid("missing MotionCommand for periodic eval".into()))?;
        let library = motion_cmd.library().clone();
        let clips = library.clips.clone();
        if clips.is_empty() {
            return Err(RlError::Invalid(
                "no motion clips available for periodic evaluation".into(),
            ));
        }
        let starts: Vec<u32> = clips.iter().map(|c| c.start).collect();
        let horizon = usize::try_from(
            clips
                .iter()
                .map(|c| c.frames.saturating_sub(1))
                .max()
                .unwrap_or(0),
        )?;
        if horizon == 0 {
            return Err(RlError::Invalid(
                "motion clips contain no periodic evaluation steps".into(),
            ));
        }
        let mut eval_cfg = train_env.env_cfg().clone().into_play();
        disable_timeout_for_clip_eval(&mut eval_cfg);
        disable_mirror_for_eval(&mut eval_cfg);
        let options = build_mimic_env_options(
            library,
            train_env.model(),
            train_env.device(),
            base_policy,
            Some(train_env.backend().clone()),
        )
        .map_err(|e| RlError::Invalid(e.to_string()))?;
        let mut env = ManagerBasedRlEnv::with_options(
            train_env.backend().clone(),
            train_env.model().clone(),
            eval_cfg,
            starts.len(),
            Mode::Eval,
            1,
            train_env.device(),
            options,
        )?
        .with_auto_reset(false)
        .with_skip_critic_obs(true);
        let (_, eval_mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| RlError::Invalid("missing MotionCommand on periodic eval env".into()))?;
        eval_mc.set_starts(starts)?;
        Ok(Self {
            env,
            clips,
            horizon,
        })
    }

    pub fn run(&mut self, learner: &Learner) -> RlResult<HookEvalReport> {
        let started = Instant::now();
        let mut hidden = init_hidden_opt(learner, self.env.num_envs(), self.env.device())?;
        let collector = BpttRolloutCollector::new(self.horizon)?;
        let summary = collector.eval_episode(&mut self.env, |obs| {
            eval_act_step(learner, obs, &mut hidden)
        })?;
        let eval_s = started.elapsed().as_secs_f64();

        let total_clips = self.clips.len();
        let mut survived_clips = 0usize;
        let mut alive_sum = 0.0f64;
        for ((clip, &steps), &terminated) in self
            .clips
            .iter()
            .zip(&summary.world_steps)
            .zip(&summary.world_terminated)
        {
            if !terminated {
                survived_clips += 1;
            }
            let reference_steps = clip.frames.saturating_sub(1).max(1);
            alive_sum += f64::from(steps) / f64::from(reference_steps);
        }
        let denom = total_clips.max(1) as f64;
        let survival_rate = survived_clips as f64 / denom;
        let mean_alive_frac = alive_sum / denom;
        let mut tracker_scalars = BTreeMap::new();
        tracker_scalars.insert("survival_rate".to_owned(), survival_rate);
        tracker_scalars.insert("mean_alive_frac".to_owned(), mean_alive_frac);
        tracker_scalars.insert(
            "mean_episode_return".to_owned(),
            summary.mean_episode_return,
        );
        tracker_scalars.insert("mean_step_reward".to_owned(), summary.mean_step_reward);
        tracker_scalars.insert("eval_s".to_owned(), eval_s);
        for (k, &v) in &summary.metrics {
            tracker_scalars.insert(k.clone(), v);
        }
        Ok(HookEvalReport {
            survived_clips,
            total_clips,
            survival_rate,
            mean_alive_frac,
            mean_episode_return: summary.mean_episode_return,
            mean_step_reward: summary.mean_step_reward,
            eval_s,
            metrics: summary.metrics,
            tracker_scalars,
        })
    }
}

/// [`TrainingHooks`] implementation for motion-tracking tasks (`Surprise-Mimic-*`), managing
/// adaptive reference-frame sampling, 150-update probe sweeps, and periodic full-clip evaluation.
pub struct TrackingHooks {
    sampler: Sampler,
    probes: ProbeSchedule,
    probe_env: Option<Box<PersistentMotionProbeEnv>>,
    eval_env: Option<Box<PeriodicMotionEvalEnv>>,
    valid: Vec<bool>,
    mirror_enabled: bool,
    bin_prior: Option<Vec<f32>>,
    gmax: f64,
    base_policy: Option<Arc<BeniOnnxBase>>,
    rollout_frames: Vec<u32>,
    rollout_mirrored: Vec<bool>,
}

impl TrackingHooks {
    /// Initializes [`TrackingHooks`] from a compiled motion-tracking [`ManagerBasedRlEnv`].
    pub fn from_env(
        env: &ManagerBasedRlEnv<Arc<ForestEngine>>,
        seed: u64,
        base_policy: Option<Arc<BeniOnnxBase>>,
    ) -> RlResult<Self> {
        let (_, mc) = env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| {
                RlError::Invalid("missing MotionCommand in motion-tracking env".into())
            })?;
        let library = mc.library().clone();
        let mirror_enabled = mc.mirror_enabled();
        let bin_prior = mc
            .resolve_bin_prior(SAMPLER_BIN_FRAMES)
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let valid = library.valid_frames();
        let sampler = Sampler::with_options(&valid, mirror_enabled, bin_prior.as_deref())
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let probes = ProbeSchedule::new_mirrored(&library.clips, seed, mirror_enabled)
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let gmax = motion_tracking_gmax(env.env_cfg());
        Ok(Self {
            sampler,
            probes,
            probe_env: None,
            eval_env: None,
            valid,
            mirror_enabled,
            bin_prior,
            gmax,
            base_policy,
            rollout_frames: Vec::new(),
            rollout_mirrored: Vec::new(),
        })
    }
}

impl TrainingHooks<Arc<ForestEngine>> for TrackingHooks {
    fn restore_checkpoint(
        &mut self,
        ckpt: &Checkpoint,
        dims: Dimensions,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        iteration: usize,
    ) -> RlResult<f64> {
        let seconds: f64 = ckpt.scalar("training_seconds")?;
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(RlError::Checkpoint(
                "invalid cumulative training seconds".into(),
            ));
        }
        let ckpt_dims = Dimensions {
            worlds: ckpt.scalar("worlds")?,
            horizon: ckpt.scalar("horizon")?,
            regression_rows: ckpt.scalar("regression_rows")?,
        };
        if ckpt_dims != dims {
            return Err(RlError::InvalidSchedule {
                field: "resume",
                reason: "requires the checkpoint window and actor regression dimensions".into(),
            });
        }
        let mut sampler =
            Sampler::from_tensors(&ckpt.tensors).map_err(|e| RlError::Checkpoint(e.to_string()))?;
        if self.mirror_enabled {
            sampler
                .expand_for_mirror(&self.valid)
                .map_err(|e| RlError::Checkpoint(e.to_string()))?;
        }
        sampler
            .set_prior(self.bin_prior.as_deref(), &self.valid)
            .map_err(|e| RlError::Checkpoint(e.to_string()))?;
        self.sampler = sampler;

        let (_, mc) = env
            .commands()
            .first_of_type::<MotionCommand>()
            .ok_or_else(|| {
                RlError::Invalid("missing MotionCommand in motion-tracking env".into())
            })?;
        let seed: u64 = ckpt.scalar("seed")?;
        self.probes = ProbeSchedule::new_mirrored(&mc.library().clips, seed, self.mirror_enabled)
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let probe_worlds = self.probes.tile_count().min(dims.worlds);
        for past_it in 0..iteration {
            if past_it >= 300 && (past_it - 300).is_multiple_of(150) {
                let _ = self.probes.draw_with_stops(probe_worlds);
            }
        }
        Ok(seconds)
    }

    fn write_run_artifacts(&self, out_dir: &Path, seed: u64, dims: Dimensions) -> RlResult<()> {
        let config = include_str!("../../assets/lafan1.toml")
            .replace(
                "hidden = [2048, 1024, 512, 256]",
                &format!("hidden = {:?}", ACTOR_HIDDEN),
            )
            .replace("seed = 0\n", &format!("seed = {seed}\n"))
            .replace(
                "num_envs = 2048\n",
                &format!("num_envs = {}\n", dims.worlds),
            )
            .replace("horizon = 64\n", &format!("horizon = {}\n", dims.horizon))
            .replace(
                "batch = 16384\n",
                &format!("batch = {}\n", dims.regression_rows),
            );
        fs::write(out_dir.join("config.resolved.toml"), config)?;
        Ok(())
    }

    fn before_start(
        &mut self,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        dims: Dimensions,
        kr_init: Key,
        device: &Device,
    ) -> RlResult<()> {
        let (starts, starts_mirrored) = self
            .sampler
            .draw_with_mirror(&self.valid, dims.worlds, kr_init.child(0), device)
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                RlError::Invalid("missing MotionCommand in motion-tracking env".into())
            })?;
        mc.set_starts_with_mirror(starts, starts_mirrored)?;
        let _ = env.reset(None)?;
        if let Some((_, mc)) = env.commands_mut().first_of_type_mut::<MotionCommand>() {
            let _ = mc.drain_window_samples();
        }
        Ok(())
    }

    fn prepare_step(
        &mut self,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        dims: Dimensions,
        step_key: Key,
        device: &Device,
    ) -> RlResult<bool> {
        let kr = step_key.child(0);
        let (frames, mirrored) = self
            .sampler
            .draw_with_mirror(&self.valid, dims.worlds, kr.child(0), device)
            .map_err(|e| RlError::Invalid(e.to_string()))?;
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                RlError::Invalid("missing MotionCommand in motion-tracking env".into())
            })?;
        mc.prepare_reset_samples(&frames, &mirrored)?;
        env.prepare_reset_pool(kr.child(1))?;
        Ok(true)
    }

    fn after_collect(&mut self, env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>) -> RlResult<()> {
        let (_, mc) = env
            .commands_mut()
            .first_of_type_mut::<MotionCommand>()
            .ok_or_else(|| {
                RlError::Invalid("missing MotionCommand in motion-tracking env".into())
            })?;
        let (frames, mirrored) = mc.drain_window_samples();
        self.rollout_frames = frames;
        self.rollout_mirrored = mirrored;
        Ok(())
    }

    fn after_update(
        &mut self,
        update_idx: usize,
        until: usize,
        dims: Dimensions,
        update: &Update,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        learner: &Learner,
    ) -> RlResult<Option<f64>> {
        let targets = (update.targets.clone() / self.gmax)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        self.sampler
            .update_with_mirror(
                &self.rollout_frames,
                &self.rollout_mirrored,
                &targets,
                &self.valid,
            )
            .map_err(|e| RlError::Invalid(e.to_string()))?;

        if update_idx >= 300 && (update_idx - 300).is_multiple_of(150) {
            surprise_rl::signal::check_interrupted()?;
            let probe_start = Instant::now();
            let probe_worlds = self.probes.tile_count().min(dims.worlds);
            let drawn = self.probes.draw_with_stops(probe_worlds);
            let runner = match &mut self.probe_env {
                Some(existing) => existing.as_mut(),
                None => {
                    let created =
                        PersistentMotionProbeEnv::new(env, self.base_policy.clone(), probe_worlds)?;
                    self.probe_env.insert(Box::new(created)).as_mut()
                }
            };
            let (probe_steps, probe_fell) = runner.run(learner, &drawn)?;
            self.sampler
                .record_probe_starts_with_mirror(&drawn, &probe_steps, &probe_fell, &self.valid)
                .map_err(|e| RlError::Invalid(e.to_string()))?;
            let elapsed_probe = probe_start.elapsed().as_secs_f64();
            eprintln!(
                "probe upd {:4}/{:<4} worlds={} ({:.2}s)",
                update_idx + 1,
                until,
                probe_worlds,
                elapsed_probe,
            );
            return Ok(Some(elapsed_probe));
        }
        Ok(None)
    }

    fn checkpoint_tensors(&self) -> Vec<PackTensor> {
        self.sampler.checkpoint_tensors()
    }

    fn persist_run_scalars(&self) -> bool {
        true
    }

    fn on_periodic_eval(
        &mut self,
        env: &mut ManagerBasedRlEnv<Arc<ForestEngine>>,
        learner: &Learner,
    ) -> RlResult<Option<HookEvalReport>> {
        surprise_rl::signal::check_interrupted()?;
        let evaluator = match &mut self.eval_env {
            Some(existing) => existing.as_mut(),
            None => {
                let created = PeriodicMotionEvalEnv::new(env, self.base_policy.clone())?;
                self.eval_env.insert(Box::new(created)).as_mut()
            }
        };
        Ok(Some(evaluator.run(learner)?))
    }
}
