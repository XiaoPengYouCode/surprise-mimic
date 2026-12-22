//! Native `surprise-board` experiment tracking integration for [`crate::on_policy_runner`].

use crate::Result;
use crate::checkpoint::put_json;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use surprise_board_sdk::env::{env_or_dotenv, load_dotenv};
pub use surprise_board_sdk::{RunMode as TrackerMode, RunState as TrackerRunState};

/// Default project name used when `SURPRISE_BOARD_PROJECT` is not overridden.
pub const DEFAULT_PROJECT: &str = "surprise-lab";

/// Programmatic tracking configuration.
///
/// Most callers pass [`TrackerConfig::default()`], which automatically reads
/// `SURPRISE_BOARD_URL`, `SURPRISE_BOARD_TOKEN`, `SURPRISE_BOARD_PROJECT`, and
/// `SURPRISE_BOARD_MODE` from process env / `.env`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrackerConfig<'a> {
    pub project: Option<&'a str>,
    pub experiment_name: Option<&'a str>,
    pub group: Option<&'a str>,
    pub notes: Option<&'a str>,
    pub tags: Vec<String>,
    pub mode: Option<TrackerMode>,
    pub server_url: Option<&'a str>,
    pub token: Option<&'a str>,
}

/// Per-update training snapshot forwarded to `surprise-board`.
pub struct UpdateMetrics<'a> {
    pub update: usize,
    pub reward: f64,
    pub loss: f64,
    pub actor_loss: f64,
    pub critic_loss: f64,
    pub done_frac: f64,
    pub env_steps: u64,
    pub step_s: f64,
    pub elapsed_s: f64,
    pub forward_s: f64,
    pub backward_s: f64,
    pub optimizer_s: f64,
    pub probe_s: Option<f64>,
    pub window_env_steps: usize,
    pub rollout_metrics: &'a BTreeMap<String, f64>,
    pub curriculum: Option<CurriculumMetrics>,
}

/// Optional curriculum state values logged under the `curriculum/` section.
#[derive(Clone, Copy, Debug)]
pub struct CurriculumMetrics {
    pub mean_terrain_level: f64,
    pub max_terrain_level: f64,
    pub command_vel_scale: f64,
    pub dr_scale: f64,
}

fn parse_mode(raw: &str) -> Option<TrackerMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cloud" | "online" => Some(TrackerMode::Cloud),
        "offline" | "local" => Some(TrackerMode::Offline),
        "disabled" | "off" | "none" => Some(TrackerMode::Disabled),
        _ => None,
    }
}

/// Live `surprise-board` run handle owned by `train_impl`.
pub struct TrainingTracker {
    run: Option<surprise_board_sdk::Run>,
}

impl TrainingTracker {
    /// Initializes tracking from `cfg`, process environment, and `.env`.
    ///
    /// In cloud mode, tracking activates automatically whenever both `SURPRISE_BOARD_URL`
    /// and `SURPRISE_BOARD_TOKEN` are provided (via `cfg`, env, or `.env`).
    pub fn start(
        cfg: &TrackerConfig<'_>,
        default_experiment_name: &str,
        out_dir: &Path,
        run_meta: &Value,
    ) -> Result<Self> {
        let dotenv = load_dotenv();
        let mode = cfg
            .mode
            .or_else(|| env_or_dotenv("SURPRISE_BOARD_MODE", &dotenv).and_then(|s| parse_mode(&s)));
        if mode == Some(TrackerMode::Disabled) {
            return Ok(Self { run: None });
        }

        let is_offline = mode == Some(TrackerMode::Offline);
        let server_url = cfg
            .server_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| env_or_dotenv("SURPRISE_BOARD_URL", &dotenv));
        let token = cfg
            .token
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| env_or_dotenv("SURPRISE_BOARD_TOKEN", &dotenv));

        if !is_offline && (server_url.is_none() || token.is_none()) {
            return Ok(Self { run: None });
        }

        let env_project = env_or_dotenv("SURPRISE_BOARD_PROJECT", &dotenv);
        let project = cfg
            .project
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_project.as_deref())
            .unwrap_or(DEFAULT_PROJECT);

        let exp_name = cfg
            .experiment_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_experiment_name);

        let mut builder = surprise_board_sdk::init(project)
            .experiment_name(exp_name)
            .config(run_meta.clone())
            .log_dir(out_dir.join("board"));

        if let Some(group) = cfg.group.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.group(group);
        }
        if let Some(notes) = cfg.notes.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.notes(notes);
        }
        if !cfg.tags.is_empty() {
            builder = builder.tags(cfg.tags.iter().cloned());
        }
        if let Some(m) = mode {
            builder = builder.mode(m);
        }
        if let Some(url) = server_url {
            builder = builder.server_url(url);
        }
        if let Some(tok) = token {
            builder = builder.token(tok);
        }

        let run = builder.start()?;
        let info = run.info();
        if let Some(url) = run.web_url() {
            eprintln!(
                "SurpriseBoard tracking active (project={} exp={} run={}): {url}",
                info.project, info.experiment_name, info.run_id
            );
        } else {
            eprintln!(
                "SurpriseBoard tracking active (mode={:?} project={} exp={} run={} dir={})",
                info.mode,
                info.project,
                info.experiment_name,
                info.run_id,
                out_dir.join("board").display()
            );
        }
        put_json(
            &out_dir.join("board_run.json"),
            &json!({
                "mode": format!("{:?}", info.mode),
                "project": info.project,
                "run_id": info.run_id,
                "experiment_name": info.experiment_name,
                "web_url": info.web_url,
            }),
        )?;

        Ok(Self { run: Some(run) })
    }

    /// Logs a single training update's core metrics, performance timings, rollout diagnostics,
    /// and optional curriculum snapshot (non-blocking).
    pub fn log_update(&self, m: &UpdateMetrics<'_>) {
        let Some(run) = &self.run else {
            return;
        };
        let step = i64::try_from(m.update).unwrap_or(i64::MAX);
        let mut points: Vec<(&str, f64)> = Vec::with_capacity(16 + m.rollout_metrics.len());
        points.push(("train/reward", m.reward));
        points.push(("train/loss", m.loss));
        points.push(("train/actor_loss", m.actor_loss));
        points.push(("train/critic_loss", m.critic_loss));
        points.push(("train/done_frac", m.done_frac));
        points.push(("train/env_steps", m.env_steps as f64));
        points.push(("perf/step_s", m.step_s));
        points.push(("perf/elapsed_s", m.elapsed_s));
        points.push(("perf/forward_s", m.forward_s));
        points.push(("perf/backward_s", m.backward_s));
        points.push(("perf/optimizer_s", m.optimizer_s));
        if let Some(probe_s) = m.probe_s {
            points.push(("perf/probe_s", probe_s));
        }
        if m.step_s > 0.0 && m.window_env_steps > 0 {
            points.push(("perf/env_steps_per_s", m.window_env_steps as f64 / m.step_s));
        }
        if let Some(curr) = m.curriculum {
            points.push(("curriculum/mean_terrain_level", curr.mean_terrain_level));
            points.push(("curriculum/max_terrain_level", curr.max_terrain_level));
            points.push(("curriculum/command_vel_scale", curr.command_vel_scale));
            points.push(("curriculum/dr_scale", curr.dr_scale));
        }
        for (k, &v) in m.rollout_metrics {
            points.push((k.as_str(), v));
        }
        if let Err(err) = run.log_step(step, m.elapsed_s, m.env_steps, points) {
            eprintln!(
                "SurpriseBoard warning: failed queuing metrics at update {}: {err}",
                m.update
            );
        }
    }

    /// Logs periodic deterministic evaluation metrics (non-blocking).
    pub fn log_eval(
        &self,
        update: usize,
        elapsed_s: f64,
        env_steps: u64,
        metrics: &BTreeMap<String, f64>,
    ) {
        let Some(run) = &self.run else {
            return;
        };
        if metrics.is_empty() {
            return;
        }
        let step = i64::try_from(update).unwrap_or(i64::MAX);
        let pairs: Vec<(&str, f64)> = metrics.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        if let Err(err) =
            run.log_eval_with_meta(step, Some(elapsed_s), Some(env_steps), pairs, None)
        {
            eprintln!("SurpriseBoard warning: failed queuing eval at update {update}: {err}");
        }
    }

    pub fn finish(self) {
        self.finish_with_outcome(TrackerOutcome::Finished);
    }

    pub fn abort(self) {
        self.finish_with_outcome(TrackerOutcome::Aborted);
    }

    pub fn crash(self) {
        self.finish_with_outcome(TrackerOutcome::Crashed);
    }

    pub fn finish_for_result<T>(self, result: &Result<T>) {
        match result {
            Ok(_) => self.finish(),
            Err(crate::Error::Interrupted { .. }) => self.abort(),
            Err(_) => self.crash(),
        }
    }

    fn finish_with_outcome(self, outcome: TrackerOutcome) {
        let state = match outcome {
            TrackerOutcome::Finished => TrackerRunState::Finished,
            TrackerOutcome::Aborted => TrackerRunState::Killed,
            TrackerOutcome::Crashed => TrackerRunState::Failed,
        };
        if let Some(run) = self.run
            && let Err(err) = run.finish(state)
        {
            eprintln!(
                "SurpriseBoard warning: failed reporting final state {} cleanly: {err}",
                state.as_str()
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackerOutcome {
    Finished,
    Aborted,
    Crashed,
}
