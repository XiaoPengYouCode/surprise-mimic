//! Optional SwanLab experiment tracking integration for [`crate::on_policy_runner`].
//!
//! Enabled by default via the `swanlab` Cargo feature and powered by [`swanlab_sdk`]
//! (native synchronous Rust SDK with background HTTP upload thread), adding zero
//! synchronization overhead to the GPU training loop.
//!
//! Configuration is loaded automatically at training startup from process environment
//! variables and `.env` (searched from the current directory upward), using
//! [`DEFAULT_SWANLAB_PROJECT`] as the default project name.

use crate::Result;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[cfg(feature = "swanlab")]
use crate::checkpoint::put_json;
#[cfg(feature = "swanlab")]
use serde_json::json;
#[cfg(feature = "swanlab")]
pub use swanlab_sdk::{LogLevel, RunMode as SwanLabMode, RunState as SwanLabRunState};

#[cfg(not(feature = "swanlab"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwanLabMode {
    Cloud,
    Offline,
    Disabled,
}

/// Hardcoded default SwanLab project name used when `SWANLAB_PROJECT` is not overridden.
pub const DEFAULT_SWANLAB_PROJECT: &str = "surprise-lab";

/// Programmatic SwanLab tracking configuration.
///
/// Most callers simply pass [`SwanLabConfig::default()`], which automatically reads
/// `SWANLAB_API_KEY` (and optional `SWANLAB_PROJECT`, `SWANLAB_MODE`, `SWANLAB_WORKSPACE`,
/// `SWANLAB_HOST`, `SWANLAB_WEB_HOST`) from process env / `.env` and defaults the project
/// name to [`DEFAULT_SWANLAB_PROJECT`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SwanLabConfig<'a> {
    pub project: Option<&'a str>,
    pub workspace: Option<&'a str>,
    pub experiment_name: Option<&'a str>,
    pub description: Option<&'a str>,
    pub group: Option<&'a str>,
    pub tags: Vec<String>,
    pub mode: Option<SwanLabMode>,
    pub api_host: Option<&'a str>,
    pub web_host: Option<&'a str>,
}

/// Per-update training snapshot forwarded to SwanLab.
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
    /// Periodic failure-probe sweep duration when executed on this update (`None` otherwise).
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

/// Parses `.env` text into a `KEY -> VALUE` map without mutating process environment state.
fn parse_dotenv_str(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let val = v.trim();
        let val = if let Some(rest) = val.strip_prefix('"') {
            rest.split_once('"').map_or(val, |(inner, _)| inner)
        } else if let Some(rest) = val.strip_prefix('\'') {
            rest.split_once('\'').map_or(val, |(inner, _)| inner)
        } else if let Some(idx) = val.find(" #") {
            val[..idx].trim_end()
        } else {
            val
        };
        map.insert(key.to_owned(), val.to_owned());
    }
    map
}

fn find_dotenv(start: &Path) -> Option<PathBuf> {
    let mut dir = Some(start);
    while let Some(current) = dir {
        let candidate = current.join(".env");
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = current.parent();
    }
    None
}

fn load_dotenv() -> BTreeMap<String, String> {
    let Ok(cwd) = std::env::current_dir() else {
        return BTreeMap::new();
    };
    let Some(path) = find_dotenv(&cwd) else {
        return BTreeMap::new();
    };
    std::fs::read_to_string(path)
        .map(|s| parse_dotenv_str(&s))
        .unwrap_or_default()
}

fn env_or_dotenv(key: &str, dotenv: &BTreeMap<String, String>) -> Option<String> {
    std::env::var(key)
        .ok()
        .or_else(|| dotenv.get(key).cloned())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

#[cfg(feature = "swanlab")]
fn parse_mode(raw: &str) -> Option<SwanLabMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cloud" | "online" => Some(SwanLabMode::Cloud),
        "offline" | "local" => Some(SwanLabMode::Offline),
        "disabled" | "off" => Some(SwanLabMode::Disabled),
        _ => None,
    }
}

#[cfg(feature = "swanlab")]
fn has_netrc_credentials() -> bool {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".swanlab").join(".netrc"))
        .is_some_and(|p| p.is_file())
}

/// Live SwanLab run handle owned by `train_impl`.
///
/// When tracking is disabled or compiled without the `swanlab` feature, every method
/// is a zero-cost no-op.
pub struct TrainingTracker {
    #[cfg(feature = "swanlab")]
    run: Option<swanlab_sdk::Run>,
}

impl TrainingTracker {
    /// Initializes SwanLab tracking from `cfg`, process environment, and `.env`.
    ///
    /// Uses [`DEFAULT_SWANLAB_PROJECT`] unless overridden via `cfg.project` or
    /// `SWANLAB_PROJECT`. In cloud mode, tracking activates automatically whenever
    /// `SWANLAB_API_KEY` (in env or `.env`) or `~/.swanlab/.netrc` is present.
    #[cfg(feature = "swanlab")]
    pub fn start(
        cfg: &SwanLabConfig<'_>,
        default_experiment_name: &str,
        out_dir: &Path,
        run_meta: &Value,
    ) -> Result<Self> {
        let dotenv = load_dotenv();
        let mode = cfg
            .mode
            .or_else(|| env_or_dotenv("SWANLAB_MODE", &dotenv).and_then(|raw| parse_mode(&raw)));
        if mode == Some(SwanLabMode::Disabled) {
            return Ok(Self { run: None });
        }

        let api_key = env_or_dotenv("SWANLAB_API_KEY", &dotenv);
        let is_offline = mode == Some(SwanLabMode::Offline);
        if !is_offline && api_key.is_none() && !has_netrc_credentials() {
            return Ok(Self { run: None });
        }

        let env_project = env_or_dotenv("SWANLAB_PROJECT", &dotenv);
        let project = cfg
            .project
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_project.as_deref())
            .unwrap_or(DEFAULT_SWANLAB_PROJECT);

        let exp_name = cfg
            .experiment_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_experiment_name);

        let mut builder = swanlab_sdk::init(project)
            .experiment_name(exp_name)
            .job_type("train")
            .config(run_meta.clone())
            .log_dir(out_dir.join("swanlab"));

        if let Some(key) = api_key {
            builder = builder.api_key(key);
        }

        let env_ws = env_or_dotenv("SWANLAB_WORKSPACE", &dotenv);
        if let Some(ws) = cfg
            .workspace
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_ws.as_deref())
        {
            builder = builder.workspace(ws);
        }
        if let Some(desc) = cfg.description.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.description(desc);
        }
        if let Some(group) = cfg.group.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.group(group);
        }
        if !cfg.tags.is_empty() {
            builder = builder.tags(cfg.tags.iter().cloned());
        }
        if let Some(mode) = mode {
            builder = builder.mode(mode);
        }
        let env_host = env_or_dotenv("SWANLAB_HOST", &dotenv);
        if let Some(host) = cfg
            .api_host
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_host.as_deref())
        {
            builder = builder.api_host(host);
        }
        let env_web_host = env_or_dotenv("SWANLAB_WEB_HOST", &dotenv);
        if let Some(web_host) = cfg
            .web_host
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(env_web_host.as_deref())
        {
            builder = builder.web_host(web_host);
        }

        let run = builder.start()?;
        let info = run.info();
        if let Some(url) = run.web_url() {
            eprintln!(
                "SwanLab tracking active (project={} exp={} run={}): {url}",
                info.project, info.experiment_name, info.experiment_id
            );
        } else {
            eprintln!(
                "SwanLab tracking active (mode={:?} project={} exp={} run={} dir={})",
                info.mode,
                info.project,
                info.experiment_name,
                info.experiment_id,
                out_dir.join("swanlab").display()
            );
        }
        put_json(
            &out_dir.join("swanlab_run.json"),
            &json!({
                "mode": format!("{:?}", info.mode),
                "username": info.username,
                "project": info.project,
                "project_id": info.project_id,
                "experiment_id": info.experiment_id,
                "experiment_name": info.experiment_name,
                "web_url": info.web_url,
            }),
        )?;

        Ok(Self { run: Some(run) })
    }

    #[cfg(not(feature = "swanlab"))]
    pub fn start(
        _cfg: &SwanLabConfig<'_>,
        _default_experiment_name: &str,
        _out_dir: &Path,
        _run_meta: &Value,
    ) -> Result<Self> {
        let _ = (load_dotenv, env_or_dotenv);
        Ok(Self {})
    }

    /// Logs a single training update's core metrics, performance timings, rollout diagnostics,
    /// and optional curriculum snapshot (non-blocking).
    pub fn log_update(&self, m: &UpdateMetrics<'_>) {
        #[cfg(feature = "swanlab")]
        {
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
            if let Err(err) = run.log(step, points) {
                eprintln!(
                    "SwanLab warning: failed queuing metrics at update {}: {err}",
                    m.update
                );
            }
        }
        #[cfg(not(feature = "swanlab"))]
        {
            let _ = m;
        }
    }

    /// Logs periodic deterministic evaluation metrics under the `eval/` section (non-blocking).
    pub fn log_eval(&self, update: usize, metrics: &BTreeMap<String, f64>) {
        #[cfg(feature = "swanlab")]
        {
            let Some(run) = &self.run else {
                return;
            };
            if metrics.is_empty() {
                return;
            }
            let step = i64::try_from(update).unwrap_or(i64::MAX);
            let owned: Vec<(String, f64)> = metrics
                .iter()
                .map(|(k, &v)| {
                    let key = if k.starts_with("eval/") {
                        k.clone()
                    } else {
                        format!("eval/{k}")
                    };
                    (key, v)
                })
                .collect();
            let points: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            if let Err(err) = run.log(step, points) {
                eprintln!("SwanLab warning: failed queuing eval metrics at update {update}: {err}");
            }
        }
        #[cfg(not(feature = "swanlab"))]
        {
            let _ = (update, metrics);
        }
    }

    /// Forwards a periodic summary line to SwanLab's console log panel (non-blocking).
    pub fn log_line(&self, update: usize, message: &str) {
        #[cfg(feature = "swanlab")]
        {
            let Some(run) = &self.run else {
                return;
            };
            let step = i64::try_from(update).unwrap_or(i64::MAX);
            if let Err(err) = run.log_console(LogLevel::Info, step, message) {
                eprintln!("SwanLab warning: failed queuing log at update {update}: {err}");
            }
        }
        #[cfg(not(feature = "swanlab"))]
        {
            let _ = (update, message);
        }
    }

    /// Flushes all pending metrics and marks the SwanLab run as `FINISHED`.
    pub fn finish(self) {
        self.finish_with_outcome(TrackerOutcome::Finished);
    }

    /// Flushes all pending metrics and marks the SwanLab run as `ABORTED`
    /// (e.g. after `SIGINT` / `Ctrl+C` or `SIGTERM`).
    pub fn abort(self) {
        self.finish_with_outcome(TrackerOutcome::Aborted);
    }

    /// Flushes all pending metrics and marks the SwanLab run as `CRASHED`
    /// (e.g. after a non-finite metric or runtime error).
    pub fn crash(self) {
        self.finish_with_outcome(TrackerOutcome::Crashed);
    }

    /// Finalizes the SwanLab run according to the training loop outcome, mirroring
    /// `rsl_rl`'s `OnPolicyRunner.learn()` logger lifecycle (`FINISHED` / `ABORTED` / `CRASHED`).
    pub fn finish_for_result<T>(self, result: &Result<T>) {
        match result {
            Ok(_) => self.finish(),
            Err(crate::Error::Interrupted { .. }) => self.abort(),
            Err(_) => self.crash(),
        }
    }

    fn finish_with_outcome(self, outcome: TrackerOutcome) {
        #[cfg(feature = "swanlab")]
        {
            let state = match outcome {
                TrackerOutcome::Finished => SwanLabRunState::Finished,
                TrackerOutcome::Aborted => SwanLabRunState::Aborted,
                TrackerOutcome::Crashed => SwanLabRunState::Crashed,
            };
            let mut this = self;
            if let Some(run) = this.run.take()
                && let Err(err) = run.finish_with_state(state)
            {
                eprintln!(
                    "SwanLab warning: failed reporting final state {} cleanly: {err}",
                    state.as_str()
                );
            }
        }
        #[cfg(not(feature = "swanlab"))]
        {
            let _ = (self, outcome);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackerOutcome {
    Finished,
    Aborted,
    Crashed,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_parser_handles_quotes_comments_and_export() {
        let parsed = parse_dotenv_str(
            "\n# comment\nSWANLAB_API_KEY=abc123\nexport SWANLAB_PROJECT=\"my-proj\"\nSWANLAB_MODE='offline' # trailing\n",
        );
        assert_eq!(
            parsed.get("SWANLAB_API_KEY").map(String::as_str),
            Some("abc123")
        );
        assert_eq!(
            parsed.get("SWANLAB_PROJECT").map(String::as_str),
            Some("my-proj")
        );
        assert_eq!(
            parsed.get("SWANLAB_MODE").map(String::as_str),
            Some("offline")
        );
    }

    #[cfg(feature = "swanlab")]
    #[test]
    fn offline_tracker_uses_default_project_and_writes_metadata() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = SwanLabConfig {
            mode: Some(SwanLabMode::Offline),
            ..SwanLabConfig::default()
        };
        let meta = serde_json::json!({ "task_id": "Surprise-Mimic-Unitree-G1-Grounded-v0", "worlds": 2048 });
        let tracker = TrainingTracker::start(&cfg, "g1_mimic_unitree43", dir.path(), &meta)
            .expect("start offline tracker");

        let mut rollout_metrics = BTreeMap::new();
        rollout_metrics.insert("reward/foot_pos".into(), 0.012);
        rollout_metrics.insert("tracking/joint_abs_err".into(), 0.085);

        tracker.log_update(&UpdateMetrics {
            update: 42,
            reward: 0.095,
            loss: -4.2,
            actor_loss: -2.1,
            critic_loss: 0.15,
            done_frac: 0.004,
            env_steps: 131_072,
            step_s: 6.2,
            elapsed_s: 260.4,
            forward_s: 2.3,
            backward_s: 2.1,
            optimizer_s: 1.7,
            probe_s: Some(1.2),
            window_env_steps: 131_072,
            rollout_metrics: &rollout_metrics,
            curriculum: None,
        });
        tracker.log_line(42, "upd 42/1000 rew=+0.0950");
        let mut eval_metrics = BTreeMap::new();
        eval_metrics.insert("survival_rate".into(), 1.0);
        eval_metrics.insert("tracking/joint_abs_err".into(), 0.081);
        tracker.log_eval(42, &eval_metrics);
        tracker.finish();

        let saved: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("swanlab_run.json"))
                .expect("read swanlab_run.json"),
        )
        .expect("parse swanlab_run.json");
        assert_eq!(saved["project"], DEFAULT_SWANLAB_PROJECT);
        assert_eq!(saved["experiment_name"], "g1_mimic_unitree43");
    }

    #[cfg(feature = "swanlab")]
    #[test]
    fn finish_for_result_reports_finished_aborted_and_crashed_states() {
        let cases: [(&str, Result<()>, &str); 3] = [
            ("ok_run", Ok(()), "FINISHED"),
            (
                "interrupted_run",
                Err(crate::Error::Interrupted {
                    signal: crate::signal::TerminationSignal::SigInt,
                }),
                "ABORTED",
            ),
            (
                "crashed_run",
                Err(crate::Error::NonFiniteMetric {
                    update: 7,
                    metric: "reward",
                }),
                "CRASHED",
            ),
        ];

        for (name, outcome, expected_state) in cases {
            let dir = tempfile::tempdir().expect("tempdir");
            let cfg = SwanLabConfig {
                mode: Some(SwanLabMode::Offline),
                ..SwanLabConfig::default()
            };
            let tracker = TrainingTracker::start(&cfg, name, dir.path(), &serde_json::json!({}))
                .expect("start offline tracker");
            tracker.finish_for_result(&outcome);

            let saved: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(dir.path().join("swanlab_run.json"))
                    .expect("read swanlab_run.json"),
            )
            .expect("parse swanlab_run.json");
            let exp_id = saved["experiment_id"]
                .as_str()
                .expect("experiment_id string");
            let state_path = dir.path().join("swanlab").join(exp_id).join("state.json");
            let state_json: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&state_path).expect("read offline state.json"),
            )
            .expect("parse offline state.json");
            assert_eq!(
                state_json["state"], expected_state,
                "unexpected final SwanLab state for {name}"
            );
        }
    }
}
