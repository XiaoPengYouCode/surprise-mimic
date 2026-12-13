//! Isaac Lab-style task registry pairing [`ManagerBasedRlEnvCfg`] with algorithm [`RunnerCfg`].

use crate::Result;
use nabla_env::{
    EventMode, ManagerBasedRlEnvCfg, RewardTerm, TASK_BENI_STUNTS, default_task_id_for_robot,
    list_env_tasks, load_env_cfg,
};
use nabla_po::{HORIZON, LrScheduleCfg, UPDATES, WORLDS};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Algorithm / runner hyperparameters paired with an environment task (mirrors Isaac Lab's
/// `RslRlOnPolicyRunnerCfg` attached alongside `ManagerBasedRlEnvCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunnerCfg {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
    pub chunk_rows: usize,
    pub updates: usize,
    pub lr_schedule: LrScheduleCfg,
}

impl RunnerCfg {
    #[must_use]
    pub fn humanoid_default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 16384,
            chunk_rows: 1024,
            updates: UPDATES,
            lr_schedule: LrScheduleCfg::from_scratch(),
        }
    }

    #[must_use]
    pub fn beni_default() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 1024,
            updates: 3000,
            lr_schedule: LrScheduleCfg::from_scratch(),
        }
    }
}

/// Resolved task bundle consumed by `train`, `evaluate`, and `record`.
#[derive(Clone, Debug)]
pub struct ResolvedTask {
    pub task_id: String,
    pub env_cfg: ManagerBasedRlEnvCfg,
    pub runner_cfg: RunnerCfg,
}

/// Human-readable summary of a registered task for `cargo x tasks`.
#[derive(Clone, Debug)]
pub struct TaskSummary {
    pub id: String,
    pub default_robot: String,
    pub description: String,
    pub interval_events: Vec<String>,
    pub extra_rewards: Vec<String>,
    pub runner: RunnerCfg,
}

fn default_runner_for_task(task_id: &str) -> RunnerCfg {
    if task_id.eq_ignore_ascii_case(TASK_BENI_STUNTS) {
        RunnerCfg::beni_default()
    } else {
        RunnerCfg::humanoid_default()
    }
}

/// Enumerate all built-in registered tasks and their default manager/runner specs.
#[must_use]
pub fn list_tasks() -> Vec<TaskSummary> {
    list_env_tasks()
        .iter()
        .filter_map(|entry| {
            let cfg = entry.build(false).ok()?;
            let interval_events = cfg
                .events
                .terms
                .iter()
                .filter(|t| matches!(t.mode, EventMode::Interval { .. }))
                .map(|t| t.name.clone())
                .collect();
            let extra_rewards = cfg
                .rewards
                .terms
                .iter()
                .filter(|t| {
                    matches!(
                        t.term,
                        RewardTerm::TorsoClearancePenalty { .. }
                            | RewardTerm::SoftLandingAbsorption { .. }
                    )
                })
                .map(|t| t.name.clone())
                .collect();
            Some(TaskSummary {
                id: entry.id.to_owned(),
                default_robot: entry.default_robot.to_owned(),
                description: entry.description.to_owned(),
                interval_events,
                extra_rewards,
                runner: default_runner_for_task(entry.id),
            })
        })
        .collect()
}

/// Resolve an environment + runner configuration from `--task`, `--task-config`, and robot defaults.
///
/// - When `--task-config` is supplied, loads the TOML [`ManagerBasedRlEnvCfg`] from disk.
/// - Otherwise resolves `--task` from the global registry (defaulting to
///   `Nabla-Mimic-Beni-Stunts-v0` for `--robot beni` and `Nabla-Mimic-Humanoid-Flat-v0` otherwise).
/// - When `play` is true (evaluation / recording), strips interval perturbations and sensor noise.
/// - When `is_finetune` is true (`--init-policy`), adapts the LR schedule to `LrScheduleCfg::finetune`.
pub fn resolve_task(
    task: Option<&str>,
    task_config: Option<&Path>,
    robot_name: &str,
    play: bool,
    is_finetune: bool,
    until_update: Option<usize>,
) -> Result<ResolvedTask> {
    let env_cfg = if let Some(path) = task_config {
        let cfg = ManagerBasedRlEnvCfg::from_toml_file(path)?;
        if play { cfg.into_play() } else { cfg }
    } else {
        let id = task.unwrap_or_else(|| default_task_id_for_robot(robot_name));
        load_env_cfg(id, play)?
    };
    let task_id = env_cfg.task_id.clone();
    let mut runner_cfg = default_runner_for_task(&task_id);
    if is_finetune {
        let horizon_updates = until_update.unwrap_or(1000);
        runner_cfg.lr_schedule = LrScheduleCfg::finetune(horizon_updates);
    }
    Ok(ResolvedTask {
        task_id,
        env_cfg,
        runner_cfg,
    })
}
