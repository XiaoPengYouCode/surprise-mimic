//! Surprise Lab task registry pairing [`ManagerBasedRlEnvCfg`] with algorithm [`RunnerCfg`].

use crate::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use surprise_lab::envs::{EventMode, ManagerBasedRlEnvCfg};
use surprise_lab::registry::{
    TASK_JUMP_SERIALLEG, TASK_JUMP_SERIALLEG_ROUGH, TASK_LOCOMOTION_SERIALLEG_RMA,
    TASK_STAIRS_PERCEPTIVE, TASK_STANDUP_SERIALLEG, TASK_VELOCITY_FLAT, TASK_VELOCITY_ROUGH,
    TASK_VELOCITY_SERIALLEG, TASK_VELOCITY_SERIALLEG_ROUGH, TASK_VELOCITY_WHEEL_LEGGED,
    canonical_task_id, find_registered_task, list_all_env_tasks,
};
use surprise_mimic::mdp::commands::FUNC_MOTION;
use surprise_mimic::tracking_env_cfg::{
    TASK_BENI_STUNTS, TASK_ROBO_PARTY_RP1_GROUNDED, TASK_UNITREE_G1_GROUNDED, register_plugin,
};
use surprise_po::{HORIZON, LrScheduleCfg, PolicySpec, UPDATES, WORLDS};

/// Ensures built-in domain plugins (such as `surprise-mimic`) have registered their MDP term
/// factories and task presets into `surprise_lab`. Idempotent and thread-safe.
pub fn ensure_plugins_registered() {
    register_plugin();
}

/// Returns `true` when `cfg` configures a `"mimic::motion"` command term.
#[must_use]
pub fn is_motion_tracking_cfg(cfg: &ManagerBasedRlEnvCfg) -> bool {
    cfg.commands.terms.iter().any(|c| c.func == FUNC_MOTION)
}

/// Default task ID selected when `--task` is omitted for backwards-compatible CLI invocation.
fn default_task_id_for_robot(robot_id: &str) -> &'static str {
    if robot_id.eq_ignore_ascii_case("beni")
        || robot_id.eq_ignore_ascii_case("open_beni")
        || robot_id.eq_ignore_ascii_case("open-beni")
    {
        TASK_BENI_STUNTS
    } else if robot_id.eq_ignore_ascii_case("serialleg")
        || robot_id.eq_ignore_ascii_case("se3")
        || robot_id.eq_ignore_ascii_case("se3_rl")
        || robot_id.eq_ignore_ascii_case("se3-rl")
    {
        TASK_VELOCITY_SERIALLEG
    } else if robot_id.eq_ignore_ascii_case("rp1") {
        TASK_ROBO_PARTY_RP1_GROUNDED
    } else {
        TASK_UNITREE_G1_GROUNDED
    }
}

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
    /// Enable EMA actor empirical observation normalization (`EmpiricalNormalization`).
    #[serde(default)]
    pub obs_normalization: bool,
    /// Optional override for feed-forward/recurrent actor MLP hidden widths (`0` skips slot).
    #[serde(default)]
    pub actor_hidden: Option<[usize; 3]>,
    /// Optional override for critic MLP hidden widths (`0` skips slot).
    #[serde(default)]
    pub critic_hidden: Option<[usize; 3]>,
    /// Optional GRU hidden width; when `Some(h)` with `h > 0`, selects `PolicyArch::Recurrent`.
    #[serde(default)]
    pub recurrent_hidden: Option<usize>,
    #[serde(default)]
    pub depth_latent_dim: Option<usize>,
    /// Default experiment directory / tracker run name under `logs/` (mirrors Isaac Lab's
    /// `RslRlOnPolicyRunnerCfg.experiment_name`).
    #[serde(default)]
    pub experiment_name: Option<String>,
    /// Optional default motion dataset directory for motion-tracking tasks when `--data` is omitted.
    #[serde(default)]
    pub default_data: Option<String>,
}

impl RunnerCfg {
    #[must_use]
    pub fn humanoid_default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 8192,
            chunk_rows: 16384,
            updates: UPDATES,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: false,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("g1_mimic".into()),
            default_data: Some("datasets/retargeted/unitree_g1".into()),
        }
    }

    #[must_use]
    pub fn rp1_default() -> Self {
        Self {
            experiment_name: Some("robo_party_rp1_mimic_grounded".into()),
            default_data: Some("datasets/retargeted/roboparty_rp1".into()),
            ..Self::humanoid_default()
        }
    }

    #[must_use]
    pub fn beni_default() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 3000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: false,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("beni_stunts".into()),
            default_data: None,
        }
    }

    #[must_use]
    pub fn velocity_flat() -> Self {
        Self {
            worlds: 512,
            horizon: 32,
            regression_rows: 4096,
            chunk_rows: 16384,
            updates: 2000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: false,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("g1_velocity_flat".into()),
            default_data: None,
        }
    }

    #[must_use]
    pub fn velocity_wheel_legged() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 2000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: false,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("velocity_wheel_legged".into()),
            default_data: None,
        }
    }

    #[must_use]
    pub fn jump_serialleg() -> Self {
        Self {
            worlds: 256,
            horizon: 56,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 2000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: false,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("serialleg_jump".into()),
            default_data: None,
        }
    }

    #[must_use]
    pub fn standup_serialleg() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 1500,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: true,
            actor_hidden: Some([256, 128, 64]),
            critic_hidden: Some([256, 128, 0]),
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("serialleg_standup".into()),
            default_data: None,
        }
    }

    #[must_use]
    pub fn locomotion_serialleg_rma() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 2000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: true,
            actor_hidden: Some([512, 256, 128]),
            critic_hidden: Some([512, 256, 128]),
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: Some("serialleg_rma".into()),
            default_data: None,
        }
    }

    /// Clean default runner configuration for custom manager-based tasks.
    #[must_use]
    pub fn manager_based() -> Self {
        Self {
            worlds: 256,
            horizon: 32,
            regression_rows: 2048,
            chunk_rows: 16384,
            updates: 2000,
            lr_schedule: LrScheduleCfg::from_scratch(),
            obs_normalization: true,
            actor_hidden: None,
            critic_hidden: None,
            recurrent_hidden: None,
            depth_latent_dim: None,
            experiment_name: None,
            default_data: None,
        }
    }

    /// Resolves the motion dataset directory for a task: explicit `--data` always wins;
    /// otherwise uses `self.default_data` when present on disk (falling back to `"data"` when
    /// `"data"` exists).
    #[must_use]
    pub fn resolve_data_dir(&self, explicit: Option<&Path>) -> PathBuf {
        if let Some(dir) = explicit {
            return dir.to_path_buf();
        }
        if let Some(default) = self.default_data.as_deref() {
            let path = PathBuf::from(default);
            if path.exists() {
                return path;
            }
            let fallback = PathBuf::from("data");
            if fallback.exists() {
                return fallback;
            }
            return path;
        }
        PathBuf::from("data")
    }

    /// Resolves the default output root directory under `logs/` when `--output` is omitted.
    #[must_use]
    pub fn default_output_root(&self, task_id: &str) -> PathBuf {
        let name = self
            .experiment_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(task_id);
        Path::new("logs").join(name)
    }

    /// Builds the [`PolicySpec`] for single-stream (`FeedForward` / `Recurrent`) tasks
    /// honoring `obs_normalization`, `actor_hidden`, `critic_hidden`, and `recurrent_hidden`.
    #[must_use]
    pub fn policy_spec(&self, obs_dim: usize, critic_dim: usize, actions: usize) -> PolicySpec {
        let mut spec = match self.recurrent_hidden.filter(|&h| h > 0) {
            Some(hidden) => PolicySpec::recurrent(obs_dim, critic_dim, actions, hidden),
            None => PolicySpec::feed_forward(obs_dim, critic_dim, actions),
        };
        if let Some(h) = self.actor_hidden {
            spec = spec.with_actor_hidden(h);
        }
        if let Some(h) = self.critic_hidden {
            spec = spec.with_critic_hidden(h);
        }
        spec.with_obs_norm(self.obs_normalization)
    }
}

/// CLI or programmatic overrides applied onto a resolved task's [`RunnerCfg`] and [`ManagerBasedRlEnvCfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunnerOverrides {
    /// Override GRU hidden size (`Some(0)` disables recurrence; `Some(h)` enables `PolicyArch::Recurrent`).
    pub recurrent_hidden: Option<usize>,
    pub depth_latent_dim: Option<usize>,
    /// Override actor EMA `EmpiricalNormalization`.
    pub obs_normalization: Option<bool>,
    /// Override actor MLP hidden layer widths.
    pub actor_hidden: Option<[usize; 3]>,
    /// Override critic MLP hidden layer widths.
    pub critic_hidden: Option<[usize; 3]>,
    /// Override runtime sagittal-plane trajectory mirroring probability in `[0.0, 1.0]` on
    /// `"mimic::motion"` command terms (`0.5` for training, `1.0` for mirrored eval/record).
    pub mirror_prob: Option<f32>,
}

impl RunnerOverrides {
    /// Returns `true` when no CLI/programmatic overrides are set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.recurrent_hidden.is_none()
            && self.depth_latent_dim.is_none()
            && self.obs_normalization.is_none()
            && self.actor_hidden.is_none()
            && self.critic_hidden.is_none()
    }

    /// Applies any configured overrides onto `cfg` in place.
    pub fn apply(&self, cfg: &mut RunnerCfg) {
        if let Some(h) = self.recurrent_hidden {
            cfg.recurrent_hidden = (h > 0).then_some(h);
        }
        if let Some(d) = self.depth_latent_dim {
            cfg.depth_latent_dim = (d > 0).then_some(d);
        }
        if let Some(enable) = self.obs_normalization {
            cfg.obs_normalization = enable;
        }
        if let Some(widths) = self.actor_hidden {
            cfg.actor_hidden = Some(widths);
        }
        if let Some(widths) = self.critic_hidden {
            cfg.critic_hidden = Some(widths);
        }
    }

    /// Applies environment-level overrides (such as `--mirror` / `--mirror-prob`) onto `env_cfg`.
    pub fn apply_env(&self, env_cfg: &mut ManagerBasedRlEnvCfg) -> Result<()> {
        let Some(prob) = self.mirror_prob else {
            return Ok(());
        };
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(crate::Error::Invalid(format!(
                "mirror_prob must be finite and within [0.0, 1.0], got {prob}"
            )));
        }
        let mut applied = false;
        for term in &mut env_cfg.commands.terms {
            if term.func == FUNC_MOTION {
                let mut params: surprise_mimic::mdp::commands::MotionCommandParams =
                    serde_json::from_value(term.params.clone()).unwrap_or_default();
                params.mirror_prob = prob;
                term.params = serde_json::to_value(&params)
                    .map_err(|e| crate::Error::Invalid(e.to_string()))?;
                applied = true;
            }
        }
        if !applied {
            return Err(crate::Error::Invalid(
                "--mirror / --mirror-prob requires a motion-tracking task with a `mimic::motion` command term"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Resolved task bundle consumed by `train`, `evaluate`, and `record`.
#[derive(Clone, Debug)]
pub struct ResolvedTask {
    pub task_id: String,
    pub default_robot: String,
    pub env_cfg: ManagerBasedRlEnvCfg,
    pub runner_cfg: RunnerCfg,
}

/// Human-readable summary of a registered task for `cargo x tasks`.
#[derive(Clone, Debug)]
pub struct TaskSummary {
    pub id: String,
    pub default_robot: String,
    pub description: String,
    pub commands: Vec<String>,
    pub obs_groups: Vec<String>,
    pub interval_events: Vec<String>,
    pub extra_rewards: Vec<String>,
    pub runner: RunnerCfg,
}

fn dynamic_runners() -> &'static RwLock<BTreeMap<String, RunnerCfg>> {
    static RUNNERS: OnceLock<RwLock<BTreeMap<String, RunnerCfg>>> = OnceLock::new();
    RUNNERS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Dynamically register (or replace) a [`RunnerCfg`] associated with `task_id`.
///
/// Pair with [`surprise_lab::registry::register_env_task`] so custom tasks resolve with their intended
/// runner hyperparameters via [`resolve_task`] and appear accurately in [`list_tasks`].
pub fn register_runner_cfg(task_id: impl Into<String>, runner: RunnerCfg) {
    ensure_plugins_registered();
    let raw = task_id.into();
    let key = canonical_task_id(&raw).to_ascii_lowercase();
    if key.is_empty() {
        return;
    }
    let mut guard = dynamic_runners()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(key, runner);
}

fn runner_for_task(task_id: &str) -> RunnerCfg {
    let key = canonical_task_id(task_id).to_ascii_lowercase();
    if let Some(runner) = dynamic_runners()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .cloned()
    {
        return runner;
    }
    default_runner_for_task(task_id)
}

fn default_runner_for_task(task_id: &str) -> RunnerCfg {
    if task_id.eq_ignore_ascii_case(TASK_UNITREE_G1_GROUNDED) {
        RunnerCfg {
            experiment_name: Some("unitree_g1_mimic_grounded".into()),
            ..RunnerCfg::humanoid_default()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_ROBO_PARTY_RP1_GROUNDED) {
        RunnerCfg::rp1_default()
    } else if task_id.eq_ignore_ascii_case(TASK_BENI_STUNTS) {
        RunnerCfg::beni_default()
    } else if task_id.eq_ignore_ascii_case(TASK_STANDUP_SERIALLEG) {
        RunnerCfg::standup_serialleg()
    } else if task_id.eq_ignore_ascii_case(TASK_LOCOMOTION_SERIALLEG_RMA) {
        RunnerCfg::locomotion_serialleg_rma()
    } else if task_id.eq_ignore_ascii_case(TASK_JUMP_SERIALLEG) {
        RunnerCfg {
            experiment_name: Some("serialleg_jump_flat".into()),
            ..RunnerCfg::jump_serialleg()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_JUMP_SERIALLEG_ROUGH) {
        RunnerCfg {
            experiment_name: Some("serialleg_jump_rough".into()),
            ..RunnerCfg::jump_serialleg()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_VELOCITY_WHEEL_LEGGED) {
        RunnerCfg {
            experiment_name: Some("beni_velocity".into()),
            ..RunnerCfg::velocity_wheel_legged()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_VELOCITY_SERIALLEG) {
        RunnerCfg {
            experiment_name: Some("serialleg_velocity_flat".into()),
            ..RunnerCfg::velocity_wheel_legged()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_VELOCITY_SERIALLEG_ROUGH) {
        RunnerCfg {
            experiment_name: Some("serialleg_velocity_rough".into()),
            ..RunnerCfg::velocity_wheel_legged()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_VELOCITY_FLAT) {
        RunnerCfg::velocity_flat()
    } else if task_id.eq_ignore_ascii_case(TASK_VELOCITY_ROUGH) {
        RunnerCfg {
            experiment_name: Some("g1_velocity_rough".into()),
            ..RunnerCfg::velocity_flat()
        }
    } else if task_id.eq_ignore_ascii_case(TASK_STAIRS_PERCEPTIVE) {
        RunnerCfg {
            updates: 5000,
            lr_schedule: LrScheduleCfg::from_scratch_for(5000),
            obs_normalization: true,
            recurrent_hidden: Some(256),
            depth_latent_dim: Some(64),
            experiment_name: Some("g1_stairs_perceptive".into()),
            ..RunnerCfg::velocity_flat()
        }
    } else {
        RunnerCfg::manager_based()
    }
}

fn is_extra_reward_func(func: &str) -> bool {
    matches!(
        func,
        surprise_mimic::mdp::rewards::FUNC_PELVIS_ORI
            | surprise_mimic::mdp::rewards::FUNC_FOOT_POS
            | surprise_mimic::mdp::rewards::FUNC_FOOT_ORI
            | surprise_mimic::mdp::rewards::FUNC_FOOT_LANDING_IMPACT
            | surprise_lab::envs::mdp::rewards::FUNC_TORSO_CLEARANCE_PENALTY
            | surprise_mimic::mdp::rewards::FUNC_SOFT_LANDING_ABSORPTION
            | surprise_lab::envs::mdp::rewards::FUNC_JUMP_APEX_HEIGHT
            | surprise_lab::envs::mdp::rewards::FUNC_FEET_AIR_TIME
            | surprise_lab::envs::mdp::rewards::FUNC_FEET_SLIDE
            | surprise_lab::envs::mdp::rewards::FUNC_FOOT_CLEARANCE
            | surprise_lab::envs::mdp::rewards::FUNC_FOOT_UNSAFE_EDGE
            | surprise_lab::envs::mdp::rewards::FUNC_FOOT_ALTERNATION
            | surprise_lab::envs::mdp::rewards::FUNC_GAIT_PHASE_CLEARANCE
            | surprise_lab::envs::mdp::rewards::FUNC_GAIT_PHASE_CONTACT
            | surprise_lab::envs::mdp::rewards::FUNC_BASE_HEIGHT_ABOVE_SUPPORT
            | surprise_lab::envs::mdp::rewards::FUNC_IDLE_PENALTY
            | surprise_lab::envs::mdp::rewards::FUNC_FEET_TOO_NEAR
            | surprise_lab::envs::mdp::rewards::FUNC_FEET_ORIENTATION_L2
            | surprise_lab::envs::mdp::rewards::FUNC_STAND_STILL
            | surprise_lab::envs::mdp::rewards::FUNC_TORSO_ORIENTATION_L2
            | surprise_lab::envs::mdp::rewards::FUNC_TORSO_ANG_VEL_XY_L2
            | surprise_lab::envs::mdp::rewards::FUNC_ACTION_ACC_L2
            | surprise_lab::envs::mdp::rewards::FUNC_JOINT_VEL_L2
            | surprise_lab::envs::mdp::rewards::FUNC_UNDESIRED_CONTACTS
            | surprise_lab::envs::mdp::rewards::FUNC_LIMB_TERRAIN_CLEARANCE
            | surprise_lab::envs::mdp::rewards::FUNC_TORQUE_L2
            | surprise_lab::envs::mdp::rewards::FUNC_JOINT_DEVIATION_L1
    )
}

/// Enumerate all registered tasks (built-in, plugin-provided, and dynamically registered)
/// along with their runner specs.
#[must_use]
pub fn list_tasks() -> Vec<TaskSummary> {
    ensure_plugins_registered();
    list_all_env_tasks()
        .into_iter()
        .filter_map(|entry| {
            let cfg = entry.build(false).ok()?;
            let commands = cfg.commands.terms.iter().map(|c| c.func.clone()).collect();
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
                .filter(|t| is_extra_reward_func(t.func.as_str()))
                .map(|t| t.name.clone())
                .collect();
            let obs_groups = cfg
                .observations
                .groups
                .iter()
                .map(|g| format!("{}({} terms)", g.name, g.terms.len()))
                .collect();
            let runner = runner_for_task(&entry.id);
            Some(TaskSummary {
                id: entry.id,
                default_robot: entry.default_robot,
                description: entry.description,
                commands,
                obs_groups,
                interval_events,
                extra_rewards,
                runner,
            })
        })
        .collect()
}

/// Resolve an environment + runner configuration from `--task` and robot defaults.
///
/// - Resolves `--task` from the Surprise Lab task registry (including plugin-provided tasks,
///   dynamically registered tasks, and legacy `Nabla-*` aliases), defaulting to
///   `Surprise-Mimic-Beni-Stunts-v0` for `--robot beni`, `Surprise-Velocity-SerialLeg-v0` for
///   `serialleg`, `Surprise-Mimic-Robo-Party-RP1-Grounded-v0` for `rp1`, and
///   `Surprise-Mimic-Unitree-G1-Grounded-v0` otherwise.
/// - When `play` is true (evaluation / recording), strips interval perturbations and sensor noise.
/// - When `is_finetune` is true (`--init-policy`), adapts the LR schedule to `LrScheduleCfg::finetune`.
pub fn resolve_task(
    task: Option<&str>,
    robot_name: &str,
    play: bool,
    is_finetune: bool,
    until_update: Option<usize>,
) -> Result<ResolvedTask> {
    ensure_plugins_registered();
    let id = task.unwrap_or_else(|| default_task_id_for_robot(robot_name));
    let entry =
        find_registered_task(id).ok_or_else(|| surprise_lab::Error::UnknownTask(id.to_owned()))?;
    let env_cfg = entry.build(play)?;
    let task_id = entry.id;
    let default_robot = entry.default_robot;
    let mut runner_cfg = runner_for_task(&task_id);
    if is_finetune {
        let horizon_updates = until_update.unwrap_or(runner_cfg.updates);
        runner_cfg.lr_schedule = LrScheduleCfg::finetune(horizon_updates);
    }
    Ok(ResolvedTask {
        task_id,
        default_robot,
        env_cfg,
        runner_cfg,
    })
}
