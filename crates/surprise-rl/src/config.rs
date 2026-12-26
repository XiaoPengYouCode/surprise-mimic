//! Runner configuration, CLI/programmatic overrides, schedule validation, and
//! [`PolicySpec`] / [`ActionLayout`] derivation from a compiled [`ManagerBasedRlEnv`].

use crate::{
    ActionKind, ActionLayout, Error, HORIZON, LrScheduleCfg, PolicyArch, PolicySpec, Result,
    UPDATES, WORLDS,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::observations::{
    FUNC_RAY_CASTER_CAMERA_DEPTH, RayCasterCameraDepthParams,
};
use surprise_lab::envs::{ManagerBasedRlEnv, PhysicsBackend, VecEnv};

/// Algorithm / runner hyperparameters paired with an environment task.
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
    /// Optional 2D CNN depth encoder output width (`> 0` requires `recurrent_hidden > 0`).
    #[serde(default)]
    pub depth_latent_dim: Option<usize>,
    /// Default experiment directory / tracker run name under `logs/`.
    #[serde(default)]
    pub experiment_name: Option<String>,
    /// Optional default dataset directory for data-backed tasks when `--data` is omitted.
    #[serde(default)]
    pub default_data: Option<String>,
}

impl RunnerCfg {
    /// Standard humanoid BPTT defaults (`2048w x 64h`, 24,000 updates).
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
            experiment_name: None,
            default_data: None,
        }
    }

    /// Sets the default experiment directory / tracker run name.
    #[must_use]
    pub fn with_experiment_name(mut self, name: impl Into<String>) -> Self {
        self.experiment_name = Some(name.into());
        self
    }

    /// Sets the default dataset directory used when `--data` is omitted.
    #[must_use]
    pub fn with_default_data(mut self, path: impl Into<String>) -> Self {
        self.default_data = Some(path.into());
        self
    }

    /// Resolves the dataset directory: uses `explicit` when provided, otherwise `self.default_data`
    /// when present on disk (falling back to `"data"` when `"data"` exists).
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

/// CLI or programmatic policy/runner overrides applied onto a resolved task's [`RunnerCfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunnerOverrides {
    /// Override GRU hidden size (`Some(0)` disables recurrence; `Some(h)` enables `PolicyArch::Recurrent`).
    pub recurrent_hidden: Option<usize>,
    /// Override 2D CNN depth encoder latent width (`Some(0)` disables CNN).
    pub depth_latent_dim: Option<usize>,
    /// Override actor EMA `EmpiricalNormalization`.
    pub obs_normalization: Option<bool>,
    /// Override actor MLP hidden layer widths.
    pub actor_hidden: Option<[usize; 3]>,
    /// Override critic MLP hidden layer widths.
    pub critic_hidden: Option<[usize; 3]>,
    /// Optional runtime sagittal-plane trajectory mirroring probability in `[0.0, 1.0]`.
    pub mirror_prob: Option<f32>,
}

impl RunnerOverrides {
    /// Returns `true` when no network/runner overrides are set (ignores `mirror_prob`).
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
}

/// Validated rollout window dimensions (`worlds * horizon` + regression batch size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
}

impl Default for Dimensions {
    fn default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 8192,
        }
    }
}

/// Algorithm-level training schedule passed to [`crate::runner::OnPolicyRunner`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainSchedule<'a> {
    pub seed: u64,
    pub chunk_rows: Option<usize>,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
}

impl TrainSchedule<'_> {
    /// Resolves and validates rollout window dimensions against `base` defaults.
    pub fn dimensions(&self, base: Dimensions) -> Result<Dimensions> {
        let dims = Dimensions {
            worlds: self.worlds.unwrap_or(base.worlds),
            horizon: self.horizon.unwrap_or(base.horizon),
            regression_rows: self.regression_rows.unwrap_or(base.regression_rows),
        };
        let rows = dims
            .worlds
            .checked_mul(dims.horizon)
            .ok_or_else(|| Error::InvalidSchedule {
                field: "window",
                reason: "worlds * horizon overflow".into(),
            })?;
        if rows < 4 || !rows.is_multiple_of(4) || u32::try_from(rows).is_err() {
            return Err(Error::InvalidSchedule {
                field: "window",
                reason: "must fit u32 and contain four equal nonempty critic minibatches".into(),
            });
        }
        if dims.regression_rows == 0 {
            return Err(Error::InvalidSchedule {
                field: "regression_rows",
                reason: "must be positive".into(),
            });
        }
        Ok(dims)
    }
}

/// Derives the [`PolicySpec`] directly from a compiled [`ManagerBasedRlEnv`]'s observation
/// groups and action dimensions:
/// - Dual-stream `MimicDualStream` when both `"history"` and `"goal"` groups exist.
/// - Single-stream `FeedForward` or `Recurrent` (honoring `runner_cfg`) using `"policy"`.
pub fn policy_spec_for_env<B: PhysicsBackend>(
    env: &ManagerBasedRlEnv<B>,
    runner_cfg: &RunnerCfg,
) -> Result<PolicySpec> {
    let critic_dim = env
        .obs()
        .group("critic")
        .ok_or_else(|| {
            Error::Invalid("environment missing required `critic` observation group".into())
        })?
        .total_dim;
    let act_dim = env.action_spec().dim;
    if let (Some(history), Some(goal)) = (env.obs().group("history"), env.obs().group("goal")) {
        Ok(PolicySpec::mimic(
            history.total_dim,
            goal.total_dim,
            critic_dim,
            act_dim,
        ))
    } else {
        let policy_group = env.obs().group("policy").ok_or_else(|| {
            Error::Invalid(
                "environment must define either (`history`, `goal`) or `policy` observation group"
                    .into(),
            )
        })?;
        let policy_dim = policy_group.total_dim;
        let spec = runner_cfg.policy_spec(policy_dim, critic_dim, act_dim);
        if let Some(latent_dim) = runner_cfg.depth_latent_dim.filter(|&d| d > 0) {
            if runner_cfg.recurrent_hidden.unwrap_or(0) == 0 {
                return Err(Error::Invalid(
                    "depth_latent_dim requires recurrent_hidden > 0 (pass --depth-latent 0 to disable the depth CNN)".into(),
                ));
            }
            let policy_group_cfg = env.env_cfg().observations.group("policy").ok_or_else(|| {
                Error::Invalid("environment config missing `policy` observation group".into())
            })?;
            if policy_group_cfg.history_len != 1 || policy_group.history_len != 1 {
                return Err(Error::Invalid(format!(
                    "depth CNN requires `policy` history_len == 1 (got cfg={}, compiled={})",
                    policy_group_cfg.history_len, policy_group.history_len
                )));
            }
            let depth_indices: Vec<usize> = policy_group_cfg
                .terms
                .iter()
                .enumerate()
                .filter_map(|(idx, term)| {
                    (term.func == FUNC_RAY_CASTER_CAMERA_DEPTH).then_some(idx)
                })
                .collect();
            if depth_indices.len() != 1 {
                return Err(Error::Invalid(format!(
                    "depth CNN requires exactly 1 `{FUNC_RAY_CASTER_CAMERA_DEPTH}` term in `policy` (found {})",
                    depth_indices.len()
                )));
            }
            let depth_idx = depth_indices[0];
            if depth_idx + 1 != policy_group_cfg.terms.len()
                || policy_group.terms.len() != policy_group_cfg.terms.len()
            {
                return Err(Error::Invalid(format!(
                    "`{FUNC_RAY_CASTER_CAMERA_DEPTH}` must be the last term in `policy` observation group"
                )));
            }
            let depth_term = &policy_group_cfg.terms[depth_idx];
            let params: RayCasterCameraDepthParams =
                serde_json::from_value(depth_term.params.clone()).map_err(|e| {
                    Error::Invalid(format!(
                        "invalid `{FUNC_RAY_CASTER_CAMERA_DEPTH}` params: {e}"
                    ))
                })?;
            let [h, w] = env
                .sensors()
                .ray_caster_camera_shape(params.sensor.as_deref())
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "missing ray_caster_camera sensor {:?} for depth CNN",
                        params.sensor
                    ))
                })?;
            if h < 4 || w < 4 {
                return Err(Error::Invalid(format!(
                    "invalid depth image shape [{h}, {w}] for depth CNN (expected >= 4x4)"
                )));
            }
            let depth_dim = h
                .checked_mul(w)
                .ok_or_else(|| Error::Invalid("depth image dimensions overflow".into()))?;
            if policy_group.terms.last().map(|t| t.dim) != Some(depth_dim) {
                return Err(Error::Invalid(format!(
                    "compiled trailing `policy` obs dim {:?} does not match depth image dim {depth_dim} ({h}x{w})",
                    policy_group.terms.last().map(|t| t.dim)
                )));
            }
            if depth_dim >= policy_dim {
                return Err(Error::Invalid(format!(
                    "depth image dim {depth_dim} ({h}x{w}) must be < policy obs dim {policy_dim}"
                )));
            }
            return Ok(spec.with_depth_cnn(h, w, latent_dim));
        }
        Ok(spec)
    }
}

/// Builds an [`ActionLayout`] from per-action velocity flags, scales, and robot step deltas.
pub fn action_layout_from_parts(
    vel_flags: &[bool],
    scales: &[f64],
    model: &Model,
) -> Result<ActionLayout> {
    let kinds: Vec<ActionKind> = vel_flags
        .iter()
        .map(|&is_vel| {
            if is_vel {
                ActionKind::Velocity
            } else {
                ActionKind::Position
            }
        })
        .collect();
    ActionLayout::from_kinds_and_scales(
        &kinds,
        scales,
        model.position_step_delta,
        model.velocity_step_delta,
    )
}

/// Derives the [`ActionLayout`] directly from a compiled [`ManagerBasedRlEnv`].
pub fn action_layout_for_env<B: PhysicsBackend>(
    env: &ManagerBasedRlEnv<B>,
) -> Result<ActionLayout> {
    action_layout_from_parts(
        env.action_velocity_flags(),
        env.action_scales(),
        env.model(),
    )
}

/// Serializes [`ActionLayout`] groups into JSON metadata for `run.json`.
#[must_use]
pub fn action_groups_json(action_layout: &ActionLayout) -> Vec<serde_json::Value> {
    action_layout
        .groups()
        .iter()
        .map(|g| {
            let kind = match g.kind() {
                ActionKind::Position => "position",
                ActionKind::Velocity => "velocity",
            };
            json!({
                "kind": kind,
                "indices": g.indices(),
                "delta": g.delta(),
            })
        })
        .collect()
}

/// Canonical string label for a [`PolicyArch`] used in logs and `run.json`.
#[must_use]
pub fn policy_arch_label(arch: PolicyArch) -> &'static str {
    match arch {
        PolicyArch::FeedForward => "feed_forward",
        PolicyArch::Recurrent => "recurrent",
        _ => "mimic_dual_stream",
    }
}
