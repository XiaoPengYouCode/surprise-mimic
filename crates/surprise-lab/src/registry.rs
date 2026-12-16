//! Isaac Lab-style global task registry mapping task IDs to [`ManagerBasedRlEnvCfg`] blueprints.
//!
//! Includes the canonical built-in `Surprise-*` lab tasks (with backwards-compatible `Nabla-*`
//! prefix alias lookup) plus thread-safe runtime task registration via [`register_env_task`]
//! for downstream task plugins.

use crate::envs::manager_based_rl_env_cfg::ManagerBasedRlEnvCfg;
use crate::error::{Error, Result};
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

/// Zero-mocap body-frame velocity command locomotion on flat ground for any humanoid.
pub const TASK_VELOCITY_FLAT: &str = "Surprise-Velocity-Flat-v0";
/// Zero-mocap rough-terrain velocity locomotion for any humanoid (Isaac Lab TerrainGeneratorCfg).
pub const TASK_VELOCITY_ROUGH: &str = "Surprise-Velocity-Rough-v0";
/// Zero-mocap wheel-legged velocity command locomotion with 360-degree `sin/cos` wheel encoding.
pub const TASK_VELOCITY_WHEEL_LEGGED: &str = "Surprise-Velocity-WheelLegged-v0";
/// Zero-mocap closed-chain SE3 SerialLeg velocity command locomotion (6 motors + 2 gas springs).
pub const TASK_VELOCITY_SERIALLEG: &str = "Surprise-Velocity-SerialLeg-v0";
/// Zero-mocap rough-terrain closed-chain SE3 SerialLeg velocity locomotion (cobbles/waves/slopes/boxes).
pub const TASK_VELOCITY_SERIALLEG_ROUGH: &str = "Surprise-Velocity-SerialLeg-Rough-v0";
/// Zero-TO differentiable standing & running jump for closed-chain SE3 SerialLeg.
pub const TASK_JUMP_SERIALLEG: &str = "Surprise-Jump-SerialLeg-v0";
/// Zero-TO rough-terrain running & jumping for closed-chain SE3 SerialLeg (blind policy + HeightScan critic).
pub const TASK_JUMP_SERIALLEG_ROUGH: &str = "Surprise-Jump-SerialLeg-Rough-v0";
/// Command-free upright stand-up & balance recovery for SE3 SerialLeg (`lab::null` command).
pub const TASK_STANDUP_SERIALLEG: &str = "Surprise-StandUp-SerialLeg-v0";
/// Sim-to-real RMA rough locomotion for SE3 SerialLeg (`history_len=5`, `EmpiricalNormalization`, 6-dim DR, delay, contact/energy rewards).
pub const TASK_LOCOMOTION_SERIALLEG_RMA: &str = "Surprise-Locomotion-SerialLeg-Rma-v0";

/// Static metadata and constructor entry for a built-in environment task.
pub struct EnvTaskEntry {
    pub id: &'static str,
    pub description: &'static str,
    pub default_robot: &'static str,
    build_cfg: fn() -> ManagerBasedRlEnvCfg,
}

impl EnvTaskEntry {
    /// Build the validated [`ManagerBasedRlEnvCfg`] for training (`play = false`)
    /// or evaluation/playback (`play = true`).
    pub fn build(&self, play: bool) -> Result<ManagerBasedRlEnvCfg> {
        let cfg = (self.build_cfg)();
        let cfg = if play { cfg.into_play() } else { cfg };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Runtime task entry unifying built-in static tasks and dynamically registered user/plugin tasks.
#[derive(Clone)]
pub struct RegisteredTask {
    pub id: String,
    pub description: String,
    pub default_robot: String,
    build_cfg: Arc<dyn Fn(bool) -> Result<ManagerBasedRlEnvCfg> + Send + Sync>,
}

impl fmt::Debug for RegisteredTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredTask")
            .field("id", &self.id)
            .field("description", &self.description)
            .field("default_robot", &self.default_robot)
            .finish()
    }
}

impl RegisteredTask {
    /// Build the validated [`ManagerBasedRlEnvCfg`] for training (`play = false`)
    /// or evaluation/playback (`play = true`).
    pub fn build(&self, play: bool) -> Result<ManagerBasedRlEnvCfg> {
        let cfg = (self.build_cfg)(play)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn from_builtin(entry: &'static EnvTaskEntry) -> Self {
        Self {
            id: entry.id.to_owned(),
            description: entry.description.to_owned(),
            default_robot: entry.default_robot.to_owned(),
            build_cfg: Arc::new(move |play| entry.build(play)),
        }
    }
}

static BUILTIN_TASKS: &[EnvTaskEntry] = &[
    EnvTaskEntry {
        id: TASK_VELOCITY_FLAT,
        description: "Zero-mocap body-frame 2D velocity locomotion on flat ground (ObsManager + FeedForward BPTT)",
        default_robot: "g1",
        build_cfg: ManagerBasedRlEnvCfg::velocity_flat,
    },
    EnvTaskEntry {
        id: TASK_VELOCITY_ROUGH,
        description: "Zero-mocap rough-terrain 2D velocity locomotion (Isaac Lab curriculum heightfield + HeightScan critic)",
        default_robot: "g1",
        build_cfg: ManagerBasedRlEnvCfg::velocity_rough,
    },
    EnvTaskEntry {
        id: TASK_VELOCITY_WHEEL_LEGGED,
        description: "Zero-mocap wheel-legged 2D velocity locomotion with 360-deg sin/cos wheel obs and torso clearance",
        default_robot: "beni",
        build_cfg: ManagerBasedRlEnvCfg::velocity_wheel_legged,
    },
    EnvTaskEntry {
        id: TASK_VELOCITY_SERIALLEG,
        description: "Zero-mocap closed-chain SE3 SerialLeg 2D velocity locomotion (6 motors + 4 passive links + 2 gas springs)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::velocity_serialleg,
    },
    EnvTaskEntry {
        id: TASK_VELOCITY_SERIALLEG_ROUGH,
        description: "Zero-mocap rough-terrain closed-chain SE3 SerialLeg velocity locomotion (cobbles/waves/slopes/boxes + HeightScan)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::velocity_serialleg_rough,
    },
    EnvTaskEntry {
        id: TASK_JUMP_SERIALLEG,
        description: "Zero-TO differentiable standing & running jump for SE3 SerialLeg (horizon=56 BPTT discovers crouch/launch/landing)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::jump_serialleg,
    },
    EnvTaskEntry {
        id: TASK_JUMP_SERIALLEG_ROUGH,
        description: "Zero-TO rough-terrain running & jumping for SE3 SerialLeg (cobbles/waves/slopes/bumps + HeightScan critic)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::jump_serialleg_rough,
    },
    EnvTaskEntry {
        id: TASK_STANDUP_SERIALLEG,
        description: "Command-free upright stand-up & balance recovery for SE3 SerialLeg (lab::null command)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::standup_serialleg,
    },
    EnvTaskEntry {
        id: TASK_LOCOMOTION_SERIALLEG_RMA,
        description: "Sim-to-real RMA locomotion for SE3 SerialLeg (5-frame obs history, EmpiricalNormalization, 1-step delay, 6-dim DR, contact/energy rewards)",
        default_robot: "serialleg",
        build_cfg: ManagerBasedRlEnvCfg::locomotion_serialleg_rma,
    },
];

fn dynamic_registry() -> &'static RwLock<Vec<RegisteredTask>> {
    static REGISTRY: OnceLock<RwLock<Vec<RegisteredTask>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Normalizes a task ID by trimming whitespace and mapping legacy `Nabla-*` prefixes
/// (case-insensitive) to canonical `Surprise-*` IDs for both built-in and plugin-registered tasks.
#[must_use]
pub fn canonical_task_id(raw: &str) -> Cow<'_, str> {
    let trimmed = raw.trim();
    const LEGACY_PREFIX: &str = "nabla-";
    if trimmed.len() >= LEGACY_PREFIX.len()
        && trimmed.is_char_boundary(LEGACY_PREFIX.len())
        && trimmed[..LEGACY_PREFIX.len()].eq_ignore_ascii_case(LEGACY_PREFIX)
    {
        Cow::Owned(format!("Surprise-{}", &trimmed[LEGACY_PREFIX.len()..]))
    } else {
        Cow::Borrowed(trimmed)
    }
}

/// Dynamically register a custom or plugin environment task at runtime (thread-safe).
///
/// Rejects empty `id` or `default_robot`, and rejects collisions with built-in task IDs
/// (including legacy `Nabla-*` aliases). Re-registering an existing dynamic task ID
/// (case-insensitive) replaces its definition in place.
pub fn register_env_task(
    id: impl Into<String>,
    description: impl Into<String>,
    default_robot: impl Into<String>,
    build_cfg: impl Fn(bool) -> Result<ManagerBasedRlEnvCfg> + Send + Sync + 'static,
) -> Result<()> {
    let id_raw = id.into();
    let id_trimmed = id_raw.trim().to_owned();
    if id_trimmed.is_empty() {
        return Err(Error::InvalidConfig {
            field: "task_id",
            reason: "registered task ID must be non-empty".into(),
        });
    }
    let robot_raw = default_robot.into();
    let robot_trimmed = robot_raw.trim().to_owned();
    if robot_trimmed.is_empty() {
        return Err(Error::InvalidConfig {
            field: "default_robot",
            reason: "registered task default_robot must be non-empty".into(),
        });
    }
    if find_env_task(&id_trimmed).is_some() {
        return Err(Error::InvalidConfig {
            field: "task_id",
            reason: format!("cannot override built-in task `{id_trimmed}`"),
        });
    }

    let canonical_id = canonical_task_id(&id_trimmed).into_owned();
    let task = RegisteredTask {
        id: canonical_id.clone(),
        description: description.into(),
        default_robot: robot_trimmed,
        build_cfg: Arc::new(build_cfg),
    };
    let mut guard = dynamic_registry()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = guard
        .iter_mut()
        .find(|entry| canonical_task_id(&entry.id).eq_ignore_ascii_case(&canonical_id))
    {
        *existing = task;
    } else {
        guard.push(task);
    }
    Ok(())
}

/// Return all built-in registered environment tasks.
#[must_use]
pub fn list_env_tasks() -> &'static [EnvTaskEntry] {
    BUILTIN_TASKS
}

/// Return all registered environment tasks (built-ins followed by dynamically registered tasks).
#[must_use]
pub fn list_all_env_tasks() -> Vec<RegisteredTask> {
    let guard = dynamic_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut all = Vec::with_capacity(BUILTIN_TASKS.len() + guard.len());
    all.extend(BUILTIN_TASKS.iter().map(RegisteredTask::from_builtin));
    all.extend(guard.iter().cloned());
    all
}

/// Look up a built-in environment task by ID (case-insensitive, with legacy `Nabla-*` -> `Surprise-*` alias support).
#[must_use]
pub fn find_env_task(id: &str) -> Option<&'static EnvTaskEntry> {
    let canonical = canonical_task_id(id);
    BUILTIN_TASKS
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(canonical.as_ref()))
}

/// Look up any registered environment task (built-in or dynamically registered) by ID,
/// supporting case-insensitive matching and legacy `Nabla-*` -> `Surprise-*` prefix aliases.
#[must_use]
pub fn find_registered_task(id: &str) -> Option<RegisteredTask> {
    if let Some(builtin) = find_env_task(id) {
        return Some(RegisteredTask::from_builtin(builtin));
    }
    let trimmed = id.trim();
    let canonical = canonical_task_id(trimmed);
    let guard = dynamic_registry()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .iter()
        .find(|entry| {
            entry.id.eq_ignore_ascii_case(trimmed)
                || entry.id.eq_ignore_ascii_case(canonical.as_ref())
        })
        .cloned()
}

/// Resolve a registered task ID (built-in or dynamic) into a validated [`ManagerBasedRlEnvCfg`].
pub fn load_env_cfg(id: &str, play: bool) -> Result<ManagerBasedRlEnvCfg> {
    let entry = find_registered_task(id).ok_or_else(|| Error::UnknownTask(id.to_owned()))?;
    entry.build(play)
}

/// Default task ID selected when `--task` is omitted for backwards-compatible CLI invocation.
#[must_use]
pub fn default_task_id_for_robot(robot_id: &str) -> &'static str {
    if robot_id.eq_ignore_ascii_case("beni")
        || robot_id.eq_ignore_ascii_case("open_beni")
        || robot_id.eq_ignore_ascii_case("open-beni")
    {
        TASK_VELOCITY_WHEEL_LEGGED
    } else if robot_id.eq_ignore_ascii_case("serialleg")
        || robot_id.eq_ignore_ascii_case("se3")
        || robot_id.eq_ignore_ascii_case("se3_rl")
        || robot_id.eq_ignore_ascii_case("se3-rl")
    {
        TASK_VELOCITY_SERIALLEG
    } else {
        TASK_VELOCITY_FLAT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::builder::ObsGroupBuilder;
    use crate::envs::mdp;

    #[test]
    fn legacy_nabla_aliases_resolve_to_canonical_surprise_tasks() -> Result<()> {
        let vel = find_env_task("Nabla-Velocity-Flat-v0")
            .ok_or_else(|| Error::Invalid("legacy velocity alias missing".into()))?;
        assert_eq!(vel.id, TASK_VELOCITY_FLAT);
        let vel_cfg = load_env_cfg("nabla-velocity-flat-v0", false)?;
        assert_eq!(vel_cfg.task_id, TASK_VELOCITY_FLAT);

        let standup = find_registered_task("Nabla-StandUp-SerialLeg-v0")
            .ok_or_else(|| Error::Invalid("legacy standup alias missing".into()))?;
        assert_eq!(standup.id, TASK_STANDUP_SERIALLEG);
        let standup_play = load_env_cfg("Nabla-StandUp-SerialLeg-v0", true)?;
        assert_eq!(standup_play.task_id, TASK_STANDUP_SERIALLEG);
        assert!(!standup_play.observations.enable_corruption);
        Ok(())
    }

    #[test]
    fn dynamic_register_find_and_load_with_env_cfg_builder_and_legacy_alias() -> Result<()> {
        let task_id = "Surprise-Custom-BalanceTest-v0";
        register_env_task(task_id, "Custom test balance task", "g1", move |play| {
            let cfg = ManagerBasedRlEnvCfg::builder(task_id)
                .command(mdp::commands::null("null"))
                .obs_corruption(true)
                .obs_group(
                    ObsGroupBuilder::new("policy")
                        .corruption(true)
                        .term(mdp::observations::projected_gravity("gravity"))
                        .build(),
                )
                .obs_group(
                    ObsGroupBuilder::new("critic")
                        .corruption(false)
                        .term(mdp::observations::projected_gravity("gravity"))
                        .build(),
                )
                .reward(mdp::rewards::alive_bonus("alive", 1.0))
                .termination(mdp::terminations::non_finite_state("non_finite"))
                .build()?;
            Ok(if play { cfg.into_play() } else { cfg })
        })?;

        let found = find_registered_task(task_id)
            .ok_or_else(|| Error::Invalid("dynamic task not found".into()))?;
        assert_eq!(found.id, task_id);
        assert_eq!(found.default_robot, "g1");
        assert!(list_all_env_tasks().iter().any(|t| t.id == task_id));

        // Legacy Nabla-* alias resolves dynamically registered plugin tasks automatically.
        let alias = find_registered_task("Nabla-Custom-BalanceTest-v0")
            .ok_or_else(|| Error::Invalid("legacy alias for dynamic task not found".into()))?;
        assert_eq!(alias.id, task_id);

        let train_cfg = load_env_cfg(task_id, false)?;
        let play_cfg = load_env_cfg(task_id, true)?;
        assert_eq!(train_cfg.task_id, task_id);
        assert!(train_cfg.observations.enable_corruption);
        assert!(!play_cfg.observations.enable_corruption);

        // Re-registering the same dynamic ID upserts in place.
        register_env_task(task_id, "Updated description", "serialleg", move |play| {
            let cfg = ManagerBasedRlEnvCfg::standup_serialleg()
                .into_builder()
                .task_id(task_id)
                .build()?;
            Ok(if play { cfg.into_play() } else { cfg })
        })?;
        let updated = find_registered_task(task_id)
            .ok_or_else(|| Error::Invalid("updated task not found".into()))?;
        assert_eq!(updated.description, "Updated description");
        assert_eq!(updated.default_robot, "serialleg");
        Ok(())
    }

    #[test]
    fn dynamic_registration_rejects_empty_and_builtin_collisions() {
        assert!(matches!(
            register_env_task("  ", "desc", "g1", |_| Ok(
                ManagerBasedRlEnvCfg::velocity_flat()
            )),
            Err(Error::InvalidConfig {
                field: "task_id",
                ..
            })
        ));
        assert!(matches!(
            register_env_task("Custom-NoRobot-v0", "desc", "", |_| Ok(
                ManagerBasedRlEnvCfg::velocity_flat()
            )),
            Err(Error::InvalidConfig {
                field: "default_robot",
                ..
            })
        ));
        assert!(matches!(
            register_env_task(TASK_VELOCITY_FLAT, "dup", "g1", |_| Ok(
                ManagerBasedRlEnvCfg::velocity_flat()
            )),
            Err(Error::InvalidConfig {
                field: "task_id",
                ..
            })
        ));
        assert!(matches!(
            register_env_task("Nabla-Velocity-Flat-v0", "legacy dup", "g1", |_| Ok(
                ManagerBasedRlEnvCfg::velocity_flat()
            )),
            Err(Error::InvalidConfig {
                field: "task_id",
                ..
            })
        ));
    }
}
