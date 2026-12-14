//! Isaac Lab-style global task registry mapping task IDs to [`ManagerBasedRlEnvCfg`] blueprints.

use crate::{Error, ManagerBasedRlEnvCfg, Result};
use std::fmt;

/// Default clean humanoid whole-body motion tracking task (flat ground, no torso-clearance kill).
pub const TASK_HUMANOID_FLAT: &str = "Nabla-Mimic-Humanoid-Flat-v0";
/// Humanoid motion tracking with BeyondMimic-style upright periodic push recovery.
pub const TASK_HUMANOID_PUSH: &str = "Nabla-Mimic-Humanoid-Push-v0";
/// Wheeled-legged Beni stunt tracking with upper-body clearance guard & soft-landing bonuses.
pub const TASK_BENI_STUNTS: &str = "Nabla-Mimic-Beni-Stunts-v0";
/// Zero-mocap body-frame velocity command locomotion on flat ground for any humanoid.
pub const TASK_VELOCITY_FLAT: &str = "Nabla-Velocity-Flat-v0";
/// Zero-mocap rough-terrain velocity locomotion for any humanoid (Isaac Lab TerrainGeneratorCfg).
pub const TASK_VELOCITY_ROUGH: &str = "Nabla-Velocity-Rough-v0";
/// Zero-mocap wheel-legged velocity command locomotion with 360-degree `sin/cos` wheel encoding.
pub const TASK_VELOCITY_WHEEL_LEGGED: &str = "Nabla-Velocity-WheelLegged-v0";
/// Zero-mocap closed-chain SE3 SerialLeg velocity command locomotion (6 motors + 2 gas springs).
pub const TASK_VELOCITY_SERIALLEG: &str = "Nabla-Velocity-SerialLeg-v0";
/// Zero-mocap rough-terrain closed-chain SE3 SerialLeg velocity locomotion (cobbles/waves/slopes/boxes).
pub const TASK_VELOCITY_SERIALLEG_ROUGH: &str = "Nabla-Velocity-SerialLeg-Rough-v0";
/// Zero-TO differentiable standing & running jump for closed-chain SE3 SerialLeg.
pub const TASK_JUMP_SERIALLEG: &str = "Nabla-Jump-SerialLeg-v0";
/// Zero-TO rough-terrain running & jumping for closed-chain SE3 SerialLeg (blind policy + HeightScan critic).
pub const TASK_JUMP_SERIALLEG_ROUGH: &str = "Nabla-Jump-SerialLeg-Rough-v0";
/// Command-free upright stand-up & balance recovery for SE3 SerialLeg (`TaskFamily::ManagerBased` + `CommandTerm::Null`).
pub const TASK_STANDUP_SERIALLEG: &str = "Nabla-StandUp-SerialLeg-v0";
/// Sim-to-real RMA rough locomotion for SE3 SerialLeg (`history_len=5`, `EmpiricalNormalization`, 6-dim DR, delay, contact/energy rewards).
pub const TASK_LOCOMOTION_SERIALLEG_RMA: &str = "Nabla-Locomotion-SerialLeg-Rma-v0";

/// Validated registered task identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TaskId(String);

impl TaskId {
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for TaskId {
    type Error = Error;

    fn try_from(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(Error::InvalidConfig {
                field: "task_id",
                reason: "task ID must be non-empty".into(),
            });
        }
        Ok(Self(trimmed.to_owned()))
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Metadata and constructor entry inside [`EnvRegistry`].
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

static BUILTIN_TASKS: &[EnvTaskEntry] = &[
    EnvTaskEntry {
        id: TASK_HUMANOID_FLAT,
        description: "Humanoid whole-body motion tracking on flat ground (clean tracking rewards, no torso-clearance kill)",
        default_robot: "g1",
        build_cfg: ManagerBasedRlEnvCfg::humanoid_mimic_flat,
    },
    EnvTaskEntry {
        id: TASK_HUMANOID_PUSH,
        description: "Humanoid whole-body tracking with BeyondMimic-style upright periodic push_robot recovery",
        default_robot: "g1",
        build_cfg: ManagerBasedRlEnvCfg::humanoid_mimic_push,
    },
    EnvTaskEntry {
        id: TASK_BENI_STUNTS,
        description: "Wheeled-legged Beni stunt tracking with upper-body floor clearance guard and soft-landing absorption",
        default_robot: "beni",
        build_cfg: ManagerBasedRlEnvCfg::beni_stunts,
    },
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
        description: "Command-free upright stand-up & balance recovery for SE3 SerialLeg (TaskFamily::ManagerBased + CommandTerm::Null)",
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

/// Return all built-in registered environment tasks.
#[must_use]
pub fn list_env_tasks() -> &'static [EnvTaskEntry] {
    BUILTIN_TASKS
}

/// Look up a registered environment task by ID (case-insensitive convenience match).
#[must_use]
pub fn find_env_task(id: &str) -> Option<&'static EnvTaskEntry> {
    BUILTIN_TASKS
        .iter()
        .find(|e| e.id.eq_ignore_ascii_case(id.trim()))
}

/// Resolve a registered task ID into a validated [`ManagerBasedRlEnvCfg`].
pub fn load_env_cfg(id: &str, play: bool) -> Result<ManagerBasedRlEnvCfg> {
    let entry = find_env_task(id).ok_or_else(|| Error::UnknownTask(id.to_owned()))?;
    entry.build(play)
}

/// Default task ID selected when `--task` is omitted for backwards-compatible CLI invocation.
#[must_use]
pub fn default_task_id_for_robot(robot_id: &str) -> &'static str {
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
    } else {
        TASK_HUMANOID_FLAT
    }
}
