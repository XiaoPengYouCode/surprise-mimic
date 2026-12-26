//! Single authoritative task registry unifying environment configs ([`ManagerBasedRlEnvCfg`])
//! and RL runner hyperparameters ([`RunnerCfg`]) across all built-in and dynamically registered
//! tasks.

use crate::tracking::mdp::rewards as mimic_rewards;
use crate::tracking::tracking_env_cfg::{
    TASK_BENI_STUNTS, TASK_ROBO_PARTY_RP1_GROUNDED, TASK_UNITREE_G1_GROUNDED, TrackingEnvCfg,
    register_plugin,
};
use crate::velocity::LocomotionVelocityEnvCfg;
use crate::{Error, Result};
use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};
use surprise_lab::envs::{EventMode, ManagerBasedRlEnvCfg};
use surprise_rl::LrScheduleCfg;
use surprise_rl::config::RunnerCfg;

/// Zero-mocap body-frame velocity command locomotion on flat ground for any humanoid.
pub const TASK_VELOCITY_FLAT: &str = "Surprise-Velocity-Flat-v0";
/// Zero-mocap rough-terrain velocity locomotion for any humanoid.
pub const TASK_VELOCITY_ROUGH: &str = "Surprise-Velocity-Rough-v0";
/// Perceptive stairs locomotion with depth camera CNN + GRU.
pub const TASK_STAIRS_PERCEPTIVE: &str = "Surprise-Stairs-Perceptive-v0";
/// Zero-mocap wheel-legged velocity command locomotion with 360-degree `sin/cos` wheel encoding.
pub const TASK_VELOCITY_WHEEL_LEGGED: &str = "Surprise-Velocity-WheelLegged-v0";
/// Zero-mocap closed-chain SE3 SerialLeg velocity command locomotion (6 motors + 2 gas springs).
pub const TASK_VELOCITY_SERIALLEG: &str = "Surprise-Velocity-SerialLeg-v0";
/// Zero-mocap rough-terrain closed-chain SE3 SerialLeg velocity locomotion.
pub const TASK_VELOCITY_SERIALLEG_ROUGH: &str = "Surprise-Velocity-SerialLeg-Rough-v0";
/// Zero-TO differentiable standing & running jump for closed-chain SE3 SerialLeg.
pub const TASK_JUMP_SERIALLEG: &str = "Surprise-Jump-SerialLeg-v0";
/// Zero-TO rough-terrain running & jumping for closed-chain SE3 SerialLeg.
pub const TASK_JUMP_SERIALLEG_ROUGH: &str = "Surprise-Jump-SerialLeg-Rough-v0";
/// Command-free upright stand-up & balance recovery for SE3 SerialLeg (`lab::null` command).
pub const TASK_STANDUP_SERIALLEG: &str = "Surprise-StandUp-SerialLeg-v0";
/// Sim-to-real RMA rough locomotion for SE3 SerialLeg.
pub const TASK_LOCOMOTION_SERIALLEG_RMA: &str = "Surprise-Locomotion-SerialLeg-Rma-v0";

/// Ensures `"mimic::*"` MDP terms are registered in `surprise_lab::managers::TermRegistry`.
pub fn ensure_terms_registered() {
    register_plugin();
}

/// Normalizes legacy `Nabla-*` task ID prefixes to canonical `Surprise-*` IDs.
#[must_use]
pub fn canonical_task_id(id: &str) -> Cow<'_, str> {
    if let Some(rest) = id
        .strip_prefix("Nabla-")
        .or_else(|| id.strip_prefix("nabla-"))
    {
        Cow::Owned(format!("Surprise-{rest}"))
    } else {
        Cow::Borrowed(id)
    }
}

/// Default task ID selected when `--task` is omitted for CLI compatibility.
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
    } else if robot_id.eq_ignore_ascii_case("rp1") {
        TASK_ROBO_PARTY_RP1_GROUNDED
    } else {
        TASK_UNITREE_G1_GROUNDED
    }
}

// Per-task RunnerCfg builders paired directly with each task blueprint.

fn runner_unitree_g1_grounded() -> RunnerCfg {
    RunnerCfg {
        experiment_name: Some("unitree_g1_mimic_grounded".into()),
        default_data: Some("datasets/retargeted/unitree_g1".into()),
        ..RunnerCfg::humanoid_default()
    }
}

fn runner_rp1_grounded() -> RunnerCfg {
    RunnerCfg {
        experiment_name: Some("robo_party_rp1_mimic_grounded".into()),
        default_data: Some("datasets/retargeted/roboparty_rp1".into()),
        ..RunnerCfg::humanoid_default()
    }
}

fn runner_beni_stunts() -> RunnerCfg {
    RunnerCfg {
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

pub fn runner_velocity_flat() -> RunnerCfg {
    RunnerCfg {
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

fn runner_velocity_rough() -> RunnerCfg {
    RunnerCfg {
        experiment_name: Some("g1_velocity_rough".into()),
        ..runner_velocity_flat()
    }
}

fn runner_stairs_perceptive() -> RunnerCfg {
    RunnerCfg {
        updates: 5000,
        lr_schedule: LrScheduleCfg::from_scratch_for(5000),
        obs_normalization: true,
        recurrent_hidden: Some(256),
        depth_latent_dim: Some(64),
        experiment_name: Some("g1_stairs_perceptive".into()),
        ..runner_velocity_flat()
    }
}

fn runner_velocity_wheel_legged(exp: &str) -> RunnerCfg {
    RunnerCfg {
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
        experiment_name: Some(exp.into()),
        default_data: None,
    }
}

fn runner_jump_serialleg(exp: &str) -> RunnerCfg {
    RunnerCfg {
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
        experiment_name: Some(exp.into()),
        default_data: None,
    }
}

fn runner_standup_serialleg() -> RunnerCfg {
    RunnerCfg {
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

pub fn runner_locomotion_serialleg_rma() -> RunnerCfg {
    RunnerCfg {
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

/// Clean default runner configuration for custom dynamically registered tasks.
#[must_use]
pub fn runner_manager_based() -> RunnerCfg {
    RunnerCfg {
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

struct BuiltinTaskEntry {
    id: &'static str,
    description: &'static str,
    default_robot: &'static str,
    build_env: fn(bool) -> ManagerBasedRlEnvCfg,
    build_runner: fn() -> RunnerCfg,
}

static BUILTIN_TASKS: &[BuiltinTaskEntry] = &[
    BuiltinTaskEntry {
        id: TASK_VELOCITY_FLAT,
        description: "Zero-mocap body-frame 2D velocity locomotion on flat ground (ObsManager + FeedForward BPTT)",
        default_robot: "g1",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::velocity_flat().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: runner_velocity_flat,
    },
    BuiltinTaskEntry {
        id: TASK_VELOCITY_ROUGH,
        description: "Zero-mocap rough-terrain 2D velocity locomotion (curriculum heightfield + HeightScan critic)",
        default_robot: "g1",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::velocity_rough().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: runner_velocity_rough,
    },
    BuiltinTaskEntry {
        id: TASK_STAIRS_PERCEPTIVE,
        description: "Zero-mocap perceptive stairs locomotion (48x32 depth CNN + GRU actor, BoxTerrain stairs)",
        default_robot: "g1",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::stairs_perceptive().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: runner_stairs_perceptive,
    },
    BuiltinTaskEntry {
        id: TASK_VELOCITY_WHEEL_LEGGED,
        description: "Zero-mocap wheel-legged velocity locomotion (360-deg wheel sin/cos obs + grouped Position/Velocity actions)",
        default_robot: "beni",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::velocity_wheel_legged().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: || runner_velocity_wheel_legged("beni_velocity"),
    },
    BuiltinTaskEntry {
        id: TASK_VELOCITY_SERIALLEG,
        description: "Zero-mocap closed-chain SE3 SerialLeg velocity locomotion (6 motors + 2 gas springs, actuated encoder policy)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::velocity_serialleg().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: || runner_velocity_wheel_legged("serialleg_velocity_flat"),
    },
    BuiltinTaskEntry {
        id: TASK_VELOCITY_SERIALLEG_ROUGH,
        description: "Zero-mocap rough-terrain closed-chain SE3 SerialLeg velocity locomotion (blind actor + HeightScan critic)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::velocity_serialleg_rough().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: || runner_velocity_wheel_legged("serialleg_velocity_rough"),
    },
    BuiltinTaskEntry {
        id: TASK_JUMP_SERIALLEG,
        description: "Zero-TO differentiable standing & running jump for closed-chain SE3 SerialLeg (horizon=56 BPTT)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::jump_serialleg().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: || runner_jump_serialleg("serialleg_jump_flat"),
    },
    BuiltinTaskEntry {
        id: TASK_JUMP_SERIALLEG_ROUGH,
        description: "Zero-TO rough-terrain running & jumping for closed-chain SE3 SerialLeg (blind actor + HeightScan critic)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::jump_serialleg_rough().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: || runner_jump_serialleg("serialleg_jump_rough"),
    },
    BuiltinTaskEntry {
        id: TASK_STANDUP_SERIALLEG,
        description: "Command-free upright stand-up & balance recovery for closed-chain SE3 SerialLeg (EmpiricalNormalization)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::standup_serialleg().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: runner_standup_serialleg,
    },
    BuiltinTaskEntry {
        id: TASK_LOCOMOTION_SERIALLEG_RMA,
        description: "Sim-to-real RMA rough locomotion for SE3 SerialLeg (history=5, 6-dim DR, action delay, illegal_contact)",
        default_robot: "serialleg",
        build_env: |play| {
            let cfg = LocomotionVelocityEnvCfg::locomotion_serialleg_rma().into_env_cfg();
            if play { cfg.into_play() } else { cfg }
        },
        build_runner: runner_locomotion_serialleg_rma,
    },
    BuiltinTaskEntry {
        id: TASK_UNITREE_G1_GROUNDED,
        description: "Unitree G1 whole-body motion tracking with pelvis/foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
        default_robot: "g1",
        build_env: |play| {
            let cfg = TrackingEnvCfg::unitree_g1_grounded();
            if play {
                cfg.into_play()
            } else {
                cfg.into_env_cfg()
            }
        },
        build_runner: runner_unitree_g1_grounded,
    },
    BuiltinTaskEntry {
        id: TASK_ROBO_PARTY_RP1_GROUNDED,
        description: "RoboParty RP1 whole-body motion tracking with pelvis/foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
        default_robot: "rp1",
        build_env: |play| {
            let cfg = TrackingEnvCfg::robo_party_rp1_grounded();
            if play {
                cfg.into_play()
            } else {
                cfg.into_env_cfg()
            }
        },
        build_runner: runner_rp1_grounded,
    },
    BuiltinTaskEntry {
        id: TASK_BENI_STUNTS,
        description: "Wheeled-legged Beni stunt tracking with upper-body floor clearance guard and soft-landing absorption",
        default_robot: "beni",
        build_env: |play| {
            let cfg = TrackingEnvCfg::beni_stunts();
            if play {
                cfg.into_play()
            } else {
                cfg.into_env_cfg()
            }
        },
        build_runner: runner_beni_stunts,
    },
];

/// Registered task entry unifying built-in presets and dynamically registered user tasks.
#[derive(Clone)]
pub struct RegisteredTask {
    pub id: String,
    pub description: String,
    pub default_robot: String,
    build_env: Arc<dyn Fn(bool) -> Result<ManagerBasedRlEnvCfg> + Send + Sync>,
    build_runner: Arc<dyn Fn() -> RunnerCfg + Send + Sync>,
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
    /// Builds the validated [`ManagerBasedRlEnvCfg`] for training (`play = false`) or
    /// evaluation/playback (`play = true`).
    pub fn build(&self, play: bool) -> Result<ManagerBasedRlEnvCfg> {
        ensure_terms_registered();
        let cfg = (self.build_env)(play)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Builds the task's paired [`RunnerCfg`].
    #[must_use]
    pub fn runner_cfg(&self) -> RunnerCfg {
        (self.build_runner)()
    }

    fn from_builtin(entry: &'static BuiltinTaskEntry) -> Self {
        Self {
            id: entry.id.to_owned(),
            description: entry.description.to_owned(),
            default_robot: entry.default_robot.to_owned(),
            build_env: Arc::new(move |play| Ok((entry.build_env)(play))),
            build_runner: Arc::new(entry.build_runner),
        }
    }
}

fn dynamic_tasks() -> &'static RwLock<Vec<RegisteredTask>> {
    static TASKS: OnceLock<RwLock<Vec<RegisteredTask>>> = OnceLock::new();
    TASKS.get_or_init(|| RwLock::new(Vec::new()))
}

/// Registers a custom task pairing an environment config builder with its [`RunnerCfg`].
pub fn register_task<F>(
    id: impl Into<String>,
    description: impl Into<String>,
    default_robot: impl Into<String>,
    runner: RunnerCfg,
    builder: F,
) -> Result<()>
where
    F: Fn(bool) -> Result<ManagerBasedRlEnvCfg> + Send + Sync + 'static,
{
    let id = id.into();
    let canonical = canonical_task_id(&id);
    if BUILTIN_TASKS
        .iter()
        .any(|t| t.id.eq_ignore_ascii_case(&canonical))
    {
        return Err(Error::Invalid(format!(
            "cannot override built-in task `{id}`"
        )));
    }
    let mut guard = dynamic_tasks()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard
        .iter()
        .any(|t| canonical_task_id(&t.id).eq_ignore_ascii_case(&canonical))
    {
        return Err(Error::Invalid(format!("duplicate task `{id}`")));
    }
    guard.push(RegisteredTask {
        id,
        description: description.into(),
        default_robot: default_robot.into(),
        build_env: Arc::new(builder),
        build_runner: Arc::new(move || runner.clone()),
    });
    Ok(())
}

/// Looks up any built-in or dynamically registered task by ID (case-insensitive; accepts legacy
/// `Nabla-*` prefix aliases).
#[must_use]
pub fn find_registered_task(id: &str) -> Option<RegisteredTask> {
    let canonical = canonical_task_id(id);
    if let Some(entry) = BUILTIN_TASKS
        .iter()
        .find(|t| t.id.eq_ignore_ascii_case(&canonical))
    {
        return Some(RegisteredTask::from_builtin(entry));
    }
    dynamic_tasks()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|t| canonical_task_id(&t.id).eq_ignore_ascii_case(&canonical))
        .cloned()
}

/// Returns every built-in and dynamically registered task.
#[must_use]
pub fn list_all_tasks() -> Vec<RegisteredTask> {
    let mut out: Vec<RegisteredTask> = BUILTIN_TASKS
        .iter()
        .map(RegisteredTask::from_builtin)
        .collect();
    out.extend(
        dynamic_tasks()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned(),
    );
    out
}

/// Loads and validates a registered task's [`ManagerBasedRlEnvCfg`] by ID.
pub fn load_env_cfg(task_id: &str, play: bool) -> Result<ManagerBasedRlEnvCfg> {
    let entry =
        find_registered_task(task_id).ok_or_else(|| Error::UnknownTask(task_id.to_owned()))?;
    entry.build(play)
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
    pub description: String,
    pub default_robot: String,
    pub runner: RunnerCfg,
    pub commands: Vec<String>,
    pub obs_groups: Vec<String>,
    pub interval_events: Vec<String>,
    pub extra_rewards: Vec<String>,
}

fn is_extra_reward_func(func: &str) -> bool {
    matches!(
        func,
        mimic_rewards::FUNC_PELVIS_ORI
            | mimic_rewards::FUNC_FOOT_POS
            | mimic_rewards::FUNC_FOOT_ORI
            | mimic_rewards::FUNC_FOOT_LANDING_IMPACT
            | mimic_rewards::FUNC_SOFT_LANDING_ABSORPTION
            | surprise_lab::envs::mdp::rewards::FUNC_TORSO_CLEARANCE_PENALTY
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

/// Enumerates all registered tasks along with their runner specs and manager summaries.
#[must_use]
pub fn list_tasks() -> Vec<TaskSummary> {
    ensure_terms_registered();
    list_all_tasks()
        .into_iter()
        .filter_map(|entry| {
            let cfg = entry.build(false).ok()?;
            let commands = cfg
                .commands
                .terms
                .iter()
                .map(|c| format!("{} ({})", c.name, c.func))
                .collect();
            let obs_groups = cfg
                .observations
                .groups
                .iter()
                .map(|g| format!("{}({}t,h={})", g.name, g.terms.len(), g.history_len))
                .collect();
            let interval_events = cfg
                .events
                .terms
                .iter()
                .filter(|e| matches!(e.mode, EventMode::Interval { .. }))
                .map(|e| e.name.clone())
                .collect();
            let extra_rewards = cfg
                .rewards
                .terms
                .iter()
                .filter(|r| is_extra_reward_func(&r.func))
                .map(|r| format!("{}={:+.2}", r.name, r.weight))
                .collect();
            Some(TaskSummary {
                id: entry.id.clone(),
                description: entry.description.clone(),
                default_robot: entry.default_robot.clone(),
                runner: entry.runner_cfg(),
                commands,
                obs_groups,
                interval_events,
                extra_rewards,
            })
        })
        .collect()
}

/// Resolves a task ID (falling back to the robot's default task when omitted) into its validated
/// [`ManagerBasedRlEnvCfg`] and [`RunnerCfg`], automatically applying a finetune LR schedule when
/// `finetune == true`.
pub fn resolve_task(
    task_id: Option<&str>,
    robot_id: &str,
    play: bool,
    finetune: bool,
    until_update: Option<usize>,
) -> Result<ResolvedTask> {
    ensure_terms_registered();
    let requested = task_id.unwrap_or_else(|| default_task_id_for_robot(robot_id));
    let entry =
        find_registered_task(requested).ok_or_else(|| Error::UnknownTask(requested.to_owned()))?;
    let env_cfg = entry.build(play)?;
    let mut runner_cfg = entry.runner_cfg();
    if finetune {
        let total = until_update.unwrap_or(runner_cfg.updates);
        runner_cfg.lr_schedule = LrScheduleCfg::finetune(total);
    }
    Ok(ResolvedTask {
        task_id: entry.id,
        default_robot: entry.default_robot,
        env_cfg,
        runner_cfg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_tasks_validate_and_clean_play_config() {
        let tasks = list_all_tasks();
        assert_eq!(tasks.len(), 13);
        let unique_ids: std::collections::BTreeSet<&str> =
            tasks.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(unique_ids.len(), tasks.len(), "duplicate builtin task ids");
        for entry in tasks {
            let train_cfg = entry.build(false).expect("builtin train cfg valid");
            let play_cfg = entry.build(true).expect("builtin play cfg valid");
            assert!(
                train_cfg.validate().is_ok(),
                "train cfg invalid: {}",
                entry.id
            );
            assert!(
                play_cfg.validate().is_ok(),
                "play cfg invalid: {}",
                entry.id
            );
            assert!(!play_cfg.observations.enable_corruption);
            assert!(play_cfg.events.interval_pushes().is_empty());
        }
    }

    #[test]
    fn legacy_nabla_prefix_aliases_resolve_canonically() {
        let resolved = resolve_task(Some("Nabla-Velocity-Flat-v0"), "g1", false, false, None)
            .expect("legacy alias should resolve");
        assert_eq!(resolved.task_id, TASK_VELOCITY_FLAT);
    }
}
