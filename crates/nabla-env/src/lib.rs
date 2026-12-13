//! Isaac Lab-inspired manager-based RL environment configuration, traits, and task registry.
//!
//! `nabla-env` decouples task design (events, rewards, terminations, observation noise)
//! from both robot-body specifications (`configs/robots/<id>.toml`) and RL algorithms.

mod cfg;
mod error;
mod registry;
mod terrain;
mod vec_env;

pub use cfg::{
    CommandManagerCfg, CommandTerm, CommandTermCfg, EventManagerCfg, EventMode, EventTerm,
    EventTermCfg, JointMask, ManagerBasedRlEnvCfg, ObsGroupCfg, ObsTerm, ObsTermCfg,
    ObservationManagerCfg, PushEventSpec, PushGate, ResetRandomizationParams, RewardManagerCfg,
    RewardTerm, RewardTermCfg, SensorNoiseCfg, SimCfg, TaskFamily, TerminationKind,
    TerminationManagerCfg, TerminationTerm, TerminationTermCfg,
};
pub use error::{Error, Result};
pub use registry::{
    EnvTaskEntry, TASK_BENI_STUNTS, TASK_HUMANOID_FLAT, TASK_HUMANOID_PUSH, TASK_JUMP_SERIALLEG,
    TASK_JUMP_SERIALLEG_ROUGH, TASK_VELOCITY_FLAT, TASK_VELOCITY_ROUGH, TASK_VELOCITY_SERIALLEG,
    TASK_VELOCITY_SERIALLEG_ROUGH, TASK_VELOCITY_WHEEL_LEGGED, TaskId, default_task_id_for_robot,
    find_env_task, list_env_tasks, load_env_cfg,
};
pub use terrain::{
    GeneratedTerrain, SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg,
};
pub use vec_env::{
    ActionSpec, DiffVecEnv, ObsBatch, ObsGroupSpec, ObsGroupsSpec, StepGrads, StepOutput, VecEnv,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_tasks_validate_and_isolate_task_terms() {
        let flat = load_env_cfg(TASK_HUMANOID_FLAT, false).expect("flat task valid");
        assert!(!flat.uses_torso_clearance());
        assert!(flat.events.interval_pushes().is_empty());
        assert!(flat.observations.enable_corruption);

        let push = load_env_cfg(TASK_HUMANOID_PUSH, false).expect("push task valid");
        assert!(!push.uses_torso_clearance());
        assert_eq!(push.events.interval_pushes().len(), 1);

        let push_play = load_env_cfg(TASK_HUMANOID_PUSH, true).expect("push play valid");
        assert!(push_play.events.interval_pushes().is_empty());
        assert!(!push_play.observations.enable_corruption);

        let beni = load_env_cfg(TASK_BENI_STUNTS, false).expect("beni task valid");
        assert!(beni.uses_torso_clearance());
        assert!(beni.rewards.uses_torso_clearance());
        assert!(beni.terminations.uses_torso_clearance());
        assert!(
            beni.rewards
                .terms
                .iter()
                .any(|t| matches!(t.term, RewardTerm::SoftLandingAbsorption { .. }))
        );
    }

    #[test]
    fn toml_round_trip_preserves_env_cfg() {
        for entry in list_env_tasks() {
            let cfg = entry.build(false).expect("builtin cfg valid");
            let encoded = cfg.to_toml_string().expect("serialize toml");
            let decoded = ManagerBasedRlEnvCfg::from_toml_str(&encoded).expect("parse toml");
            assert_eq!(cfg, decoded, "round-trip mismatch for {}", entry.id);
        }
    }

    #[test]
    fn validation_rejects_invalid_push_probability() {
        let mut cfg = ManagerBasedRlEnvCfg::humanoid_mimic_push();
        cfg.events.upsert(EventTermCfg {
            name: "push_robot".into(),
            mode: EventMode::Interval { prob_per_step: 1.5 },
            term: EventTerm::PushRobot {
                lin_vel: [0.45, 0.45, 0.1],
                ang_vel: [0.4, 0.4, 0.5],
                gate: PushGate::Always,
            },
        });
        assert!(cfg.validate().is_err());
    }
}
