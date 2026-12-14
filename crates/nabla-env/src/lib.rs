//! Isaac Lab / `mjlab`-inspired manager-based RL environment configuration, traits, and task registry.
//!
//! Tasks are defined cleanly in Rust code (`ManagerBasedRlEnvCfg`) composing modular managers
//! ([`ActionManagerCfg`], [`SensorManagerCfg`], [`ObservationManagerCfg`], [`CommandManagerCfg`],
//! [`EventManagerCfg`], [`RewardManagerCfg`], [`TerminationManagerCfg`], [`CurriculumManagerCfg`],
//! [`MetricsManagerCfg`]). Robot-body properties stay in `configs/robots/<id>.toml`.

mod actions;
mod cfg;
mod curriculum;
mod error;
mod metrics;
mod registry;
mod sensors;
mod terrain;
mod vec_env;

pub use actions::{ActionDelayCfg, ActionFilterCfg, ActionManagerCfg, ActionTerm, ActionTermCfg};
pub use cfg::{
    CommandManagerCfg, CommandTerm, CommandTermCfg, EventManagerCfg, EventMode, EventTerm,
    EventTermCfg, JointMask, ManagerBasedRlEnvCfg, ObsGroupCfg, ObsTerm, ObsTermCfg,
    ObservationManagerCfg, PhysicsRandomizationParams, PushEventSpec, PushGate,
    ResetRandomizationParams, RewardManagerCfg, RewardTerm, RewardTermCfg, SensorNoiseCfg, SimCfg,
    TaskFamily, TerminationKind, TerminationManagerCfg, TerminationTerm, TerminationTermCfg,
};
pub use curriculum::{CurriculumManagerCfg, CurriculumTerm, CurriculumTermCfg, RewardStage};
pub use error::{Error, Result};
pub use metrics::{MetricKind, MetricTermCfg, MetricsManagerCfg};
pub use registry::{
    EnvTaskEntry, TASK_BENI_STUNTS, TASK_HUMANOID_FLAT, TASK_HUMANOID_PUSH, TASK_JUMP_SERIALLEG,
    TASK_JUMP_SERIALLEG_ROUGH, TASK_VELOCITY_FLAT, TASK_VELOCITY_ROUGH, TASK_VELOCITY_SERIALLEG,
    TASK_VELOCITY_SERIALLEG_ROUGH, TASK_VELOCITY_WHEEL_LEGGED, TaskId, default_task_id_for_robot,
    find_env_task, list_env_tasks, load_env_cfg,
};
pub use sensors::{ContactBodyFilter, SensorKind, SensorManagerCfg, SensorTermCfg};
pub use terrain::{
    GeneratedTerrain, SubTerrainCfg, SubTerrainEntry, TerrainCfg, TerrainGeneratorCfg,
};
pub use vec_env::{
    ActionSpec, CurriculumSnapshot, DiffVecEnv, ObsBatch, ObsGroupSpec, ObsGroupsSpec, StepGrads,
    StepOutput, VecEnv,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_tasks_validate_and_isolate_task_terms() {
        for entry in list_env_tasks() {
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

        let flat = load_env_cfg(TASK_HUMANOID_FLAT, false).expect("flat task valid");
        assert!(!flat.uses_torso_clearance());
        assert!(flat.events.interval_pushes().is_empty());
        assert!(flat.observations.enable_corruption);

        let push = load_env_cfg(TASK_HUMANOID_PUSH, false).expect("push task valid");
        assert!(!push.uses_torso_clearance());
        assert_eq!(push.events.interval_pushes().len(), 1);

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

        let rough_jump = load_env_cfg(TASK_JUMP_SERIALLEG_ROUGH, false).expect("rough jump valid");
        assert!(rough_jump.curriculum.has_terrain_levels());
        assert!(!rough_jump.sensors.sensors.is_empty());
        assert!(!rough_jump.metrics.terms.is_empty());
    }

    #[test]
    fn validation_rejects_invalid_manager_configs() {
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

        let mut act = ActionManagerCfg::wheel_legged();
        act.filter.alpha = 0.0;
        assert!(act.validate().is_err());

        let mut curr = CurriculumManagerCfg::rough_locomotion();
        curr.upsert(CurriculumTermCfg {
            name: "bad_levels".into(),
            term: CurriculumTerm::TerrainLevels {
                promote_frac: 0.3,
                demote_frac: 0.5,
                max_level: None,
            },
        });
        assert!(curr.validate().is_err());
    }
}
