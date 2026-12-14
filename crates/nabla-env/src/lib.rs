//! Isaac Lab / `mjlab`-inspired manager-based RL environment configuration, traits, and task registry.
//!
//! Tasks are defined cleanly in Rust code (`ManagerBasedRlEnvCfg`) composing modular managers
//! ([`ActionManagerCfg`], [`SensorManagerCfg`], [`ObservationManagerCfg`], [`CommandManagerCfg`],
//! [`EventManagerCfg`], [`RewardManagerCfg`], [`TerminationManagerCfg`], [`CurriculumManagerCfg`],
//! [`MetricsManagerCfg`]). Robot-body properties stay in `configs/robots/<id>.toml`.

mod actions;
mod builder;
mod cfg;
mod curriculum;
mod error;
mod metrics;
mod registry;
mod sensors;
mod terrain;
mod vec_env;

pub use actions::{ActionDelayCfg, ActionFilterCfg, ActionManagerCfg, ActionTerm, ActionTermCfg};
pub use builder::{
    EnvCfgBuilder, EventManagerBuilder, ObsGroupBuilder, RewardManagerBuilder,
    TerminationManagerBuilder,
};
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
    TASK_JUMP_SERIALLEG_ROUGH, TASK_LOCOMOTION_SERIALLEG_RMA, TASK_STANDUP_SERIALLEG,
    TASK_VELOCITY_FLAT, TASK_VELOCITY_ROUGH, TASK_VELOCITY_SERIALLEG,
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

    #[test]
    fn validation_rejects_invalid_contact_reward_and_termination_thresholds() {
        let mut bad_air = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        bad_air.rewards.upsert(RewardTermCfg {
            name: "feet_air_time".into(),
            weight: 0.25,
            term: RewardTerm::FeetAirTime { threshold: -0.1 },
        });
        assert!(matches!(
            bad_air.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.feet_air_time.threshold",
                ..
            })
        ));

        let mut bad_undesired = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        bad_undesired.rewards.upsert(RewardTermCfg {
            name: "undesired_contacts".into(),
            weight: -1.0,
            term: RewardTerm::UndesiredContacts {
                force_threshold: -1.0,
            },
        });
        assert!(matches!(
            bad_undesired.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.undesired_contacts.force_threshold",
                ..
            })
        ));

        let mut bad_illegal = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        bad_illegal.terminations.upsert(TerminationTermCfg {
            name: "illegal_contact".into(),
            kind: TerminationKind::Failure,
            term: TerminationTerm::IllegalContact {
                force_threshold: 0.0,
            },
        });
        assert!(matches!(
            bad_illegal.validate(),
            Err(Error::InvalidConfig {
                field: "terminations.threshold",
                ..
            })
        ));
    }

    #[test]
    fn family_validation_enforces_velocity2d_and_required_obs_groups() {
        let vel_without_cmd = ManagerBasedRlEnvCfg::standup_serialleg()
            .into_builder()
            .family(TaskFamily::VelocityLocomotion)
            .build();
        assert!(matches!(
            vel_without_cmd,
            Err(Error::InvalidConfig {
                field: "commands",
                ..
            })
        ));

        let mut missing_policy = ManagerBasedRlEnvCfg::standup_serialleg();
        missing_policy
            .observations
            .groups
            .retain(|g| g.name != "policy");
        assert!(matches!(
            missing_policy.validate(),
            Err(Error::InvalidConfig {
                field: "observations.groups",
                ..
            })
        ));

        let mut missing_critic = ManagerBasedRlEnvCfg::standup_serialleg();
        missing_critic
            .observations
            .groups
            .retain(|g| g.name != "critic");
        assert!(matches!(
            missing_critic.validate(),
            Err(Error::InvalidConfig {
                field: "observations.groups",
                ..
            })
        ));
    }

    #[test]
    fn registry_has_12_tasks_including_standup_and_rma_showcases() {
        let tasks = list_env_tasks();
        assert_eq!(tasks.len(), 12);

        let standup_train = load_env_cfg(TASK_STANDUP_SERIALLEG, false).expect("standup train");
        let standup_play = load_env_cfg(TASK_STANDUP_SERIALLEG, true).expect("standup play");
        assert!(standup_train.validate().is_ok());
        assert!(standup_play.validate().is_ok());
        assert_eq!(standup_train.family, TaskFamily::ManagerBased);
        assert!(standup_train.commands.velocity_2d().is_none());
        assert!(
            standup_train
                .commands
                .terms
                .iter()
                .any(|c| matches!(c.term, CommandTerm::Null))
        );
        assert!(!standup_play.observations.enable_corruption);
        assert!(standup_play.events.interval_pushes().is_empty());

        let rma_train = load_env_cfg(TASK_LOCOMOTION_SERIALLEG_RMA, false).expect("rma train");
        let rma_play = load_env_cfg(TASK_LOCOMOTION_SERIALLEG_RMA, true).expect("rma play");
        assert!(rma_train.validate().is_ok());
        assert!(rma_play.validate().is_ok());
        assert_eq!(
            rma_train
                .observations
                .group("policy")
                .expect("policy group")
                .history_len,
            5
        );
        assert_eq!(rma_train.actions.delay, ActionDelayCfg::fixed(1));
        assert!(
            rma_train
                .events
                .terms
                .iter()
                .any(|e| matches!(e.term, EventTerm::RandomizePhysics { .. }))
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| matches!(r.term, RewardTerm::FeetAirTime { .. }))
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| matches!(r.term, RewardTerm::TorqueL2))
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| matches!(r.term, RewardTerm::ActionL2))
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| matches!(r.term, RewardTerm::JointAccL2))
        );
        assert!(
            rma_train
                .terminations
                .terms
                .iter()
                .any(|t| matches!(t.term, TerminationTerm::IllegalContact { .. }))
        );
        assert!(!rma_play.observations.enable_corruption);
        assert!(rma_play.events.interval_pushes().is_empty());
    }
}
