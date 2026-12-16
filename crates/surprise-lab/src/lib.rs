//! Surprise Lab: Isaac Lab / `mjlab`-inspired manager-based differentiable RL framework.
//!
//! Tasks are defined declaratively in Rust code ([`envs::ManagerBasedRlEnvCfg`]) composing modular
//! manager configurations ([`scene::InteractiveSceneCfg`], [`managers::ActionManagerCfg`],
//! [`sensors::SensorManagerCfg`], [`envs::ObservationManagerCfg`], [`envs::CommandManagerCfg`],
//! [`envs::EventManagerCfg`], [`envs::RewardManagerCfg`], [`envs::TerminationManagerCfg`],
//! [`managers::CurriculumManagerCfg`], [`managers::MetricsManagerCfg`]), executed by the
//! nine peer runtime managers ([`managers::CommandManager`], [`managers::ActionManager`],
//! [`managers::ObsManager`], [`sensors::SensorManager`], [`managers::EventManager`],
//! [`managers::RewardManager`], [`managers::TerminationManager`],
//! [`managers::CurriculumManager`], [`managers::MetricsManager`]) inside the unified
//! [`envs::ManagerBasedRlEnv`] implementing [`envs::VecEnv`] + [`envs::DiffVecEnv`].
//! Robot-body properties stay in `configs/robots/<id>.toml`.

pub mod assets;
pub mod envs;
pub mod error;
pub mod managers;
pub mod registry;
pub mod scene;
pub mod sensors;
pub mod terrains;
pub mod utils;

pub use error::{Error, Result};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::{EventMode, EventTerm, EventTermCfg, ManagerBasedRlEnvCfg, PushGate, mdp};
    use crate::managers::{
        ActionDelayCfg, ActionManagerCfg, CurriculumManagerCfg, CurriculumTerm, CurriculumTermCfg,
    };
    use crate::registry::{
        TASK_JUMP_SERIALLEG_ROUGH, TASK_LOCOMOTION_SERIALLEG_RMA, TASK_STANDUP_SERIALLEG,
        TASK_VELOCITY_FLAT, list_env_tasks, load_env_cfg,
    };

    #[test]
    fn builtin_lab_tasks_validate_and_isolate_task_terms() {
        let tasks = list_env_tasks();
        assert_eq!(tasks.len(), 9, "expected 9 built-in lab presets");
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

        let flat = load_env_cfg(TASK_VELOCITY_FLAT, false).expect("velocity_flat valid");
        assert!(flat.observations.enable_corruption);
        assert!(!flat.events.interval_pushes().is_empty());

        let rough_jump = load_env_cfg(TASK_JUMP_SERIALLEG_ROUGH, false).expect("rough jump valid");
        assert!(rough_jump.curriculum.has_terrain_levels());
        assert!(!rough_jump.sensors.sensors.is_empty());
        assert!(!rough_jump.metrics.terms.is_empty());
    }

    #[test]
    fn validation_rejects_invalid_manager_configs() {
        let mut cfg = ManagerBasedRlEnvCfg::velocity_flat();
        cfg.events.upsert(EventTermCfg {
            name: "push_robot".into(),
            mode: EventMode::Interval { prob_per_step: 1.5 },
            term: EventTerm::PushRobot {
                lin_vel: [0.45, 0.45, 0.1],
                ang_vel: [0.4, 0.4, 0.5],
                gate: PushGate::Always,
            },
            preserve_on_play: false,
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
        bad_air.rewards.upsert(mdp::rewards::feet_air_time(
            "feet_air_time",
            0.25,
            -0.1,
            None,
        ));
        assert!(matches!(
            bad_air.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.feet_air_time.threshold",
                ..
            })
        ));

        let mut bad_undesired = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        bad_undesired
            .rewards
            .upsert(mdp::rewards::undesired_contacts(
                "undesired_contacts",
                -1.0,
                -1.0,
                None,
            ));
        assert!(matches!(
            bad_undesired.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.undesired_contacts.force_threshold",
                ..
            })
        ));

        let mut bad_illegal = ManagerBasedRlEnvCfg::locomotion_serialleg_rma();
        bad_illegal
            .terminations
            .upsert(mdp::terminations::illegal_contact(
                "illegal_contact",
                0.0,
                Some("contact_illegal".into()),
            ));
        assert!(matches!(
            bad_illegal.validate(),
            Err(Error::InvalidConfig {
                field: "terminations.threshold",
                ..
            })
        ));
    }

    #[test]
    fn registry_has_unique_builtin_tasks_including_standup_and_rma_showcases() {
        let tasks = list_env_tasks();
        assert_eq!(tasks.len(), 9);
        let unique_ids: std::collections::BTreeSet<&str> = tasks.iter().map(|t| t.id).collect();
        assert_eq!(unique_ids.len(), tasks.len(), "duplicate builtin task ids");

        let standup_train = load_env_cfg(TASK_STANDUP_SERIALLEG, false).expect("standup train");
        let standup_play = load_env_cfg(TASK_STANDUP_SERIALLEG, true).expect("standup play");
        assert!(standup_train.validate().is_ok());
        assert!(standup_play.validate().is_ok());
        assert!(
            standup_train
                .commands
                .terms
                .iter()
                .any(|c| c.func == mdp::commands::FUNC_NULL)
        );
        assert!(
            !standup_train
                .commands
                .terms
                .iter()
                .any(|c| c.func == mdp::commands::FUNC_VELOCITY_2D)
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
                .any(|r| r.func == mdp::rewards::FUNC_FEET_AIR_TIME)
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| r.func == mdp::rewards::FUNC_TORQUE_L2)
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| r.func == mdp::rewards::FUNC_ACTION_L2)
        );
        assert!(
            rma_train
                .rewards
                .terms
                .iter()
                .any(|r| r.func == mdp::rewards::FUNC_JOINT_ACC_L2)
        );
        assert!(
            rma_train
                .terminations
                .terms
                .iter()
                .any(|t| t.func == mdp::terminations::FUNC_ILLEGAL_CONTACT)
        );
        assert!(!rma_play.observations.enable_corruption);
        assert!(rma_play.events.interval_pushes().is_empty());
    }

    #[test]
    fn all_builtin_tasks_roundtrip_manager_based_rl_env_cfg_json() {
        let tasks = list_env_tasks();
        assert_eq!(tasks.len(), 9);
        for entry in tasks {
            for play in [false, true] {
                let cfg = entry.build(play).expect("builtin cfg builds");
                let json = serde_json::to_string(&cfg).expect("serialize ManagerBasedRlEnvCfg");
                let decoded: ManagerBasedRlEnvCfg =
                    serde_json::from_str(&json).expect("deserialize ManagerBasedRlEnvCfg");
                assert_eq!(
                    decoded, cfg,
                    "JSON round-trip mismatch for task `{}` (play={play})",
                    entry.id
                );
                assert!(
                    decoded.validate().is_ok(),
                    "deserialized cfg failed validate for `{}` (play={play})",
                    entry.id
                );
            }
        }
    }
}
