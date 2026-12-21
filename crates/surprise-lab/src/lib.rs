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
    use crate::registry::list_env_tasks;

    #[test]
    fn builtin_lab_tasks_validate_and_clean_play_config() {
        let tasks = list_env_tasks();
        assert!(!tasks.is_empty());
        let unique_ids: std::collections::BTreeSet<&str> = tasks.iter().map(|t| t.id).collect();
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
}
