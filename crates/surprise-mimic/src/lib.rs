//! Motion-tracking (mimic) task plugin for Surprise Lab.
//!
//! Registers all `"mimic::*"` command, observation, reward, and termination MDP terms into
//! `surprise_lab::managers::TermRegistry` and exposes the four declarative motion-tracking task presets
//! (`Surprise-Mimic-Humanoid-Flat-v0`, `Surprise-Mimic-Humanoid-Grounded-v0`,
//! `Surprise-Mimic-Humanoid-Push-v0`, `Surprise-Mimic-Beni-Stunts-v0`) executed directly by
//! `surprise_lab::envs::ManagerBasedRlEnv`.

pub mod base_policy;
pub mod error;
pub mod mdp;
pub mod mirror;
pub mod motion;
pub mod npz;
pub mod tracking_env_cfg;

pub use error::{Error, Result};

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
