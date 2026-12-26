//! Motion-tracking (mimic) task family: reference motion loading, sagittal mirroring,
//! `"mimic::*"` MDP terms, adaptive frame sampling, periodic clip probing, and
//! `Surprise-Mimic-*` presets.

pub mod base_policy;
#[cfg(test)]
pub(crate) mod fixture;
pub mod hooks;
pub mod mdp;
pub mod mirror;
pub mod motion;
pub mod npz;
pub(crate) mod probe_random;
pub mod sampler;
pub mod tracking_env_cfg;

#[cfg(test)]
mod tests;
