//! Custom user closure extension hooks (`func = my_fn` parity with Isaac Lab / `mjlab`).
//!
//! Allows callers to attach arbitrary differentiable Burn tensor observations, rewards,
//! terminations, and lifecycle events directly onto [`crate::envs::ManagerBasedRlEnv`] using
//! [`crate::envs::env_view::EnvView`] and [`crate::envs::env_state::EnvState`].

use crate::envs::env_state::EnvState;
use crate::envs::manager_based_rl_env_cfg::{EventMode, TerminationKind};
use crate::error::Result;
use crate::managers::reward_manager::RewardFn;
use crate::managers::term_registry::ObsFn;
use crate::managers::termination_manager::TerminationFn;
use burn::tensor::{Bool, Tensor};
use std::fmt;
use std::sync::Arc;
use surprise_kernel::random::Key;

/// Differentiable custom observation closure returning `[N, dim]`.
pub type CustomObsFn = ObsFn;

/// Differentiable custom reward closure returning unweighted `[N]` values.
pub type CustomRewardFn = RewardFn;

/// Custom termination closure returning per-world boolean mask `[N]`.
pub type CustomTerminationFn = TerminationFn;

/// Custom event closure mutating [`EnvState`] on startup, reset, or interval triggers.
pub type CustomEventFn =
    Arc<dyn Fn(&mut EnvState, Option<&Tensor<1, Bool>>, Key) -> Result<()> + Send + Sync>;

/// Registered custom observation closure attached to a named observation group.
#[derive(Clone)]
pub struct CustomObsEntry {
    pub name: String,
    pub group: String,
    pub dim: usize,
    pub func: CustomObsFn,
}

impl fmt::Debug for CustomObsEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomObsEntry")
            .field("name", &self.name)
            .field("group", &self.group)
            .field("dim", &self.dim)
            .finish()
    }
}

/// Registered custom weighted reward closure.
#[derive(Clone)]
pub struct CustomRewardEntry {
    pub name: String,
    pub weight: f64,
    pub scale_by_dt: bool,
    pub func: CustomRewardFn,
}

impl fmt::Debug for CustomRewardEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomRewardEntry")
            .field("name", &self.name)
            .field("weight", &self.weight)
            .field("scale_by_dt", &self.scale_by_dt)
            .finish()
    }
}

/// Registered custom termination closure.
#[derive(Clone)]
pub struct CustomTerminationEntry {
    pub name: String,
    pub kind: TerminationKind,
    pub func: CustomTerminationFn,
}

impl fmt::Debug for CustomTerminationEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomTerminationEntry")
            .field("name", &self.name)
            .field("kind", &self.kind)
            .finish()
    }
}

/// Registered custom event closure.
#[derive(Clone)]
pub struct CustomEventEntry {
    pub name: String,
    pub mode: EventMode,
    /// When `true`, this custom event continues executing during `Mode::Eval` / playback.
    pub preserve_on_play: bool,
    pub func: CustomEventFn,
}

impl fmt::Debug for CustomEventEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomEventEntry")
            .field("name", &self.name)
            .field("mode", &self.mode)
            .field("preserve_on_play", &self.preserve_on_play)
            .finish()
    }
}

/// Collection of user-supplied differentiable obs, reward, termination, and event hooks.
#[derive(Clone, Debug, Default)]
pub struct CustomTerms {
    pub obs: Vec<CustomObsEntry>,
    pub rewards: Vec<CustomRewardEntry>,
    pub terminations: Vec<CustomTerminationEntry>,
    pub events: Vec<CustomEventEntry>,
}

impl CustomTerms {
    /// Returns `true` when no custom observation, reward, termination, or event hooks exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.obs.is_empty()
            && self.rewards.is_empty()
            && self.terminations.is_empty()
            && self.events.is_empty()
    }
}
