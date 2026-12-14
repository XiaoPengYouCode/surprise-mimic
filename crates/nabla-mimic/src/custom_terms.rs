//! Custom user closure / trait extension hooks (`func = my_fn` parity with Isaac Lab / `mjlab`).
//!
//! Allows callers to attach arbitrary differentiable Burn tensor observations, rewards, and
//! terminations directly onto [`crate::VelocityTask`] without editing `nabla-env` enums.

use crate::sensor_manager::SensorReadings;
use crate::{Mode, Result, VelocityState};
use burn::tensor::{Bool, Tensor};
use nabla_env::TerminationKind;
use std::fmt;
use std::sync::Arc;

/// Read-only context passed to a [`CustomObsFn`].
pub struct CustomObsContext<'a> {
    pub state: &'a VelocityState,
    pub sensors: Option<&'a SensorReadings>,
    pub mode: Mode,
}

/// Read-only step context passed to a [`CustomRewardFn`].
pub struct CustomStepContext<'a> {
    pub prev: &'a VelocityState,
    pub next: &'a VelocityState,
    pub action: &'a Tensor<2>,
    pub sensors: Option<&'a SensorReadings>,
    pub dt: f64,
}

/// Differentiable custom observation closure returning `[N, dim]`.
pub type CustomObsFn = Arc<dyn Fn(&CustomObsContext<'_>) -> Result<Tensor<2>> + Send + Sync>;

/// Differentiable custom reward closure returning unweighted `[N]` values
/// (scaled by `weight * dt` and optional curriculum multiplier by `VelocityTask`).
pub type CustomRewardFn = Arc<dyn Fn(&CustomStepContext<'_>) -> Result<Tensor<1>> + Send + Sync>;

/// Custom termination closure returning per-world boolean mask `[N]`.
pub type CustomTerminationFn =
    Arc<dyn Fn(&VelocityState, Option<&SensorReadings>) -> Result<Tensor<1, Bool>> + Send + Sync>;

/// Target observation group(s) receiving a [`CustomObsEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CustomObsTarget {
    Policy,
    Critic,
    Both,
}

impl CustomObsTarget {
    /// True when this target applies to the `policy` observation group.
    #[must_use]
    pub fn includes_policy(self) -> bool {
        match self {
            Self::Policy | Self::Both => true,
            Self::Critic => false,
        }
    }

    /// True when this target applies to the `critic` observation group.
    #[must_use]
    pub fn includes_critic(self) -> bool {
        match self {
            Self::Critic | Self::Both => true,
            Self::Policy => false,
        }
    }
}

/// Registered custom observation closure.
#[derive(Clone)]
pub struct CustomObsEntry {
    pub name: String,
    pub dim: usize,
    pub target: CustomObsTarget,
    pub func: CustomObsFn,
}

impl fmt::Debug for CustomObsEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomObsEntry")
            .field("name", &self.name)
            .field("dim", &self.dim)
            .field("target", &self.target)
            .finish()
    }
}

/// Registered custom weighted reward closure.
#[derive(Clone)]
pub struct CustomRewardEntry {
    pub name: String,
    pub weight: f64,
    pub func: CustomRewardFn,
}

impl fmt::Debug for CustomRewardEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomRewardEntry")
            .field("name", &self.name)
            .field("weight", &self.weight)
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

/// Collection of user-supplied differentiable obs, reward, and termination hooks.
#[derive(Clone, Debug, Default)]
pub struct CustomTerms {
    pub obs: Vec<CustomObsEntry>,
    pub rewards: Vec<CustomRewardEntry>,
    pub terminations: Vec<CustomTerminationEntry>,
}

impl CustomTerms {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.obs.is_empty() && self.rewards.is_empty() && self.terminations.is_empty()
    }

    #[must_use]
    pub fn policy_extra_dim(&self) -> usize {
        self.obs
            .iter()
            .filter(|e| e.target.includes_policy())
            .map(|e| e.dim)
            .sum()
    }

    #[must_use]
    pub fn critic_extra_dim(&self) -> usize {
        self.obs
            .iter()
            .filter(|e| e.target.includes_critic())
            .map(|e| e.dim)
            .sum()
    }
}
