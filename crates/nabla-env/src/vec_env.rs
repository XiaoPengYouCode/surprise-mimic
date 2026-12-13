//! Engine- and algorithm-agnostic vectorized environment traits (Isaac Lab 3.0 / Issue #4).
//!
//! [`VecEnv`] defines the standard batched GPU step/reset interface consumed by
//! zero-order RL algorithms (PPO/SAC) and evaluators. [`DiffVecEnv`] extends it
//! with taped differentiable rollouts and explicit VJP backpropagation for
//! first-order policy optimization (NablaPO / SHAC / BPTT).

use crate::Result;
use burn::tensor::{Bool, Tensor};
use std::collections::BTreeMap;

/// Shape metadata for one named observation group (e.g., `"policy"`, `"goal"`, `"critic"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObsGroupSpec {
    pub name: String,
    pub dim: usize,
    pub history_len: usize,
}

/// Ordered collection of observation group specifications exposed by a [`VecEnv`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObsGroupsSpec {
    pub groups: Vec<ObsGroupSpec>,
}

impl ObsGroupsSpec {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ObsGroupSpec> {
        self.groups.iter().find(|g| g.name == name)
    }
}

/// Action space dimensions exposed by a [`VecEnv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionSpec {
    pub dim: usize,
}

/// Named batched observation tensors (`[num_envs, group_dim]`) keyed by group name.
pub type ObsBatch = BTreeMap<String, Tensor<2>>;

/// Output of one batched environment step across `num_envs` parallel worlds.
pub struct StepOutput {
    pub obs: ObsBatch,
    pub reward: Tensor<1>,
    /// True for genuine physical failures (no value bootstrapping).
    pub terminated: Tensor<1, Bool>,
    /// True for episode time-outs / clip endings (bootstrap terminal value).
    pub truncated: Tensor<1, Bool>,
}

/// Incoming adjoint sensitivities for [`DiffVecEnv::step_vjp`].
pub struct StepGrads {
    pub d_obs: ObsBatch,
    pub d_reward: Tensor<1>,
}

/// Algorithm-agnostic GPU vectorized environment.
pub trait VecEnv {
    fn num_envs(&self) -> usize;
    fn obs_spec(&self) -> &ObsGroupsSpec;
    fn action_spec(&self) -> &ActionSpec;

    /// Reset all environments (`None`) or the selected boolean mask (`Some(mask)`).
    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> Result<ObsBatch>;

    /// Advance all parallel environments by one control step without recording autodiff tape.
    fn step(&mut self, actions: &Tensor<2>) -> Result<StepOutput>;
}

/// First-order differentiable extension of [`VecEnv`] for BPTT / NablaPO.
pub trait DiffVecEnv: VecEnv {
    type Tape;

    /// Advance all parallel environments and capture the adjoint tape for backpropagation.
    fn step_diff(&mut self, actions: &Tensor<2>) -> Result<(StepOutput, Self::Tape)>;

    /// Backpropagate downstream sensitivities through one control step into the input action.
    fn step_vjp(&self, tape: &Self::Tape, grads: &StepGrads) -> Result<Tensor<2>>;
}
