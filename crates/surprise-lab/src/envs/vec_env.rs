//! Engine- and algorithm-agnostic vectorized environment traits (Isaac Lab 4.0 / `mjlab`).
//!
//! [`VecEnv`] defines the standard batched GPU step/reset interface consumed by
//! zero-order RL algorithms (PPO/SAC) and evaluators. [`DiffVecEnv`] extends it
//! with taped differentiable rollouts and explicit VJP backpropagation for
//! first-order policy optimization (SurprisePO / SHAC / BPTT).

use crate::Result;
use burn::tensor::{Bool, Tensor};
use std::collections::BTreeMap;

/// Execution mode selecting training noise/randomization vs deterministic evaluation.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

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

/// Snapshot of active curriculum progression reported for logging & RMA conditioning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CurriculumSnapshot {
    /// Mean terrain difficulty level across worlds (`0.0` on flat ground).
    pub mean_terrain_level: f64,
    /// Maximum terrain difficulty level reached by any world.
    pub max_terrain_level: usize,
    /// Active velocity command range multiplier in `[0.0, 1.0]`.
    pub command_vel_scale: f64,
    /// Active domain randomization amplitude multiplier in `[0.0, 1.0]`.
    pub dr_scale: f64,
}

/// Output of one batched environment step across `num_envs` parallel worlds.
pub struct StepOutput {
    /// Post-reset observation batch for the next step `t + 1`.
    pub obs: ObsBatch,
    /// Pre-reset post-step observations captured right after physics and before
    /// auto-reset splicing or interval events (analogous to Gymnasium's `final_observation`
    /// / Isaac Lab's pre-reset critic observations for value bootstrapping & TD targets).
    /// May be empty for eval-only environments that do not expose a critic group.
    pub pre_reset_obs: ObsBatch,
    pub reward: Tensor<1>,
    /// True for genuine physical failures (no value bootstrapping).
    pub terminated: Tensor<1, Bool>,
    /// True for episode time-outs / clip endings (bootstrap terminal value).
    pub truncated: Tensor<1, Bool>,
    /// Zero-gradient diagnostic metrics collected for this step (`MetricsManager`).
    pub metrics: BTreeMap<String, f64>,
}

/// Incoming adjoint sensitivities for [`DiffVecEnv::step_vjp`].
pub struct StepGrads {
    /// Sensitivities with respect to pre-reset post-step observations (e.g., `"critic"`
    /// from terminal/timeout value bootstrapping).
    pub d_obs: ObsBatch,
    /// Sensitivities with respect to the step reward (`[num_envs]`).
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

    /// Advance curriculum schedules after an optimizer update (default no-op).
    fn update_curriculum(
        &mut self,
        _update_idx: u64,
        _metrics: &BTreeMap<String, f64>,
    ) -> CurriculumSnapshot {
        CurriculumSnapshot::default()
    }

    /// Capture the active curriculum progression state for checkpointing (default `None`).
    fn curriculum_state(&self) -> Option<crate::managers::CurriculumState> {
        None
    }

    /// Restore previously checkpointed curriculum progression state (default no-op).
    fn load_curriculum_state(&mut self, _state: &crate::managers::CurriculumState) -> Result<()> {
        Ok(())
    }

    /// Drain accumulated episode/window diagnostic metrics (`MetricsManager`).
    fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }
}

/// First-order differentiable extension of [`VecEnv`] for multi-step BPTT / SHAC / SurprisePO.
///
/// During reverse-mode backpropagation through a rollout window `t = H-1 .. 0`, a runner:
/// 1. Calls [`step_vjp`](Self::step_vjp) with reward/post-obs sensitivities and the carried
///    [`StateCotangent`](Self::StateCotangent) from step `t + 1` to obtain `(d_action_t, d_state_t)`.
/// 2. Differentiates the policy `a_t = pi(obs_t, h_t)` w.r.t. `obs_t` (and `h_t` if recurrent).
/// 3. For `t > 0`, calls [`obs_vjp`](Self::obs_vjp) to fold closed-loop policy observation
///    sensitivities `d_obs_t` through `obs_t = O(s_t)` into `d_state_t`, producing the complete
///    [`StateCotangent`](Self::StateCotangent) carried into step `t - 1`.
pub trait DiffVecEnv: VecEnv {
    /// Per-step forward activations and physics adjoint tape.
    type Tape;
    /// Environment-internal differentiable state cotangent carried backward across time steps
    /// (e.g., physics `qpos`/`qvel`, `previous` action, `ActionState`, and `ObsHistory` frames).
    type StateCotangent;

    /// Advance all parallel environments and capture the adjoint tape for backpropagation.
    fn step_diff(&mut self, actions: &Tensor<2>) -> Result<(StepOutput, Self::Tape)>;

    /// Backpropagate downstream sensitivities and the carried state cotangent from step `t + 1`
    /// through one control step into `(d_action_t, d_state_t)`.
    ///
    /// Implementations MUST zero out `next_state_grad` on worlds that terminated or truncated
    /// on this step (`done = terminated | truncated`), so gradients never cross episode boundaries.
    fn step_vjp(
        &self,
        tape: &Self::Tape,
        grads: &StepGrads,
        next_state_grad: Option<&Self::StateCotangent>,
    ) -> Result<(Tensor<2>, Self::StateCotangent)>;

    /// Backpropagate closed-loop policy observation sensitivities `d_obs_t` through the pre-step
    /// observation map `o_t = O(s_t)` and merge them into `state_grad`.
    fn obs_vjp(
        &self,
        tape: &Self::Tape,
        d_obs: &ObsBatch,
        state_grad: Self::StateCotangent,
    ) -> Result<Self::StateCotangent>;
}
