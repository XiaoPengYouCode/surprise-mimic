//! Task-agnostic physical and domain-randomization state (`EnvState`) shared by
//! all managers, MDP terms, and [`crate::envs::env_view::EnvView`].

use burn::tensor::{Int, Tensor};

/// Core batched physical and domain-randomization state for `N` parallel environments.
///
/// Kept strictly task-agnostic: task-specific signals (velocity targets, jump phases,
/// motion-capture reference frames, etc.) live inside [`crate::managers::command_manager::CommandManager`].
#[derive(Clone)]
pub struct EnvState {
    /// Generalized positions `[N, nq]`.
    pub qpos: Tensor<2>,
    /// Generalized velocities `[N, nv]`.
    pub qvel: Tensor<2>,
    /// Physics solver warm-start impulses `[N, nv]`.
    pub warm: Tensor<2>,
    /// Raw previous policy action `[N, action_dim]`.
    pub previous: Tensor<2>,
    /// Raw policy action from two steps ago `[N, action_dim]`.
    pub prev_previous: Tensor<2>,
    /// Per-world ground friction coefficient `[N]`.
    pub friction: Tensor<1>,
    /// Per-world torso center-of-mass offset `[N, 3]`.
    pub com: Tensor<2>,
    /// Per-world joint encoder bias `[N, joints]`.
    pub bias: Tensor<2>,
    /// Active terrain tile index per world (`len == N`).
    pub terrain_tiles: Vec<usize>,
    /// Episode age in control steps per world (`[N]` device-resident integer counter).
    pub steps: Tensor<1, Int>,
}

impl EnvState {
    /// Number of parallel environments represented by this state.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.qpos.dims()[0]
    }

    /// Reads per-world episode step counters back to host memory (tests and diagnostics only).
    pub fn steps_vec(&self) -> crate::Result<Vec<u32>> {
        let raw = self
            .steps
            .clone()
            .try_into_data()?
            .try_into_vec_as::<i64>()?;
        raw.into_iter()
            .map(|s| u32::try_from(s).map_err(crate::Error::from))
            .collect()
    }

    /// Returns a copy with all tensors detached from any active Burn autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            qpos: self.qpos.clone().inner(),
            qvel: self.qvel.clone().inner(),
            warm: self.warm.clone().inner(),
            previous: self.previous.clone().inner(),
            prev_previous: self.prev_previous.clone().inner(),
            friction: self.friction.clone().inner(),
            com: self.com.clone().inner(),
            bias: self.bias.clone().inner(),
            terrain_tiles: self.terrain_tiles.clone(),
            steps: self.steps.clone(),
        }
    }
}
