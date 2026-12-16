//! Task-agnostic physical and domain-randomization state (`EnvState`) shared by
//! all managers, MDP terms, and [`crate::envs::env_view::EnvView`].

use burn::tensor::Tensor;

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
    /// Per-world ground friction coefficient `[N]`.
    pub friction: Tensor<1>,
    /// Per-world torso center-of-mass offset `[N, 3]`.
    pub com: Tensor<2>,
    /// Per-world joint encoder bias `[N, joints]`.
    pub bias: Tensor<2>,
    /// Active terrain tile index per world (`len == N`).
    pub terrain_tiles: Vec<usize>,
    /// Episode age in control steps per world (`len == N`).
    pub steps: Vec<u32>,
}

impl EnvState {
    /// Number of parallel environments represented by this state.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.steps.len()
    }

    /// Returns a copy with all tensors detached from any active Burn autodiff graph.
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            qpos: self.qpos.clone().inner(),
            qvel: self.qvel.clone().inner(),
            warm: self.warm.clone().inner(),
            previous: self.previous.clone().inner(),
            friction: self.friction.clone().inner(),
            com: self.com.clone().inner(),
            bias: self.bias.clone().inner(),
            terrain_tiles: self.terrain_tiles.clone(),
            steps: self.steps.clone(),
        }
    }
}
