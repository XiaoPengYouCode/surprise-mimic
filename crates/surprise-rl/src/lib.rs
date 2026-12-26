//! Surprise RL: differentiable BPTT policy optimization (based on upstream `sailab-ai/NablaPO`),
//! on-policy runner, rollout collector, and experiment tracking.

pub mod collector;
pub mod config;
mod error;
pub mod io;
pub mod runner;
pub mod signal;
pub mod tracker;

pub use error::{Error, Result};

mod checkpoint;
pub use checkpoint::Checkpoint;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod cube_activation;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod cube_clip;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod cube_ops;
mod learner;
mod network;
mod optim;
pub use surprise_random as random;
mod window;

pub use learner::{
    CompactActorStep, FeedForwardBatch, Learner, RecurrentActorStep, RecurrentBatch, Update,
    WindowBatch,
};
pub use network::{ACTOR_HIDDEN, DEFAULT_CRITIC_HIDDEN, DEFAULT_FF_ACTOR_HIDDEN};
pub use optim::LrScheduleCfg;
pub use window::{
    ActionGroup, ActionKind, ActionLayout, DEFAULT_POSITION_DELTA, DEFAULT_VELOCITY_DELTA_FRACTION,
    clip_cotangents, clip_cotangents_grouped, td_lambda,
};

pub const GOAL_FRAMES: usize = 4;
pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 278;
pub const CRITIC_DIM: usize = 417;
pub const JOINTS: usize = 29;
pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;

/// Policy network topology selected by [`PolicySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolicyArch {
    /// Two-stream Mimic encoder (`10` ref frames -> latent) + decoder (`latent + 10 hist frames + 6 ori`).
    MimicDualStream,
    /// General single-stream feed-forward MLP (`obs_dim -> actor_hidden -> actions`) for non-Mimic tasks.
    FeedForward,
    /// Single-layer GRU cell (`obs_dim -> hidden_dim`) followed by an MLP head (`hidden_dim -> actor_hidden -> actions`).
    Recurrent,
}

/// Policy input/output dimensions and architecture options derived from the active task and robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicySpec {
    pub history_dim: usize,
    pub goal_dim: usize,
    pub critic_dim: usize,
    pub joints: usize,
    /// Configurable hidden widths for `FeedForward` / `Recurrent` actor MLPs (`0` entries are skipped).
    pub actor_hidden: [usize; 3],
    /// Configurable hidden widths for the critic MLP (`0` entries are skipped).
    pub critic_hidden: [usize; 3],
    /// GRU hidden state dimension (`0` disables recurrence; `> 0` selects [`PolicyArch::Recurrent`]).
    pub recurrent_hidden: usize,
    /// When `true`, enables EMA [`EmpiricalNormalization`] on actor observations (saved in checkpoints).
    pub obs_norm: bool,
    /// Depth image dimensions `[height, width]` appended after proprioception (`[0, 0]` disables CNN).
    pub depth_shape: [usize; 2],
    /// Output latent width of the 2D CNN depth encoder (`0` disables CNN).
    pub depth_latent_dim: usize,
}

impl PolicySpec {
    /// Default Unitree G1 29-DoF tracking dimensions.
    pub const fn g1() -> Self {
        Self::mimic(HISTORY_DIM, GOAL_DIM, CRITIC_DIM, JOINTS)
    }

    /// Standard tracking policy dimensions for a robot with `joints` actuated joints.
    pub const fn for_joints(joints: usize) -> Self {
        Self::mimic(
            10 * (3 * joints + 6),
            GOAL_FRAMES * (2 * joints + 10) + 6,
            12 * joints + 69,
            joints,
        )
    }

    /// Custom dual-stream Mimic policy dimensions.
    #[must_use]
    pub const fn mimic(
        history_dim: usize,
        goal_dim: usize,
        critic_dim: usize,
        joints: usize,
    ) -> Self {
        Self {
            history_dim,
            goal_dim,
            critic_dim,
            joints,
            actor_hidden: DEFAULT_FF_ACTOR_HIDDEN,
            critic_hidden: DEFAULT_CRITIC_HIDDEN,
            recurrent_hidden: 0,
            obs_norm: false,
            depth_shape: [0, 0],
            depth_latent_dim: 0,
        }
    }

    /// General single-stream feed-forward policy dimensions for non-Mimic RL tasks
    /// (e.g., velocity locomotion, balancing, wheel-legged control).
    #[must_use]
    pub const fn feed_forward(obs_dim: usize, critic_dim: usize, actions: usize) -> Self {
        Self {
            history_dim: obs_dim,
            goal_dim: 0,
            critic_dim,
            joints: actions,
            actor_hidden: DEFAULT_FF_ACTOR_HIDDEN,
            critic_hidden: DEFAULT_CRITIC_HIDDEN,
            recurrent_hidden: 0,
            obs_norm: false,
            depth_shape: [0, 0],
            depth_latent_dim: 0,
        }
    }

    /// Recurrent GRU + MLP policy dimensions for partially observable / memory-requiring RL tasks.
    #[must_use]
    pub const fn recurrent(
        obs_dim: usize,
        critic_dim: usize,
        actions: usize,
        recurrent_hidden: usize,
    ) -> Self {
        Self {
            history_dim: obs_dim,
            goal_dim: 0,
            critic_dim,
            joints: actions,
            actor_hidden: DEFAULT_FF_ACTOR_HIDDEN,
            critic_hidden: DEFAULT_CRITIC_HIDDEN,
            recurrent_hidden,
            obs_norm: false,
            depth_shape: [0, 0],
            depth_latent_dim: 0,
        }
    }

    /// Overrides the actor MLP hidden layer widths (`0` entries are omitted).
    #[must_use]
    pub const fn with_actor_hidden(mut self, actor_hidden: [usize; 3]) -> Self {
        self.actor_hidden = actor_hidden;
        self
    }

    /// Overrides the critic MLP hidden layer widths (`0` entries are omitted).
    #[must_use]
    pub const fn with_critic_hidden(mut self, critic_hidden: [usize; 3]) -> Self {
        self.critic_hidden = critic_hidden;
        self
    }

    /// Toggles EMA actor empirical observation normalization.
    #[must_use]
    pub const fn with_obs_norm(mut self, obs_norm: bool) -> Self {
        self.obs_norm = obs_norm;
        self
    }

    /// Configures a 2D CNN depth encoder over the trailing `height * width` observation slice.
    #[must_use]
    pub const fn with_depth_cnn(mut self, height: usize, width: usize, latent_dim: usize) -> Self {
        self.depth_shape = [height, width];
        self.depth_latent_dim = latent_dim;
        self
    }

    /// Returns whether the 2D CNN depth encoder is enabled.
    #[must_use]
    pub const fn has_depth_cnn(self) -> bool {
        self.depth_shape[0] > 0 && self.depth_shape[1] > 0 && self.depth_latent_dim > 0
    }

    /// Number of flattened depth pixels at the tail of the actor observation vector.
    #[must_use]
    pub const fn depth_dim(self) -> usize {
        self.depth_shape[0] * self.depth_shape[1]
    }

    /// Width of the proprioceptive prefix before any trailing depth pixels.
    #[must_use]
    pub const fn proprio_dim(self) -> usize {
        self.history_dim.saturating_sub(self.depth_dim())
    }

    /// Returns the policy topology implied by this specification.
    #[must_use]
    pub const fn arch(self) -> PolicyArch {
        if self.goal_dim > 0 {
            PolicyArch::MimicDualStream
        } else if self.recurrent_hidden > 0 {
            PolicyArch::Recurrent
        } else {
            PolicyArch::FeedForward
        }
    }

    /// Width of the static 4-knot reference portion of the actor goal.
    pub const fn static_goal_dim(self) -> usize {
        self.goal_dim.saturating_sub(network::TAIL)
    }

    /// Per-frame reference feature width.
    pub const fn ref_channels(self) -> usize {
        self.static_goal_dim() / GOAL_FRAMES
    }

    /// Per-frame proprioception history width.
    pub const fn hist_channels(self) -> usize {
        self.history_dim / 10
    }

    pub(crate) fn actor_mlp_dims(self, input_dim: usize) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(input_dim);
        for &w in &self.actor_hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(self.joints);
        dims
    }

    pub(crate) fn critic_mlp_dims(self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(5);
        dims.push(self.critic_dim);
        for &w in &self.critic_hidden {
            if w > 0 {
                dims.push(w);
            }
        }
        dims.push(1);
        dims
    }

    pub(crate) fn validate(self) -> Result<()> {
        if self.goal_dim > 0 && self.recurrent_hidden > 0 {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream (recurrent_hidden == 0) or Recurrent (goal_dim == 0)",
                actual: format!(
                    "goal_dim={} with recurrent_hidden={}",
                    self.goal_dim, self.recurrent_hidden
                ),
            });
        }
        if !self.critic_hidden.iter().any(|&w| w > 0) {
            return Err(Error::Invalid(
                "critic_hidden must contain at least one positive width".into(),
            ));
        }
        if self.depth_shape[0] > 0 || self.depth_shape[1] > 0 || self.depth_latent_dim > 0 {
            if self.arch() != PolicyArch::Recurrent {
                return Err(Error::UnsupportedArch {
                    expected: "Recurrent",
                    actual: format!("{:?} with depth_cnn", self.arch()),
                });
            }
            let depth_dim = self.depth_shape[0]
                .checked_mul(self.depth_shape[1])
                .ok_or_else(|| Error::Invalid("depth_shape dimensions overflow".into()))?;
            if self.depth_shape[0] < 4
                || self.depth_shape[1] < 4
                || self.depth_latent_dim == 0
                || depth_dim >= self.history_dim
            {
                return Err(Error::Invalid(format!(
                    "invalid depth CNN spec: depth_shape={:?}, depth_latent_dim={}, history_dim={}",
                    self.depth_shape, self.depth_latent_dim, self.history_dim
                )));
            }
        }
        match self.arch() {
            PolicyArch::FeedForward => {
                if self.joints == 0
                    || self.history_dim == 0
                    || self.critic_dim == 0
                    || !self.actor_hidden.iter().any(|&w| w > 0)
                {
                    return Err(Error::Invalid(format!(
                        "invalid feed-forward policy spec: obs_dim={}, critic_dim={}, actions={}, actor_hidden={:?}",
                        self.history_dim, self.critic_dim, self.joints, self.actor_hidden
                    )));
                }
            }
            PolicyArch::Recurrent => {
                if self.joints == 0
                    || self.history_dim == 0
                    || self.critic_dim == 0
                    || self.recurrent_hidden == 0
                    || !self.actor_hidden.iter().any(|&w| w > 0)
                {
                    return Err(Error::Invalid(format!(
                        "invalid recurrent policy spec: obs_dim={}, critic_dim={}, actions={}, recurrent_hidden={}, actor_hidden={:?}",
                        self.history_dim,
                        self.critic_dim,
                        self.joints,
                        self.recurrent_hidden,
                        self.actor_hidden
                    )));
                }
            }
            PolicyArch::MimicDualStream => {
                if self.joints == 0
                    || self.history_dim == 0
                    || self.critic_dim == 0
                    || self.goal_dim <= network::TAIL
                {
                    return Err(Error::Invalid(format!(
                        "invalid policy spec: history_dim={}, goal_dim={}, critic_dim={}, joints={}",
                        self.history_dim, self.goal_dim, self.critic_dim, self.joints
                    )));
                }
                if !self.history_dim.is_multiple_of(10) {
                    return Err(Error::ShapeMismatch {
                        context: "MimicDualStream history_dim",
                        expected: "multiple of 10".into(),
                        actual: self.history_dim.to_string(),
                    });
                }
                if !self.static_goal_dim().is_multiple_of(GOAL_FRAMES) {
                    return Err(Error::ShapeMismatch {
                        context: "MimicDualStream static_goal_dim",
                        expected: "multiple of 4".into(),
                        actual: self.static_goal_dim().to_string(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Robot and simulator identity recorded inside training checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RobotMetadata {
    pub robot_id: String,
    pub model_hash: String,
    pub layout_hash: String,
    pub substeps: usize,
}
