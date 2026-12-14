//! NablaPO tracking policy, learner, and checkpoint formats.

mod error;
pub use error::{Error, Result};

mod checkpoint;
pub use checkpoint::Checkpoint;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod cube_activation;
mod learner;
mod network;
mod optim;
pub use nabla_random as random;
mod window;

pub use learner::{ActorPolicy, FeedForwardBatch, Learner, Update, WindowBatch};
pub use network::ACTOR_HIDDEN;
pub use optim::LrScheduleCfg;
pub use window::{
    ActionGroup, ActionKind, ActionLayout, DEFAULT_POSITION_DELTA, DEFAULT_VELOCITY_DELTA_FRACTION,
    clip_cotangents, clip_cotangents_grouped, td_lambda,
};

pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 686;
pub const CRITIC_DIM: usize = 825;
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
    /// General single-stream feed-forward MLP (`obs_dim -> [512, 256, 128] -> actions`) for non-Mimic tasks.
    FeedForward,
}

/// Policy input/output dimensions derived from the active task and robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicySpec {
    pub history_dim: usize,
    pub goal_dim: usize,
    pub critic_dim: usize,
    pub joints: usize,
}

impl PolicySpec {
    /// Default Unitree G1 29-DoF tracking dimensions.
    pub const fn g1() -> Self {
        Self {
            history_dim: HISTORY_DIM,
            goal_dim: GOAL_DIM,
            critic_dim: CRITIC_DIM,
            joints: JOINTS,
        }
    }

    /// Standard tracking policy dimensions for a robot with `joints` actuated joints.
    pub const fn for_joints(joints: usize) -> Self {
        Self {
            history_dim: 10 * (3 * joints + 6),
            goal_dim: 10 * (2 * joints + 10) + 6,
            critic_dim: 24 * joints + 129,
            joints,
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
        }
    }

    /// Returns the policy topology implied by this specification.
    #[must_use]
    pub const fn arch(self) -> PolicyArch {
        if self.goal_dim == 0 {
            PolicyArch::FeedForward
        } else {
            PolicyArch::MimicDualStream
        }
    }

    /// Width of the static 10-frame reference portion of the actor goal.
    pub const fn static_goal_dim(self) -> usize {
        self.goal_dim.saturating_sub(network::TAIL)
    }

    /// Per-frame reference feature width.
    pub const fn ref_channels(self) -> usize {
        self.static_goal_dim() / 10
    }

    /// Per-frame proprioception history width.
    pub const fn hist_channels(self) -> usize {
        self.history_dim / 10
    }

    pub(crate) fn validate(self) -> Result<()> {
        match self.arch() {
            PolicyArch::FeedForward => {
                if self.joints == 0 || self.history_dim == 0 || self.critic_dim == 0 {
                    return Err(Error::Invalid(format!(
                        "invalid feed-forward policy spec: obs_dim={}, critic_dim={}, actions={}",
                        self.history_dim, self.critic_dim, self.joints
                    )));
                }
            }
            PolicyArch::MimicDualStream => {
                if self.joints == 0
                    || self.history_dim == 0
                    || self.critic_dim == 0
                    || self.goal_dim <= network::TAIL
                    || !self.history_dim.is_multiple_of(10)
                    || !self.static_goal_dim().is_multiple_of(10)
                {
                    return Err(Error::Invalid(format!(
                        "invalid policy spec: history_dim={}, goal_dim={}, critic_dim={}, joints={}",
                        self.history_dim, self.goal_dim, self.critic_dim, self.joints
                    )));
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
