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

pub use learner::{ActorPolicy, Learner, Update, WindowBatch};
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

/// Policy input/output dimensions derived from the active tracking task and robot.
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
