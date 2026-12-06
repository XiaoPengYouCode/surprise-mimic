//! NablaPO tracking policy, learner, and checkpoint formats.

mod error;
pub use error::{Error, Result};

mod checkpoint;
pub use checkpoint::Checkpoint;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
mod cube_activation;
mod export;
mod learner;
mod network;
mod npz;
mod optim;
pub use nabla_random as random;
mod window;

pub use export::export_tracking_policy;
pub use learner::{ActorPolicy, Learner, Update, WindowBatch};
pub use network::ACTOR_HIDDEN;
pub use window::{clip_cotangents, td_lambda};

pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 686;
pub const CRITIC_DIM: usize = 825;
pub const JOINTS: usize = 29;
pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;
