//! NablaPO tracking policy, learner, and checkpoint formats.

mod checkpoint;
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
pub use learner::{Learner, Update, WindowBatch};
pub use network::ACTOR_HIDDEN;
pub use window::{clip_cotangents, td_lambda};

pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 686;
pub const CRITIC_DIM: usize = 825;
pub const JOINTS: usize = 29;
pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;

/// An invalid learner input, gradient, or checkpoint.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("no gradient retained for {0}")]
    MissingGradient(String),
    #[error("checkpoint format error: {0}")]
    Format(#[from] safetensors::SafeTensorError),
    #[error("policy archive error: {0}")]
    Archive(#[from] zip::result::ZipError),
    #[error("policy metadata error: {0}")]
    Metadata(#[from] serde_json::Error),
    #[error("checkpoint I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("could not read tensor data: {0}")]
    TensorData(String),
}

pub type Result<T> = std::result::Result<T, Error>;
