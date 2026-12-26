use std::path::{Path, PathBuf};

/// Errors from policy optimization, rollout collection, checkpointing, or the on-policy runner.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("interrupted by {signal}")]
    Interrupted {
        signal: crate::signal::TerminationSignal,
    },

    #[error("invalid schedule field `{field}`: {reason}")]
    InvalidSchedule { field: &'static str, reason: String },

    #[error("non-finite training metric `{metric}` at update {update}")]
    NonFiniteMetric { update: usize, metric: &'static str },

    #[error("{context}: expected shape {expected}, got {actual}")]
    ShapeMismatch {
        context: &'static str,
        expected: String,
        actual: String,
    },

    #[error("expected {expected} policy architecture, got {actual}")]
    UnsupportedArch {
        expected: &'static str,
        actual: String,
    },

    #[error("checkpoint {field} mismatch: expected {expected}, got {actual}")]
    CheckpointMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },

    #[error("{0}")]
    Checkpoint(String),

    #[error("no gradient retained for {0}")]
    MissingGradient(&'static str),

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("could not read tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

    #[error("tensor read: {0}")]
    TensorRead(#[from] burn::tensor::TensorReadError),

    #[error("initializing {input}x{output} weights: {source}")]
    Initialization {
        input: usize,
        output: usize,
        #[source]
        source: surprise_kernel::random::Error,
    },

    #[error("checkpoint format error: {0}")]
    Format(#[from] burn::store::burn_pack::Error),

    #[error("{operation} {path}: {source}")]
    File {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("integer out of range: {0}")]
    Integer(#[from] std::num::TryFromIntError),

    #[error("{0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Lab(#[from] surprise_lab::Error),

    #[error("{0}")]
    Random(#[from] surprise_kernel::random::Error),

    #[error("Tracker error: {0}")]
    Tracker(#[from] surprise_board_sdk::Error),

    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn file(
        operation: &'static str,
        path: &Path,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::File {
            operation,
            path: path.into(),
            source: Box::new(source),
        }
    }
}
