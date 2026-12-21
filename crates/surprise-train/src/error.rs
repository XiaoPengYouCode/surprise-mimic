use std::path::{Path, PathBuf};

/// Errors preparing assets, training a policy, or restoring a run.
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
    #[error(
        "task `{task_id}` uses MotionTracking dual-stream architecture and does not support --recurrent-hidden / --obs-norm / --actor-hidden / --critic-hidden overrides"
    )]
    UnsupportedRunnerOverride { task_id: String },
    #[error("{0}")]
    Checkpoint(String),
    #[error("{operation} {path}: {source}")]
    File {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("{0}")]
    Invalid(String),
    #[error("tensor read: {0}")]
    TensorRead(#[from] burn::tensor::TensorReadError),
    #[error("invalid evaluation row: {0}")]
    RowShape(#[from] std::array::TryFromSliceError),
    #[error("integer out of range: {0}")]
    Integer(#[from] std::num::TryFromIntError),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Burnpack(#[from] burn::store::burn_pack::Error),
    #[error("{0}")]
    Engine(#[from] surprise_engine::Error),
    #[error("{0}")]
    Lab(#[from] surprise_lab::Error),
    #[error("{0}")]
    Model(#[from] surprise_model::Error),
    #[error("{0}")]
    Layout(#[from] surprise_layout::LayoutError),
    #[error("{0}")]
    Random(#[from] surprise_random::Error),
    #[error("{0}")]
    Tracking(#[from] surprise_mimic::Error),
    #[error("{0}")]
    Learner(#[from] surprise_po::Error),
    #[cfg(feature = "swanlab")]
    #[error("SwanLab error: {0}")]
    SwanLab(#[from] swanlab_sdk::Error),
}

impl From<burn::backend::ExecutionError> for Error {
    fn from(source: burn::backend::ExecutionError) -> Self {
        Self::TensorRead(source.into())
    }
}

impl From<burn::tensor::DataError> for Error {
    fn from(source: burn::tensor::DataError) -> Self {
        Self::TensorRead(source.into())
    }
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
