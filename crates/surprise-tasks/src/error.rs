use std::path::{Path, PathBuf};

/// Errors preparing tasks, loading motions, running workflows, or resolving task configs.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("interrupted by {signal}")]
    Interrupted {
        signal: surprise_rl::signal::TerminationSignal,
    },

    #[error("unknown registered task `{0}`")]
    UnknownTask(String),

    #[error("invalid schedule field `{field}`: {reason}")]
    InvalidSchedule { field: &'static str, reason: String },

    #[error(
        "task `{task_id}` uses MotionTracking dual-stream architecture and does not support --recurrent-hidden / --obs-norm / --actor-hidden / --critic-hidden overrides"
    )]
    UnsupportedRunnerOverride { task_id: String },

    #[error("{context}: expected shape {expected}, got {actual}")]
    ShapeMismatch {
        context: &'static str,
        expected: String,
        actual: String,
    },

    #[error("{}: {source}", path.display())]
    MotionFile {
        path: PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("{operation} {path}: {source}")]
    File {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    #[error("{0}")]
    Checkpoint(String),

    #[error("{0}")]
    Invalid(String),

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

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
    Layout(#[from] surprise_engine::layout::LayoutError),

    #[error("{0}")]
    Random(#[from] surprise_kernel::random::Error),

    #[error("{0}")]
    Rl(surprise_rl::Error),
}

impl From<surprise_rl::Error> for Error {
    fn from(err: surprise_rl::Error) -> Self {
        match err {
            surprise_rl::Error::Interrupted { signal } => Self::Interrupted { signal },
            other => Self::Rl(other),
        }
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
