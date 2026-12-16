use std::path::PathBuf;

/// Errors loading motions or evaluating motion-tracking tasks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{0}")]
    Invalid(String),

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

    #[error("CSV row {row}: {source}")]
    CsvNumber {
        row: usize,
        #[source]
        source: std::num::ParseFloatError,
    },

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

    #[error("integer out of range: {0}")]
    Integer(#[from] std::num::TryFromIntError),

    #[error(transparent)]
    Random(#[from] surprise_random::Error),

    #[error(transparent)]
    Lab(#[from] surprise_lab::Error),

    #[cfg(feature = "metal")]
    #[error(transparent)]
    Engine(#[from] surprise_engine::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
