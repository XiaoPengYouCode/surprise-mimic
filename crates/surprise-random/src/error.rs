/// Errors generating device samples or reading Threefry keys.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid Threefry sample dimensions {rows} by {count}")]
    InvalidDimensions { rows: usize, count: usize },

    #[error("{0}")]
    Backend(String),

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

    #[error("integer out of range: {0}")]
    Integer(#[from] std::num::TryFromIntError),
}

pub type Result<T> = std::result::Result<T, Error>;
