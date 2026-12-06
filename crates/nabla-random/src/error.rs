use std::fmt;

/// Errors generating device samples or reading Threefry keys.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    InvalidDimensions { rows: usize, count: usize },
    Backend(String),
    Execution(burn::backend::ExecutionError),
    TensorData(burn::tensor::DataError),
    Integer(std::num::TryFromIntError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { rows, count } => {
                write!(f, "invalid Threefry sample dimensions {rows} by {count}")
            }
            Self::Backend(message) => f.write_str(message),
            Self::Execution(e) => write!(f, "tensor execution: {e}"),
            Self::TensorData(e) => write!(f, "tensor data: {e}"),
            Self::Integer(e) => write!(f, "integer out of range: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Execution(e) => Some(e),
            Self::TensorData(e) => Some(e),
            Self::Integer(e) => Some(e),
            _ => None,
        }
    }
}

impl From<burn::backend::ExecutionError> for Error {
    fn from(source: burn::backend::ExecutionError) -> Self {
        Self::Execution(source)
    }
}

impl From<burn::tensor::DataError> for Error {
    fn from(source: burn::tensor::DataError) -> Self {
        Self::TensorData(source)
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(source: std::num::TryFromIntError) -> Self {
        Self::Integer(source)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
