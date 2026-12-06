use std::fmt;

/// Errors loading motions or evaluating the G1 tracking task.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Invalid(String),
    MotionFile {
        path: std::path::PathBuf,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    CsvNumber {
        row: usize,
        source: std::num::ParseFloatError,
    },
    Execution(burn::backend::ExecutionError),
    TensorData(burn::tensor::DataError),
    Integer(std::num::TryFromIntError),
    Random(nabla_random::Error),
    #[cfg(feature = "metal")]
    Engine(nabla_engine::Error),
    Geometry(serde_json::Error),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::MotionFile { path, source } => write!(f, "{}: {source}", path.display()),
            Self::CsvNumber { row, source } => write!(f, "CSV row {row}: {source}"),
            Self::Execution(e) => write!(f, "tensor execution: {e}"),
            Self::TensorData(e) => write!(f, "tensor data: {e}"),
            Self::Integer(e) => write!(f, "integer out of range: {e}"),
            Self::Random(e) => e.fmt(f),
            #[cfg(feature = "metal")]
            Self::Engine(e) => e.fmt(f),
            Self::Geometry(e) => write!(f, "G1 geometry: {e}"),
            Self::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MotionFile { source, .. } => Some(source.as_ref()),
            Self::CsvNumber { source, .. } => Some(source),
            Self::Execution(e) => Some(e),
            Self::TensorData(e) => Some(e),
            Self::Integer(e) => Some(e),
            Self::Random(e) => Some(e),
            #[cfg(feature = "metal")]
            Self::Engine(e) => Some(e),
            Self::Geometry(e) => Some(e),
            Self::Io(e) => Some(e),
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

impl From<nabla_random::Error> for Error {
    fn from(source: nabla_random::Error) -> Self {
        Self::Random(source)
    }
}

#[cfg(feature = "metal")]
impl From<nabla_engine::Error> for Error {
    fn from(source: nabla_engine::Error) -> Self {
        Self::Engine(source)
    }
}

impl From<serde_json::Error> for Error {
    fn from(source: serde_json::Error) -> Self {
        Self::Geometry(source)
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io(source)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
