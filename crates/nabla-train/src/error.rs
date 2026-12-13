use std::fmt;

/// Errors preparing assets, training a policy, or restoring a run.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Invalid(String),
    Checkpoint(String),
    File {
        operation: &'static str,
        path: std::path::PathBuf,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    StartDownload(std::io::Error),
    TensorRead(burn::tensor::TensorReadError),
    RowShape(std::array::TryFromSliceError),
    Integer(std::num::TryFromIntError),
    Io(std::io::Error),
    Json(serde_json::Error),
    Burnpack(burn::store::burn_pack::Error),
    Engine(nabla_engine::Error),
    Env(nabla_env::Error),
    Model(nabla_model::Error),
    Layout(nabla_layout::LayoutError),
    Random(nabla_random::Error),
    Tracking(nabla_mimic::Error),
    Learner(nabla_po::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Checkpoint(message) => f.write_str(message),
            Self::File {
                operation,
                path,
                source,
            } => write!(f, "{operation} {}: {source}", path.display()),
            Self::StartDownload(source) => write!(f, "starting curl: {source}"),
            Self::TensorRead(e) => write!(f, "tensor read: {e}"),
            Self::RowShape(e) => write!(f, "invalid evaluation row: {e}"),
            Self::Integer(e) => write!(f, "integer out of range: {e}"),
            Self::Io(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
            Self::Burnpack(e) => e.fmt(f),
            Self::Engine(e) => e.fmt(f),
            Self::Env(e) => e.fmt(f),
            Self::Model(e) => e.fmt(f),
            Self::Layout(e) => e.fmt(f),
            Self::Random(e) => e.fmt(f),
            Self::Tracking(e) => e.fmt(f),
            Self::Learner(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::File { source, .. } => Some(source.as_ref()),
            Self::StartDownload(source) => Some(source),
            Self::TensorRead(e) => Some(e),
            Self::RowShape(e) => Some(e),
            Self::Integer(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            Self::Burnpack(e) => Some(e),
            Self::Engine(e) => Some(e),
            Self::Env(e) => Some(e),
            Self::Model(e) => Some(e),
            Self::Layout(e) => Some(e),
            Self::Random(e) => Some(e),
            Self::Tracking(e) => Some(e),
            Self::Learner(e) => Some(e),
            _ => None,
        }
    }
}

impl From<burn::tensor::TensorReadError> for Error {
    fn from(source: burn::tensor::TensorReadError) -> Self {
        Self::TensorRead(source)
    }
}

impl From<std::array::TryFromSliceError> for Error {
    fn from(source: std::array::TryFromSliceError) -> Self {
        Self::RowShape(source)
    }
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

impl From<std::num::TryFromIntError> for Error {
    fn from(source: std::num::TryFromIntError) -> Self {
        Self::Integer(source)
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io(source)
    }
}

impl From<serde_json::Error> for Error {
    fn from(source: serde_json::Error) -> Self {
        Self::Json(source)
    }
}

impl From<nabla_engine::Error> for Error {
    fn from(source: nabla_engine::Error) -> Self {
        Self::Engine(source)
    }
}

impl From<nabla_env::Error> for Error {
    fn from(source: nabla_env::Error) -> Self {
        Self::Env(source)
    }
}

impl From<nabla_model::Error> for Error {
    fn from(source: nabla_model::Error) -> Self {
        Self::Model(source)
    }
}

impl From<nabla_layout::LayoutError> for Error {
    fn from(source: nabla_layout::LayoutError) -> Self {
        Self::Layout(source)
    }
}

impl From<nabla_random::Error> for Error {
    fn from(source: nabla_random::Error) -> Self {
        Self::Random(source)
    }
}

impl From<nabla_mimic::Error> for Error {
    fn from(source: nabla_mimic::Error) -> Self {
        Self::Tracking(source)
    }
}

impl From<nabla_po::Error> for Error {
    fn from(source: nabla_po::Error) -> Self {
        Self::Learner(source)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn file(
        operation: &'static str,
        path: &std::path::Path,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::File {
            operation,
            path: path.into(),
            source: Box::new(source),
        }
    }
}

impl From<burn::store::burn_pack::Error> for Error {
    fn from(source: burn::store::burn_pack::Error) -> Self {
        Self::Burnpack(source)
    }
}
