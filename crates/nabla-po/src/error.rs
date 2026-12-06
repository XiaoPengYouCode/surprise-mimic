use std::fmt;

/// An invalid learner input, gradient, initialization, or checkpoint.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Invalid(String),
    MissingGradient(String),
    TensorData(String),
    Initialization {
        input: usize,
        output: usize,
        source: nabla_random::Error,
    },
    Format(burn::store::burn_pack::Error),
    Archive(zip::result::ZipError),
    Metadata(serde_json::Error),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::MissingGradient(name) => write!(f, "no gradient retained for {name}"),
            Self::TensorData(e) => write!(f, "could not read tensor data: {e}"),
            Self::Initialization {
                input,
                output,
                source,
            } => write!(f, "initializing {input}x{output} weights: {source}"),
            Self::Format(e) => write!(f, "checkpoint format error: {e}"),
            Self::Archive(e) => write!(f, "policy archive error: {e}"),
            Self::Metadata(e) => write!(f, "policy metadata error: {e}"),
            Self::Io(e) => write!(f, "checkpoint I/O error: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Initialization { source, .. } => Some(source),
            Self::Format(e) => Some(e),
            Self::Archive(e) => Some(e),
            Self::Metadata(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<burn::store::burn_pack::Error> for Error {
    fn from(source: burn::store::burn_pack::Error) -> Self {
        Self::Format(source)
    }
}

impl From<zip::result::ZipError> for Error {
    fn from(source: zip::result::ZipError) -> Self {
        Self::Archive(source)
    }
}

impl From<serde_json::Error> for Error {
    fn from(source: serde_json::Error) -> Self {
        Self::Metadata(source)
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io(source)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
