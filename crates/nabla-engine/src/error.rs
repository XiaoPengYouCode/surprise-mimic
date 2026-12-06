use std::fmt;

/// Errors configuring or running the G1 solver.
#[derive(Debug)]
pub enum Error {
    Unsupported,
    Invalid(String),
    Kernel(String),
    #[cfg(feature = "warp-oracle")]
    Python(pyo3::PyErr),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("G1 simulation requires an Apple Metal device"),
            Self::Invalid(message) => f.write_str(message),
            Self::Kernel(e) => write!(f, "CubeCL: {e}"),
            #[cfg(feature = "warp-oracle")]
            Self::Python(e) => write!(f, "MuJoCo Warp CPU: {e}"),
        }
    }
}

impl std::error::Error for Error {
    #[cfg(feature = "warp-oracle")]
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Python(e) => Some(e),
            _ => None,
        }
    }
}

#[cfg(feature = "warp-oracle")]
impl From<pyo3::PyErr> for Error {
    fn from(source: pyo3::PyErr) -> Self {
        Self::Python(source)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
