use std::fmt;

/// Errors configuring or running the G1 solver.
#[derive(Debug)]
pub enum Error {
    Unsupported,
    Invalid(String),
    Kernel(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("G1 simulation requires an Apple Metal device"),
            Self::Invalid(message) => f.write_str(message),
            Self::Kernel(e) => write!(f, "CubeCL: {e}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
