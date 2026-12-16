/// Errors configuring or running the SurpriseEngine Forest solver.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("SurpriseEngine Metal simulation requires an Apple Metal device")]
    Unsupported,

    #[error("{context}: expected shape {expected}, got {actual}")]
    ShapeMismatch {
        context: &'static str,
        expected: String,
        actual: String,
    },

    #[error("CubeCL: {0}")]
    Kernel(String),

    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;
