/// An invalid learner input, gradient, initialization, or checkpoint.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{context}: expected shape {expected}, got {actual}")]
    ShapeMismatch {
        context: &'static str,
        expected: String,
        actual: String,
    },

    #[error("expected {expected} policy architecture, got {actual}")]
    UnsupportedArch {
        expected: &'static str,
        actual: String,
    },

    #[error("checkpoint {field} mismatch: expected {expected}, got {actual}")]
    CheckpointMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },

    #[error("no gradient retained for {0}")]
    MissingGradient(&'static str),

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("could not read tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

    #[error("initializing {input}x{output} weights: {source}")]
    Initialization {
        input: usize,
        output: usize,
        #[source]
        source: surprise_random::Error,
    },

    #[error("checkpoint format error: {0}")]
    Format(#[from] burn::store::burn_pack::Error),

    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;
