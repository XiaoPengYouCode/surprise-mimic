/// Errors produced while validating or executing environment configurations and tasks.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid environment configuration `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    #[error("unknown registered task `{0}`")]
    UnknownTask(String),

    #[error("environment runtime error: {0}")]
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, Error>;
