use std::path::PathBuf;

/// Errors produced while validating, parsing, or resolving environment configurations and tasks.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid environment configuration `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    #[error("unknown registered task `{0}`")]
    UnknownTask(String),

    #[error("reading task configuration `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("parsing TOML task configuration: {0}")]
    TomlDecode(#[from] toml::de::Error),

    #[error("serializing TOML task configuration: {0}")]
    TomlEncode(#[from] toml::ser::Error),

    #[error("environment runtime error: {0}")]
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, Error>;
