use crate::capability::UnsupportedModel;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unsupported model: {0}")]
    Unsupported(#[from] UnsupportedModel),
    #[error("invalid model: {0}")]
    Invalid(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ONNX parse error: {0}")]
    OnnxParse(String),
    #[error("ONNX tensor `{name}`: {reason}")]
    OnnxTensor { name: String, reason: String },
    #[cfg(feature = "mujoco")]
    #[error("MuJoCo error: {0}")]
    Mujoco(String),
    #[cfg(not(feature = "mujoco"))]
    #[error("the mujoco feature is disabled: {0}")]
    MujocoDisabled(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;
