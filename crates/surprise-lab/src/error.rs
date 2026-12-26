/// Errors produced while validating or executing environment configurations, managers, and tasks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid environment configuration `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    #[error("unknown registered task `{0}`")]
    UnknownTask(String),

    #[error("duplicate {kind} `{name}`")]
    DuplicateName { kind: &'static str, name: String },

    #[error("unknown {kind} `{name}`")]
    UnknownSensor { kind: &'static str, name: String },

    #[error("{consumer} requires sensor reading `{sensor}`")]
    MissingSensorReading {
        sensor: String,
        consumer: &'static str,
    },

    #[error("{context} shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        context: &'static str,
        expected: String,
        actual: String,
    },

    #[error("{context} index {index} out of range (len {len})")]
    IndexOutOfRange {
        context: &'static str,
        index: usize,
        len: usize,
    },

    #[error("incompatible actuator mode for term `{term}` on joint `{joint}`: {reason}")]
    IncompatibleActuatorMode {
        term: String,
        joint: String,
        reason: &'static str,
    },

    #[error("unsupported event mode `{mode}` for event `{name}` ({term})")]
    UnsupportedEventMode {
        name: String,
        mode: &'static str,
        term: &'static str,
    },

    #[error("unsupported {family} term `{term}`")]
    UnsupportedTaskTerm { term: String, family: &'static str },

    #[error("backend error: {0}")]
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),

    #[error("differentiable BPTT does not support {feature}: {reason}")]
    UnsupportedDiffFeature {
        feature: &'static str,
        reason: &'static str,
    },

    #[error("{0}")]
    Invalid(String),

    #[error("tensor execution: {0}")]
    Execution(#[from] burn::backend::ExecutionError),

    #[error("tensor data: {0}")]
    TensorData(#[from] burn::tensor::DataError),

    #[error("integer out of range: {0}")]
    Integer(#[from] std::num::TryFromIntError),

    #[error(transparent)]
    Random(#[from] surprise_kernel::random::Error),

    #[error("robot geometry: {0}")]
    Geometry(#[from] serde_json::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Engine(#[from] surprise_engine::Error),

    #[error(transparent)]
    Model(#[from] surprise_model::Error),

    #[error(transparent)]
    Layout(#[from] surprise_engine::layout::LayoutError),
}

pub type Result<T> = std::result::Result<T, Error>;
