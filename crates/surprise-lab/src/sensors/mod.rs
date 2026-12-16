//! Declarative sensor configurations and runtime [`SensorManager`].

pub mod sensor_cfg;
pub mod sensor_manager;

pub use sensor_cfg::{ContactBodyFilter, SensorKind, SensorManagerCfg, SensorTermCfg};
pub use sensor_manager::{ContactReading, ImuReading, SensorManager, SensorReadings, SensorState};
