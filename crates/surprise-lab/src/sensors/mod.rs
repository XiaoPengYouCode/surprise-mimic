//! Declarative sensor configurations and runtime [`SensorManager`].

pub mod patterns;
pub mod ray_caster;
pub mod sensor_cfg;
pub mod sensor_manager;

pub use patterns::{
    BpearlPatternCfg, CameraConvention, CompiledRayPattern, GridOrdering, GridPatternCfg,
    LidarPatternCfg, PinholeCameraPatternCfg, RayPatternCfg, compile_pattern,
    convention_to_opengl_quat,
};
pub use ray_caster::{
    RayCaster, RayCasterCamera, RayCasterCameraData, RayCasterData, build_scene_render_context,
};
pub use sensor_cfg::{
    CameraDataType, CameraOffsetCfg, ContactBodyFilter, DepthClippingBehavior, OffsetCfg,
    RayAlignment, RayCasterCameraCfg, RayCasterCfg, RayCasterTarget, SensorKind, SensorManagerCfg,
    SensorTermCfg,
};
pub use sensor_manager::{ContactReading, ImuReading, SensorManager, SensorReadings, SensorState};
