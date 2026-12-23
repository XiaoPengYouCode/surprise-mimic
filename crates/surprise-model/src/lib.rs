//! Canonical engine model for SurpriseEngine (ported from `sailab-ai/NablaEngine`'s model/export layer).
//!
//! Stage A of the native port: this crate owns the model representation and the
//! MuJoCo import. It intentionally does not depend on Burn, CubeCL or any robot name.

mod camera_xml;
mod capability;
mod error;
mod export;
mod model;
pub mod onnx;
pub mod profile;
pub mod robots;

pub use camera_xml::{ParsedMjcfCamera, attach_mjcf_cameras, parse_mjcf_cameras};
pub use capability::{Finding, Report, Scope, Status, UnsupportedModel, check};
pub use error::{Error, Result};
pub use export::{
    ExportMeta, ExportOptions, ensure_floor_plane, export_mjcf, export_mjcf_str,
    mix_contact_params, preprocess_mjcf_strip_visual_meshes, preprocess_urdf_for_mujoco,
};
pub use model::{
    Actuator, Body, BoxTerrainData, Camera, CameraMode, CameraProjection, ContactPair, Dof,
    EngineModel, Equality, EqualityType, Geom, GeomType, HFieldData, Joint, JointType, MeshData,
    Options, Tendon, TendonType,
};
pub use onnx::{load_onnx_f32_initializers, parse_onnx_f32_initializers, take_onnx_tensor};
pub use profile::{
    ActuatorMode, CameraProfile, ControlProfile, ExportProfile, JointControl, JointRule,
    RobotIdentity, RobotProfile, TrackingProfile,
};
pub use robots::{KNOWN_ROBOTS, RobotPreset, export_known_robot, preset};
