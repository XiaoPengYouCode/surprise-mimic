//! Canonical engine model used by the Rust port of NablaEngine's model/export layer.
//!
//! Stage A of the native port: this crate owns the model representation and the
//! MuJoCo import. It intentionally does not depend on Burn, CubeCL or any robot name.

mod capability;
mod error;
mod export;
mod model;

pub use capability::{Finding, Report, Scope, Status, UnsupportedModel, check};
pub use error::{Error, Result};
pub use export::{ExportMeta, ExportOptions, export_mjcf};
pub use model::{
    Actuator, Body, ContactPair, Dof, EngineModel, Geom, GeomType, Joint, JointType, Options,
};
