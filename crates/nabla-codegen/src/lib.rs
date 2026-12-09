//! Code generation for the Rust port of NablaEngine's forest engine.
//!
//! Generates both upstream-compatible C headers (`header`) for diffing and
//! auditable Rust/CubeCL model modules (`emit_cubecl_module`, `kinematics_table`).

mod cubecl;
mod header;

pub use cubecl::{emit_cubecl_module, kinematics_table};
pub use header::{Tree, header, joint_header, tree_header, trees};
