//! Code generation for the Rust port of NablaEngine's forest engine.
//!
//! Generates upstream-compatible C headers (`header`), model constant/layout
//! modules (`emit_cubecl_module`, `kinematics_table`), and standalone compilable
//! per-model CubeCL solver modules (`emit_cubecl_solver_module`, `deduce_feature_flags`)
//! with unrolled tree-sparse `L^T D L` Cholesky kernels and pair-type feature gates.

mod cubecl;
mod header;
mod solver_gen;

pub use cubecl::{emit_cubecl_module, kinematics_table};
pub use header::{Tree, header, joint_header, tree_header, trees};
pub use solver_gen::{ModelFeatureFlags, deduce_feature_flags, emit_cubecl_solver_module};
