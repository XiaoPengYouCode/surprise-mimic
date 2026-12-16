//! Code generation for SurpriseEngine's forest engine (ported from `sailab-ai/NablaEngine`).
//!
//! Generates model constant/layout modules (`emit_cubecl_module`,
//! `kinematics_table`) and standalone compilable per-model CubeCL solver
//! modules (`emit_cubecl_solver_module`, `deduce_feature_flags`) with unrolled
//! tree-sparse `L^T D L` Cholesky kernels and pair-type feature gates.

mod cubecl;
mod solver_gen;

pub use cubecl::{emit_cubecl_module, kinematics_table};
pub use solver_gen::{ModelFeatureFlags, deduce_feature_flags, emit_cubecl_solver_module};
