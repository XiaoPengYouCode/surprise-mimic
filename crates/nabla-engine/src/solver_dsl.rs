//! CubeCL kernels for the G1 split forward solver and its adjoint.
//!
//! One 32-lane group owns a world. The shared and device records use 32-bit
//! words, including a full word for each small contact index. This lets
//! neighboring lanes write separate elements without read-modify-write.
//! Solver phases reuse scratch ranges after synchronization.

#[allow(
    clippy::all,
    non_snake_case,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_variables,
    reason = "Kernel arithmetic and indexing follow the upstream G1 solver"
)]
#[path = "solver_dsl/kernels.rs"]
mod kernels;
#[path = "solver_dsl_ops.rs"]
mod ops;

pub(super) use kernels::{k_adjoint, k_post, k_pre};

include!("solver_dsl/model.rs");
