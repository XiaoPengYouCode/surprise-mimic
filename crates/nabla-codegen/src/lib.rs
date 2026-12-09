//! Code generation for the Rust port of NablaEngine's forest engine.
//!
//! Stage C starts with the model header and compile-time maps. The generated
//! text is diffed against upstream before the CubeCL solver is emitted.

mod header;

pub use header::{Tree, header, joint_header, tree_header, trees};
