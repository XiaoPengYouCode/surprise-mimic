//! CPU reference simulation used to validate the generated CubeCL kernels.

mod kinematics;

pub use kinematics::{Kinematics, forward};
