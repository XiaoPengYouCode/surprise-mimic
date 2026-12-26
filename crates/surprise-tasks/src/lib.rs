//! Surprise Tasks: all concrete RL task definitions (locomotion, stairs, jump, stand-up, RMA,
//! and whole-body motion tracking), the single authoritative task registry, and task workflows.

pub mod error;
pub mod registry;
pub mod tracking;
pub mod velocity;
pub mod workflow;

pub use error::{Error, Result};
