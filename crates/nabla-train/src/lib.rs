//! Data preparation and motion sampling for G1 training.

mod error;
pub use error::{Error, Result};
pub mod assets;
pub mod checkpoint;
mod probe_random;
pub mod sampler;
