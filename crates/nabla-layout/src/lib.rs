//! Robot layout: the model-derived tables the engine kernels consume.
//!
//! Stage B of the native port. The layout is independent of robot names and
//! derives its dimensions from the model tree.

mod cholesky;
mod layout;
mod topology;

pub use cholesky::{CholeskyError, Schedule};
pub use layout::{Layout, LayoutError};
pub use topology::{MAX_ANCESTORS, MAX_CHILDREN, Topology, TopologyError};
