//! Robot layout: the model-derived tables the engine kernels consume.
//!
//! Stage B of the native port. The layout is independent of robot names and
//! derives its dimensions, sparsity patterns, contact tables, and deterministic
//! hashes from the model tree.

mod cholesky;
mod layout;
mod sparse;
mod topology;

pub use cholesky::{CholeskyError, Schedule};
pub use layout::{BufferLayout, ContactPairLayout, Layout, LayoutError, model_hash};
pub use sparse::SparsePattern;
pub use topology::{MAX_ANCESTORS, MAX_CHILDREN, Topology, TopologyError};
