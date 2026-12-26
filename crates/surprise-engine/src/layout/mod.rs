//! Robot layout and static feature flags for SurpriseEngine.
//!
//! Derives kinematic-tree topology, tree-sparse Cholesky CSR patterns,
//! contact pair tables, constant buffer layouts, deterministic hashes, and
//! compile-time solver feature gates from an [`surprise_model::EngineModel`].

mod features;
#[allow(clippy::module_inception)]
mod layout;
mod sparse;
mod topology;

pub use features::{ModelFeatureFlags, deduce_feature_flags};
pub use layout::{BufferLayout, ContactPairLayout, Layout, LayoutError, model_hash};
pub use sparse::SparsePattern;
pub use topology::{MAX_ANCESTORS, MAX_CHILDREN, Topology, TopologyError};
