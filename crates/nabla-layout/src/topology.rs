//! Kinematic-tree and forest layout, ported from NablaEngine's
//! `forest_engine/kinematics.py` and `source.py` width rules.
//!
//! Supports both single-tree robots and multi-tree forests (e.g., robot + free
//! objects) with arbitrary body counts up to 128 bodies.

use serde::{Deserialize, Serialize};

pub const MAX_CHILDREN: usize = 32;
pub const MAX_ANCESTORS: usize = 40;
pub const ANCESTOR_UNROLLED: usize = 16;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TopologyError {
    #[error("expected world and at least one body")]
    Shape,
    #[error("body {body} has parent {parent}; parents must precede children")]
    ParentOrder { body: usize, parent: usize },
    #[error("body {body} is not under the free root")]
    ForeignRoot { body: usize },
    #[error("body {body} has {count} children; the engine supports at most {MAX_CHILDREN}")]
    TooManyChildren { body: usize, count: usize },
    #[error("body {body} has {count} hinge ancestors; the engine supports at most {MAX_ANCESTORS}")]
    TooManyAncestors { body: usize, count: usize },
}

/// The body forest and the derived tables the kernels consume.
///
/// `parents[0]` is the world body; any body `b >= 1` with `parents[b] == 0`
/// starts an independent kinematic tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Topology {
    parents: Vec<usize>,
    depths: Vec<usize>,
    roots: Vec<usize>,
    root_of: Vec<usize>,
    children: Vec<Vec<usize>>,
    child_width: usize,
    ancestors: Vec<Vec<usize>>,
    ancestor_width: usize,
    ancestor_masks: Vec<u64>,
    ancestor_masks_wide: Vec<[u64; 2]>,
    dof_body: Vec<usize>,
}

impl Topology {
    pub fn new(parents: &[usize]) -> Result<Self, TopologyError> {
        let n = parents.len();
        if n < 2 || parents[0] != 0 {
            return Err(TopologyError::Shape);
        }

        let mut depths = vec![0usize; n];
        let mut children = vec![Vec::new(); n];
        let mut roots = Vec::new();
        let mut root_of = vec![0usize; n];

        for (body, &parent) in parents.iter().enumerate().skip(1) {
            if parent >= body {
                return Err(TopologyError::ParentOrder { body, parent });
            }
            depths[body] = depths[parent] + 1;
            if parent == 0 {
                roots.push(body);
                root_of[body] = body;
            } else {
                root_of[body] = root_of[parent];
                children[parent].push(body);
            }
        }
        if roots.is_empty() {
            return Err(TopologyError::Shape);
        }

        let mut child_width = 3;
        for (body, list) in children.iter().enumerate() {
            if list.len() > MAX_CHILDREN {
                return Err(TopologyError::TooManyChildren {
                    body,
                    count: list.len(),
                });
            }
            child_width = child_width.max(list.len());
        }

        // Ancestors exclude the world body and the body's own tree root (which
        // holds the root joint), matching `forest_engine/kinematics.py`.
        let mut ancestors = vec![Vec::new(); n];
        for body in 1..n {
            if parents[body] == 0 {
                continue;
            }
            let mut parent = parents[body];
            while parent > 0 && parents[parent] != 0 {
                ancestors[body].push(parent);
                if ancestors[body].len() > MAX_ANCESTORS {
                    return Err(TopologyError::TooManyAncestors {
                        body,
                        count: ancestors[body].len(),
                    });
                }
                parent = parents[parent];
            }
        }

        let ancestor_width = ancestors.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let ancestor_width = if ancestor_width <= 12 {
            12
        } else if ancestor_width <= ANCESTOR_UNROLLED {
            ANCESTOR_UNROLLED
        } else {
            MAX_ANCESTORS
        };

        let mut ancestor_masks = vec![0u64; n];
        let mut ancestor_masks_wide = vec![[0u64; 2]; n];
        for body in 1..n {
            let parent = parents[body];
            let mut lo = ancestor_masks_wide[parent][0];
            let mut hi = ancestor_masks_wide[parent][1];
            if body < 64 {
                lo |= 1u64 << body;
            } else if body < 128 {
                hi |= 1u64 << (body - 64);
            }
            ancestor_masks[body] = lo;
            ancestor_masks_wide[body] = [lo, hi];
        }

        // Default single-tree free+hinge dof_body mapping; Layout overrides
        // from actual model DOFs when available.
        let mut dof_body = Vec::with_capacity(6 + n.saturating_sub(2));
        for (body, &parent) in parents.iter().enumerate().skip(1) {
            if parent == 0 {
                dof_body.extend(std::iter::repeat_n(body, 6));
            } else {
                dof_body.push(body);
            }
        }

        Ok(Self {
            parents: parents.to_vec(),
            depths,
            roots,
            root_of,
            children,
            child_width,
            ancestors,
            ancestor_width,
            ancestor_masks,
            ancestor_masks_wide,
            dof_body,
        })
    }

    pub fn body_count(&self) -> usize {
        self.parents.len()
    }

    pub fn parents(&self) -> &[usize] {
        &self.parents
    }

    pub fn depths(&self) -> &[usize] {
        &self.depths
    }

    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    pub fn root_of(&self) -> &[usize] {
        &self.root_of
    }

    pub fn children(&self) -> &[Vec<usize>] {
        &self.children
    }

    pub fn child_width(&self) -> usize {
        self.child_width
    }

    pub fn ancestors(&self) -> &[Vec<usize>] {
        &self.ancestors
    }

    pub fn ancestor_width(&self) -> usize {
        self.ancestor_width
    }

    pub fn ancestor_masks(&self) -> &[u64] {
        &self.ancestor_masks
    }

    pub fn ancestor_masks_wide(&self) -> &[[u64; 2]] {
        &self.ancestor_masks_wide
    }

    pub fn dof_body(&self) -> &[usize] {
        &self.dof_body
    }

    /// Flattened `c_child`, padded to `child_width` per body.
    pub fn child_table(&self) -> Vec<usize> {
        let mut out = vec![0; self.body_count() * self.child_width];
        for (body, list) in self.children.iter().enumerate() {
            for (slot, &child) in list.iter().enumerate() {
                out[body * self.child_width + slot] = child;
            }
        }
        out
    }

    /// Flattened `c_anc`, nearest first, padded to `ancestor_width` per body.
    pub fn ancestor_table(&self) -> Vec<usize> {
        let mut out = vec![0; self.body_count() * self.ancestor_width];
        for (body, list) in self.ancestors.iter().enumerate() {
            for (slot, &ancestor) in list.iter().enumerate() {
                out[body * self.ancestor_width + slot] = ancestor;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G1_PARENTS: [usize; 31] = [
        0, 0, 1, 2, 3, 4, 5, 6, 1, 8, 9, 10, 11, 12, 1, 14, 15, 16, 17, 18, 19, 20, 21, 22, 16, 24,
        25, 26, 27, 28, 29,
    ];

    #[test]
    fn g1_layout_matches_the_reference_tree() {
        let tree = Topology::new(&G1_PARENTS).unwrap();
        assert_eq!(tree.body_count(), 31);
        assert_eq!(tree.child_width(), 3);
        assert_eq!(tree.ancestor_width(), 12);
        assert_eq!(tree.depths()[16], 4);
        assert_eq!(tree.children()[1], [2, 8, 14]);
        assert_eq!(tree.ancestors()[23], [22, 21, 20, 19, 18, 17, 16, 15, 14]);
        assert_eq!(
            tree.ancestor_masks()[23],
            (1u64 << 23)
                | (1u64 << 22)
                | (1u64 << 21)
                | (1u64 << 20)
                | (1u64 << 19)
                | (1u64 << 18)
                | (1u64 << 17)
                | (1u64 << 16)
                | (1u64 << 15)
                | (1u64 << 14)
                | (1u64 << 1)
        );
        assert_eq!(tree.dof_body()[..7], [1, 1, 1, 1, 1, 1, 2]);
    }

    #[test]
    fn supports_multi_tree_forest() {
        // Tree 1: root 1 -> child 2 -> child 3. Tree 2: free object root 4 -> child 5.
        let tree = Topology::new(&[0, 0, 1, 2, 0, 4]).unwrap();
        assert_eq!(tree.roots(), &[1, 4]);
        assert_eq!(tree.root_of(), &[0, 1, 1, 1, 4, 4]);
        assert_eq!(tree.ancestors()[3], vec![2]);
        assert!(tree.ancestors()[4].is_empty());
        assert!(tree.ancestors()[5].is_empty());
    }

    #[test]
    fn child_width_grows_with_the_tree() {
        let mut parents = vec![0, 0];
        parents.extend(std::iter::repeat_n(1, MAX_CHILDREN));
        let tree = Topology::new(&parents).unwrap();
        assert_eq!(tree.child_width(), MAX_CHILDREN);
        assert_eq!(tree.children()[1].len(), MAX_CHILDREN);
    }

    #[test]
    fn rejects_more_children_than_the_engine_supports() {
        let mut parents = vec![0, 0];
        parents.extend(std::iter::repeat_n(1, MAX_CHILDREN + 1));
        assert!(matches!(
            Topology::new(&parents),
            Err(TopologyError::TooManyChildren { .. })
        ));
    }

    #[test]
    fn rejects_parents_that_are_not_parent_first() {
        assert!(matches!(
            Topology::new(&[0, 0, 3, 1]),
            Err(TopologyError::ParentOrder { .. })
        ));
    }
}
