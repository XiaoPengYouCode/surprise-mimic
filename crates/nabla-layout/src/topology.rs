//! Kinematic-tree layout, ported from NablaEngine's `forest_engine/kinematics.py`
//! and `source.py` width rules.
//!
//! The layout is deliberately independent of G1: child and ancestor widths are
//! derived from the tree, up to the forest engine's limits.

use serde::{Deserialize, Serialize};

pub const MAX_CHILDREN: usize = 8;
pub const MAX_ANCESTORS: usize = 40;
pub const ANCESTOR_UNROLLED: usize = 16;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TopologyError {
    #[error("expected world, free root and at least one hinge body")]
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

/// The body tree and the derived tables the kernels consume.
///
/// `parents[0]` is the world body and `parents[1]` the free-root body. Hinge
/// bodies start at index 2, matching MuJoCo's compiled order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Topology {
    parents: Vec<usize>,
    depths: Vec<usize>,
    children: Vec<Vec<usize>>,
    child_width: usize,
    ancestors: Vec<Vec<usize>>,
    ancestor_width: usize,
    ancestor_masks: Vec<u64>,
    dof_body: Vec<usize>,
}

impl Topology {
    pub fn new(parents: &[usize]) -> Result<Self, TopologyError> {
        let n = parents.len();
        if n < 3 || parents[..2] != [0, 0] {
            return Err(TopologyError::Shape);
        }

        let mut depths = vec![0usize; n];
        let mut children = vec![Vec::new(); n];
        for (body, &parent) in parents.iter().enumerate().skip(1) {
            if parent >= body {
                return Err(TopologyError::ParentOrder { body, parent });
            }
            if body > 1 && parent == 0 {
                return Err(TopologyError::ForeignRoot { body });
            }
            depths[body] = depths[parent] + 1;
            if parent > 0 {
                children[parent].push(body);
            }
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

        let mut ancestors = vec![Vec::new(); n];
        for body in 2..n {
            let mut parent = parents[body];
            while parent >= 2 {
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
        for body in 1..n {
            let parent = parents[body];
            ancestor_masks[body] = ancestor_masks[parent] | (1u64 << body);
        }

        let mut dof_body = Vec::with_capacity(6 + n.saturating_sub(2));
        dof_body.extend(std::iter::repeat_n(1usize, 6));
        dof_body.extend(2..n);

        Ok(Self {
            parents: parents.to_vec(),
            depths,
            children,
            child_width,
            ancestors,
            ancestor_width,
            ancestor_masks,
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
