//! Tree Cholesky schedule, ported from `g1_engine/codegen/cholesky.rs`.
//!
//! This is the data half: ancestor rows, descendants, and the two elimination
//! orders. The code generator consumes these tables; the layout exposes them so
//! the Rust engine can build the same factor/solve passes.

use serde::{Deserialize, Serialize};

pub const LANES: usize = 32;
pub const MAX_DOFS: usize = 2 * LANES;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CholeskyError {
    #[error("a straight-line solve supports 1..={MAX_DOFS} DOFs")]
    Size,
    #[error("DOF parent {parent} does not precede DOF {child}")]
    ParentOrder { child: usize, parent: usize },
}

/// Elimination schedule for a DOF tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Schedule {
    ancestors: Vec<Vec<usize>>,
    descendants: Vec<Vec<usize>>,
    leaves_first: Vec<usize>,
    roots_first: Vec<usize>,
}

impl Schedule {
    /// `parents[i]` is the DOF parent of `i`, or `None` for a root.
    pub fn new(parents: &[Option<usize>]) -> Result<Self, CholeskyError> {
        let n = parents.len();
        if !(1..=MAX_DOFS).contains(&n) {
            return Err(CholeskyError::Size);
        }

        let mut ancestors = vec![Vec::new(); n];
        let mut descendants = vec![Vec::new(); n];
        let mut heights = vec![0usize; n];
        for (i, parent) in parents.iter().enumerate() {
            let Some(p) = *parent else { continue };
            if p >= i {
                return Err(CholeskyError::ParentOrder {
                    child: i,
                    parent: p,
                });
            }
            let mut row = vec![p];
            row.extend_from_slice(&ancestors[p]);
            for &a in &row {
                descendants[a].push(i);
            }
            ancestors[i] = row;
        }

        for (i, parent) in parents.iter().enumerate().rev() {
            if let Some(p) = parent {
                heights[*p] = heights[*p].max(1 + heights[i]);
            }
        }

        let mut leaves_first: Vec<_> = (0..n).collect();
        let mut roots_first = leaves_first.clone();
        leaves_first.sort_by_key(|&i| (heights[i], i));
        roots_first.sort_by_key(|&i| (ancestors[i].len(), i));

        Ok(Self {
            ancestors,
            descendants,
            leaves_first,
            roots_first,
        })
    }

    pub fn len(&self) -> usize {
        self.ancestors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ancestors.is_empty()
    }

    pub fn ancestors(&self) -> &[Vec<usize>] {
        &self.ancestors
    }

    pub fn descendants(&self) -> &[Vec<usize>] {
        &self.descendants
    }

    /// Elimination order, leaves first.
    pub fn leaves_first(&self) -> &[usize] {
        &self.leaves_first
    }

    /// The alternative order, shallow roots first.
    pub fn roots_first(&self) -> &[usize] {
        &self.roots_first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_the_reference_pivot_order() {
        // DOF parents for the old test's body tree [0, 0, 1, 2, 1]:
        // free chain 0..5, body 2 -> 5, body 3 -> 6, body 4 -> 5.
        let parents = [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(5),
        ];
        let schedule = Schedule::new(&parents).unwrap();
        assert_eq!(schedule.leaves_first(), [7, 8, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(schedule.roots_first().first(), Some(&0));
        assert_eq!(schedule.ancestors()[8], [5, 4, 3, 2, 1, 0]);
        assert_eq!(schedule.descendants()[1], [2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn rejects_parent_after_child_and_oversized_trees() {
        assert!(matches!(
            Schedule::new(&[None, Some(2), Some(1)]),
            Err(CholeskyError::ParentOrder { .. })
        ));
        assert_eq!(Schedule::new(&[]), Err(CholeskyError::Size));
        let mut huge = vec![None];
        huge.extend((1..=MAX_DOFS).map(|i| Some(i - 1)));
        assert_eq!(Schedule::new(&huge), Err(CholeskyError::Size));
    }
}
