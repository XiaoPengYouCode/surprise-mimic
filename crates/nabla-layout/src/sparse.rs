//! Mass-matrix sparsity pattern and contact-DOF support tables, ported from
//! NablaEngine's `forest_engine/sparse_pattern.py`.
//!
//! Works for arbitrary single-tree, multi-tree (robot + objects), and 64+ DOF
//! kinematic forests without the 64-DOF single-warp cap.

use serde::{Deserialize, Serialize};

/// Lower-triangular sparsity pattern of the mass matrix `M(q)` and its
/// Cholesky factor `L` (which has zero fill-in for kinematic trees).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparsePattern {
    /// Total DOF count (`nv`).
    pub nv: usize,
    /// DOF parent (`None` for root DOFs of each tree).
    pub dof_parent: Vec<Option<usize>>,
    /// Tree index (`0..ntree`) that each DOF belongs to.
    pub dof_tree: Vec<usize>,
    /// CSR row offsets into `col_ind` (length `nv + 1`). Each row `i` stores
    /// all column indices `j <= i` in the lower triangle of `L` in ascending order.
    pub row_ptr: Vec<usize>,
    /// Column indices for the lower triangle of `L` (including the diagonal `j == i`).
    pub col_ind: Vec<usize>,
    /// Off-diagonal ancestor DOF indices for each DOF `i` (nearest parent first).
    pub ancestors: Vec<Vec<usize>>,
    /// Descendant DOF indices for each DOF `i`.
    pub descendants: Vec<Vec<usize>>,
    /// Elimination order (leaves first) for `L` factorization and `L^T x = y`.
    pub leaves_first: Vec<usize>,
    /// Forward-substitution order (roots first) for `L y = b`.
    pub roots_first: Vec<usize>,
    /// Number of kinematic trees.
    pub ntree: usize,
    /// Maximum DOF count in any single tree.
    pub max_tree_dofs: usize,
}

impl SparsePattern {
    /// Build the exact tree-Cholesky sparsity pattern from `dof_parent`.
    pub fn from_dof_parents(dof_parent: &[Option<usize>]) -> Self {
        let nv = dof_parent.len();
        let mut ancestors = vec![Vec::new(); nv];
        let mut descendants = vec![Vec::new(); nv];
        let mut dof_tree = vec![0usize; nv];
        let mut tree_sizes: Vec<usize> = Vec::new();

        for (i, &parent) in dof_parent.iter().enumerate() {
            match parent {
                None => {
                    let tid = tree_sizes.len();
                    dof_tree[i] = tid;
                    tree_sizes.push(1);
                }
                Some(p) => {
                    let tid = dof_tree[p];
                    dof_tree[i] = tid;
                    tree_sizes[tid] += 1;
                    let mut row = Vec::with_capacity(ancestors[p].len() + 1);
                    row.push(p);
                    row.extend_from_slice(&ancestors[p]);
                    for &a in &row {
                        descendants[a].push(i);
                    }
                    ancestors[i] = row;
                }
            }
        }

        let mut row_ptr = Vec::with_capacity(nv + 1);
        let mut col_ind = Vec::new();
        row_ptr.push(0);
        for (i, anc) in ancestors.iter().enumerate() {
            // Ancestors are stored nearest-first (descending); emit ascending + diagonal.
            for &j in anc.iter().rev() {
                col_ind.push(j);
            }
            col_ind.push(i);
            row_ptr.push(col_ind.len());
        }

        let mut heights = vec![0usize; nv];
        for (i, &parent) in dof_parent.iter().enumerate().rev() {
            if let Some(p) = parent {
                heights[p] = heights[p].max(heights[i] + 1);
            }
        }
        let mut leaves_first: Vec<usize> = (0..nv).collect();
        let mut roots_first = leaves_first.clone();
        leaves_first.sort_by_key(|&i| (heights[i], i));
        roots_first.sort_by_key(|&i| (ancestors[i].len(), i));

        let ntree = tree_sizes.len();
        let max_tree_dofs = tree_sizes.into_iter().max().unwrap_or(0);

        Self {
            nv,
            dof_parent: dof_parent.to_vec(),
            dof_tree,
            row_ptr,
            col_ind,
            ancestors,
            descendants,
            leaves_first,
            roots_first,
            ntree,
            max_tree_dofs,
        }
    }

    /// Number of stored non-zeros in the lower triangle of `M` / `L`.
    pub fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Column indices in row `i` (sorted ascending, ending with `i`).
    pub fn row(&self, i: usize) -> &[usize] {
        &self.col_ind[self.row_ptr[i]..self.row_ptr[i + 1]]
    }

    /// Find the flat CSR index of lower-triangular entry `(row, col)` with `col <= row`.
    pub fn index_of(&self, row: usize, col: usize) -> Option<usize> {
        let start = self.row_ptr[row];
        let cols = self.row(row);
        cols.binary_search(&col).ok().map(|offset| start + offset)
    }

    /// Compute the sorted unique set of DOFs affecting a pair of bodies
    /// (the Jacobian support for a contact between `body1` and `body2`).
    pub fn pair_dof_support(
        &self,
        body_dofs: &[Vec<usize>],
        body1: usize,
        body2: usize,
    ) -> Vec<usize> {
        let mut dofs = Vec::new();
        for &body in &[body1, body2] {
            if body == 0 || body >= body_dofs.len() {
                continue;
            }
            for &d in &body_dofs[body] {
                dofs.push(d);
                dofs.extend_from_slice(&self.ancestors[d]);
            }
        }
        dofs.sort_unstable();
        dofs.dedup();
        dofs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_pattern_handles_multi_tree_and_over_64_dofs() {
        // Two independent trees: tree 0 has 40 DOFs (chain), tree 1 has 32 DOFs (chain) -> 72 DOFs.
        let mut parents = Vec::with_capacity(72);
        parents.push(None);
        for i in 1..40 {
            parents.push(Some(i - 1));
        }
        parents.push(None);
        for i in 41..72 {
            parents.push(Some(i - 1));
        }
        let pattern = SparsePattern::from_dof_parents(&parents);
        assert_eq!(pattern.nv, 72);
        assert_eq!(pattern.ntree, 2);
        assert_eq!(pattern.max_tree_dofs, 40);
        // Two dense triangular blocks: 40*41/2 + 32*33/2 = 820 + 528 = 1348.
        assert_eq!(pattern.nnz(), 820 + 528);
        // No cross-tree coupling.
        assert_eq!(pattern.index_of(40, 0), None);
        assert!(pattern.index_of(45, 40).is_some());
        assert_eq!(pattern.dof_tree[39], 0);
        assert_eq!(pattern.dof_tree[40], 1);
    }
}
