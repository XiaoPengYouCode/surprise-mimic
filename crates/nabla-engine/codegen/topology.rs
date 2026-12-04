// Derived from NablaEngine 1.0.5, g1_engine/source.py and step.py, under Apache-2.0.
use std::fmt::Display;
use std::io::{self, Write};

use super::cholesky::Schedule;

const CHILD_WIDTH: usize = 3;
const ANCESTOR_WIDTH: usize = 12;

pub struct Topology<'a> {
    parents: &'a [usize],
    children: Vec<[usize; CHILD_WIDTH]>,
    child_counts: Vec<usize>,
    depths: Vec<usize>,
    ancestor_masks: Vec<u32>,
}

impl<'a> Topology<'a> {
    pub fn new(parents: &'a [usize]) -> io::Result<Self> {
        let n = parents.len();
        if !(3..=32).contains(&n) || parents[..2] != [0, 0] {
            return Err(io::Error::other(
                "expected world, free root and 1..=30 hinges",
            ));
        }
        let mut children = vec![[0; CHILD_WIDTH]; n];
        let mut child_counts = vec![0; n];
        let mut depths = vec![0; n];
        let mut ancestor_masks = vec![0; n];
        for (b, &p) in parents.iter().enumerate().skip(1) {
            if p >= b || (b > 1 && p == 0) {
                return Err(io::Error::other(
                    "expected a free root and parent-first hinges",
                ));
            }
            depths[b] = depths[p] + 1;
            if depths[b] > ANCESTOR_WIDTH + 2 {
                return Err(io::Error::other("hinge ancestor capacity exceeded"));
            }
            ancestor_masks[b] = ancestor_masks[p] | 1 << b;
            if p > 0 {
                let slot = children[p]
                    .get_mut(child_counts[p])
                    .ok_or_else(|| io::Error::other("body child capacity exceeded"))?;
                *slot = b;
                child_counts[p] += 1;
            }
        }
        Ok(Self {
            parents,
            children,
            child_counts,
            depths,
            ancestor_masks,
        })
    }

    pub fn body_tables(&self, out: &mut impl Write) -> io::Result<()> {
        let n = self.parents.len();
        let mut qpos = vec![0; n];
        let mut dofs = vec![0; n];
        for b in 2..n {
            qpos[b] = b + 5;
            dofs[b] = b + 4;
        }
        table(out, "int", "c_parent", self.parents.iter(), "")?;
        table(out, "int", "c_depth", self.depths.iter(), "")?;
        table(out, "int", "c_qadr", qpos.iter(), "")?;
        table(out, "int", "c_dadr", dofs.iter(), "")?;
        table(out, "int", "c_nchild", self.child_counts.iter(), "")?;
        table(
            out,
            "int",
            "c_child",
            self.children.as_flattened().iter(),
            "",
        )
    }

    pub fn hinge_ancestors(&self, out: &mut impl Write) -> io::Result<()> {
        let n = self.parents.len();
        let mut ancestors = vec![[0; ANCESTOR_WIDTH]; n];
        let mut counts = vec![0; n];
        for (b, &p) in self.parents.iter().enumerate().skip(2) {
            let mut joint = p;
            while joint >= 2 {
                ancestors[b][counts[b]] = joint;
                counts[b] += 1;
                joint = self.parents[joint];
            }
        }
        table(out, "int", "c_nanc", counts.iter(), "")?;
        table(out, "int", "c_anc", ancestors.as_flattened().iter(), "")
    }

    pub fn contact_masks(&self, out: &mut impl Write) -> io::Result<()> {
        let dof_bodies = std::iter::repeat_n(1usize, 6).chain(2..self.parents.len());
        table(out, "int", "c_dofbody", dof_bodies, "")?;
        table(out, "uint", "c_ancmask", self.ancestor_masks.iter(), "u")
    }

    pub fn cholesky(&self) -> io::Result<Schedule> {
        // The six DOFs of the free joint form a chain. Each hinge follows its parent's last DOF.
        let parents: Vec<_> = (0usize..6)
            .map(|i| i.checked_sub(1))
            .chain(self.parents[2..].iter().map(|p| Some(p + 4)))
            .collect();
        Schedule::new(&parents)
    }
}

fn table(
    out: &mut impl Write,
    ty: &str,
    name: &str,
    rows: impl Iterator<Item = impl Display>,
    suffix: &str,
) -> io::Result<()> {
    let rows: Vec<_> = rows.map(|x| format!("{x}{suffix}")).collect();
    writeln!(
        out,
        "constant {ty} {name}[{}] = {{{}}};",
        rows.len(),
        rows.join(", ")
    )
}

pub fn contact_hessian(out: &mut impl Write, width: usize) -> io::Result<()> {
    const LANES: usize = 32;
    const PASSES: usize = 3;
    if !(1..=LANES).contains(&width) {
        return Err(io::Error::other(
            "G1 contact Hessian requires 1..=32 support DOFs",
        ));
    }
    let mut entries = Vec::new();
    let mut first = 0;
    while first < width {
        let lanes = |end| {
            (0..end)
                .map(|column: usize| (end - column.max(first)).div_ceil(PASSES))
                .sum::<usize>()
        };
        let end = (first + 1..=width)
            .take_while(|&end| lanes(end) <= LANES)
            .last()
            .ok_or_else(|| io::Error::other("contact columns do not fit a warp"))?;
        let mut rows = [[255 << 16; LANES]; PASSES];
        let mut lane = 0;
        for column in 0..end {
            let start = column.max(first);
            let stride = (end - start).div_ceil(PASSES);
            for j in 0..stride {
                for (pass, row) in rows.iter_mut().enumerate() {
                    let a = start + j + stride * pass;
                    let (index, threshold) = if a < end { (a, a) } else { (column, 255) };
                    row[lane] = index | column << 8 | threshold << 16;
                }
                lane += 1;
            }
        }
        entries.extend(rows.into_iter().flatten());
        first = end;
    }
    table(out, "uint", "c_hcol", entries.iter(), "")
}
