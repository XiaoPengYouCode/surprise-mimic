// Derived from NablaEngine 1.0.5, g1_engine/source.py, under Apache-2.0.
use std::io::{self, Write};

const LANES: usize = 32;
const SIGNATURE: &str = "template <class PT0_, class PT1_> __device__ __noinline__ void";

pub struct Schedule {
    ancestors: Vec<Vec<usize>>,
    descendants: Vec<Vec<usize>>,
    leaves_first: Vec<usize>,
    roots_first: Vec<usize>,
}

impl Schedule {
    pub fn new(parents: &[Option<usize>]) -> io::Result<Self> {
        let n = parents.len();
        if !(1..=2 * LANES).contains(&n) {
            return Err(io::Error::other(
                "a straight-line solve supports 1..=64 DOFs",
            ));
        }
        let mut ancestors = vec![Vec::new(); n];
        let mut descendants = ancestors.clone();
        let mut heights = vec![0usize; n];
        for (i, parent) in parents.iter().enumerate() {
            if let Some(p) = *parent {
                if p >= i {
                    return Err(io::Error::other("a DOF parent must precede its child"));
                }
                let mut row = vec![p];
                row.extend_from_slice(&ancestors[p]);
                for &a in &row {
                    descendants[a].push(i);
                }
                ancestors[i] = row;
            }
        }
        for (i, &p) in parents.iter().enumerate().rev() {
            if let Some(p) = p {
                heights[p] = heights[p].max(1 + heights[i]);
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

    fn registers(&self) -> std::ops::Range<usize> {
        0..self.ancestors.len().div_ceil(LANES)
    }

    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        self.factor(out)?;
        self.solve(out)
    }

    fn factor(&self, out: &mut impl Write) -> io::Result<()> {
        let n = self.ancestors.len();
        writeln!(
            out,
            "{SIGNATURE} chol_tree_factor(PT0_ A, PT1_ L, int copy, int lane) {{"
        )?;
        writeln!(
            out,
            "  __syncwarp();\n  (void)copy;\n  const unsigned bit = 1u << lane;"
        )?;
        for slot in self.registers() {
            writeln!(out, "  float a{slot}[{n}];")?;
        }
        for (row, ancestors) in self.ancestors.iter().enumerate() {
            let offset = triangle(row);
            for slot in self.registers() {
                let base = slot * LANES;
                let mask = mask(ancestors, slot)
                    | if row / LANES == slot {
                        1 << (row % LANES)
                    } else {
                        0
                    };
                if mask == 0 {
                    writeln!(out, "  a{slot}[{row}] = 0.f;")?;
                } else {
                    writeln!(
                        out,
                        "  a{slot}[{row}] = (0x{mask:08x}u & bit) ? A[{offset} + lane + {base}] : 0.f;"
                    )?;
                }
            }
        }
        writeln!(out, "  __syncwarp();")?;
        for &pivot in &self.leaves_first {
            let lane = pivot % LANES;
            let slot = pivot / LANES;
            let ancestors = &self.ancestors[pivot];
            writeln!(out, "  {{")?;
            writeln!(
                out,
                "    const float x = fmaxf(__shfl_sync(0xffffffffu, a{slot}[{pivot}], {lane}), 1e-30f);"
            )?;
            writeln!(
                out,
                "    float inv = rsqrtf(x);\n    inv = inv * (1.5f - 0.5f * x * inv * inv);\n    const float d = x * inv;"
            )?;
            for s in self.registers() {
                let mask = mask(ancestors, s);
                if mask != 0 {
                    writeln!(
                        out,
                        "    if (0x{mask:08x}u & bit) a{s}[{pivot}] = a{s}[{pivot}] * inv;"
                    )?;
                }
            }
            for &i in ancestors {
                writeln!(
                    out,
                    "    const float c{i} = __shfl_sync(0xffffffffu, a{}[{pivot}], {});",
                    i / LANES,
                    i % LANES
                )?;
            }
            for s in self.registers() {
                let mask = mask(ancestors, s);
                if mask == 0 {
                    continue;
                }
                writeln!(out, "    if (0x{mask:08x}u & bit) {{")?;
                for &i in ancestors.iter().rev() {
                    writeln!(
                        out,
                        "      a{s}[{i}] = __fmaf_rn(-(c{i}), (a{s}[{pivot}]), (a{s}[{i}]));"
                    )?;
                }
                writeln!(out, "    }}")?;
            }
            writeln!(out, "    if (lane == {lane}) a{slot}[{pivot}] = d;\n  }}")?;
        }
        writeln!(out, "  __syncwarp();")?;
        for row in 0..n {
            let offset = triangle(row);
            for slot in 0..=row / LANES {
                let base = slot * LANES;
                writeln!(
                    out,
                    "  if (lane + {base} <= {row}) L[{offset} + lane + {base}] = a{slot}[{row}];"
                )?;
            }
        }
        writeln!(out, "  __syncwarp();\n}}")
    }

    fn solve(&self, out: &mut impl Write) -> io::Result<()> {
        let n = self.ancestors.len();
        writeln!(
            out,
            "{SIGNATURE} chol_tree_solve(PT0_ L, PT1_ b, int lane) {{"
        )?;
        writeln!(out, "  __syncwarp();\n  const unsigned bit = 1u << lane;")?;
        for slot in self.registers() {
            let row = format!("lane + {}", slot * LANES);
            writeln!(out, "  float y{slot} = {row} < {n} ? b[{row}] : 0.f;")?;
            writeln!(
                out,
                "  const float iv{slot} = {row} < {n} ? 1.f / L[(({row}) * (({row}) + 1) / 2 + ({row}))] : 0.f;"
            )?;
        }
        for &i in &self.leaves_first {
            broadcast(out, i, 'z')?;
            let offset = triangle(i);
            for slot in self.registers() {
                let mask = mask(&self.ancestors[i], slot);
                let base = slot * LANES;
                if mask != 0 {
                    writeln!(
                        out,
                        "    if (0x{mask:08x}u & bit) y{slot} = __fmaf_rn(-(L[{offset} + lane + {base}]), (z), (y{slot}));"
                    )?;
                }
            }
            writeln!(out, "  }}")?;
        }
        for &i in &self.roots_first {
            broadcast(out, i, 'x')?;
            for slot in self.registers() {
                let mask = mask(&self.descendants[i], slot);
                let row = format!("lane + {}", slot * LANES);
                if mask != 0 {
                    writeln!(
                        out,
                        "    if (0x{mask:08x}u & bit) y{slot} = __fmaf_rn(-(L[(({row}) * (({row}) + 1) / 2 + ({i}))]), (x), (y{slot}));"
                    )?;
                }
            }
            writeln!(out, "  }}")?;
        }
        writeln!(out, "  __syncwarp();")?;
        for slot in self.registers() {
            let base = slot * LANES;
            writeln!(
                out,
                "  if (lane + {base} < {n}) b[lane + {base}] = y{slot};"
            )?;
        }
        writeln!(out, "  __syncwarp();\n}}")
    }
}

fn broadcast(out: &mut impl Write, pivot: usize, name: char) -> io::Result<()> {
    let slot = pivot / LANES;
    let lane = pivot % LANES;
    writeln!(
        out,
        "  {{ const float {name} = __shfl_sync(0xffffffffu, y{slot} * iv{slot}, {lane});"
    )?;
    writeln!(out, "    if (lane == {lane}) y{slot} = {name};")
}

fn triangle(row: usize) -> usize {
    row * (row + 1) / 2
}

fn mask(rows: &[usize], slot: usize) -> u32 {
    rows.iter()
        .filter(|&&r| r / LANES == slot)
        .fold(0, |m, &r| m | 1 << (r % LANES))
}
