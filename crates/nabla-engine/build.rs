#[path = "codegen/cholesky.rs"]
mod cholesky;
#[path = "codegen/topology.rs"]
mod topology;

use std::io::{self, Write};
use std::path::PathBuf;
use std::{env, fs};

// Menagerie f3b6013, unitree_g1/g1_mjx.xml: body indices in compiled MuJoCo order.
const PARENTS: &[usize] = &[
    0, 0, 1, 2, 3, 4, 5, 6, 1, 8, 9, 10, 11, 12, 1, 14, 15, 16, 17, 18, 19, 20, 21, 22, 16, 24, 25,
    26, 27, 28, 29,
];

// The largest G1 contact in the released collision set reaches 6 root + 3 waist + 7 arm DOFs.
const CONTACT_SUPPORT: usize = 16;

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=codegen");
    println!("cargo:rerun-if-changed=kernels/g1.metal.in");
    let out = env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("Cargo must set OUT_DIR"))?;
    let mut shader = Vec::new();
    let model = topology::Topology::new(PARENTS)?;
    for line in include_str!("kernels/g1.metal.in").lines() {
        match line {
            "#include \"g1_body_tables.metal\"" => model.body_tables(&mut shader)?,
            "#include \"g1_hinge_ancestors.metal\"" => model.hinge_ancestors(&mut shader)?,
            "#include \"g1_contact_masks.metal\"" => model.contact_masks(&mut shader)?,
            "#include \"g1_contact_hessian.metal\"" => {
                topology::contact_hessian(&mut shader, CONTACT_SUPPORT)?
            }
            "#include \"tree_cholesky.metal\"" => model.cholesky()?.write(&mut shader)?,
            _ => writeln!(shader, "{line}")?,
        }
    }
    fs::write(PathBuf::from(out).join("g1.metal"), shader)
}
