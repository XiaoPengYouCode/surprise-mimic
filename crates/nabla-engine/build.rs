use std::{env, fs, path::PathBuf};

use nabla_codegen::emit_cubecl_solver_module;
use nabla_layout::Layout;
use nabla_model::EngineModel;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let g1_path = manifest_dir.join("../nabla-layout/tests/fixtures/g1_model.json");
    println!("cargo:rerun-if-changed={}", g1_path.display());

    let text = fs::read_to_string(&g1_path).expect("read g1_model.json fixture");
    let model: EngineModel = serde_json::from_str(&text).expect("parse g1_model.json");
    let layout = Layout::from_model(&model, "torso_link").expect("build G1 layout");
    let src = emit_cubecl_solver_module(&model, &layout);

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out_path = out_dir.join("g1_generated_solver.rs");
    fs::write(&out_path, src).expect("write g1_generated_solver.rs");
}
