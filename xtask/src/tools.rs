//! CLI-only offline utilities (`cargo x export` and `cargo x codegen`).

use std::fs;
use std::path::Path;
use surprise_lab::runtime::{
    DEFAULT_CONTROL_DT, default_com_body, load_engine_model, load_robot_profile,
    normalize_control_substeps,
};
use surprise_layout::Layout;
use surprise_tasks::workflow::RobotConfig;
use surprise_tasks::{Error, Result};

/// Exports one or all known robots into `output_dir` as `<id>.json` and `<id>.xml`.
pub fn export_robots(robot: &str, assets_root: &Path, output_dir: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(output_dir)?;
    let targets: Vec<&str> = if robot.eq_ignore_ascii_case("all") {
        surprise_model::KNOWN_ROBOTS.to_vec()
    } else {
        let p = surprise_model::preset(robot).ok_or_else(|| {
            Error::Invalid(format!(
                "unknown robot {robot:?}; expected \"all\" or one of {:?}",
                surprise_model::KNOWN_ROBOTS
            ))
        })?;
        vec![p.id]
    };
    let mut exported = Vec::with_capacity(targets.len());
    for id in targets {
        let model = surprise_model::export_known_robot(id, assets_root)?;
        let json = serde_json::to_string_pretty(&model)?;
        let xml = model.to_mjcf_xml();
        let json_path = output_dir.join(format!("{id}.json"));
        let xml_path = output_dir.join(format!("{id}.xml"));
        fs::write(&json_path, json)
            .map_err(|source| Error::file("writing exported JSON", &json_path, source))?;
        fs::write(&xml_path, xml)
            .map_err(|source| Error::file("writing exported XML", &xml_path, source))?;
        exported.push(format!(
            "{id} ({} DoF, nb={}, npair={}, foot_pairs={})",
            model.nu(),
            model.nbody(),
            model.npair(),
            model.foot_pairs.len()
        ));
    }
    Ok(exported)
}

/// Generates a standalone compilable per-model Rust/CubeCL solver module (`*.rs`).
pub fn codegen_solver(robot: RobotConfig<'_>, output: &Path) -> Result<String> {
    let spec = robot.load_spec();
    let mut model = load_engine_model(spec)?;
    normalize_control_substeps(&mut model, DEFAULT_CONTROL_DT)?;
    let profile = load_robot_profile(spec, &model)?;
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&model)?
    };
    let layout = Layout::from_model(&model, com_body)?;
    let src = surprise_codegen::emit_cubecl_solver_module(&model, &layout);
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(output, &src)
        .map_err(|source| Error::file("writing generated CubeCL solver", output, source))?;
    Ok(format!(
        "{} (nb={}, nv={}, nnz={}, bytes={})",
        model.robot,
        layout.topology.body_count(),
        layout.nv,
        layout.sparse_pattern().nnz(),
        src.len()
    ))
}
