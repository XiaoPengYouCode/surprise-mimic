//! CLI-only offline utilities (`cargo x export`).

use std::fs;
use std::path::Path;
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
