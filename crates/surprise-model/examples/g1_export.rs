use std::path::PathBuf;
use surprise_model::{ExportOptions, export_mjcf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: g1_export SCENE_MJCF [OUT.json]");
    let out = args.next().map(PathBuf::from);
    let options = ExportOptions {
        robot: "g1".into(),
        foot_geoms: [
            "left_foot1_collision",
            "left_foot2_collision",
            "left_foot3_collision",
            "right_foot1_collision",
            "right_foot2_collision",
            "right_foot3_collision",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        com_body: "torso_link".into(),
        substeps: 10,
        key: Some("knees_bent".into()),
        feet_only: true,
        locomotion: true,
        ..Default::default()
    };
    let model = export_mjcf(&path, &options)?;
    match out {
        Some(out) => {
            std::fs::write(&out, serde_json::to_vec_pretty(&model)?)?;
            eprintln!("wrote {}", out.display());
        }
        None => println!("{}", serde_json::to_string_pretty(&model.meta(&options))?),
    }
    Ok(())
}
