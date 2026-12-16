use surprise_model::{ExportOptions, export_mjcf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).expect("usage: g1_probe SCENE_MJCF");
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
    let meta = model.meta(&options);
    println!("{}", serde_json::to_string_pretty(&meta)?);
    println!("first body: {:?}", model.bodies[1]);
    println!("first joint: {:?}", model.joints[0]);
    Ok(())
}
