use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use mimic_gencoord::{GenCoord, Kinematics};
use mjcf_rs::{Model, body::JointType};
use std::path::Path;

#[test]
#[ignore = "requires the G1 model downloaded by cargo run -p xtask -- prepare"]
fn tracks_all_g1_links_like_mjlab_research() -> Result<()> {
    let xml = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml");
    let model = Model::from_file(&xml)?;
    let names = model
        .bodies_iter()
        .flat_map(|(_, entry)| &entry.body.joints)
        .filter(|joint| joint.type_ == JointType::Hinge)
        .map(|joint| joint.name.as_deref().context("unnamed G1 hinge"))
        .collect::<Result<Vec<_>>>()?;
    let tracked = [
        "pelvis",
        "left_hip_roll_link",
        "left_knee_link",
        "left_ankle_roll_link",
        "right_hip_roll_link",
        "right_knee_link",
        "right_ankle_roll_link",
        "torso_link",
        "left_shoulder_roll_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "right_shoulder_roll_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
    ];
    let device = Device::Cpu;
    let fk = Kinematics::from_mjcf(&xml, &names, &tracked, &device)?;
    let mut full = vec![0.3f32, 0.2, 0.7, 0.5, 0.5, -0.5, 0.5];
    full.extend((0..29).map(|j| 0.2 * (j as f32).sin()));
    full.extend([1., 0.2, -0.1, 0.2, 0.6, -0.4]);
    full.extend((0..29).map(|j| 0.75 * (j as f32).cos()));
    let coords = GenCoord::new(29, 0.02, 4)?;
    let state = coords.represent(&Tensor::from_vec(full, (1, 71), &device)?)?;
    let links = fk.world_frame_bodies(&state)?;
    let actual = Tensor::cat(
        &[
            links.position,
            links.quaternion,
            links.linear_velocity,
            links.angular_velocity,
        ],
        2,
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
    // Generated from the pinned mjlab_research ForwardKinematics and cross-checked with mj_objectVelocity.
    let expected = include_bytes!("g1-fk.bin")
        .chunks_exact(4)
        .map(|a| f32::from_le_bytes([a[0], a[1], a[2], a[3]]));
    assert_eq!(actual.len(), expected.len());
    for (i, (x, y)) in actual.into_iter().zip(expected).enumerate() {
        assert!((x - y).abs() < 2e-6, "component {i}: {x} != {y}");
    }
    Ok(())
}
