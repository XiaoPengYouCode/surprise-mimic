//! Semantic joint-space retargeting from G1 LAFAN1 CSV clips to arbitrary humanoid robots.
//!
//! Matches joints by normalized `(side, part, axis)` semantics, aligns joint sign
//! via the dot product of G1 and target joint axes, clamps to target joint limits,
//! and adjusts root height per frame so the lowest foot contact matches the source
//! foot ground clearance.

use crate::{Error, Result, default_com_body};
use nabla_layout::Layout;
use nabla_mimic::{Model, RobotSpec};
use nabla_model::EngineModel;
use std::fmt::Write as _;
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Hip,
    Knee,
    Ankle,
    Waist,
    Shoulder,
    Elbow,
    Wrist,
    Head,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dof {
    Pitch,
    Roll,
    Yaw,
    Single,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JointKey {
    side: Side,
    part: Part,
    dof: Dof,
}

fn canonical_joint_key(name: &str, axis: [f64; 3]) -> Option<JointKey> {
    let lower = name.to_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    let side = if tokens.iter().any(|&t| t == "left" || t == "l") {
        Side::Left
    } else if tokens.iter().any(|&t| t == "right" || t == "r") {
        Side::Right
    } else {
        Side::Center
    };

    let part = if tokens.iter().any(|&t| t == "hip" || t == "thigh") {
        Part::Hip
    } else if tokens.contains(&"knee") {
        Part::Knee
    } else if tokens.iter().any(|&t| t == "ankle" || t == "foot") {
        Part::Ankle
    } else if tokens
        .iter()
        .any(|&t| t == "waist" || t == "torso" || t == "trunk" || t == "chest")
    {
        Part::Waist
    } else if tokens.iter().any(|&t| t == "shoulder" || t == "arm") {
        Part::Shoulder
    } else if tokens.contains(&"elbow") {
        Part::Elbow
    } else if tokens.iter().any(|&t| t == "wrist" || t == "hand") {
        Part::Wrist
    } else if tokens.iter().any(|&t| t == "head" || t == "neck") {
        Part::Head
    } else {
        return None;
    };

    let dof = if tokens.iter().any(|&t| t == "pitch" || t == "y") {
        Dof::Pitch
    } else if tokens.iter().any(|&t| t == "roll" || t == "x") {
        Dof::Roll
    } else if tokens.iter().any(|&t| t == "yaw" || t == "z") {
        Dof::Yaw
    } else if matches!(part, Part::Knee | Part::Elbow) {
        Dof::Single
    } else {
        // Infer from dominant local axis if unnamed.
        let ax = axis[0].abs();
        let ay = axis[1].abs();
        let az = axis[2].abs();
        if ax >= ay && ax >= az {
            Dof::Roll
        } else if ay >= ax && ay >= az {
            Dof::Pitch
        } else {
            Dof::Yaw
        }
    };

    Some(JointKey { side, part, dof })
}

#[derive(Clone, Copy, Debug)]
struct JointMap {
    g1_index: Option<usize>,
    sign: f64,
    limit: [f64; 2],
    default: f64,
}

fn build_joint_mapping(g1: &Model, target: &Model) -> Vec<JointMap> {
    let g1_keys: Vec<Option<JointKey>> = g1
        .links
        .iter()
        .skip(1)
        .map(|l| canonical_joint_key(&l.joint, l.axis))
        .collect();

    target
        .links
        .iter()
        .skip(1)
        .enumerate()
        .map(|(j, link)| {
            let key = canonical_joint_key(&link.joint, link.axis);
            let matched = key.and_then(|tk| {
                // Exact semantic match first.
                g1_keys.iter().position(|gk| *gk == Some(tk)).or_else(|| {
                    // Allow single-DoF knee/elbow to match pitch variant.
                    if matches!(tk.part, Part::Knee | Part::Elbow) {
                        g1_keys.iter().position(|gk| {
                            gk.is_some_and(|k| k.side == tk.side && k.part == tk.part)
                        })
                    } else {
                        None
                    }
                })
            });
            let sign = matched.map_or(1.0, |gi| {
                let ga = g1.links[gi + 1].axis;
                let ta = link.axis;
                let dot = ga[0] * ta[0] + ga[1] * ta[1] + ga[2] * ta[2];
                if dot.abs() > 0.25 { dot.signum() } else { 1.0 }
            });
            JointMap {
                g1_index: matched,
                sign,
                limit: link.limit,
                default: target.offset[j],
            }
        })
        .collect()
}

/// Summary reported after retargeting a dataset of G1 CSV clips to a target robot.
#[derive(Clone, Debug)]
pub struct RetargetSummary {
    pub robot_id: String,
    pub target_joints: usize,
    pub matched_joints: usize,
    pub clips_written: usize,
    pub frames_written: usize,
}

/// Retarget G1 LAFAN1 CSV motion files in `source_dir` onto the robot described by
/// `model_json`, writing ready-to-train CSV files into `output_dir`.
pub fn retarget_from_g1(
    model_json: &Path,
    source_dir: &Path,
    output_dir: &Path,
    max_clips: Option<usize>,
) -> Result<RetargetSummary> {
    let text = fs::read_to_string(model_json)
        .map_err(|source| Error::file("reading target model JSON", model_json, source))?;
    let engine_model: EngineModel = serde_json::from_str(&text)?;
    let com_body = default_com_body(&engine_model)?;
    let layout = Layout::from_model(&engine_model, com_body)?;
    let spec = RobotSpec::from_engine_model(&engine_model, &layout, &[])?;
    let target = Model::from_spec(&spec)?;
    let g1 = Model::new()?;
    let mapping = build_joint_mapping(&g1, &target);
    let matched_joints = mapping.iter().filter(|m| m.g1_index.is_some()).count();

    let mut csvs: Vec<_> = fs::read_dir(source_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_type().is_ok_and(|t| t.is_file())
                && e.path().extension().and_then(|s| s.to_str()) == Some("csv")
        })
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    csvs.sort();
    if let Some(limit) = max_clips {
        csvs.truncate(limit);
    }
    if csvs.is_empty() {
        return Err(Error::Invalid(format!(
            "no source CSV files found in {}",
            source_dir.display()
        )));
    }
    fs::create_dir_all(output_dir)?;

    let mut frames_written = 0usize;
    let mut g1_wxyz = vec![0.0f64; g1.qpos()];
    let mut tgt_wxyz = vec![0.0f64; target.qpos()];

    for name in &csvs {
        let src_path = source_dir.join(name);
        let raw = fs::read_to_string(&src_path)
            .map_err(|source| Error::file("reading source clip", &src_path, source))?;
        let mut out = String::with_capacity(raw.len());
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let vals: Vec<f64> = trimmed
                .split(',')
                .map(|tok| {
                    tok.trim()
                        .parse::<f64>()
                        .map_err(|_| Error::Invalid(format!("invalid float in {name}: {tok}")))
                })
                .collect::<Result<_>>()?;
            if vals.len() != g1.qpos() {
                return Err(Error::Invalid(format!(
                    "{name} has {} columns, expected G1 qpos {}",
                    vals.len(),
                    g1.qpos()
                )));
            }
            // Input CSV quaternion is xyzw at indices 3..7; Model::foot_min expects wxyz at 3..7.
            g1_wxyz[0..3].copy_from_slice(&vals[0..3]);
            g1_wxyz[3] = vals[6];
            g1_wxyz[4] = vals[3];
            g1_wxyz[5] = vals[4];
            g1_wxyz[6] = vals[5];
            g1_wxyz[7..].copy_from_slice(&vals[7..]);

            tgt_wxyz[0..7].copy_from_slice(&g1_wxyz[0..7]);
            for (j, map) in mapping.iter().enumerate() {
                let raw_angle = match map.g1_index {
                    Some(gi) => map.sign * g1_wxyz[7 + gi],
                    None => map.default,
                };
                tgt_wxyz[7 + j] = raw_angle.clamp(map.limit[0], map.limit[1]);
            }

            let g1_foot = g1.foot_min(&g1_wxyz);
            let tgt_foot = target.foot_min(&tgt_wxyz);
            let z_adj = tgt_wxyz[2] + (g1_foot - tgt_foot);

            // Emit in CSV xyzw order: px,py,pz,qx,qy,qz,qw,joints...
            let _ = write!(
                out,
                "{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                vals[0], vals[1], z_adj, vals[3], vals[4], vals[5], vals[6]
            );
            for &angle in &tgt_wxyz[7..] {
                let _ = write!(out, ",{angle:.6}");
            }
            out.push('\n');
            frames_written += 1;
        }
        let dst_path = output_dir.join(name);
        fs::write(&dst_path, out)
            .map_err(|source| Error::file("writing retargeted clip", &dst_path, source))?;
    }

    Ok(RetargetSummary {
        robot_id: engine_model.robot,
        target_joints: target.joints(),
        matched_joints,
        clips_written: csvs.len(),
        frames_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_joint_key_matches_vendor_naming_conventions() {
        assert_eq!(
            canonical_joint_key("left_hip_pitch_joint", [0.0, 1.0, 0.0]),
            canonical_joint_key("left_hip_y_joint", [0.0, 1.0, 0.0])
        );
        assert_eq!(
            canonical_joint_key("left_hip_pitch_joint", [0.0, 1.0, 0.0]),
            canonical_joint_key("left_thigh_pitch_joint", [0.0, 1.0, 0.0])
        );
        assert_eq!(
            canonical_joint_key("left_hip_pitch_joint", [0.0, 1.0, 0.0]),
            canonical_joint_key("J00_HIP_PITCH_L", [0.0, 1.0, 0.0])
        );
        assert_eq!(
            canonical_joint_key("right_ankle_roll_joint", [1.0, 0.0, 0.0]),
            canonical_joint_key("right_ankle_x_joint", [1.0, 0.0, 0.0])
        );
        assert_eq!(
            canonical_joint_key("waist_yaw_joint", [0.0, 0.0, 1.0]),
            canonical_joint_key("waist_z_joint", [0.0, 0.0, 1.0])
        );
    }
}
