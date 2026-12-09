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
use nalgebra::{Matrix3, Quaternion, Unit, UnitQuaternion, Vector3};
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
                    match (tk.part, tk.dof) {
                        // Single-DoF knee/elbow or elbow pitch matches G1 knee/elbow.
                        (Part::Knee, _) | (Part::Elbow, Dof::Single | Dof::Pitch) => {
                            g1_keys.iter().position(|gk| {
                                gk.is_some_and(|k| k.side == tk.side && k.part == tk.part)
                            })
                        }
                        // Forearm pronation/supination (`elbow_yaw` on RPO/PM01) maps to G1 wrist roll.
                        (Part::Elbow, Dof::Yaw) => g1_keys.iter().position(|gk| {
                            gk.is_some_and(|k| {
                                k.side == tk.side && k.part == Part::Wrist && k.dof == Dof::Roll
                            })
                        }),
                        _ => None,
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

/// 3-DoF spherical-equivalent joint chain (e.g. left/right hip) solved via 3D
/// rotation matching so arbitrary joint orders (pitch-roll-yaw vs yaw-roll-pitch)
/// and oblique/canted axes (e.g. RPO's 30°-canted hip or PM01's 15°-canted hip)
/// produce the exact same 3D thigh orientation as G1.
#[derive(Clone, Copy, Debug)]
struct Chain3D {
    g1_joints: [usize; 3],
    target_joints: [usize; 3],
}

fn find_hip_chain(model: &Model, side: Side) -> Option<[usize; 3]> {
    let mut indices = Vec::new();
    for (j, link) in model.links.iter().skip(1).enumerate() {
        if let Some(key) = canonical_joint_key(&link.joint, link.axis)
            && key.side == side
            && key.part == Part::Hip
        {
            indices.push(j);
        }
    }
    if indices.len() == 3 {
        Some([indices[0], indices[1], indices[2]])
    } else {
        None
    }
}

fn chain_rotation(model: &Model, joints: [usize; 3], angles: [f64; 3]) -> UnitQuaternion<f64> {
    let mut r = UnitQuaternion::identity();
    for (&j, &ang) in joints.iter().zip(&angles) {
        let link = &model.links[j + 1];
        let q_rest = UnitQuaternion::new_normalize(Quaternion::new(
            link.rotation[0],
            link.rotation[1],
            link.rotation[2],
            link.rotation[3],
        ));
        let axis = Unit::new_normalize(Vector3::from(link.axis));
        r = r * q_rest * UnitQuaternion::from_axis_angle(&axis, ang);
    }
    r
}

/// Solve `target_joints` angles so the 3D orientation of the target 3-joint hip
/// chain matches `r_desired` (in pelvis frame), regardless of joint ordering or
/// non-cardinal/oblique hinge axes.
fn solve_chain_3d(
    model: &Model,
    joints: [usize; 3],
    r_desired: UnitQuaternion<f64>,
    init: [f64; 3],
) -> [f64; 3] {
    let mut theta = init;
    for _ in 0..8 {
        let mut r = UnitQuaternion::identity();
        let mut cols = [Vector3::zeros(); 3];
        for k in 0..3 {
            let link = &model.links[joints[k] + 1];
            let q_rest = UnitQuaternion::new_normalize(Quaternion::new(
                link.rotation[0],
                link.rotation[1],
                link.rotation[2],
                link.rotation[3],
            ));
            let axis = Unit::new_normalize(Vector3::from(link.axis));
            r *= q_rest;
            cols[k] = r * axis.into_inner();
            r *= UnitQuaternion::from_axis_angle(&axis, theta[k]);
        }
        // Spatial orientation error in pelvis frame: r_err * r = r_desired.
        let r_err = r_desired * r.inverse();
        let err = r_err.scaled_axis();
        if err.norm() < 1e-10 {
            break;
        }
        let jmat = Matrix3::from_columns(&cols);
        let h = jmat.transpose() * jmat + Matrix3::identity() * 1e-6;
        let rhs = jmat.transpose() * err;
        let Some(delta) = h.lu().solve(&rhs) else {
            break;
        };
        for k in 0..3 {
            let lim = model.links[joints[k] + 1].limit;
            theta[k] = (theta[k] + delta[k]).clamp(lim[0], lim[1]);
        }
    }
    theta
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
    let hip_chains: Vec<Chain3D> = [Side::Left, Side::Right]
        .into_iter()
        .filter_map(|side| {
            Some(Chain3D {
                g1_joints: find_hip_chain(&g1, side)?,
                target_joints: find_hip_chain(&target, side)?,
            })
        })
        .collect();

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
            // Refine 3-DoF hip chains via exact 3D rotation matching (handles arbitrary
            // joint orderings like RPO's yaw->roll->pitch and canted/oblique axes).
            for chain in &hip_chains {
                let g1_ang = [
                    g1_wxyz[7 + chain.g1_joints[0]],
                    g1_wxyz[7 + chain.g1_joints[1]],
                    g1_wxyz[7 + chain.g1_joints[2]],
                ];
                let r_des = chain_rotation(&g1, chain.g1_joints, g1_ang);
                let init = [
                    tgt_wxyz[7 + chain.target_joints[0]],
                    tgt_wxyz[7 + chain.target_joints[1]],
                    tgt_wxyz[7 + chain.target_joints[2]],
                ];
                let solved = solve_chain_3d(&target, chain.target_joints, r_des, init);
                for k in 0..3 {
                    tgt_wxyz[7 + chain.target_joints[k]] = solved[k];
                }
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

    #[test]
    fn oblique_rpo_hip_chain_matches_g1_3d_thigh_orientation() {
        let g1 = Model::new().expect("g1 model");
        let mut rpo_hip = g1.clone();
        // Configure links 1..4 to match RPO's 30°-canted (yaw -> roll -> pitch) hip chain.
        rpo_hip.links[1].axis = [-0.499998, 0.0, -0.866027];
        rpo_hip.links[1].limit = [-2.5, 2.5];
        rpo_hip.links[2].axis = [0.866027, 0.0, -0.499998];
        rpo_hip.links[2].limit = [-2.5, 2.5];
        rpo_hip.links[3].axis = [0.0, 1.0, 0.0];
        rpo_hip.links[3].limit = [-2.5, 2.5];

        let g1_angles = [-0.42, 0.18, -0.27];
        let r_des = chain_rotation(&g1, [0, 1, 2], g1_angles);
        let solved = solve_chain_3d(&rpo_hip, [0, 1, 2], r_des, [0.0; 3]);
        let r_got = chain_rotation(&rpo_hip, [0, 1, 2], solved);
        let err = (r_des * r_got.inverse()).angle();
        assert!(
            err < 1e-8,
            "oblique RPO hip 3D rotation mismatch: {err} rad"
        );
    }
}
