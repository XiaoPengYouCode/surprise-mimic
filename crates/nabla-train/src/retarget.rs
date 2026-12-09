//! Semantic & kinematic joint-space retargeting from G1 LAFAN1 CSV clips to arbitrary humanoid robots.
//!
//! Matches joints by normalized `(side, part, axis)` semantics, aligns joint sign
//! via the world-frame (`q = 0`) dot product of G1 and target joint axes, computes
//! automatic kinematic rest-pose zero-angle offsets from `q = 0` child limb directions
//! (so robots whose `q = 0` forearm hangs straight down `-Z` like PM01 align with G1's
//! 90°-flexed `+X` rest forearm), solves 3-DoF hip and shoulder chains via relative 3D
//! rotation matching, clamps to target joint limits, and adjusts root height per frame
//! so the lowest foot contact matches the source foot ground clearance.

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

    let dof = if tokens.contains(&"pitch") {
        Dof::Pitch
    } else if tokens.contains(&"roll") {
        Dof::Roll
    } else if tokens.contains(&"yaw") {
        Dof::Yaw
    } else if matches!(part, Part::Knee | Part::Elbow) {
        Dof::Single
    } else if part != Part::Wrist && tokens.contains(&"y") {
        Dof::Pitch
    } else if part != Part::Wrist && tokens.contains(&"x") {
        Dof::Roll
    } else if part != Part::Wrist && tokens.contains(&"z") {
        Dof::Yaw
    } else {
        // Infer from dominant world-frame axis at q = 0 (also handles rotated wrist frames
        // like DR02 Pro where local wrist_z points along world -X roll).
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

/// World-frame (`q = 0`, pelvis at origin with identity orientation) rest kinematics
/// for every link in a [`Model`].
struct RestKinematics {
    pos: Vec<Vector3<f64>>,
    rot: Vec<UnitQuaternion<f64>>,
    axis_world: Vec<Vector3<f64>>,
    limb_world: Vec<Option<Vector3<f64>>>,
}

fn rest_kinematics(model: &Model, body_ipos: Option<&[[f64; 3]]>) -> RestKinematics {
    let n = model.links.len();
    let mut pos = vec![Vector3::zeros(); n];
    let mut rot = vec![UnitQuaternion::identity(); n];
    let mut axis_world = vec![Vector3::zeros(); n];
    for (b, link) in model.links.iter().enumerate() {
        if b == 0 {
            continue;
        }
        let p = link.parent;
        let q_rest = UnitQuaternion::new_normalize(Quaternion::new(
            link.rotation[0],
            link.rotation[1],
            link.rotation[2],
            link.rotation[3],
        ));
        pos[b] = pos[p] + rot[p] * Vector3::from(link.offset);
        rot[b] = rot[p] * q_rest;
        let local_axis = Vector3::from(link.axis);
        let norm = local_axis.norm();
        axis_world[b] = if norm > 1e-12 {
            rot[b] * (local_axis / norm)
        } else {
            Vector3::zeros()
        };
    }

    let mut children = vec![Vec::<usize>::new(); n];
    for (b, link) in model.links.iter().enumerate().skip(1) {
        children[link.parent].push(b);
    }

    let mut limb_world = vec![None; n];
    for b in 1..n {
        let origin = pos[b];
        let mut best = Vector3::zeros();
        for &c in &children[b] {
            let v = pos[c] - origin;
            if v.norm() > best.norm() {
                best = v;
            }
        }
        // Walk down single-child chains if the direct child shares the same anchor.
        let mut cur = b;
        for _ in 0..4 {
            if best.norm() > 0.03 {
                break;
            }
            if children[cur].len() != 1 {
                break;
            }
            cur = children[cur][0];
            let v = pos[cur] - origin;
            if v.norm() > best.norm() {
                best = v;
            }
        }
        // Fallback to the body's inertial COM offset for leaf limbs (e.g. DR02 Std elbow).
        if best.norm() <= 0.03
            && let Some(ipos_list) = body_ipos
            && let Some(&ipos) = ipos_list.get(b)
        {
            let v = rot[b] * Vector3::from(ipos);
            if v.norm() > best.norm() {
                best = v;
            }
        }
        if best.norm() > 0.02 {
            limb_world[b] = Some(best.normalize());
        }
    }

    RestKinematics {
        pos,
        rot,
        axis_world,
        limb_world,
    }
}

/// Signed angle around unit `axis` that rotates `from_dir` onto `to_dir` in the
/// plane perpendicular to `axis`.
fn rest_angle_offset(
    axis: Vector3<f64>,
    from_dir: Vector3<f64>,
    to_dir: Vector3<f64>,
) -> Option<f64> {
    let a = axis.try_normalize(1e-9)?;
    let u_from = (from_dir - from_dir.dot(&a) * a).try_normalize(0.15)?;
    let u_to = (to_dir - to_dir.dot(&a) * a).try_normalize(0.15)?;
    Some(a.dot(&u_from.cross(&u_to)).atan2(u_from.dot(&u_to)))
}

#[derive(Clone, Copy, Debug)]
struct JointMap {
    g1_index: Option<usize>,
    sign: f64,
    zero_offset: f64,
    limit: [f64; 2],
    default: f64,
}

fn build_joint_mapping(
    g1: &Model,
    target: &Model,
    target_ipos: Option<&[[f64; 3]]>,
) -> Vec<JointMap> {
    let g1_rest = rest_kinematics(g1, None);
    let tgt_rest = rest_kinematics(target, target_ipos);
    let _ = (&g1_rest.pos, &tgt_rest.pos, &g1_rest.rot, &tgt_rest.rot);

    let g1_keys: Vec<Option<JointKey>> = g1
        .links
        .iter()
        .skip(1)
        .enumerate()
        .map(|(i, l)| canonical_joint_key(&l.joint, g1_rest.axis_world[i + 1].into()))
        .collect();

    target
        .links
        .iter()
        .skip(1)
        .enumerate()
        .map(|(j, link)| {
            let ta_w = tgt_rest.axis_world[j + 1];
            let key = canonical_joint_key(&link.joint, ta_w.into());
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
                let ga_w = g1_rest.axis_world[gi + 1];
                // For forearm twist (`elbow_yaw` -> G1 `wrist_roll`), align sign along the
                // forearm's own distal direction so straight-rest forearms (PM01 -Z) match
                // bent-rest forearms (G1 +X).
                if let Some(tk) = key
                    && tk.part == Part::Elbow
                    && tk.dof == Dof::Yaw
                    && let (Some(g_dir), Some(t_dir)) =
                        (g1_rest.limb_world[gi + 1], tgt_rest.limb_world[j + 1])
                {
                    let g_align = ga_w.dot(&g_dir);
                    let t_align = ta_w.dot(&t_dir);
                    if g_align.abs() > 0.25 && t_align.abs() > 0.25 {
                        return (g_align * t_align).signum();
                    }
                }
                let dot = ga_w.dot(&ta_w);
                if dot.abs() > 0.25 { dot.signum() } else { 1.0 }
            });
            let zero_offset = match (key, matched) {
                (Some(tk), Some(gi))
                    if matches!(
                        (tk.part, tk.dof),
                        (Part::Elbow, Dof::Single | Dof::Pitch) | (Part::Knee, _)
                    ) =>
                {
                    match (tgt_rest.limb_world[j + 1], g1_rest.limb_world[gi + 1]) {
                        (Some(t_limb), Some(g_limb)) => {
                            rest_angle_offset(ta_w, t_limb, g_limb).unwrap_or(0.0)
                        }
                        _ => 0.0,
                    }
                }
                _ => 0.0,
            };
            JointMap {
                g1_index: matched,
                sign,
                zero_offset,
                limit: link.limit,
                default: target.offset[j],
            }
        })
        .collect()
}

/// 3-DoF spherical-equivalent joint chain (e.g. left/right hip or shoulder) solved via
/// relative 3D rotation matching so arbitrary joint orders (pitch-roll-yaw vs
/// yaw-roll-pitch), static URDF frame offsets, and oblique/canted axes (RPO's 30°-canted
/// hip, PM01's 15°-canted hip & canted shoulder, A3's canted hip/shoulder) produce the
/// exact same 3D limb orientation as G1.
#[derive(Clone, Copy, Debug)]
struct Chain3D {
    g1_joints: [usize; 3],
    target_joints: [usize; 3],
    g1_rest_inv: UnitQuaternion<f64>,
    target_rest: UnitQuaternion<f64>,
}

fn find_part_chain(model: &Model, side: Side, part: Part) -> Option<[usize; 3]> {
    let mut indices = Vec::new();
    for (j, link) in model.links.iter().skip(1).enumerate() {
        if let Some(key) = canonical_joint_key(&link.joint, link.axis)
            && key.side == side
            && key.part == part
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
    let target_ipos: Vec<[f64; 3]> = engine_model.bodies.iter().skip(1).map(|b| b.ipos).collect();
    let mapping = build_joint_mapping(&g1, &target, Some(&target_ipos));
    let matched_joints = mapping.iter().filter(|m| m.g1_index.is_some()).count();
    let mut chains_3d = Vec::new();
    for part in [Part::Hip, Part::Shoulder] {
        for side in [Side::Left, Side::Right] {
            if let (Some(g1_joints), Some(target_joints)) = (
                find_part_chain(&g1, side, part),
                find_part_chain(&target, side, part),
            ) {
                let g1_rest_inv = chain_rotation(&g1, g1_joints, [0.0; 3]).inverse();
                let target_rest = chain_rotation(&target, target_joints, [0.0; 3]);
                chains_3d.push(Chain3D {
                    g1_joints,
                    target_joints,
                    g1_rest_inv,
                    target_rest,
                });
            }
        }
    }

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
                    Some(gi) => map.sign * g1_wxyz[7 + gi] + map.zero_offset,
                    None => map.default,
                };
                tgt_wxyz[7 + j] = raw_angle.clamp(map.limit[0], map.limit[1]);
            }
            // Refine 3-DoF hip and shoulder chains via relative-from-rest 3D rotation
            // matching (handles arbitrary joint orderings like RPO's yaw->roll->pitch,
            // static URDF rest quaternions, and canted/oblique axes).
            for chain in &chains_3d {
                let g1_ang = [
                    g1_wxyz[7 + chain.g1_joints[0]],
                    g1_wxyz[7 + chain.g1_joints[1]],
                    g1_wxyz[7 + chain.g1_joints[2]],
                ];
                let r_des = chain_rotation(&g1, chain.g1_joints, g1_ang)
                    * chain.g1_rest_inv
                    * chain.target_rest;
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

    #[test]
    fn straight_rest_elbow_computes_zero_offset_relative_to_g1_bent_rest() {
        let g1 = Model::new().expect("g1 model");
        let mut pm01_like = g1.clone();
        // Find left elbow link and orient its child (forearm) straight down -Z like PM01,
        // instead of G1's +X (90°-flexed) rest forearm.
        let elbow_link = pm01_like
            .links
            .iter()
            .position(|l| l.joint == "left_elbow_joint")
            .expect("left_elbow_joint");
        let child_link = pm01_like
            .links
            .iter()
            .position(|l| l.parent == elbow_link)
            .expect("elbow child");
        pm01_like.links[elbow_link].limit = [-2.195, 0.737];
        pm01_like.links[child_link].offset = [0.0138, 0.0098, -0.1547];

        let mapping = build_joint_mapping(&g1, &pm01_like, None);
        let m = mapping[elbow_link - 1];
        assert_eq!(m.g1_index, Some(elbow_link - 1));
        assert!((m.sign - 1.0).abs() < 1e-12);
        // Offset should be roughly -1.38 rad (-79 deg), NOT 0.0.
        assert!(
            m.zero_offset < -1.2 && m.zero_offset > -1.65,
            "unexpected elbow zero_offset: {}",
            m.zero_offset
        );
        // G1 T-pose (+1.41 rad) must map close to 0 (straight), never clamped backwards at +0.737.
        let tpose = (m.sign * 1.406 + m.zero_offset).clamp(m.limit[0], m.limit[1]);
        assert!(
            tpose.abs() < 0.25,
            "T-pose elbow should be near straight (0 rad), got {tpose}"
        );
        // G1 90-deg bent pose (0.0 rad) must map to negative flexion (~ -1.4 rad).
        let bent = (m.sign * 0.0 + m.zero_offset).clamp(m.limit[0], m.limit[1]);
        assert!(
            bent < -1.2 && bent > -1.65,
            "90-deg bent elbow should flex forward (~ -1.4 rad), got {bent}"
        );
    }

    #[test]
    fn world_frame_axis_flips_sign_through_rotated_parent_frame() {
        let g1 = Model::new().expect("g1 model");
        let mut rotated = g1.clone();
        // Rotate the elbow link's rest frame by 180 deg around Z so local +Y becomes world -Y.
        let elbow_link = rotated
            .links
            .iter()
            .position(|l| l.joint == "left_elbow_joint")
            .expect("left_elbow_joint");
        rotated.links[elbow_link].rotation = [0.0, 0.0, 0.0, 1.0];
        let mapping = build_joint_mapping(&g1, &rotated, None);
        assert!(
            (mapping[elbow_link - 1].sign + 1.0).abs() < 1e-12,
            "expected world-frame sign -1.0, got {}",
            mapping[elbow_link - 1].sign
        );
    }
}
