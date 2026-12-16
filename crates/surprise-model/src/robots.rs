//! Native multi-robot preset catalog and asset exporters for all supported robots:
//! G1 (29 DoF), RP1 (28 DoF), RPO (23 DoF), DR02 Std (21 DoF), DR02 Pro (31 DoF),
//! A3 T2.5 (31 DoF), PM01 (24 DoF URDF), and Mondo Robotics Beni (7 DoF wheel-legged).

#[cfg(feature = "mujoco")]
use std::collections::BTreeMap;
#[cfg(feature = "mujoco")]
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{Error, Result};
#[cfg(feature = "mujoco")]
use crate::export::{
    ExportOptions, ensure_floor_plane, export_mjcf_str, preprocess_mjcf_strip_visual_meshes,
    preprocess_urdf_for_mujoco,
};
use crate::model::EngineModel;
#[cfg(feature = "mujoco")]
use crate::model::{GeomType, JointType};

/// Canonical robot identifiers natively supported by `surprise-mimic`.
pub const KNOWN_ROBOTS: &[&str] = &[
    "g1",
    "rp1",
    "rpo",
    "dr02_std",
    "dr02_pro",
    "a3",
    "pm01",
    "beni",
    "serialleg",
];

/// Metadata describing how a known robot is imported from a vendor asset root.
#[derive(Clone, Copy, Debug)]
pub struct RobotPreset {
    pub id: &'static str,
    pub display_name: &'static str,
    pub expected_dof: usize,
    pub com_body: &'static str,
    pub relative_asset: &'static str,
}

/// Look up a built-in humanoid robot preset by identifier (case-insensitive).
pub fn preset(id: &str) -> Option<RobotPreset> {
    match id.to_ascii_lowercase().as_str() {
        "g1" => Some(RobotPreset {
            id: "g1",
            display_name: "Unitree G1",
            expected_dof: 29,
            com_body: "torso_link",
            relative_asset: "crates/surprise-model/tests/fixtures/g1_mjx_feet.xml",
        }),
        "rp1" => Some(RobotPreset {
            id: "rp1",
            display_name: "RoboParty RP1",
            expected_dof: 28,
            com_body: "waist_yaw_link",
            relative_asset: "rp1/mjcf/rp1_flat.xml",
        }),
        "rpo" => Some(RobotPreset {
            id: "rpo",
            display_name: "RoboParty RPO",
            expected_dof: 23,
            com_body: "torso_link",
            relative_asset: "rpo/mjcf/rpo.xml",
        }),
        "dr02_std" | "dr02-std" | "dr02" => Some(RobotPreset {
            id: "dr02_std",
            display_name: "DEEP Robotics DR02 Standard",
            expected_dof: 21,
            com_body: "body",
            relative_asset: "dr02/mjcf/DR02_std.xml",
        }),
        "dr02_pro" | "dr02-pro" => Some(RobotPreset {
            id: "dr02_pro",
            display_name: "DEEP Robotics DR02 Pro",
            expected_dof: 31,
            com_body: "body",
            relative_asset: "dr02/mjcf/DR02_pro.xml",
        }),
        "a3" | "a3_t2d5" => Some(RobotPreset {
            id: "a3",
            display_name: "AgiBot A3 T2.5",
            expected_dof: 31,
            com_body: "torso_Link",
            relative_asset: "a3/mjcf/a3_t2d5.xml",
        }),
        "pm01" => Some(RobotPreset {
            id: "pm01",
            display_name: "EngineAI PM01",
            expected_dof: 24,
            com_body: "LINK_TORSO_YAW",
            relative_asset: "pm01/serial_pm01_edu.urdf",
        }),
        "beni" | "open_beni" | "open-beni" => Some(RobotPreset {
            id: "beni",
            display_name: "Mondo Robotics Beni",
            expected_dof: 7,
            com_body: "base_link",
            relative_asset: "beni/mjcf/beni.xml",
        }),
        "serialleg" | "se3" | "se3_rl" | "se3-rl" => Some(RobotPreset {
            id: "serialleg",
            display_name: "SE3 SerialLeg Closed-Chain Wheel-Legged",
            expected_dof: 6,
            com_body: "base_link",
            relative_asset: "serialleg/mjcf/serialleg_closed_chain_v3_train_obb_trim.xml",
        }),
        _ => None,
    }
}

/// Inject capsule foot colliders right before the closing `</body>` tag of `body_name`.
#[cfg(feature = "mujoco")]
#[allow(clippy::too_many_arguments)]
fn inject_foot_capsules_into_body(
    xml: &str,
    body_name: &str,
    prefix: &str,
    z_center: f64,
    radius: f64,
    x_lo: f64,
    x_hi: f64,
    ys: &[f64],
) -> (String, Vec<String>) {
    let needle = format!("name=\"{body_name}\"");
    let Some(start) = xml.find(&needle) else {
        return (xml.to_owned(), Vec::new());
    };
    let Some(close_rel) = xml[start..].find("</body>") else {
        return (xml.to_owned(), Vec::new());
    };
    let insert_at = start + close_rel;
    let mut geoms = String::new();
    let mut names = Vec::new();
    for (idx, &y) in ys.iter().enumerate() {
        let name = format!("{prefix}{}_collision", idx + 1);
        let _ = writeln!(
            geoms,
            "      <geom name=\"{name}\" type=\"capsule\" contype=\"1\" conaffinity=\"1\" condim=\"3\" friction=\"0.8 0.005 0.0001\" solref=\"0.01 1\" size=\"{radius}\" fromto=\"{x_lo} {y} {z_center} {x_hi} {y} {z_center}\"/>"
        );
        names.push(name);
    }
    let mut out = String::with_capacity(xml.len() + geoms.len());
    out.push_str(&xml[..insert_at]);
    out.push_str(&geoms);
    out.push_str(&xml[insert_at..]);
    (out, names)
}

/// Assign explicit names to unnamed box foot geoms inside `body_name` (used by DR02).
#[cfg(feature = "mujoco")]
fn name_foot_geom_in_body(xml: &str, body_name: &str, geom_name: &str) -> String {
    let needle = format!("name=\"{body_name}\"");
    let Some(start) = xml.find(&needle) else {
        return xml.to_owned();
    };
    let Some(close_rel) = xml[start..].find("</body>") else {
        return xml.to_owned();
    };
    let slice = &xml[start..start + close_rel];
    if let Some(gpos) = slice.find("<geom ")
        && !slice[gpos..].starts_with("<geom name=")
    {
        let insert_at = start + gpos + "<geom ".len();
        let mut out = String::with_capacity(xml.len() + geom_name.len() + 10);
        out.push_str(&xml[..insert_at]);
        let _ = write!(out, "name=\"{geom_name}\" ");
        out.push_str(&xml[insert_at..]);
        return out;
    }
    xml.to_owned()
}

/// Extract per-joint `<limit effort="..."/>` values from a URDF string.
#[cfg(feature = "mujoco")]
fn parse_urdf_joint_efforts(urdf: &str) -> BTreeMap<String, f64> {
    let mut efforts = BTreeMap::new();
    let mut rest = urdf;
    while let Some(pos) = rest.find("<joint ") {
        let after = &rest[pos..];
        let Some(end) = after.find("</joint>") else {
            break;
        };
        let block = &after[..end];
        if let Some(name) = extract_attr(block, "name")
            && let Some(lim_pos) = block.find("<limit ")
            && let Some(eff_str) = extract_attr(&block[lim_pos..], "effort")
            && let Ok(eff) = eff_str.parse::<f64>()
            && eff > 0.0
        {
            efforts.insert(name.to_owned(), eff);
        }
        rest = &after[end + "</joint>".len()..];
    }
    efforts
}

#[cfg(feature = "mujoco")]
fn extract_attr<'a>(snippet: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = snippet.find(&needle)? + needle.len();
    let end = snippet[start..].find('"')?;
    Some(&snippet[start..start + end])
}

/// Specification for injecting a bank of parallel foot contact capsules into a body.
#[cfg(feature = "mujoco")]
#[derive(Clone, Copy, Debug)]
pub struct FootCapsuleSpec<'a> {
    pub body_name: &'a str,
    pub prefix: &'a str,
    pub z_center: f64,
    pub radius: f64,
    pub x_lo: f64,
    pub x_hi: f64,
    pub ys: &'a [f64],
}

/// Convert a URDF-only humanoid (e.g. EngineAI PM01) into a complete floating-base
/// MJCF scene with a ground plane, `<freejoint/>`, foot contact capsules, and
/// effort-limited `<motor>` actuators for all revolute joints, then run the
/// standard `export_mjcf_str` pipeline.
#[cfg(feature = "mujoco")]
pub fn export_urdf_floating_humanoid(
    urdf_path: &Path,
    options: &ExportOptions,
    foot_specs: &[FootCapsuleSpec<'_>],
    standing_z: f64,
) -> Result<EngineModel> {
    let raw_urdf = std::fs::read_to_string(urdf_path)?;
    let efforts = parse_urdf_joint_efforts(&raw_urdf);
    let cleaned_urdf = preprocess_urdf_for_mujoco(urdf_path)?;
    let raw_mj = mujoco_rs::wrappers::mj_model::MjModel::from_xml_string(&cleaned_urdf)
        .map_err(|e| Error::Mujoco(e.to_string()))?;
    let raw_opts = ExportOptions {
        robot: options.robot.clone(),
        com_body: options.com_body.clone(),
        timestep: options.timestep,
        substeps: options.substeps,
        ..Default::default()
    };
    let mut base = EngineModel::from_mujoco(&raw_mj, urdf_path.display().to_string(), &raw_opts)?;
    // Set root body standing height and inject freejoint + actuators + floor into MJCF.
    if base.bodies.len() > 1 {
        base.bodies[1].pos[2] = standing_z;
    }
    // Emit a self-contained MJCF with a freejoint on body 1, floor plane, and motors.
    let mut xml = emit_floating_mjcf_from_urdf_model(&base, &efforts);
    let mut foot_names = options.foot_geoms.clone();
    for spec in foot_specs {
        let (next_xml, added) = inject_foot_capsules_into_body(
            &xml,
            spec.body_name,
            spec.prefix,
            spec.z_center,
            spec.radius,
            spec.x_lo,
            spec.x_hi,
            spec.ys,
        );
        xml = next_xml;
        for name in added {
            if !foot_names.contains(&name) {
                foot_names.push(name);
            }
        }
    }
    let mut final_opts = options.clone();
    final_opts.foot_geoms = foot_names;
    export_mjcf_str(&xml, urdf_path.display().to_string(), &final_opts)
}

#[cfg(feature = "mujoco")]
fn emit_floating_mjcf_from_urdf_model(
    model: &EngineModel,
    efforts: &BTreeMap<String, f64>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "<mujoco model=\"{}\">", model.robot);
    let _ = writeln!(
        out,
        "  <compiler angle=\"radian\" balanceinertia=\"true\"/>"
    );
    let _ = writeln!(
        out,
        "  <option timestep=\"{}\" integrator=\"implicitfast\" iterations=\"5\" ls_iterations=\"8\"><flag eulerdamp=\"disable\"/></option>",
        model.options.timestep
    );
    let _ = writeln!(out, "  <default>");
    let _ = writeln!(out, "    <joint armature=\"0.01\" damping=\"0.1\"/>");
    let _ = writeln!(out, "  </default>");
    let _ = writeln!(out, "  <worldbody>");
    let _ = writeln!(
        out,
        "    <geom name=\"floor\" type=\"plane\" size=\"0 0 0.05\" condim=\"3\" contype=\"1\" conaffinity=\"1\" friction=\"0.8 0.005 0.0001\"/>"
    );
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); model.bodies.len()];
    for b in 1..model.bodies.len() {
        children[model.bodies[b].parent].push(b);
    }
    for &root in &children[0] {
        write_urdf_body(&mut out, model, &children, root, true, 4);
    }
    let _ = writeln!(out, "  </worldbody>");
    let _ = writeln!(out, "  <actuator>");
    for j in &model.joints {
        if j.kind == JointType::Hinge || j.kind == JointType::Slide {
            let eff = efforts.get(&j.name).copied().unwrap_or(88.0);
            let _ = writeln!(
                out,
                "    <motor name=\"{}_motor\" joint=\"{}\" gear=\"1\" ctrllimited=\"true\" ctrlrange=\"-{} {}\"/>",
                j.name, j.name, eff, eff
            );
        }
    }
    let _ = writeln!(out, "  </actuator>");
    let _ = writeln!(out, "</mujoco>");
    out
}

#[cfg(feature = "mujoco")]
fn write_urdf_body(
    out: &mut String,
    model: &EngineModel,
    children: &[Vec<usize>],
    b: usize,
    is_root: bool,
    indent: usize,
) {
    let pad = " ".repeat(indent);
    let body = &model.bodies[b];
    let _ = writeln!(
        out,
        "{pad}<body name=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\">",
        body.name,
        body.pos[0],
        body.pos[1],
        body.pos[2],
        body.quat[0],
        body.quat[1],
        body.quat[2],
        body.quat[3]
    );
    if body.mass > 0.0 {
        let _ = writeln!(
            out,
            "{pad}  <inertial pos=\"{} {} {}\" quat=\"{} {} {} {}\" mass=\"{}\" diaginertia=\"{} {} {}\"/>",
            body.ipos[0],
            body.ipos[1],
            body.ipos[2],
            body.iquat[0],
            body.iquat[1],
            body.iquat[2],
            body.iquat[3],
            body.mass,
            body.inertia[0].max(1e-7),
            body.inertia[1].max(1e-7),
            body.inertia[2].max(1e-7),
        );
    }
    if is_root {
        let _ = writeln!(out, "{pad}  <freejoint name=\"root_freejoint\"/>");
    }
    for j in model.joints.iter().filter(|j| j.body == b) {
        if j.kind == JointType::Hinge {
            let lim = if j.limited {
                format!(" limited=\"true\" range=\"{} {}\"", j.range[0], j.range[1])
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "{pad}  <joint name=\"{}\" type=\"hinge\" pos=\"{} {} {}\" axis=\"{} {} {}\"{lim}/>",
                j.name, j.pos[0], j.pos[1], j.pos[2], j.axis[0], j.axis[1], j.axis[2]
            );
        }
    }
    for g in model.geoms.iter().filter(|g| g.body == b) {
        let kind_size = match g.kind {
            GeomType::Sphere => Some(("sphere", format!("{}", g.size[0]))),
            GeomType::Capsule => Some(("capsule", format!("{} {}", g.size[0], g.size[1]))),
            GeomType::Cylinder => Some(("cylinder", format!("{} {}", g.size[0], g.size[1]))),
            GeomType::Box => Some(("box", format!("{} {} {}", g.size[0], g.size[1], g.size[2]))),
            _ => None,
        };
        if let Some((kind, size)) = kind_size {
            let _ = writeln!(
                out,
                "{pad}  <geom name=\"{}\" type=\"{kind}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" size=\"{size}\" contype=\"0\" conaffinity=\"0\"/>",
                g.name, g.pos[0], g.pos[1], g.pos[2], g.quat[0], g.quat[1], g.quat[2], g.quat[3]
            );
        }
    }
    for &child in &children[b] {
        write_urdf_body(out, model, children, child, false, indent + 2);
    }
    let _ = writeln!(out, "{pad}</body>");
}

/// Remove all `<tag ...>...</tag>` blocks from an XML snippet.
#[cfg(feature = "mujoco")]
fn strip_xml_block(xml: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find(&open) {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        if let Some(end) = after.find(&close) {
            rest = &after[end + close.len()..];
        } else {
            out.push_str(after);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Remove self-closing tags starting with `prefix` whose contents contain `needle`.
#[cfg(feature = "mujoco")]
fn strip_self_closing_tag(xml: &str, prefix: &str, needle: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find(prefix) {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        let Some(end) = after.find("/>") else {
            out.push_str(after);
            return out;
        };
        let tag = &after[..end + 2];
        if !tag.contains(needle) {
            out.push_str(tag);
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    out
}

/// Preprocess Open-Beni's vendor MJCF for `ForestEngine` export:
/// - strips external `<asset>` texture/material tags and visual meshes;
/// - removes the mechanical `head_roll_joint` (`±0.05 rad`) and renames
///   `head_intermediate` -> `head` / `head` -> `head_gimbal` so `fusestatic`
///   merges the `1e-9`-mass intermediate body with the real head inertia;
/// - zeroes `joint.ref` (`0.3` / `0.5`) to match `beni_robot.py`'s encoder zero;
/// - names the wheel cylinder collision geoms `LW_collision` / `RW_collision`;
/// - replaces the 22 overlapping XML actuators with one actuator per controlled joint
///   (subsequently parameterized as position PD or wheel velocity servos from `beni.toml`).
#[cfg(feature = "mujoco")]
fn preprocess_beni_mjcf(path: &Path) -> Result<String> {
    let xml = preprocess_mjcf_strip_visual_meshes(path)?;
    let xml = strip_xml_block(&xml, "asset");
    let xml = strip_xml_block(&xml, "actuator");
    let xml = strip_self_closing_tag(&xml, "<joint ", "name=\"head_roll_joint\"");
    let xml = xml
        .replace("<body name=\"head\" ", "<body name=\"head_gimbal\" ")
        .replace("<body name=\"head_intermediate\" ", "<body name=\"head\" ")
        .replace(" ref=\"0.3\"", "")
        .replace(" ref=\"0.5\"", "");
    let xml = name_foot_geom_in_body(&xml, "LW_Link", "LW_collision");
    let xml = name_foot_geom_in_body(&xml, "RW_Link", "RW_collision");
    let xml = ensure_floor_plane(&xml);
    let actuators = concat!(
        "  <actuator>\n",
        "    <motor name=\"head_yaw_joint_act\" joint=\"head_yaw_joint\" gear=\"1\"/>\n",
        "    <motor name=\"L1_act\" joint=\"L1\" gear=\"1\"/>\n",
        "    <motor name=\"L2_act\" joint=\"L2\" gear=\"1\"/>\n",
        "    <motor name=\"LW_act\" joint=\"LW\" gear=\"1\"/>\n",
        "    <motor name=\"R1_act\" joint=\"R1\" gear=\"1\"/>\n",
        "    <motor name=\"R2_act\" joint=\"R2\" gear=\"1\"/>\n",
        "    <motor name=\"RW_act\" joint=\"RW\" gear=\"1\"/>\n",
        "  </actuator>\n",
        "</mujoco>",
    );
    Ok(xml.replace("</mujoco>", actuators))
}

/// Preprocess SE3 SerialLeg closed-chain MJCF for flat-ground `ForestEngine` export:
/// - strips external `<asset>` mesh/texture tags and all `type="mesh"` geoms (all body
///   inertias are explicitly specified in XML, and flat-ground wheel contacts use analytic
///   `l_wheel_Link_collision_0` / `r_wheel_Link_collision_0` cylinders);
/// - removes `material="grid"` on the floor plane after stripping `<asset>`;
/// - injects the 6 joint motors (`lf0`, `l_drive_bar`, `rf0`, `r_drive_bar`, `l_wheel`,
///   `r_wheel`) alongside the existing 2 constant-bias 300 N knee gas-spring tendon actuators.
#[cfg(feature = "mujoco")]
fn preprocess_serialleg_mjcf(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)?;
    let xml = strip_xml_block(&raw, "asset");
    let mut filtered = String::with_capacity(xml.len());
    for line in xml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("<geom ") && trimmed.contains("type=\"mesh\"") {
            continue;
        }
        filtered.push_str(&line.replace(" material=\"grid\"", ""));
        filtered.push('\n');
    }
    let xml = ensure_floor_plane(&filtered);
    let motors = concat!(
        "    <motor name=\"lf0_Joint_motor\" joint=\"lf0_Joint\" gear=\"1\"/>\n",
        "    <motor name=\"l_drive_bar_Joint_motor\" joint=\"l_drive_bar_Joint\" gear=\"1\"/>\n",
        "    <motor name=\"rf0_Joint_motor\" joint=\"rf0_Joint\" gear=\"1\"/>\n",
        "    <motor name=\"r_drive_bar_Joint_motor\" joint=\"r_drive_bar_Joint\" gear=\"1\"/>\n",
        "    <motor name=\"l_wheel_Joint_motor\" joint=\"l_wheel_Joint\" gear=\"1\"/>\n",
        "    <motor name=\"r_wheel_Joint_motor\" joint=\"r_wheel_Joint\" gear=\"1\"/>\n",
        "  </actuator>",
    );
    if !xml.contains("</actuator>") {
        return Err(Error::Invalid(
            "serialleg MJCF expected an <actuator> block containing knee gas springs".into(),
        ));
    }
    Ok(xml.replacen("</actuator>", motors, 1))
}

/// Export any of the 8 natively supported robots (`g1`, `rp1`, `rpo`,
/// `dr02_std`, `dr02_pro`, `a3`, `pm01`, `beni`) from `assets_root` (typically
/// `assets/robots`) into a validated, ForestEngine-ready [`EngineModel`], driven
/// by `configs/robots/<id>.toml`.
#[cfg(feature = "mujoco")]
pub fn export_known_robot(robot_id: &str, assets_root: &Path) -> Result<EngineModel> {
    let p = preset(robot_id).ok_or_else(|| {
        Error::Invalid(format!(
            "unknown robot preset {robot_id:?}; expected one of {:?}",
            KNOWN_ROBOTS
        ))
    })?;
    let profile = crate::profile::RobotProfile::load_for_robot(p.id)?.ok_or_else(|| {
        Error::Invalid(format!(
            "missing declarative robot profile configs/robots/{}.toml",
            p.id
        ))
    })?;
    let opts = profile.to_export_options();
    match p.id {
        "g1" => {
            let rel = &profile.robot.relative_asset;
            let path = if assets_root.join(rel).exists() {
                assets_root.join(rel)
            } else if Path::new(rel).exists() {
                Path::new(rel).to_path_buf()
            } else {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/g1_mjx_feet.xml")
            };
            crate::export::export_mjcf(&path, &opts)
        }
        "rp1" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = ensure_floor_plane(&preprocess_mjcf_strip_visual_meshes(&path)?);
            export_mjcf_str(&xml, path.display().to_string(), &opts)
        }
        "rpo" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = ensure_floor_plane(&preprocess_mjcf_strip_visual_meshes(&path)?);
            // RPO vendor MJCF has only STL mesh geoms; place 3 foot capsules per foot matching
            // standing ankle height (base_link z=0.75, ankle z=0.041 -> sole z=-0.041).
            let (xml, l_feet) = inject_foot_capsules_into_body(
                &xml,
                "left_ankle_roll_link",
                "left_foot",
                -0.031,
                0.010,
                -0.065,
                0.105,
                &[-0.025, 0.0, 0.025],
            );
            let (xml, r_feet) = inject_foot_capsules_into_body(
                &xml,
                "right_ankle_roll_link",
                "right_foot",
                -0.031,
                0.010,
                -0.065,
                0.105,
                &[-0.025, 0.0, 0.025],
            );
            let mut opts = opts;
            if opts.foot_geoms.is_empty() {
                opts.foot_geoms = l_feet.into_iter().chain(r_feet).collect();
            }
            export_mjcf_str(&xml, path.display().to_string(), &opts)
        }
        "dr02_std" | "dr02_pro" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = ensure_floor_plane(&preprocess_mjcf_strip_visual_meshes(&path)?);
            let xml = name_foot_geom_in_body(&xml, "left_ankle_x_link", "left_foot_collision");
            let xml = name_foot_geom_in_body(&xml, "right_ankle_x_link", "right_foot_collision");
            let mut model = export_mjcf_str(&xml, path.display().to_string(), &opts)?;
            // Vendor DR02 MJCF starts base_link at z=0; lift standing init pose above floor.
            if model.init_qpos.len() > 2 && model.init_qpos[2] < 0.2 {
                model.init_qpos[2] = 0.905;
            }
            Ok(model)
        }
        "a3" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = ensure_floor_plane(&preprocess_mjcf_strip_visual_meshes(&path)?);
            export_mjcf_str(&xml, path.display().to_string(), &opts)
        }
        "pm01" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            // PM01 URDF defines J_FIXED_FOOT_L/R at z=-0.04631 below LINK_ANKLE_ROLL_L/R,
            // and leg chain sum is ~0.775m -> standing base_link height ~0.822m.
            export_urdf_floating_humanoid(
                &path,
                &opts,
                &[
                    FootCapsuleSpec {
                        body_name: "LINK_ANKLE_ROLL_L",
                        prefix: "left_foot",
                        z_center: -0.03631,
                        radius: 0.010,
                        x_lo: -0.065,
                        x_hi: 0.105,
                        ys: &[-0.025, 0.0, 0.025],
                    },
                    FootCapsuleSpec {
                        body_name: "LINK_ANKLE_ROLL_R",
                        prefix: "right_foot",
                        z_center: -0.03631,
                        radius: 0.010,
                        x_lo: -0.065,
                        x_hi: 0.105,
                        ys: &[-0.025, 0.0, 0.025],
                    },
                ],
                0.822,
            )
        }
        "beni" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = preprocess_beni_mjcf(&path)?;
            let mut model = export_mjcf_str(&xml, path.display().to_string(), &opts)?;
            // Place Beni in its nominal standing pose (base z = 0.112 m, L1/R1 = 0.3, L2/R2 = 0.5).
            if model.init_qpos.len() > 2 && model.init_qpos[2] < 0.05 {
                model.init_qpos[2] = 0.112;
            }
            for joint in &model.joints {
                if let Some(&q0) = profile.tracking.default_pose.get(&joint.name)
                    && joint.qposadr < model.init_qpos.len()
                {
                    model.init_qpos[joint.qposadr] = q0;
                }
            }
            Ok(model)
        }
        "serialleg" => {
            let path = assets_root.join(&profile.robot.relative_asset);
            let xml = preprocess_serialleg_mjcf(&path)?;
            export_mjcf_str(&xml, path.display().to_string(), &opts)
        }
        _ => Err(Error::Invalid(format!("unhandled robot preset {}", p.id))),
    }
}

#[cfg(not(feature = "mujoco"))]
pub fn export_known_robot(_robot_id: &str, _assets_root: &Path) -> Result<EngineModel> {
    Err(Error::MujocoDisabled(
        "build surprise-model with --features mujoco",
    ))
}
