use nalgebra::{Matrix3, Quaternion, Rotation3, Unit, UnitQuaternion, Vector3};

use crate::error::{Error, Result};
use crate::model::{
    Camera, CameraMode, CameraProjection, EngineModel, default_cam_fovy, default_cam_ipd,
};

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedMjcfCamera {
    pub name: String,
    pub body_name: Option<String>,
    pub target_body_name: Option<String>,
    pub mode: CameraMode,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub fovy: f64,
    pub projection: CameraProjection,
    pub resolution: [u32; 2],
    pub sensorsize: [f64; 2],
    pub intrinsic: [f64; 4],
    pub ipd: f64,
}

fn find_tag_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    let mut idx = start;
    while idx < bytes.len() {
        let b = bytes[idx];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(semi) = after.find(';') {
            let entity = &after[1..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ => out.push_str(&after[..=semi]),
            }
            rest = &after[semi + 1..];
        } else {
            out.push_str(after);
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn parse_attrs(input: &str) -> Result<Vec<(&str, String)>> {
    let bytes = input.as_bytes();
    let mut attrs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let name = &input[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            return Err(Error::Invalid(format!(
                "malformed XML attribute near `{name}`"
            )));
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || (bytes[i] != b'"' && bytes[i] != b'\'') {
            return Err(Error::Invalid(format!(
                "expected quoted value for XML attribute `{name}`"
            )));
        }
        let quote = bytes[i];
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(Error::Invalid(format!(
                "unterminated quoted value for XML attribute `{name}`"
            )));
        }
        let val = unescape_xml(&input[val_start..i]);
        i += 1;
        attrs.push((name, val));
    }
    Ok(attrs)
}

fn parse_f64_array<const N: usize>(attr: &str, raw: &str) -> Result<[f64; N]> {
    let mut out = [0.0; N];
    let mut count = 0usize;
    for tok in raw.split_whitespace() {
        if count >= N {
            return Err(Error::Invalid(format!(
                "camera attribute `{attr}` expected {N} numbers, got `{raw}`"
            )));
        }
        let val: f64 = tok.parse().map_err(|_| {
            Error::Invalid(format!(
                "camera attribute `{attr}` has invalid float `{tok}`"
            ))
        })?;
        if !val.is_finite() {
            return Err(Error::Invalid(format!(
                "camera attribute `{attr}` must be finite, got `{tok}`"
            )));
        }
        out[count] = val;
        count += 1;
    }
    if count != N {
        return Err(Error::Invalid(format!(
            "camera attribute `{attr}` expected {N} numbers, got {count} in `{raw}`"
        )));
    }
    Ok(out)
}

fn parse_u32_array<const N: usize>(attr: &str, raw: &str) -> Result<[u32; N]> {
    let mut out = [0u32; N];
    let mut count = 0usize;
    for tok in raw.split_whitespace() {
        if count >= N {
            return Err(Error::Invalid(format!(
                "camera attribute `{attr}` expected {N} integers, got `{raw}`"
            )));
        }
        let val: u32 = tok.parse().map_err(|_| {
            Error::Invalid(format!(
                "camera attribute `{attr}` has invalid integer `{tok}`"
            ))
        })?;
        out[count] = val;
        count += 1;
    }
    if count != N {
        return Err(Error::Invalid(format!(
            "camera attribute `{attr}` expected {N} integers, got {count} in `{raw}`"
        )));
    }
    Ok(out)
}

fn parse_f64_scalar(attr: &str, raw: &str) -> Result<f64> {
    let val: f64 = raw.trim().parse().map_err(|_| {
        Error::Invalid(format!(
            "camera attribute `{attr}` has invalid float `{raw}`"
        ))
    })?;
    if !val.is_finite() {
        return Err(Error::Invalid(format!(
            "camera attribute `{attr}` must be finite, got `{raw}`"
        )));
    }
    Ok(val)
}

fn quat_to_wxyz(q: UnitQuaternion<f64>) -> [f64; 4] {
    [q.w, q.i, q.j, q.k]
}

fn parse_camera_mode(raw: &str) -> Result<CameraMode> {
    match raw.trim() {
        "fixed" => Ok(CameraMode::Fixed),
        "track" => Ok(CameraMode::Track),
        "trackcom" | "track_com" => Ok(CameraMode::TrackCom),
        "targetbody" | "target_body" => Ok(CameraMode::TargetBody),
        "targetbodycom" | "target_body_com" => Ok(CameraMode::TargetBodyCom),
        other => Err(Error::Invalid(format!("unknown camera mode `{other}`"))),
    }
}

fn quat_from_xyaxes(raw: &str) -> Result<[f64; 4]> {
    let v = parse_f64_array::<6>("xyaxes", raw)?;
    let x_raw = Vector3::new(v[0], v[1], v[2]);
    let x_norm = x_raw.norm();
    if x_norm <= 1e-12 {
        return Err(Error::Invalid(
            "camera `xyaxes` X axis must have non-zero length".into(),
        ));
    }
    let x = x_raw / x_norm;
    let y_raw = Vector3::new(v[3], v[4], v[5]);
    let y_orth = y_raw - x * x.dot(&y_raw);
    let y_norm = y_orth.norm();
    if y_norm <= 1e-12 {
        return Err(Error::Invalid(
            "camera `xyaxes` Y axis must not be collinear with X axis".into(),
        ));
    }
    let y = y_orth / y_norm;
    let z = x.cross(&y);
    let rot = Matrix3::from_columns(&[x, y, z]);
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rot));
    Ok(quat_to_wxyz(q))
}

fn quat_from_zaxis(raw: &str) -> Result<[f64; 4]> {
    let v = parse_f64_array::<3>("zaxis", raw)?;
    let z_raw = Vector3::new(v[0], v[1], v[2]);
    let z_norm = z_raw.norm();
    if z_norm <= 1e-12 {
        return Err(Error::Invalid(
            "camera `zaxis` must have non-zero length".into(),
        ));
    }
    let z_dir = z_raw / z_norm;
    let q = UnitQuaternion::rotation_between(&Vector3::z(), &z_dir).unwrap_or_else(|| {
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI)
    });
    Ok(quat_to_wxyz(q))
}

fn quat_from_euler(raw: &str, angle_rad: bool, eulerseq: [u8; 3]) -> Result<[f64; 4]> {
    let v = parse_f64_array::<3>("euler", raw)?;
    let mut q = UnitQuaternion::identity();
    for (&ch, &ang) in eulerseq.iter().zip(&v) {
        let rad = if angle_rad { ang } else { ang.to_radians() };
        let axis = match ch.to_ascii_lowercase() {
            b'x' => Vector3::x_axis(),
            b'y' => Vector3::y_axis(),
            _ => Vector3::z_axis(),
        };
        let qi = UnitQuaternion::from_axis_angle(&axis, rad);
        if ch.is_ascii_lowercase() {
            q *= qi;
        } else {
            q = qi * q;
        }
    }
    Ok(quat_to_wxyz(q))
}

fn quat_from_axisangle(raw: &str, angle_rad: bool) -> Result<[f64; 4]> {
    let v = parse_f64_array::<4>("axisangle", raw)?;
    let axis_raw = Vector3::new(v[0], v[1], v[2]);
    let norm = axis_raw.norm();
    if norm <= 1e-12 {
        return Err(Error::Invalid(
            "camera `axisangle` axis must have non-zero length".into(),
        ));
    }
    let rad = if angle_rad { v[3] } else { v[3].to_radians() };
    let q = UnitQuaternion::from_axis_angle(&Unit::new_normalize(axis_raw / norm), rad);
    Ok(quat_to_wxyz(q))
}

pub fn parse_mjcf_cameras(xml: &str) -> Result<Vec<ParsedMjcfCamera>> {
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    let mut angle_rad = false;
    let mut eulerseq = *b"xyz";
    let mut worldbody_depth = 0usize;
    let mut body_stack: Vec<Option<String>> = Vec::new();
    let mut cameras = Vec::new();

    while i < bytes.len() {
        let Some(rel_lt) = xml[i..].find('<') else {
            break;
        };
        i += rel_lt;
        let rest = &xml[i..];

        if rest.starts_with("<!--") {
            let Some(end) = rest.find("-->") else {
                return Err(Error::Invalid("unterminated XML comment".into()));
            };
            i += end + 3;
            continue;
        }
        if rest.starts_with("<?") {
            let Some(end) = rest.find("?>") else {
                return Err(Error::Invalid(
                    "unterminated XML processing instruction".into(),
                ));
            };
            i += end + 2;
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            let Some(end) = rest.find("]]>") else {
                return Err(Error::Invalid("unterminated XML CDATA section".into()));
            };
            i += end + 3;
            continue;
        }
        if rest.starts_with("<!") {
            let Some(gt) = find_tag_end(bytes, i + 2) else {
                return Err(Error::Invalid("unterminated XML declaration".into()));
            };
            i = gt + 1;
            continue;
        }

        let Some(gt) = find_tag_end(bytes, i + 1) else {
            return Err(Error::Invalid("unterminated XML tag".into()));
        };
        let raw_inner = xml[i + 1..gt].trim();
        i = gt + 1;

        if raw_inner.is_empty() {
            continue;
        }
        if let Some(closing) = raw_inner.strip_prefix('/') {
            match closing.trim() {
                "worldbody" => {
                    worldbody_depth = worldbody_depth.saturating_sub(1);
                }
                "body" if worldbody_depth > 0 => {
                    body_stack.pop();
                }
                _ => {}
            }
            continue;
        }

        let (body_slice, self_closing) = match raw_inner.strip_suffix('/') {
            Some(stripped) => (stripped.trim_end(), true),
            None => (raw_inner, false),
        };
        let (tag_name, attr_slice) = match body_slice.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => (&body_slice[..pos], &body_slice[pos..]),
            None => (body_slice, ""),
        };

        match tag_name {
            "compiler" => {
                for (k, v) in parse_attrs(attr_slice)? {
                    match k {
                        "angle" => match v.trim() {
                            "degree" => angle_rad = false,
                            "radian" => angle_rad = true,
                            other => {
                                return Err(Error::Invalid(format!(
                                    "unknown compiler angle `{other}`"
                                )));
                            }
                        },
                        "eulerseq" => {
                            let seq = v.trim().as_bytes();
                            if seq.len() != 3 || !seq.iter().all(|b| b"xyzXYZ".contains(b)) {
                                return Err(Error::Invalid(format!(
                                    "invalid compiler eulerseq `{v}`"
                                )));
                            }
                            eulerseq = [seq[0], seq[1], seq[2]];
                        }
                        _ => {}
                    }
                }
            }
            "worldbody" => {
                if !self_closing {
                    worldbody_depth += 1;
                }
            }
            "body" if worldbody_depth > 0 => {
                if !self_closing {
                    let attrs = parse_attrs(attr_slice)?;
                    let bname = attrs
                        .into_iter()
                        .find(|(k, _)| *k == "name")
                        .map(|(_, v)| v)
                        .filter(|v| !v.is_empty());
                    body_stack.push(bname);
                }
            }
            "camera" if worldbody_depth > 0 => {
                let attrs = parse_attrs(attr_slice)?;
                let mut name: Option<String> = None;
                let mut target_body_name: Option<String> = None;
                let mut mode = CameraMode::Fixed;
                let mut pos = [0.0; 3];
                let mut quat = [1.0, 0.0, 0.0, 0.0];
                let mut orient_count = 0usize;
                let mut fovy_attr: Option<f64> = None;
                let mut projection = CameraProjection::Perspective;
                let mut resolution = [0u32; 2];
                let mut sensorsize = [0.0; 2];
                let mut intrinsic = [0.0; 4];
                let mut used_focal_pixel = false;
                let mut ipd = default_cam_ipd();

                for (k, v) in attrs {
                    match k {
                        "name" => {
                            if !v.is_empty() {
                                name = Some(v);
                            }
                        }
                        "mode" => mode = parse_camera_mode(&v)?,
                        "target" => {
                            if !v.is_empty() {
                                target_body_name = Some(v);
                            }
                        }
                        "pos" => pos = parse_f64_array::<3>("pos", &v)?,
                        "quat" => {
                            orient_count += 1;
                            let q = parse_f64_array::<4>("quat", &v)?;
                            let norm =
                                (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                            if norm <= 1e-12 {
                                return Err(Error::Invalid(
                                    "camera `quat` must have non-zero norm".into(),
                                ));
                            }
                            let uq = UnitQuaternion::new_normalize(Quaternion::new(
                                q[0], q[1], q[2], q[3],
                            ));
                            quat = quat_to_wxyz(uq);
                        }
                        "xyaxes" => {
                            orient_count += 1;
                            quat = quat_from_xyaxes(&v)?;
                        }
                        "zaxis" => {
                            orient_count += 1;
                            quat = quat_from_zaxis(&v)?;
                        }
                        "euler" => {
                            orient_count += 1;
                            quat = quat_from_euler(&v, angle_rad, eulerseq)?;
                        }
                        "axisangle" => {
                            orient_count += 1;
                            quat = quat_from_axisangle(&v, angle_rad)?;
                        }
                        "fovy" => {
                            fovy_attr = Some(parse_f64_scalar("fovy", &v)?);
                        }
                        "orthographic" => match v.trim() {
                            "true" => projection = CameraProjection::Orthographic,
                            "false" => projection = CameraProjection::Perspective,
                            other => {
                                return Err(Error::Invalid(format!(
                                    "invalid camera `orthographic` value `{other}`"
                                )));
                            }
                        },
                        "projection" => match v.trim() {
                            "perspective" => projection = CameraProjection::Perspective,
                            "orthographic" => projection = CameraProjection::Orthographic,
                            other => {
                                return Err(Error::Invalid(format!(
                                    "invalid camera `projection` value `{other}`"
                                )));
                            }
                        },
                        "resolution" => resolution = parse_u32_array::<2>("resolution", &v)?,
                        "sensorsize" => {
                            sensorsize = parse_f64_array::<2>("sensorsize", &v)?;
                            if sensorsize[0] < 0.0 || sensorsize[1] < 0.0 {
                                return Err(Error::Invalid(format!(
                                    "camera `sensorsize` must be >= 0, got {sensorsize:?}"
                                )));
                            }
                        }
                        "focal" | "focalpixel" => {
                            let f = parse_f64_array::<2>(k, &v)?;
                            if f[0] < 0.0 || f[1] < 0.0 {
                                return Err(Error::Invalid(format!(
                                    "camera `{k}` must be >= 0, got {f:?}"
                                )));
                            }
                            intrinsic[0] = f[0];
                            intrinsic[1] = f[1];
                            used_focal_pixel = k == "focalpixel";
                        }
                        "principal" | "principalpixel" => {
                            let p = parse_f64_array::<2>(k, &v)?;
                            intrinsic[2] = p[0];
                            intrinsic[3] = p[1];
                        }
                        "ipd" => {
                            ipd = parse_f64_scalar("ipd", &v)?;
                            if ipd < 0.0 {
                                return Err(Error::Invalid(format!(
                                    "camera `ipd` must be >= 0, got {ipd}"
                                )));
                            }
                        }
                        _ => {}
                    }
                }

                if orient_count > 1 {
                    return Err(Error::Invalid(
                        "camera cannot specify multiple orientation attributes".into(),
                    ));
                }

                let fovy = match fovy_attr {
                    Some(v) => v,
                    None if projection == CameraProjection::Perspective && intrinsic[1] > 0.0 => {
                        if !used_focal_pixel && sensorsize[1] > 0.0 {
                            2.0 * (sensorsize[1] / (2.0 * intrinsic[1])).atan().to_degrees()
                        } else if resolution[1] > 0 {
                            2.0 * (f64::from(resolution[1]) / (2.0 * intrinsic[1]))
                                .atan()
                                .to_degrees()
                        } else {
                            default_cam_fovy()
                        }
                    }
                    None => default_cam_fovy(),
                };
                if !fovy.is_finite() || fovy <= 0.0 {
                    return Err(Error::Invalid(format!(
                        "camera `fovy` must be > 0, got {fovy}"
                    )));
                }
                if projection == CameraProjection::Perspective && fovy >= 180.0 {
                    return Err(Error::Invalid(format!(
                        "camera `fovy` must be < 180 for perspective projection, got {fovy}"
                    )));
                }

                let cam_name = name.unwrap_or_else(|| format!("camera_{}", cameras.len()));
                let body_name = match body_stack.last() {
                    None => None,
                    Some(Some(bname)) => Some(bname.clone()),
                    Some(None) => {
                        return Err(Error::Invalid(format!(
                            "camera `{cam_name}` is nested inside an unnamed <body>"
                        )));
                    }
                };
                cameras.push(ParsedMjcfCamera {
                    name: cam_name,
                    body_name,
                    target_body_name,
                    mode,
                    pos,
                    quat,
                    fovy,
                    projection,
                    resolution,
                    sensorsize,
                    intrinsic,
                    ipd,
                });
            }
            _ => {}
        }
    }

    Ok(cameras)
}

pub fn attach_mjcf_cameras(model: &mut EngineModel, xml: &str) -> Result<usize> {
    let parsed = parse_mjcf_cameras(xml)?;
    let count = parsed.len();
    let resolve_body = |model: &EngineModel, target: &str| -> Option<usize> {
        model.body_id(target).or_else(|| {
            model
                .bodies
                .iter()
                .position(|b| b.name.rsplit('/').next() == Some(target))
        })
    };
    for cam in parsed {
        let body = match cam.body_name.as_deref() {
            None => 0,
            Some(bname) => resolve_body(model, bname).ok_or_else(|| {
                Error::Invalid(format!(
                    "camera `{}` references unknown body `{bname}`",
                    cam.name
                ))
            })?,
        };
        let target_body = match cam.target_body_name.as_deref() {
            None => None,
            Some(tname) => Some(resolve_body(model, tname).ok_or_else(|| {
                Error::Invalid(format!(
                    "camera `{}` references unknown target body `{tname}`",
                    cam.name
                ))
            })?),
        };
        model.mount_camera(Camera {
            name: cam.name,
            body,
            mode: cam.mode,
            target_body,
            pos: cam.pos,
            quat: cam.quat,
            fovy: cam.fovy,
            projection: cam.projection,
            resolution: cam.resolution,
            sensorsize: cam.sensorsize,
            intrinsic: cam.intrinsic,
            ipd: cam.ipd,
        });
    }
    Ok(count)
}
