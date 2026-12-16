//! Analytical collision detection for explicit [`ContactPair`]s, matching
//! MuJoCo's contact frame, sign, and distance conventions:
//! - `dist < 0` means penetration (`margin - gap` controls inclusion);
//! - `frame[0]` is the contact normal pointing from `geom1` toward `geom2`;
//! - `frame[1]` and `frame[2]` form a right-handed orthonormal tangent basis.

use nalgebra::{Matrix3, Vector3};
use surprise_model::{EngineModel, Geom, GeomType, HFieldData};

use crate::kinematics::{Kinematics, rows_to_mat3, vec3};

/// A detected contact point ready for constraint assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct Contact {
    pub pair_idx: usize,
    pub geom1: usize,
    pub geom2: usize,
    pub body1: usize,
    pub body2: usize,
    /// Contact point in world coordinates (midpoint between surface points).
    pub pos: [f64; 3],
    /// Orthonormal contact frame: `[normal, tangent1, tangent2]`.
    pub frame: [[f64; 3]; 3],
    /// Signed distance (`< 0` = penetrating).
    pub dist: f64,
    pub dim: i32,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub gap: f64,
}

/// Construct MuJoCo's canonical orthonormal frame `[n, t1, t2]` from unit normal `n`.
pub fn make_frame(normal: Vector3<f64>) -> [[f64; 3]; 3] {
    let n = normal.normalize();
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    let ref_axis = if ax <= ay && ax <= az {
        Vector3::x()
    } else if ay <= az {
        Vector3::y()
    } else {
        Vector3::z()
    };
    let t1 = (ref_axis - n * n.dot(&ref_axis)).normalize();
    let t2 = n.cross(&t1);
    [[n.x, n.y, n.z], [t1.x, t1.y, t1.z], [t2.x, t2.y, t2.z]]
}

#[derive(Clone, Copy)]
struct RawContact {
    pos: Vector3<f64>,
    normal: Vector3<f64>,
    dist: f64,
}

/// Detect all active contacts across the model's explicit contact pairs.
pub fn detect_contacts(model: &EngineModel, kin: &Kinematics, friction_scale: f64) -> Vec<Contact> {
    let mut out = Vec::new();
    if (model.options.disableflags & (1 << 4)) != 0 {
        return out;
    }

    for (pair_idx, pair) in model.pairs.iter().enumerate() {
        let g1 = &model.geoms[pair.geom1];
        let g2 = &model.geoms[pair.geom2];
        let p1 = vec3(kin.geom_xpos[pair.geom1]);
        let r1 = rows_to_mat3(kin.geom_xmat[pair.geom1]);
        let p2 = vec3(kin.geom_xpos[pair.geom2]);
        let r2 = rows_to_mat3(kin.geom_xmat[pair.geom2]);
        let margin = pair.margin;

        let mut raw = Vec::with_capacity(4);
        collide_pair(model, g1, p1, r1, g2, p2, r2, margin, &mut raw);

        let mut friction = pair.friction;
        if friction_scale != 1.0 {
            for f in &mut friction {
                *f *= friction_scale;
            }
        }

        for rc in raw {
            if rc.dist < margin {
                out.push(Contact {
                    pair_idx,
                    geom1: pair.geom1,
                    geom2: pair.geom2,
                    body1: g1.body,
                    body2: g2.body,
                    pos: [rc.pos.x, rc.pos.y, rc.pos.z],
                    frame: make_frame(rc.normal),
                    dist: rc.dist,
                    dim: pair.dim,
                    friction,
                    solref: pair.solref,
                    solimp: pair.solimp,
                    margin: pair.margin,
                    gap: pair.gap,
                });
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn collide_pair(
    model: &EngineModel,
    g1: &Geom,
    p1: Vector3<f64>,
    r1: Matrix3<f64>,
    g2: &Geom,
    p2: Vector3<f64>,
    r2: Matrix3<f64>,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    // Normalize symmetric order so higher-enum geom is second; flip normal if swapped.
    if (g1.kind as u8) > (g2.kind as u8) {
        let start = out.len();
        collide_pair(model, g2, p2, r2, g1, p1, r1, margin, out);
        for c in &mut out[start..] {
            c.normal = -c.normal;
        }
        return;
    }

    match (g1.kind, g2.kind) {
        (GeomType::Plane, GeomType::Sphere) => {
            plane_sphere(p1, r1, p2, g2.size[0], margin, out);
        }
        (GeomType::Plane, GeomType::Capsule) => {
            plane_capsule(p1, r1, p2, r2, g2.size[0], g2.size[1], margin, out);
        }
        (GeomType::Plane, GeomType::Ellipsoid) => {
            plane_ellipsoid(p1, r1, p2, r2, g2.size, margin, out);
        }
        (GeomType::Plane, GeomType::Box) => {
            plane_box(p1, r1, p2, r2, g2.size, margin, out);
        }
        (GeomType::Plane, GeomType::Cylinder) => {
            plane_cylinder(p1, r1, p2, r2, g2.size[0], g2.size[1], margin, out);
        }
        (GeomType::Plane, GeomType::Mesh) => {
            plane_mesh(model, p1, r1, g2, p2, r2, margin, out);
        }
        (GeomType::Hfield, _) if g2.kind != GeomType::Plane && g2.kind != GeomType::Hfield => {
            hfield_geom(model, g1, p1, r1, g2, p2, r2, margin, out);
        }
        (GeomType::Sphere, GeomType::Sphere) => {
            sphere_sphere(p1, g1.size[0], p2, g2.size[0], margin, out);
        }
        (GeomType::Sphere, GeomType::Capsule) => {
            sphere_capsule(p1, g1.size[0], p2, r2, g2.size[0], g2.size[1], margin, out);
        }
        (GeomType::Sphere, GeomType::Box) => {
            sphere_box(p1, g1.size[0], p2, r2, g2.size, margin, out);
        }
        (GeomType::Sphere, GeomType::Cylinder) => {
            sphere_cylinder(p1, g1.size[0], p2, r2, g2.size[0], g2.size[1], margin, out);
        }
        (GeomType::Capsule, GeomType::Capsule) => {
            capsule_capsule(
                p1, r1, g1.size[0], g1.size[1], p2, r2, g2.size[0], g2.size[1], margin, out,
            );
        }
        (GeomType::Capsule, GeomType::Box) => {
            capsule_box(p1, r1, g1.size[0], g1.size[1], p2, r2, g2.size, margin, out);
        }
        (GeomType::Capsule, GeomType::Cylinder) => {
            capsule_capsule(
                p1, r1, g1.size[0], g1.size[1], p2, r2, g2.size[0], g2.size[1], margin, out,
            );
        }
        (GeomType::Box, GeomType::Box) => {
            box_box(p1, r1, g1.size, p2, r2, g2.size, margin, out);
        }
        (
            GeomType::Sphere
            | GeomType::Capsule
            | GeomType::Ellipsoid
            | GeomType::Cylinder
            | GeomType::Box
            | GeomType::Mesh,
            GeomType::Ellipsoid | GeomType::Cylinder | GeomType::Box | GeomType::Mesh,
        ) => {
            convex_convex(model, g1, p1, r1, g2, p2, r2, margin, out);
        }
        _ => {}
    }
}

fn plane_sphere(
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    p_sphere: Vector3<f64>,
    radius: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let n = r_plane.column(2).into_owned();
    let dist = (p_sphere - p_plane).dot(&n) - radius;
    if dist < margin {
        let pos = p_sphere - n * (radius + 0.5 * dist);
        out.push(RawContact {
            pos,
            normal: n,
            dist,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_capsule(
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    p_cap: Vector3<f64>,
    r_cap: Matrix3<f64>,
    radius: f64,
    half_len: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let n = r_plane.column(2).into_owned();
    let axis = r_cap.column(2).into_owned();
    let seg = axis * half_len;
    let e0 = p_cap - seg;
    let e1 = p_cap + seg;
    let d0 = (e0 - p_plane).dot(&n) - radius;
    let d1 = (e1 - p_plane).dot(&n) - radius;

    if half_len <= 1e-12 {
        if d0 < margin {
            out.push(RawContact {
                pos: p_cap - n * (radius + 0.5 * d0),
                normal: n,
                dist: d0,
            });
        }
        return;
    }

    if d0 < margin {
        out.push(RawContact {
            pos: e0 - n * (radius + 0.5 * d0),
            normal: n,
            dist: d0,
        });
    }
    if d1 < margin {
        out.push(RawContact {
            pos: e1 - n * (radius + 0.5 * d1),
            normal: n,
            dist: d1,
        });
    }
}

fn plane_box(
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    p_box: Vector3<f64>,
    r_box: Matrix3<f64>,
    half: [f64; 3],
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let n = r_plane.column(2).into_owned();
    let mut corners = [(0.0f64, Vector3::zeros()); 8];
    let mut idx = 0;
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let local = Vector3::new(sx * half[0], sy * half[1], sz * half[2]);
                let world = p_box + r_box * local;
                let dist = (world - p_plane).dot(&n);
                corners[idx] = (dist, world);
                idx += 1;
            }
        }
    }
    corners.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(dist, world) in corners.iter().take(4) {
        if dist < margin {
            out.push(RawContact {
                pos: world - n * (0.5 * dist),
                normal: n,
                dist,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_cylinder(
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    p_cyl: Vector3<f64>,
    r_cyl: Matrix3<f64>,
    radius: f64,
    half_len: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let n = r_plane.column(2).into_owned();
    let axis = r_cyl.column(2).into_owned();
    let cos_a = axis.dot(&n);
    // Radial direction most aligned with -n (perpendicular to cylinder axis).
    let radial = -n + axis * cos_a;
    let rad_norm = radial.norm();

    if rad_norm < 1e-6 {
        // Cylinder axis nearly normal to plane: emit 4 rim contacts on lower cap.
        let sign = if cos_a >= 0.0 { -1.0 } else { 1.0 };
        let cap_center = p_cyl + axis * (sign * half_len);
        let u = r_cyl.column(0).into_owned() * radius;
        let v = r_cyl.column(1).into_owned() * radius;
        for pt in [
            cap_center + u,
            cap_center - u,
            cap_center + v,
            cap_center - v,
        ] {
            let dist = (pt - p_plane).dot(&n);
            if dist < margin {
                out.push(RawContact {
                    pos: pt - n * (0.5 * dist),
                    normal: n,
                    dist,
                });
            }
        }
    } else {
        let dir = radial / rad_norm;
        for sign in [-1.0, 1.0] {
            let pt = p_cyl + axis * (sign * half_len) + dir * radius;
            let dist = (pt - p_plane).dot(&n);
            if dist < margin {
                out.push(RawContact {
                    pos: pt - n * (0.5 * dist),
                    normal: n,
                    dist,
                });
            }
        }
    }
}

fn sphere_sphere(
    p1: Vector3<f64>,
    r1: f64,
    p2: Vector3<f64>,
    r2: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let diff = p2 - p1;
    let d = diff.norm();
    let dist = d - (r1 + r2);
    if dist < margin {
        let normal = if d > 1e-12 { diff / d } else { Vector3::z() };
        let pos = p1 + normal * (r1 + 0.5 * dist);
        out.push(RawContact { pos, normal, dist });
    }
}

#[allow(clippy::too_many_arguments)]
fn sphere_capsule(
    p_s: Vector3<f64>,
    r_s: f64,
    p_c: Vector3<f64>,
    rot_c: Matrix3<f64>,
    r_c: f64,
    half_len: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let axis = rot_c.column(2).into_owned();
    let t = (p_s - p_c).dot(&axis).clamp(-half_len, half_len);
    let closest = p_c + axis * t;
    sphere_sphere(p_s, r_s, closest, r_c, margin, out);
}

fn sphere_box(
    p_s: Vector3<f64>,
    r_s: f64,
    p_b: Vector3<f64>,
    rot_b: Matrix3<f64>,
    half: [f64; 3],
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let local = rot_b.transpose() * (p_s - p_b);
    let clamped = Vector3::new(
        local.x.clamp(-half[0], half[0]),
        local.y.clamp(-half[1], half[1]),
        local.z.clamp(-half[2], half[2]),
    );
    let delta = local - clamped;
    let d = delta.norm();
    if d > 1e-12 {
        let dist = d - r_s;
        if dist < margin {
            // Normal points from sphere (geom1) to box (geom2).
            let normal = -(rot_b * (delta / d));
            let pos = p_s + normal * (r_s + 0.5 * dist);
            out.push(RawContact { pos, normal, dist });
        }
    } else {
        // Sphere center inside box: push out along nearest face.
        let gaps = [
            half[0] - local.x.abs(),
            half[1] - local.y.abs(),
            half[2] - local.z.abs(),
        ];
        let (axis_idx, &min_gap) = gaps
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((2, &gaps[2]));
        let mut n_local = Vector3::zeros();
        n_local[axis_idx] = if local[axis_idx] >= 0.0 { -1.0 } else { 1.0 };
        let normal = rot_b * n_local;
        let dist = -(min_gap + r_s);
        let pos = p_s + normal * (r_s + 0.5 * dist);
        out.push(RawContact { pos, normal, dist });
    }
}

#[allow(clippy::too_many_arguments)]
fn sphere_cylinder(
    p_s: Vector3<f64>,
    r_s: f64,
    p_c: Vector3<f64>,
    rot_c: Matrix3<f64>,
    r_c: f64,
    half_len: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let local = rot_c.transpose() * (p_s - p_c);
    let z_c = local.z.clamp(-half_len, half_len);
    let r_xy = (local.x * local.x + local.y * local.y).sqrt();
    let (x_c, y_c) = if r_xy > r_c && r_xy > 1e-12 {
        (local.x * r_c / r_xy, local.y * r_c / r_xy)
    } else {
        (local.x, local.y)
    };
    let closest_world = p_c + rot_c * Vector3::new(x_c, y_c, z_c);
    let diff = closest_world - p_s;
    let d = diff.norm();
    let dist = d - r_s;
    if dist < margin {
        let normal = if d > 1e-12 { diff / d } else { Vector3::z() };
        let pos = p_s + normal * (r_s + 0.5 * dist);
        out.push(RawContact { pos, normal, dist });
    }
}

#[allow(clippy::too_many_arguments)]
fn capsule_capsule(
    p1: Vector3<f64>,
    rot1: Matrix3<f64>,
    r1: f64,
    h1: f64,
    p2: Vector3<f64>,
    rot2: Matrix3<f64>,
    r2: f64,
    h2: f64,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let u = rot1.column(2).into_owned();
    let v = rot2.column(2).into_owned();
    let w0 = p1 - p2;
    let b = u.dot(&v);
    let d = u.dot(&w0);
    let e = v.dot(&w0);
    let denom = 1.0 - b * b;

    let mut s = if denom > 1e-10 {
        (b * e - d) / denom
    } else {
        0.0
    };
    s = s.clamp(-h1, h1);
    let t = (e + b * s).clamp(-h2, h2);
    s = (b * t - d).clamp(-h1, h1);

    let c1 = p1 + u * s;
    let c2 = p2 + v * t;
    sphere_sphere(c1, r1, c2, r2, margin, out);
}

#[allow(clippy::too_many_arguments)]
fn capsule_box(
    p_c: Vector3<f64>,
    rot_c: Matrix3<f64>,
    r_c: f64,
    h_c: f64,
    p_b: Vector3<f64>,
    rot_b: Matrix3<f64>,
    half: [f64; 3],
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    // Evaluate capsule endpoints and midpoint against box; keep penetrating contacts.
    let axis = rot_c.column(2).into_owned();
    for s in [-h_c, 0.0, h_c] {
        let pt = p_c + axis * s;
        sphere_box(pt, r_c, p_b, rot_b, half, margin, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn box_box(
    p1: Vector3<f64>,
    r1: Matrix3<f64>,
    h1: [f64; 3],
    p2: Vector3<f64>,
    r2: Matrix3<f64>,
    h2: [f64; 3],
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    // Separating-axis test on the 6 face normals (3 from box1, 3 from box2).
    let d = p2 - p1;
    let mut best_pen = f64::NEG_INFINITY;
    let mut best_normal = Vector3::z();

    for (i, &proj1) in h1.iter().enumerate() {
        let axis = r1.column(i).into_owned();
        let proj2 = (0..3)
            .map(|j| h2[j] * axis.dot(&r2.column(j).into_owned()).abs())
            .sum::<f64>();
        let center_dist = d.dot(&axis);
        let sep = center_dist.abs() - (proj1 + proj2);
        if sep >= margin {
            return;
        }
        if sep > best_pen {
            best_pen = sep;
            best_normal = if center_dist >= 0.0 { axis } else { -axis };
        }
    }
    for (j, &proj2) in h2.iter().enumerate() {
        let axis = r2.column(j).into_owned();
        let proj1 = (0..3)
            .map(|i| h1[i] * axis.dot(&r1.column(i).into_owned()).abs())
            .sum::<f64>();
        let center_dist = d.dot(&axis);
        let sep = center_dist.abs() - (proj1 + proj2);
        if sep >= margin {
            return;
        }
        if sep > best_pen {
            best_pen = sep;
            best_normal = if center_dist >= 0.0 { axis } else { -axis };
        }
    }

    let pos = 0.5 * (p1 + p2);
    out.push(RawContact {
        pos,
        normal: best_normal,
        dist: best_pen,
    });
}

fn plane_ellipsoid(
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    p_ell: Vector3<f64>,
    r_ell: Matrix3<f64>,
    radii: [f64; 3],
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let n = r_plane.column(2).into_owned();
    let n_loc = r_ell.transpose() * n;
    let sx = radii[0].max(1e-12);
    let sy = radii[1].max(1e-12);
    let sz = radii[2].max(1e-12);
    let denom = ((sx * n_loc.x).powi(2) + (sy * n_loc.y).powi(2) + (sz * n_loc.z).powi(2))
        .sqrt()
        .max(1e-12);
    let q_loc = Vector3::new(
        -(sx * sx) * n_loc.x / denom,
        -(sy * sy) * n_loc.y / denom,
        -(sz * sz) * n_loc.z / denom,
    );
    let q_world = p_ell + r_ell * q_loc;
    let dist = (q_world - p_plane).dot(&n);
    if dist < margin {
        out.push(RawContact {
            pos: q_world - n * (0.5 * dist),
            normal: n,
            dist,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn plane_mesh(
    model: &EngineModel,
    p_plane: Vector3<f64>,
    r_plane: Matrix3<f64>,
    g_mesh: &Geom,
    p_mesh: Vector3<f64>,
    r_mesh: Matrix3<f64>,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let Ok(mid) = usize::try_from(g_mesh.dataid) else {
        return;
    };
    let Some(mesh) = model.meshes.get(mid) else {
        return;
    };
    let n = r_plane.column(2).into_owned();
    let mut best: Vec<(f64, Vector3<f64>)> = Vec::with_capacity(8);
    for &v in &mesh.vert {
        let world = p_mesh + r_mesh * Vector3::new(v[0], v[1], v[2]);
        let dist = (world - p_plane).dot(&n);
        if dist < margin {
            best.push((dist, world));
        }
    }
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut emitted: Vec<Vector3<f64>> = Vec::with_capacity(4);
    for (dist, world) in best {
        if emitted.len() >= 4 {
            break;
        }
        if emitted.iter().any(|e| (e - world).norm_squared() < 1e-10) {
            continue;
        }
        emitted.push(world);
        out.push(RawContact {
            pos: world - n * (0.5 * dist),
            normal: n,
            dist,
        });
    }
}

/// Sample a MuJoCo heightfield in its local frame, returning `(z_surface, unit_normal_local)`.
fn sample_hfield(hf: &HFieldData, lx: f64, ly: f64) -> Option<(f64, Vector3<f64>)> {
    if hf.nrow < 2 || hf.ncol < 2 || hf.data.len() < hf.nrow * hf.ncol {
        return None;
    }
    let rx = hf.size[0].max(1e-12);
    let ry = hf.size[1].max(1e-12);
    let elev_z = hf.size[2];
    if lx < -rx || lx > rx || ly < -ry || ly > ry {
        return None;
    }
    let dx = (2.0 * rx) / (hf.ncol - 1) as f64;
    let dy = (2.0 * ry) / (hf.nrow - 1) as f64;
    let fx = ((lx + rx) / dx).clamp(0.0, (hf.ncol - 1) as f64 - 1e-12);
    let fy = ((ly + ry) / dy).clamp(0.0, (hf.nrow - 1) as f64 - 1e-12);
    let c = (fx.floor() as usize).min(hf.ncol - 2);
    let r = (fy.floor() as usize).min(hf.nrow - 2);
    let u = fx - c as f64;
    let v = fy - r as f64;

    let z00 = hf.data[r * hf.ncol + c] * elev_z;
    let z10 = hf.data[r * hf.ncol + (c + 1)] * elev_z;
    let z01 = hf.data[(r + 1) * hf.ncol + c] * elev_z;
    let z11 = hf.data[(r + 1) * hf.ncol + (c + 1)] * elev_z;

    let (z, dz_dx, dz_dy) = if u >= v {
        (
            z00 + u * (z10 - z00) + v * (z11 - z10),
            (z10 - z00) / dx,
            (z11 - z10) / dy,
        )
    } else {
        (
            z00 + u * (z11 - z01) + v * (z01 - z00),
            (z11 - z01) / dx,
            (z01 - z00) / dy,
        )
    };
    let n_local = Vector3::new(-dz_dx, -dz_dy, 1.0).normalize();
    Some((z, n_local))
}

#[allow(clippy::too_many_arguments)]
fn hfield_geom(
    model: &EngineModel,
    g_hf: &Geom,
    p_hf: Vector3<f64>,
    r_hf: Matrix3<f64>,
    g2: &Geom,
    p2: Vector3<f64>,
    r2: Matrix3<f64>,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let Ok(hf_id) = usize::try_from(g_hf.dataid) else {
        return;
    };
    let Some(hf) = model.hfields.get(hf_id) else {
        return;
    };
    let r_hf_t = r_hf.transpose();

    let eval_point = |world_pt: Vector3<f64>, radius: f64| -> Option<RawContact> {
        let loc = r_hf_t * (world_pt - p_hf);
        let (z_surf, n_loc) = sample_hfield(hf, loc.x, loc.y)?;
        let base_z = -hf.size[3];
        if loc.z + radius < base_z {
            return None;
        }
        // Signed distance along local surface normal from surface plane through (lx, ly, z_surf).
        let dist = (loc.z - z_surf) * n_loc.z - radius;
        if dist < margin {
            let n_world = r_hf * n_loc;
            let pos = world_pt - n_world * (radius + 0.5 * dist);
            Some(RawContact {
                pos,
                normal: n_world,
                dist,
            })
        } else {
            None
        }
    };

    let mut candidates: Vec<RawContact> = Vec::with_capacity(8);
    match g2.kind {
        GeomType::Sphere => {
            if let Some(c) = eval_point(p2, g2.size[0]) {
                candidates.push(c);
            }
        }
        GeomType::Capsule => {
            let axis = r2.column(2).into_owned();
            let r = g2.size[0];
            let h = g2.size[1];
            for s in [-h, 0.0, h] {
                if let Some(c) = eval_point(p2 + axis * s, r) {
                    candidates.push(c);
                }
            }
        }
        GeomType::Ellipsoid => {
            let loc_c = r_hf_t * (p2 - p_hf);
            if let Some((_, n_loc)) = sample_hfield(hf, loc_c.x, loc_c.y) {
                let n_world = r_hf * n_loc;
                let sup = support_world(model, g2, p2, r2, -n_world);
                if let Some(c) = eval_point(sup, 0.0) {
                    candidates.push(c);
                }
            }
        }
        GeomType::Box => {
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for sz in [-1.0, 1.0] {
                        let pt = p2
                            + r2 * Vector3::new(sx * g2.size[0], sy * g2.size[1], sz * g2.size[2]);
                        if let Some(c) = eval_point(pt, 0.0) {
                            candidates.push(c);
                        }
                    }
                }
            }
        }
        GeomType::Cylinder => {
            // Smooth rolling-rim contact: project terrain normal perpendicular to cylinder axis
            // so contact points track the true tire bottom regardless of wheel spin angle.
            let r = g2.size[0];
            let h = g2.size[1];
            let axis = r2.column(2).into_owned();
            let loc_c = r_hf_t * (p2 - p_hf);
            if let Some((_, n_loc)) = sample_hfield(hf, loc_c.x, loc_c.y) {
                let n_world = r_hf * n_loc;
                let radial = n_world - axis * n_world.dot(&axis);
                let r_norm = radial.norm();
                let down_dir = if r_norm > 1e-6 {
                    -radial / r_norm
                } else {
                    -r2.column(0).into_owned()
                };
                for &sz in &[-h, h] {
                    let pt = p2 + axis * sz + down_dir * r;
                    if let Some(c) = eval_point(pt, 0.0) {
                        candidates.push(c);
                    }
                }
            }
        }
        GeomType::Mesh => {
            if let Ok(mid) = usize::try_from(g2.dataid)
                && let Some(mesh) = model.meshes.get(mid)
            {
                for &v in &mesh.vert {
                    let pt = p2 + r2 * Vector3::new(v[0], v[1], v[2]);
                    if let Some(c) = eval_point(pt, 0.0) {
                        candidates.push(c);
                    }
                }
            }
        }
        _ => {}
    }

    candidates.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    let mut emitted: Vec<Vector3<f64>> = Vec::with_capacity(4);
    for c in candidates {
        if emitted.len() >= 4 {
            break;
        }
        if emitted.iter().any(|e| (e - c.pos).norm_squared() < 1e-10) {
            continue;
        }
        emitted.push(c.pos);
        out.push(c);
    }
}

/// World-space convex support mapping `argmax_{x in geom} x · dir`.
fn support_world(
    model: &EngineModel,
    geom: &Geom,
    pos: Vector3<f64>,
    rot: Matrix3<f64>,
    dir: Vector3<f64>,
) -> Vector3<f64> {
    let nrm = dir.norm();
    let d_hat = if nrm > 1e-15 { dir / nrm } else { Vector3::x() };
    let d_loc = rot.transpose() * d_hat;
    match geom.kind {
        GeomType::Sphere => pos + d_hat * geom.size[0],
        GeomType::Capsule => {
            let axis = rot.column(2).into_owned();
            let s = if d_hat.dot(&axis) >= 0.0 {
                geom.size[1]
            } else {
                -geom.size[1]
            };
            pos + axis * s + d_hat * geom.size[0]
        }
        GeomType::Ellipsoid => {
            let sx = geom.size[0].max(1e-12);
            let sy = geom.size[1].max(1e-12);
            let sz = geom.size[2].max(1e-12);
            let denom = ((sx * d_loc.x).powi(2) + (sy * d_loc.y).powi(2) + (sz * d_loc.z).powi(2))
                .sqrt()
                .max(1e-12);
            let q = Vector3::new(
                sx * sx * d_loc.x / denom,
                sy * sy * d_loc.y / denom,
                sz * sz * d_loc.z / denom,
            );
            pos + rot * q
        }
        GeomType::Box => {
            let q = Vector3::new(
                if d_loc.x >= 0.0 {
                    geom.size[0]
                } else {
                    -geom.size[0]
                },
                if d_loc.y >= 0.0 {
                    geom.size[1]
                } else {
                    -geom.size[1]
                },
                if d_loc.z >= 0.0 {
                    geom.size[2]
                } else {
                    -geom.size[2]
                },
            );
            pos + rot * q
        }
        GeomType::Cylinder => {
            let r_xy = (d_loc.x * d_loc.x + d_loc.y * d_loc.y).sqrt();
            let (cx, cy) = if r_xy > 1e-12 {
                (geom.size[0] * d_loc.x / r_xy, geom.size[0] * d_loc.y / r_xy)
            } else {
                (geom.size[0], 0.0)
            };
            let cz = if d_loc.z >= 0.0 {
                geom.size[1]
            } else {
                -geom.size[1]
            };
            pos + rot * Vector3::new(cx, cy, cz)
        }
        GeomType::Mesh => {
            if let Ok(mid) = usize::try_from(geom.dataid)
                && let Some(mesh) = model.meshes.get(mid)
                && !mesh.vert.is_empty()
            {
                let mut best_dot = f64::NEG_INFINITY;
                let mut best_v = Vector3::zeros();
                for &v in &mesh.vert {
                    let vv = Vector3::new(v[0], v[1], v[2]);
                    let dot = vv.dot(&d_loc);
                    if dot > best_dot {
                        best_dot = dot;
                        best_v = vv;
                    }
                }
                return pos + rot * best_v;
            }
            pos
        }
        _ => pos,
    }
}

#[derive(Clone, Copy)]
struct SupportVert {
    w: Vector3<f64>,
    a: Vector3<f64>,
    b: Vector3<f64>,
}

#[allow(clippy::too_many_arguments)]
fn minkowski_support(
    model: &EngineModel,
    g1: &Geom,
    p1: Vector3<f64>,
    r1: Matrix3<f64>,
    g2: &Geom,
    p2: Vector3<f64>,
    r2: Matrix3<f64>,
    dir: Vector3<f64>,
) -> SupportVert {
    let a = support_world(model, g1, p1, r1, dir);
    let b = support_world(model, g2, p2, r2, -dir);
    SupportVert { w: a - b, a, b }
}

/// Closest point to origin on segment AB, returning `(closest, t)` with `closest = (1-t)A + tB`.
fn closest_on_segment(a: Vector3<f64>, b: Vector3<f64>) -> (Vector3<f64>, f64) {
    let ab = b - a;
    let denom = ab.norm_squared();
    if denom <= 1e-18 {
        return (a, 0.0);
    }
    let t = (-a.dot(&ab) / denom).clamp(0.0, 1.0);
    (a + ab * t, t)
}

/// Barycentric closest point to origin on triangle ABC, returning `(closest, u, v, w)`.
fn closest_on_triangle(
    a: Vector3<f64>,
    b: Vector3<f64>,
    c: Vector3<f64>,
) -> (Vector3<f64>, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }
    let bp = -b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-18);
        return (a + ab * v, 1.0 - v, v, 0.0);
    }
    let cp = -c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-18);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-18);
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-18);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a * u + b * v + c * w, u, v, w)
}

/// General 3D convex-convex GJK (distance) + EPA (penetration) contact solver.
#[allow(clippy::too_many_arguments)]
fn convex_convex(
    model: &EngineModel,
    g1: &Geom,
    p1: Vector3<f64>,
    r1: Matrix3<f64>,
    g2: &Geom,
    p2: Vector3<f64>,
    r2: Matrix3<f64>,
    margin: f64,
    out: &mut Vec<RawContact>,
) {
    let mut dir = p2 - p1;
    if dir.norm_squared() < 1e-12 {
        dir = Vector3::z();
    }
    let mut simplex: Vec<SupportVert> = Vec::with_capacity(4);
    let s0 = minkowski_support(model, g1, p1, r1, g2, p2, r2, dir);
    simplex.push(s0);
    dir = -s0.w;

    let mut penetrating = false;
    for _ in 0..32 {
        if dir.norm_squared() < 1e-18 {
            penetrating = true;
            break;
        }
        let s = minkowski_support(model, g1, p1, r1, g2, p2, r2, dir);
        if s.w.dot(&dir) <= 1e-12 * dir.norm() {
            // Check separation vs close contact within `margin`.
            break;
        }
        // Duplicate vertex guard.
        if simplex.iter().any(|v| (v.w - s.w).norm_squared() < 1e-14) {
            break;
        }
        simplex.push(s);
        if update_simplex(&mut simplex, &mut dir) {
            penetrating = true;
            break;
        }
    }

    if !penetrating {
        // Compute closest point on final simplex (1..=3 vertices) to origin.
        let (pa, pb) = match simplex.len() {
            1 => (simplex[0].a, simplex[0].b),
            2 => {
                let (_, t) = closest_on_segment(simplex[0].w, simplex[1].w);
                (
                    simplex[0].a * (1.0 - t) + simplex[1].a * t,
                    simplex[0].b * (1.0 - t) + simplex[1].b * t,
                )
            }
            _ => {
                let (_, u, v, w) = closest_on_triangle(simplex[0].w, simplex[1].w, simplex[2].w);
                (
                    simplex[0].a * u + simplex[1].a * v + simplex[2].a * w,
                    simplex[0].b * u + simplex[1].b * v + simplex[2].b * w,
                )
            }
        };
        let diff = pb - pa;
        let dist = diff.norm();
        if dist < margin {
            let normal = if dist > 1e-12 {
                diff / dist
            } else {
                let c = p2 - p1;
                if c.norm() > 1e-12 {
                    c.normalize()
                } else {
                    Vector3::z()
                }
            };
            out.push(RawContact {
                pos: 0.5 * (pa + pb),
                normal,
                dist,
            });
        }
        return;
    }

    // Ensure we have a 4-vertex tetrahedron enclosing the origin before EPA.
    let probe_dirs = [
        Vector3::x(),
        -Vector3::x(),
        Vector3::y(),
        -Vector3::y(),
        Vector3::z(),
        -Vector3::z(),
    ];
    for pd in probe_dirs {
        if simplex.len() >= 4 {
            break;
        }
        let sv = minkowski_support(model, g1, p1, r1, g2, p2, r2, pd);
        if simplex.iter().all(|v| (v.w - sv.w).norm_squared() > 1e-10) {
            simplex.push(sv);
        }
    }
    if simplex.len() < 4 {
        return;
    }

    // Run EPA on the enclosing polytope.
    let mut verts = simplex;
    let mut faces: Vec<[usize; 3]> = vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    let centroid = 0.25 * (verts[0].w + verts[1].w + verts[2].w + verts[3].w);
    // Orient all faces outward from centroid.
    for f in &mut faces {
        let a = verts[f[0]].w;
        let b = verts[f[1]].w;
        let c = verts[f[2]].w;
        let n = (b - a).cross(&(c - a));
        if n.dot(&(a - centroid)) < 0.0 {
            f.swap(1, 2);
        }
    }

    let mut best_face = [0usize; 3];
    let mut best_normal = Vector3::z();
    let mut best_dist = f64::INFINITY;

    for _ in 0..32 {
        best_dist = f64::INFINITY;
        for &f in &faces {
            let a = verts[f[0]].w;
            let b = verts[f[1]].w;
            let c = verts[f[2]].w;
            let n = (b - a).cross(&(c - a));
            let nn = n.norm();
            if nn < 1e-14 {
                continue;
            }
            let n_hat = n / nn;
            let d = n_hat.dot(&a);
            if d >= -1e-9 && d < best_dist {
                best_dist = d;
                best_normal = n_hat;
                best_face = f;
            }
        }
        if !best_dist.is_finite() {
            return;
        }
        let s = minkowski_support(model, g1, p1, r1, g2, p2, r2, best_normal);
        let s_dist = s.w.dot(&best_normal);
        if s_dist - best_dist < 1e-6 {
            break;
        }
        let new_idx = verts.len();
        verts.push(s);

        // Remove faces visible from `s` and collect horizon edges.
        let mut remaining = Vec::with_capacity(faces.len());
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for f in faces {
            let a = verts[f[0]].w;
            let b = verts[f[1]].w;
            let c = verts[f[2]].w;
            let n = (b - a).cross(&(c - a));
            if n.dot(&(s.w - a)) > 1e-12 {
                for &(u, v) in &[(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    if let Some(pos) = edges.iter().position(|&(eu, ev)| eu == v && ev == u) {
                        edges.swap_remove(pos);
                    } else {
                        edges.push((u, v));
                    }
                }
            } else {
                remaining.push(f);
            }
        }
        for (u, v) in edges {
            remaining.push([u, v, new_idx]);
        }
        faces = remaining;
        if faces.is_empty() || verts.len() > 64 {
            break;
        }
    }

    if !best_dist.is_finite() {
        return;
    }
    let v0 = verts[best_face[0]];
    let v1 = verts[best_face[1]];
    let v2 = verts[best_face[2]];
    let (_, u, v, w) = closest_on_triangle(v0.w, v1.w, v2.w);
    let pa = v0.a * u + v1.a * v + v2.a * w;
    let pb = v0.b * u + v1.b * v + v2.b * w;
    out.push(RawContact {
        pos: 0.5 * (pa + pb),
        normal: best_normal,
        dist: -best_dist.max(0.0),
    });
}

fn update_simplex(simplex: &mut Vec<SupportVert>, dir: &mut Vector3<f64>) -> bool {
    match simplex.len() {
        2 => {
            let a = simplex[1].w;
            let b = simplex[0].w;
            let ab = b - a;
            let ao = -a;
            if ab.dot(&ao) > 0.0 {
                *dir = ab.cross(&ao).cross(&ab);
            } else {
                simplex.remove(0);
                *dir = ao;
            }
            false
        }
        3 => {
            let a = simplex[2].w;
            let b = simplex[1].w;
            let c = simplex[0].w;
            let ab = b - a;
            let ac = c - a;
            let ao = -a;
            let abc = ab.cross(&ac);
            if abc.cross(&ac).dot(&ao) > 0.0 {
                if ac.dot(&ao) > 0.0 {
                    simplex.remove(1);
                    *dir = ac.cross(&ao).cross(&ac);
                } else if ab.dot(&ao) > 0.0 {
                    simplex.remove(0);
                    *dir = ab.cross(&ao).cross(&ab);
                } else {
                    let keep = simplex[2];
                    simplex.clear();
                    simplex.push(keep);
                    *dir = ao;
                }
            } else if ab.cross(&abc).dot(&ao) > 0.0 {
                if ab.dot(&ao) > 0.0 {
                    simplex.remove(0);
                    *dir = ab.cross(&ao).cross(&ab);
                } else {
                    let keep = simplex[2];
                    simplex.clear();
                    simplex.push(keep);
                    *dir = ao;
                }
            } else if abc.dot(&ao) > 0.0 {
                *dir = abc;
            } else {
                simplex.swap(0, 1);
                *dir = -abc;
            }
            false
        }
        4 => {
            let a = simplex[3].w;
            let b = simplex[2].w;
            let c = simplex[1].w;
            let d = simplex[0].w;
            let ab = b - a;
            let ac = c - a;
            let ad = d - a;
            let ao = -a;

            let mut abc = ab.cross(&ac);
            if abc.dot(&ad) > 0.0 {
                abc = -abc;
            }
            if abc.dot(&ao) > 0.0 {
                simplex.remove(0);
                *dir = abc;
                return false;
            }
            let mut acd = ac.cross(&ad);
            if acd.dot(&ab) > 0.0 {
                acd = -acd;
            }
            if acd.dot(&ao) > 0.0 {
                simplex.remove(2);
                *dir = acd;
                return false;
            }
            let mut adb = ad.cross(&ab);
            if adb.dot(&ac) > 0.0 {
                adb = -adb;
            }
            if adb.dot(&ao) > 0.0 {
                simplex.remove(1);
                *dir = adb;
                return false;
            }
            true
        }
        _ => false,
    }
}
