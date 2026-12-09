//! Analytical collision detection for explicit [`ContactPair`]s, matching
//! MuJoCo's contact frame, sign, and distance conventions:
//! - `dist < 0` means penetration (`margin - gap` controls inclusion);
//! - `frame[0]` is the contact normal pointing from `geom1` toward `geom2`;
//! - `frame[1]` and `frame[2]` form a right-handed orthonormal tangent basis.

use nabla_model::{EngineModel, Geom, GeomType};
use nalgebra::{Matrix3, Vector3};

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
        collide_pair(g1, p1, r1, g2, p2, r2, margin, &mut raw);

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
        collide_pair(g2, p2, r2, g1, p1, r1, margin, out);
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
        (GeomType::Plane, GeomType::Box) => {
            plane_box(p1, r1, p2, r2, g2.size, margin, out);
        }
        (GeomType::Plane, GeomType::Cylinder) => {
            plane_cylinder(p1, r1, p2, r2, g2.size[0], g2.size[1], margin, out);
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
            // Treat cylinder endpoints as capsule-segment approximation with cap radius.
            capsule_capsule(
                p1, r1, g1.size[0], g1.size[1], p2, r2, g2.size[0], g2.size[1], margin, out,
            );
        }
        (GeomType::Box, GeomType::Box) => {
            box_box(p1, r1, g1.size, p2, r2, g2.size, margin, out);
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
