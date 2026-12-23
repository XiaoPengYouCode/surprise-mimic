#![allow(
    unused_assignments,
    clippy::assign_op_pattern,
    clippy::manual_range_contains,
    clippy::manual_swap,
    clippy::too_many_arguments
)]

use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Int as BurnInt, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::Device as CubeDevice;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use surprise_model::GeomType;

use crate::math::{Quat, Vec3};
use crate::ray::{CompiledHField, RayFilter, RayGeom, RayOutput, RayPose};

const TAG_PLANE: i32 = 0;
const TAG_SPHERE: i32 = 1;
const TAG_CAPSULE: i32 = 2;
const TAG_CYLINDER: i32 = 3;
const TAG_BOX: i32 = 4;
const TAG_ELLIPSOID: i32 = 5;
const TAG_MESH: i32 = 6;
const TAG_HFIELD: i32 = 7;
const TAG_SKIP: i32 = 8;

fn geom_tag(kind: GeomType) -> i32 {
    match kind {
        GeomType::Plane => TAG_PLANE,
        GeomType::Sphere => TAG_SPHERE,
        GeomType::Capsule => TAG_CAPSULE,
        GeomType::Cylinder => TAG_CYLINDER,
        GeomType::Box => TAG_BOX,
        GeomType::Ellipsoid => TAG_ELLIPSOID,
        GeomType::Mesh => TAG_MESH,
        GeomType::Hfield => TAG_HFIELD,
        GeomType::Sdf | GeomType::BoxTerrain => TAG_SKIP,
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct RayHit {
    hit: u32,
    t: f32,
    n: Vec3,
}

impl Assign for RayHitExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.hit.__expand_assign_method(scope, value.hit);
        self.t.__expand_assign_method(scope, value.t);
        self.n.__expand_assign_method(scope, value.n);
    }
}

#[cube]
fn hit_none() -> RayHit {
    RayHit {
        hit: 0u32,
        t: 1.0e30f32,
        n: Vec3::zero(),
    }
}

#[cube]
fn vec3_normalize(v: Vec3) -> Vec3 {
    let n2 = v.norm_sq();
    let mut out = Vec3::new(0.0f32, 0.0f32, 1.0f32);
    if n2 > 1.0e-24f32 {
        out = v.scale(n2.sqrt().recip());
    }
    out
}

#[cube]
fn aabb_slab(o: Vec3, d: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> (u32, f32, f32) {
    let mut tmin = 0.0f32;
    tmin = -1.0e30f32;
    let mut tmax = 0.0f32;
    tmax = max_t;
    let mut ok = 1u32;

    if f32::abs(d.x) > 1.0e-12f32 {
        let inv = 1.0f32 / d.x;
        let mut t1 = 0.0f32;
        t1 = (bmin.x - o.x) * inv;
        let mut t2 = 0.0f32;
        t2 = (bmax.x - o.x) * inv;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        if t1 > tmin {
            tmin = t1;
        }
        if t2 < tmax {
            tmax = t2;
        }
    } else if o.x < bmin.x || o.x > bmax.x {
        ok = 0u32;
    }

    if f32::abs(d.y) > 1.0e-12f32 {
        let inv = 1.0f32 / d.y;
        let mut t1 = 0.0f32;
        t1 = (bmin.y - o.y) * inv;
        let mut t2 = 0.0f32;
        t2 = (bmax.y - o.y) * inv;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        if t1 > tmin {
            tmin = t1;
        }
        if t2 < tmax {
            tmax = t2;
        }
    } else if o.y < bmin.y || o.y > bmax.y {
        ok = 0u32;
    }

    if f32::abs(d.z) > 1.0e-12f32 {
        let inv = 1.0f32 / d.z;
        let mut t1 = 0.0f32;
        t1 = (bmin.z - o.z) * inv;
        let mut t2 = 0.0f32;
        t2 = (bmax.z - o.z) * inv;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        if t1 > tmin {
            tmin = t1;
        }
        if t2 < tmax {
            tmax = t2;
        }
    } else if o.z < bmin.z || o.z > bmax.z {
        ok = 0u32;
    }

    let t_enter = f32::max(tmin, 0.0f32);
    if ok != 0u32 && tmax >= t_enter {
        (1u32, t_enter, tmax)
    } else {
        (0u32, 1.0e30f32, -1.0f32)
    }
}

#[cube]
fn ray_triangle(o: Vec3, d: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, max_t: f32) -> RayHit {
    let mut res = hit_none();
    let e1 = v1.sub(v0);
    let e2 = v2.sub(v0);
    let pvec = d.cross(e2);
    let det = e1.dot(pvec);
    if f32::abs(det) > 1.0e-12f32 {
        let inv_det = 1.0f32 / det;
        let tvec = o.sub(v0);
        let u = tvec.dot(pvec) * inv_det;
        if u >= -1.0e-6f32 && u <= 1.000001f32 {
            let qvec = tvec.cross(e1);
            let v = d.dot(qvec) * inv_det;
            if v >= -1.0e-6f32 && u + v <= 1.000001f32 {
                let t = e2.dot(qvec) * inv_det;
                if t >= 0.0f32 && t <= max_t {
                    let mut n = Vec3::zero();
                    n = vec3_normalize(e1.cross(e2));
                    if det < 0.0f32 {
                        n = n.scale(-1.0f32);
                    }
                    res = RayHit { hit: 1u32, t, n };
                }
            }
        }
    }
    res
}

#[cube]
fn ray_plane(o: Vec3, d: Vec3, sx: f32, sy: f32, max_t: f32) -> RayHit {
    let mut res = hit_none();
    if d.z < -1.0e-6f32 {
        let t = -o.z / d.z;
        if t >= 0.0f32 && t <= max_t {
            let px = o.x + t * d.x;
            let py = o.y + t * d.y;
            let ok_x = sx <= 0.0f32 || f32::abs(px) <= sx;
            let ok_y = sy <= 0.0f32 || f32::abs(py) <= sy;
            if ok_x && ok_y {
                res = RayHit {
                    hit: 1u32,
                    t,
                    n: Vec3::new(0.0f32, 0.0f32, 1.0f32),
                };
            }
        }
    }
    res
}

#[cube]
fn ray_sphere(o: Vec3, d: Vec3, r: f32, max_t: f32) -> RayHit {
    let mut res = hit_none();
    let b = o.dot(d);
    let c = o.norm_sq() - r * r;
    let disc = b * b - c;
    if disc >= 0.0f32 {
        let s = disc.sqrt();
        let mut t = 0.0f32;
        t = -b - s;
        if t < 0.0f32 {
            t = -b + s;
        }
        if t >= 0.0f32 && t <= max_t {
            let p = o.add(d.scale(t));
            res = RayHit {
                hit: 1u32,
                t,
                n: vec3_normalize(p),
            };
        }
    }
    res
}

#[cube]
fn ray_capsule(o: Vec3, d: Vec3, r: f32, hl: f32, max_t: f32) -> RayHit {
    let mut best_hit = 0u32;
    let mut best_t = 0.0f32;
    best_t = max_t;
    let mut best_n = Vec3::zero();

    let a = d.x * d.x + d.y * d.y;
    let b = o.x * d.x + o.y * d.y;
    let c = o.x * o.x + o.y * o.y - r * r;
    if a > 1.0e-12f32 {
        let disc = b * b - a * c;
        if disc >= 0.0f32 {
            let s = disc.sqrt();
            let t0 = (-b - s) / a;
            if t0 >= 0.0f32 && (best_hit == 0u32 && t0 <= best_t || t0 < best_t) {
                let z = o.z + t0 * d.z;
                if f32::abs(z) <= hl {
                    best_hit = 1u32;
                    best_t = t0;
                    best_n = vec3_normalize(Vec3::new(o.x + t0 * d.x, o.y + t0 * d.y, 0.0f32));
                }
            }
            let t1 = (-b + s) / a;
            if t1 >= 0.0f32 && (best_hit == 0u32 && t1 <= best_t || t1 < best_t) {
                let z = o.z + t1 * d.z;
                if f32::abs(z) <= hl {
                    best_hit = 1u32;
                    best_t = t1;
                    best_n = vec3_normalize(Vec3::new(o.x + t1 * d.x, o.y + t1 * d.y, 0.0f32));
                }
            }
        }
    }

    let oz_top = o.z - hl;
    let bt = o.x * d.x + o.y * d.y + oz_top * d.z;
    let ct = o.x * o.x + o.y * o.y + oz_top * oz_top - r * r;
    let dt = bt * bt - ct;
    if dt >= 0.0f32 {
        let s = dt.sqrt();
        let t0 = -bt - s;
        if t0 >= 0.0f32 && (best_hit == 0u32 && t0 <= best_t || t0 < best_t) {
            let z = o.z + t0 * d.z;
            if z >= hl {
                best_hit = 1u32;
                best_t = t0;
                best_n = vec3_normalize(Vec3::new(o.x + t0 * d.x, o.y + t0 * d.y, z - hl));
            }
        }
        let t1 = -bt + s;
        if t1 >= 0.0f32 && (best_hit == 0u32 && t1 <= best_t || t1 < best_t) {
            let z = o.z + t1 * d.z;
            if z >= hl {
                best_hit = 1u32;
                best_t = t1;
                best_n = vec3_normalize(Vec3::new(o.x + t1 * d.x, o.y + t1 * d.y, z - hl));
            }
        }
    }

    let oz_bot = o.z + hl;
    let bb = o.x * d.x + o.y * d.y + oz_bot * d.z;
    let cb = o.x * o.x + o.y * o.y + oz_bot * oz_bot - r * r;
    let db = bb * bb - cb;
    if db >= 0.0f32 {
        let s = db.sqrt();
        let t0 = -bb - s;
        if t0 >= 0.0f32 && (best_hit == 0u32 && t0 <= best_t || t0 < best_t) {
            let z = o.z + t0 * d.z;
            if z <= -hl {
                best_hit = 1u32;
                best_t = t0;
                best_n = vec3_normalize(Vec3::new(o.x + t0 * d.x, o.y + t0 * d.y, z + hl));
            }
        }
        let t1 = -bb + s;
        if t1 >= 0.0f32 && (best_hit == 0u32 && t1 <= best_t || t1 < best_t) {
            let z = o.z + t1 * d.z;
            if z <= -hl {
                best_hit = 1u32;
                best_t = t1;
                best_n = vec3_normalize(Vec3::new(o.x + t1 * d.x, o.y + t1 * d.y, z + hl));
            }
        }
    }

    RayHit {
        hit: best_hit,
        t: best_t,
        n: best_n,
    }
}

#[cube]
fn ray_cylinder(o: Vec3, d: Vec3, r: f32, hl: f32, max_t: f32) -> RayHit {
    let mut best_hit = 0u32;
    let mut best_t = 0.0f32;
    best_t = max_t;
    let mut best_n = Vec3::zero();

    let a = d.x * d.x + d.y * d.y;
    let b = o.x * d.x + o.y * d.y;
    let c = o.x * o.x + o.y * o.y - r * r;
    if a > 1.0e-12f32 {
        let disc = b * b - a * c;
        if disc >= 0.0f32 {
            let s = disc.sqrt();
            let t0 = (-b - s) / a;
            if t0 >= 0.0f32 && (best_hit == 0u32 && t0 <= best_t || t0 < best_t) {
                let z = o.z + t0 * d.z;
                if f32::abs(z) <= hl {
                    best_hit = 1u32;
                    best_t = t0;
                    best_n = vec3_normalize(Vec3::new(o.x + t0 * d.x, o.y + t0 * d.y, 0.0f32));
                }
            }
            let t1 = (-b + s) / a;
            if t1 >= 0.0f32 && (best_hit == 0u32 && t1 <= best_t || t1 < best_t) {
                let z = o.z + t1 * d.z;
                if f32::abs(z) <= hl {
                    best_hit = 1u32;
                    best_t = t1;
                    best_n = vec3_normalize(Vec3::new(o.x + t1 * d.x, o.y + t1 * d.y, 0.0f32));
                }
            }
        }
    }

    if f32::abs(d.z) > 1.0e-12f32 {
        let r2 = r * r;
        let t_top = (hl - o.z) / d.z;
        if t_top >= 0.0f32 && (best_hit == 0u32 && t_top <= best_t || t_top < best_t) {
            let px = o.x + t_top * d.x;
            let py = o.y + t_top * d.y;
            if px * px + py * py <= r2 {
                best_hit = 1u32;
                best_t = t_top;
                best_n = Vec3::new(0.0f32, 0.0f32, 1.0f32);
            }
        }
        let t_bot = (-hl - o.z) / d.z;
        if t_bot >= 0.0f32 && (best_hit == 0u32 && t_bot <= best_t || t_bot < best_t) {
            let px = o.x + t_bot * d.x;
            let py = o.y + t_bot * d.y;
            if px * px + py * py <= r2 {
                best_hit = 1u32;
                best_t = t_bot;
                best_n = Vec3::new(0.0f32, 0.0f32, -1.0f32);
            }
        }
    }

    RayHit {
        hit: best_hit,
        t: best_t,
        n: best_n,
    }
}

#[cube]
fn ray_box(o: Vec3, d: Vec3, h: Vec3, max_t: f32) -> RayHit {
    let mut tmin = 0.0f32;
    tmin = -1.0e30f32;
    let mut tmax = 1.0e30f32;
    let mut ok = 1u32;
    let mut en = Vec3::zero();
    let mut ex = Vec3::zero();

    if f32::abs(d.x) > 1.0e-12f32 {
        let inv = 1.0f32 / d.x;
        let mut t1 = 0.0f32;
        t1 = (-h.x - o.x) * inv;
        let mut t2 = 0.0f32;
        t2 = (h.x - o.x) * inv;
        let mut s1 = 0.0f32;
        s1 = -1.0f32;
        let mut s2 = 1.0f32;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
            s1 = 1.0f32;
            s2 = -1.0f32;
        }
        if t1 > tmin {
            tmin = t1;
            en = Vec3::new(s1, 0.0f32, 0.0f32);
        }
        if t2 < tmax {
            tmax = t2;
            ex = Vec3::new(s2, 0.0f32, 0.0f32);
        }
    } else if f32::abs(o.x) > h.x {
        ok = 0u32;
    }

    if f32::abs(d.y) > 1.0e-12f32 {
        let inv = 1.0f32 / d.y;
        let mut t1 = 0.0f32;
        t1 = (-h.y - o.y) * inv;
        let mut t2 = 0.0f32;
        t2 = (h.y - o.y) * inv;
        let mut s1 = 0.0f32;
        s1 = -1.0f32;
        let mut s2 = 1.0f32;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
            s1 = 1.0f32;
            s2 = -1.0f32;
        }
        if t1 > tmin {
            tmin = t1;
            en = Vec3::new(0.0f32, s1, 0.0f32);
        }
        if t2 < tmax {
            tmax = t2;
            ex = Vec3::new(0.0f32, s2, 0.0f32);
        }
    } else if f32::abs(o.y) > h.y {
        ok = 0u32;
    }

    if f32::abs(d.z) > 1.0e-12f32 {
        let inv = 1.0f32 / d.z;
        let mut t1 = 0.0f32;
        t1 = (-h.z - o.z) * inv;
        let mut t2 = 0.0f32;
        t2 = (h.z - o.z) * inv;
        let mut s1 = 0.0f32;
        s1 = -1.0f32;
        let mut s2 = 1.0f32;
        if t1 > t2 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
            s1 = 1.0f32;
            s2 = -1.0f32;
        }
        if t1 > tmin {
            tmin = t1;
            en = Vec3::new(0.0f32, 0.0f32, s1);
        }
        if t2 < tmax {
            tmax = t2;
            ex = Vec3::new(0.0f32, 0.0f32, s2);
        }
    } else if f32::abs(o.z) > h.z {
        ok = 0u32;
    }

    let mut res = hit_none();
    if ok != 0u32 && tmax >= f32::max(tmin, 0.0f32) {
        if tmin >= 0.0f32 {
            if tmin <= max_t {
                res = RayHit {
                    hit: 1u32,
                    t: tmin,
                    n: en,
                };
            }
        } else if tmax >= 0.0f32 && tmax <= max_t {
            res = RayHit {
                hit: 1u32,
                t: tmax,
                n: ex,
            };
        }
    }
    res
}

#[cube]
fn ray_ellipsoid(o: Vec3, d: Vec3, h: Vec3, max_t: f32) -> RayHit {
    let mut res = hit_none();
    if h.x > 1.0e-12f32 && h.y > 1.0e-12f32 && h.z > 1.0e-12f32 {
        let irx = 1.0f32 / h.x;
        let iry = 1.0f32 / h.y;
        let irz = 1.0f32 / h.z;
        let os = Vec3::new(o.x * irx, o.y * iry, o.z * irz);
        let ds = Vec3::new(d.x * irx, d.y * iry, d.z * irz);
        let a = ds.norm_sq();
        let b = os.dot(ds);
        let c = os.norm_sq() - 1.0f32;
        let disc = b * b - a * c;
        if a > 1.0e-12f32 && disc >= 0.0f32 {
            let s = disc.sqrt();
            let mut t = 0.0f32;
            t = (-b - s) / a;
            if t < 0.0f32 {
                t = (-b + s) / a;
            }
            if t >= 0.0f32 && t <= max_t {
                let p = o.add(d.scale(t));
                res = RayHit {
                    hit: 1u32,
                    t,
                    n: vec3_normalize(Vec3::new(p.x * irx * irx, p.y * iry * iry, p.z * irz * irz)),
                };
            }
        }
    }
    res
}

#[cube]
fn ray_mesh_bvh(
    o: Vec3,
    d: Vec3,
    root: i32,
    bvh_bounds: &[f32],
    bvh_meta: &[i32],
    tri_verts: &[f32],
    max_t: f32,
) -> RayHit {
    let mut best_hit = 0u32;
    let mut best_t = 0.0f32;
    best_t = max_t;
    let mut best_n = Vec3::zero();

    if root >= 0i32 {
        let r_base = (root as usize) * 6usize;
        let rmin = Vec3::load(bvh_bounds, r_base);
        let rmax = Vec3::load(bvh_bounds, r_base + 3usize);
        let (rhit, _, _) = aabb_slab(o, d, rmin, rmax, best_t);
        if rhit != 0u32 {
            let mut stack = Array::<u32>::new(64usize);
            let mut sp = 0usize;
            stack[0usize] = root as u32;
            sp = 1usize;

            while sp > 0usize {
                sp = sp - 1usize;
                let node = stack[sp] as usize;
                let m_base = node * 4usize;
                let left = bvh_meta[m_base];
                let right = bvh_meta[m_base + 1usize];
                let first_tri = bvh_meta[m_base + 2usize];
                let tri_count = bvh_meta[m_base + 3usize];

                if tri_count > 0i32 {
                    let tc = tri_count as usize;
                    let ft = first_tri as usize;
                    for k in 0..tc {
                        let t_base = (ft + k) * 9usize;
                        let v0 = Vec3::load(tri_verts, t_base);
                        let v1 = Vec3::load(tri_verts, t_base + 3usize);
                        let v2 = Vec3::load(tri_verts, t_base + 6usize);
                        let h = ray_triangle(o, d, v0, v1, v2, best_t);
                        if h.hit != 0u32 && (best_hit == 0u32 && h.t <= best_t || h.t < best_t) {
                            best_hit = 1u32;
                            best_t = h.t;
                            best_n = h.n;
                        }
                    }
                } else {
                    let mut hit_l = 0u32;
                    let mut tl = 1.0e30f32;
                    if left >= 0i32 {
                        let lb = (left as usize) * 6usize;
                        let (hl, t_enter, _) = aabb_slab(
                            o,
                            d,
                            Vec3::load(bvh_bounds, lb),
                            Vec3::load(bvh_bounds, lb + 3usize),
                            best_t,
                        );
                        hit_l = hl;
                        tl = t_enter;
                    }
                    let mut hit_r = 0u32;
                    let mut tr = 1.0e30f32;
                    if right >= 0i32 {
                        let rb = (right as usize) * 6usize;
                        let (hr, t_enter, _) = aabb_slab(
                            o,
                            d,
                            Vec3::load(bvh_bounds, rb),
                            Vec3::load(bvh_bounds, rb + 3usize),
                            best_t,
                        );
                        hit_r = hr;
                        tr = t_enter;
                    }
                    if hit_l != 0u32 && hit_r != 0u32 {
                        if tl <= tr {
                            if sp < 64usize {
                                stack[sp] = right as u32;
                                sp = sp + 1usize;
                            }
                            if sp < 64usize {
                                stack[sp] = left as u32;
                                sp = sp + 1usize;
                            }
                        } else {
                            if sp < 64usize {
                                stack[sp] = left as u32;
                                sp = sp + 1usize;
                            }
                            if sp < 64usize {
                                stack[sp] = right as u32;
                                sp = sp + 1usize;
                            }
                        }
                    } else if hit_l != 0u32 {
                        if sp < 64usize {
                            stack[sp] = left as u32;
                            sp = sp + 1usize;
                        }
                    } else if hit_r != 0u32 && sp < 64usize {
                        stack[sp] = right as u32;
                        sp = sp + 1usize;
                    }
                }
            }
        }
    }

    RayHit {
        hit: best_hit,
        t: best_t,
        n: best_n,
    }
}

#[cube]
fn ray_hfield_dda(
    o: Vec3,
    d: Vec3,
    hf_id: usize,
    hf_meta: &[u32],
    hf_size: &[f32],
    hf_data: &[f32],
    max_t: f32,
) -> RayHit {
    let mut best_hit = 0u32;
    let mut best_t = 0.0f32;
    best_t = max_t;
    let mut best_n = Vec3::zero();

    let m_base = hf_id * 4usize;
    let nrow = hf_meta[m_base] as usize;
    let ncol = hf_meta[m_base + 1usize] as usize;
    let data_off = hf_meta[m_base + 2usize] as usize;

    let s_base = hf_id * 6usize;
    let rx = hf_size[s_base];
    let ry = hf_size[s_base + 1usize];
    let elev_z = hf_size[s_base + 2usize];
    let base_z = hf_size[s_base + 3usize];
    let z_max = hf_size[s_base + 4usize];

    if nrow >= 2usize && ncol >= 2usize && rx > 0.0f32 && ry > 0.0f32 {
        let dx_cell = (2.0f32 * rx) / f32::cast_from((ncol - 1usize) as u32);
        let dy_cell = (2.0f32 * ry) / f32::cast_from((nrow - 1usize) as u32);
        let max_cx = (ncol - 2usize) as i32;
        let max_cy = (nrow - 2usize) as i32;

        if f32::abs(d.x) <= 1.0e-9f32 && f32::abs(d.y) <= 1.0e-9f32 {
            if f32::abs(d.z) > 1.0e-12f32 && f32::abs(o.x) <= rx && f32::abs(o.y) <= ry {
                let gx_f = (o.x + rx) / dx_cell;
                let gy_f = (o.y + ry) / dy_cell;
                let mut cx = 0i32;
                cx = i32::cast_from(f32::floor(gx_f));
                let mut cy = 0i32;
                cy = i32::cast_from(f32::floor(gy_f));
                if cx < 0i32 {
                    cx = 0i32;
                }
                if cx > max_cx {
                    cx = max_cx;
                }
                if cy < 0i32 {
                    cy = 0i32;
                }
                if cy > max_cy {
                    cy = max_cy;
                }

                let u = f32::clamp(gx_f - f32::cast_from(cx), 0.0f32, 1.0f32);
                let v = f32::clamp(gy_f - f32::cast_from(cy), 0.0f32, 1.0f32);

                let c_u = cx as usize;
                let r_u = cy as usize;
                let idx00 = data_off + r_u * ncol + c_u;
                let h00 = hf_data[idx00] * elev_z;
                let h10 = hf_data[idx00 + 1usize] * elev_z;
                let h01 = hf_data[idx00 + ncol] * elev_z;
                let h11 = hf_data[idx00 + ncol + 1usize] * elev_z;

                let mut z_surf = 0.0f32;
                let mut nx = 0.0f32;
                let mut ny = 0.0f32;
                if u >= v {
                    z_surf = h00 + u * (h10 - h00) + v * (h11 - h10);
                    nx = (h00 - h10) / dx_cell;
                    ny = (h10 - h11) / dy_cell;
                } else {
                    z_surf = h00 + u * (h11 - h01) + v * (h01 - h00);
                    nx = (h01 - h11) / dx_cell;
                    ny = (h00 - h01) / dy_cell;
                }

                let t = (z_surf - o.z) / d.z;
                if t >= 0.0f32 && t <= best_t {
                    let mut n = Vec3::zero();
                    n = vec3_normalize(Vec3::new(nx, ny, 1.0f32));
                    if n.dot(d) > 0.0f32 {
                        n = n.scale(-1.0f32);
                    }
                    best_hit = 1u32;
                    best_t = t;
                    best_n = n;
                }
            }
        } else {
            let bmin = Vec3::new(-rx, -ry, -f32::abs(base_z));
            let bmax = Vec3::new(rx, ry, z_max);
            let (aabb_ok, t_enter, t_exit) = aabb_slab(o, d, bmin, bmax, best_t);

            if aabb_ok != 0u32 {
                let t_start = f32::max(t_enter, 0.0f32);
                let t_end = f32::min(t_exit, best_t);

                let p_start = o.add(d.scale(t_start));
                let gx = f32::floor((p_start.x + rx) / dx_cell);
                let gy = f32::floor((p_start.y + ry) / dy_cell);
                let mut cx = 0i32;
                cx = i32::cast_from(gx);
                let mut cy = 0i32;
                cy = i32::cast_from(gy);
                if cx < 0i32 {
                    cx = 0i32;
                }
                if cx > max_cx {
                    cx = max_cx;
                }
                if cy < 0i32 {
                    cy = 0i32;
                }
                if cy > max_cy {
                    cy = max_cy;
                }

                let mut step_x = 0i32;
                let mut t_delta_x = 1.0e30f32;
                let mut t_max_x = 1.0e30f32;
                if d.x > 1.0e-12f32 {
                    step_x = 1i32;
                    t_delta_x = dx_cell / d.x;
                    let next_x = -rx + f32::cast_from(cx + 1i32) * dx_cell;
                    t_max_x = (next_x - o.x) / d.x;
                } else if d.x < -1.0e-12f32 {
                    step_x = -1i32;
                    t_delta_x = -dx_cell / d.x;
                    let next_x = -rx + f32::cast_from(cx) * dx_cell;
                    t_max_x = (next_x - o.x) / d.x;
                }

                let mut step_y = 0i32;
                let mut t_delta_y = 1.0e30f32;
                let mut t_max_y = 1.0e30f32;
                if d.y > 1.0e-12f32 {
                    step_y = 1i32;
                    t_delta_y = dy_cell / d.y;
                    let next_y = -ry + f32::cast_from(cy + 1i32) * dy_cell;
                    t_max_y = (next_y - o.y) / d.y;
                } else if d.y < -1.0e-12f32 {
                    step_y = -1i32;
                    t_delta_y = -dy_cell / d.y;
                    let next_y = -ry + f32::cast_from(cy) * dy_cell;
                    t_max_y = (next_y - o.y) / d.y;
                }

                let max_steps = ncol + nrow + 4usize;
                let mut done = 0u32;
                let mut step = 0usize;
                while done == 0u32 && step < max_steps {
                    let c_u = cx as usize;
                    let r_u = cy as usize;
                    let x0 = -rx + f32::cast_from(cx) * dx_cell;
                    let x1 = x0 + dx_cell;
                    let y0 = -ry + f32::cast_from(cy) * dy_cell;
                    let y1 = y0 + dy_cell;

                    let idx00 = data_off + r_u * ncol + c_u;
                    let idx10 = idx00 + 1usize;
                    let idx01 = idx00 + ncol;
                    let idx11 = idx01 + 1usize;

                    let p00 = Vec3::new(x0, y0, hf_data[idx00] * elev_z);
                    let p10 = Vec3::new(x1, y0, hf_data[idx10] * elev_z);
                    let p01 = Vec3::new(x0, y1, hf_data[idx01] * elev_z);
                    let p11 = Vec3::new(x1, y1, hf_data[idx11] * elev_z);

                    let h1 = ray_triangle(o, d, p00, p10, p11, best_t);
                    if h1.hit != 0u32 && (best_hit == 0u32 && h1.t <= best_t || h1.t < best_t) {
                        best_hit = 1u32;
                        best_t = h1.t;
                        best_n = h1.n;
                    }
                    let h2 = ray_triangle(o, d, p00, p11, p01, best_t);
                    if h2.hit != 0u32 && (best_hit == 0u32 && h2.t <= best_t || h2.t < best_t) {
                        best_hit = 1u32;
                        best_t = h2.t;
                        best_n = h2.n;
                    }

                    if best_hit != 0u32 {
                        done = 1u32;
                    } else if t_max_x < t_max_y {
                        if t_max_x > t_end || step_x == 0i32 {
                            done = 1u32;
                        } else {
                            cx = cx + step_x;
                            t_max_x = t_max_x + t_delta_x;
                            if cx < 0i32 || cx > max_cx {
                                done = 1u32;
                            }
                        }
                    } else if t_max_y > t_end || step_y == 0i32 {
                        done = 1u32;
                    } else {
                        cy = cy + step_y;
                        t_max_y = t_max_y + t_delta_y;
                        if cy < 0i32 || cy > max_cy {
                            done = 1u32;
                        }
                    }
                    step = step + 1usize;
                }
            }
        }
    }

    RayHit {
        hit: best_hit,
        t: best_t,
        n: best_n,
    }
}

#[cube(launch_unchecked)]
fn transform_rays_kernel(
    pos_w: &[f32],
    quat_w: &[f32],
    local_starts: &[f32],
    local_dirs: &[f32],
    out_starts: &mut [f32],
    out_dirs: &mut [f32],
    nworld: u32,
    nray: u32,
    pos_worlds: u32,
    quat_worlds: u32,
    zero_starts: u32,
) {
    let tid = ABSOLUTE_POS;
    let nr = nray as usize;
    let total = (nworld as usize) * nr;
    if tid >= total {
        terminate!();
    }
    let w = tid / nr;
    let r = tid - w * nr;
    let pw = if pos_worlds == 1u32 { 0usize } else { w };
    let qw = if quat_worlds == 1u32 { 0usize } else { w };

    let p = Vec3::load(pos_w, pw * 3usize);
    let q = Quat::load(quat_w, qw * 4usize).normalized();
    let ld = Vec3::load(local_dirs, r * 3usize);

    let mut ws = Vec3::zero();
    ws = p;
    if zero_starts == 0u32 {
        let ls = Vec3::load(local_starts, r * 3usize);
        ws = p.add(q.rotate(ls));
    }
    let wd = q.rotate(ld);
    ws.store(out_starts, tid * 3usize);
    wd.store(out_dirs, tid * 3usize);
}

#[cube(launch_unchecked)]
fn geom_poses_kernel(
    geom_meta: &[i32],
    geom_f32: &[f32],
    xpos: &[f32],
    xquat: &[f32],
    out_gpos: &mut [f32],
    out_gquat: &mut [f32],
    nworld: u32,
    nb: u32,
    ngeom: u32,
) {
    let tid = ABSOLUTE_POS;
    let total = (nworld as usize) * (ngeom as usize);
    if tid >= total {
        terminate!();
    }
    let ng = ngeom as usize;
    let w = tid / ng;
    let g = tid - w * ng;
    let body = geom_meta[g * 4usize + 1usize] as usize;
    let gf = g * 12usize;
    let lpos = Vec3::load(geom_f32, gf);
    let lquat = Quat::load(geom_f32, gf + 3usize);

    if body == 0usize {
        lpos.store(out_gpos, tid * 3usize);
        lquat.store(out_gquat, tid * 4usize);
    } else {
        let nb_u = nb as usize;
        let b_idx = w * nb_u + body;
        let bpos = Vec3::load(xpos, b_idx * 3usize);
        let bquat = Quat::load(xquat, b_idx * 4usize).normalized();
        let wpos = bpos.add(bquat.rotate(lpos));
        let wquat = bquat.mul(lquat).normalized();
        wpos.store(out_gpos, tid * 3usize);
        wquat.store(out_gquat, tid * 4usize);
    }
}

#[cube(launch_unchecked)]
fn raycast_kernel(
    geom_meta: &[i32],
    geom_f32: &[f32],
    gpos_buf: &[f32],
    gquat_buf: &[f32],
    mesh_bvh_root: &[i32],
    bvh_bounds: &[f32],
    bvh_meta: &[i32],
    tri_verts: &[f32],
    hf_meta: &[u32],
    hf_size: &[f32],
    hf_data: &[f32],
    pnt: &[f32],
    vec: &[f32],
    bodyexclude: &[i32],
    out_dist: &mut [f32],
    out_geomid: &mut [i32],
    out_normal: &mut [f32],
    nworld: u32,
    nray: u32,
    ngeom: u32,
    pnt_worlds: u32,
    vec_worlds: u32,
    gpose_worlds: u32,
    has_gpose: u32,
    has_excl: u32,
    excl_len: u32,
    flg_static: u32,
    group_mask: u32,
    max_dist: f32,
    compute_normal: u32,
) {
    let tid = ABSOLUTE_POS;
    let nr = nray as usize;
    let total = (nworld as usize) * nr;
    if tid >= total {
        terminate!();
    }
    let w = tid / nr;
    let r = tid - w * nr;

    let pw = if pnt_worlds == 1u32 { 0usize } else { w };
    let vw = if vec_worlds == 1u32 { 0usize } else { w };
    let o_w = Vec3::load(pnt, (pw * nr + r) * 3usize);
    let d_raw = Vec3::load(vec, (vw * nr + r) * 3usize);
    let d_n2 = d_raw.norm_sq();

    if d_n2 <= 1.0e-24f32 {
        out_dist[tid] = -1.0f32;
        out_geomid[tid] = -1i32;
        if compute_normal != 0u32 {
            Vec3::zero().store(out_normal, tid * 3usize);
        }
        terminate!();
    }

    let d_w = d_raw.scale(d_n2.sqrt().recip());
    let mut excl = 0i32;
    excl = -1i32;
    if has_excl != 0u32 {
        let ex_idx = if excl_len == 1u32 { 0usize } else { r };
        excl = bodyexclude[ex_idx];
    }

    let ng = ngeom as usize;
    let gw = if gpose_worlds == 1u32 { 0usize } else { w };

    let mut best_hit = 0u32;
    let mut best_t = 0.0f32;
    best_t = max_dist;
    let mut best_geom = 0i32;
    best_geom = -1i32;
    let mut best_n = Vec3::zero();

    for g in 0..ng {
        let gm = g * 4usize;
        let kind = geom_meta[gm];
        let body = geom_meta[gm + 1usize];
        let group = geom_meta[gm + 2usize];
        let dataid = geom_meta[gm + 3usize];

        let mut active = 1u32;
        if kind == TAG_SKIP {
            active = 0u32;
        }
        if flg_static == 0u32 && body == 0i32 {
            active = 0u32;
        }
        if excl >= 0i32 && body == excl {
            active = 0u32;
        }
        if group_mask != 0xffff_ffffu32 {
            if group >= 0i32 && group < 6i32 {
                let bit = 1u32 << (group as u32);
                if (group_mask & bit) == 0u32 {
                    active = 0u32;
                }
            } else {
                active = 0u32;
            }
        }

        if active != 0u32 {
            let gf = g * 12usize;
            let mut gpos = Vec3::zero();
            gpos = Vec3::load(geom_f32, gf);
            let mut gquat = Quat::identity();
            gquat = Quat::load(geom_f32, gf + 3usize);
            if has_gpose != 0u32 {
                let gp_idx = gw * ng + g;
                gpos = Vec3::load(gpos_buf, gp_idx * 3usize);
                gquat = Quat::load(gquat_buf, gp_idx * 4usize);
            }
            let rbound = geom_f32[gf + 10usize];

            let rel = o_w.sub(gpos);
            let mut pass_bound = 1u32;
            if rbound > 0.0f32 {
                let bb = rel.dot(d_w);
                let cc = rel.norm_sq() - rbound * rbound;
                let disc = bb * bb - cc;
                if disc < 0.0f32 {
                    pass_bound = 0u32;
                } else {
                    let s = disc.sqrt();
                    let t_far = -bb + s;
                    let t_near = -bb - s;
                    if t_far < 0.0f32 || t_near > best_t {
                        pass_bound = 0u32;
                    }
                }
            }

            if pass_bound != 0u32 {
                let iq = gquat.conjugate();
                let o_l = iq.rotate(rel);
                let d_l = iq.rotate(d_w);
                let sx = geom_f32[gf + 7usize];
                let sy = geom_f32[gf + 8usize];
                let sz = geom_f32[gf + 9usize];

                let mut res = hit_none();
                if kind == TAG_PLANE {
                    res = ray_plane(o_l, d_l, sx, sy, best_t);
                } else if kind == TAG_SPHERE {
                    res = ray_sphere(o_l, d_l, sx, best_t);
                } else if kind == TAG_CAPSULE {
                    res = ray_capsule(o_l, d_l, sx, sy, best_t);
                } else if kind == TAG_CYLINDER {
                    res = ray_cylinder(o_l, d_l, sx, sy, best_t);
                } else if kind == TAG_BOX {
                    res = ray_box(o_l, d_l, Vec3::new(sx, sy, sz), best_t);
                } else if kind == TAG_ELLIPSOID {
                    res = ray_ellipsoid(o_l, d_l, Vec3::new(sx, sy, sz), best_t);
                } else if kind == TAG_MESH {
                    if dataid >= 0i32 {
                        let root = mesh_bvh_root[dataid as usize];
                        res = ray_mesh_bvh(o_l, d_l, root, bvh_bounds, bvh_meta, tri_verts, best_t);
                    }
                } else if kind == TAG_HFIELD && dataid >= 0i32 {
                    res = ray_hfield_dda(
                        o_l,
                        d_l,
                        dataid as usize,
                        hf_meta,
                        hf_size,
                        hf_data,
                        best_t,
                    );
                }

                if res.hit != 0u32
                    && res.t >= 0.0f32
                    && res.t <= max_dist
                    && (best_hit == 0u32 || res.t < best_t)
                {
                    best_hit = 1u32;
                    best_t = res.t;
                    best_geom = g as i32;
                    if compute_normal != 0u32 {
                        best_n = gquat.rotate(res.n);
                    }
                }
            }
        }
    }

    if best_hit != 0u32 {
        out_dist[tid] = best_t;
        out_geomid[tid] = best_geom;
        if compute_normal != 0u32 {
            best_n.store(out_normal, tid * 3usize);
        }
    } else {
        out_dist[tid] = -1.0f32;
        out_geomid[tid] = -1i32;
        if compute_normal != 0u32 {
            Vec3::zero().store(out_normal, tid * 3usize);
        }
    }
}

fn to_f32<const D: usize>(t: &Tensor<D>) -> Option<CubeTensor> {
    if t.dtype() != DType::F32 || t.is_tracked() {
        return None;
    }
    t.clone()
        .without_autodiff()
        .try_into_primitive::<Wgpu>()
        .ok()
        .map(into_contiguous)
}

fn to_i32<const D: usize>(t: &Tensor<D, BurnInt>) -> Option<CubeTensor> {
    if t.dtype() != DType::I32 {
        return None;
    }
    t.clone()
        .try_into_primitive::<Wgpu>()
        .ok()
        .map(into_contiguous)
}

fn wrap_f32<const D: usize>(
    client: &Client,
    cube_device: &CubeDevice,
    shape: [usize; D],
    handle: Handle,
) -> Tensor<D> {
    Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
        client.clone(),
        cube_device.clone(),
        shape.into(),
        handle,
        DType::F32,
    ))
}

fn wrap_i32<const D: usize>(
    client: &Client,
    cube_device: &CubeDevice,
    shape: [usize; D],
    handle: Handle,
) -> Tensor<D, BurnInt> {
    Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
        client.clone(),
        cube_device.clone(),
        shape.into(),
        handle,
        DType::I32,
    ))
}

pub(crate) fn transform_rays_metal(
    nworld: usize,
    pos_w: &Tensor<2>,
    quat_w: &Tensor<2>,
    local_starts: &Tensor<2>,
    local_dirs: &Tensor<2>,
    zero_starts: bool,
) -> Option<(Tensor<3>, Tensor<3>)> {
    let base_dev = pos_w.device().without_autodiff();
    let cube_device = match base_dev.as_dispatch() {
        DispatchDevice::Cube(cd @ CubeDevice::Metal(_)) => cd.clone(),
        _ => return None,
    };
    if quat_w.device().without_autodiff() != base_dev
        || local_dirs.device().without_autodiff() != base_dev
        || (!zero_starts && local_starts.device().without_autodiff() != base_dev)
    {
        return None;
    }

    let [np, _] = pos_w.dims();
    let [nq, _] = quat_w.dims();
    let [nr, _] = local_dirs.dims();
    let pos_c = to_f32(pos_w)?;
    let quat_c = to_f32(quat_w)?;
    let ld_c = to_f32(local_dirs)?;
    let client = pos_c.client.clone();

    let (ls_handle, ls_len) = if zero_starts {
        (ld_c.handle.clone(), 1usize)
    } else {
        let ls_c = to_f32(local_starts)?;
        (ls_c.handle, nr * 3)
    };

    let total = nworld.checked_mul(nr)?;
    let out_elems = total.checked_mul(3)?;
    let out_bytes = out_elems.checked_mul(size_of::<f32>())?.max(4);
    let out_s_handle = client.empty(out_bytes);
    let out_d_handle = client.empty(out_bytes);
    let blocks = u32::try_from(total).ok()?.div_ceil(256);

    unsafe {
        transform_rays_kernel::launch_unchecked(
            &client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(pos_c.handle, np * 3),
            BufferArg::from_raw_parts(quat_c.handle, nq * 4),
            BufferArg::from_raw_parts(ls_handle, ls_len),
            BufferArg::from_raw_parts(ld_c.handle, nr * 3),
            BufferArg::from_raw_parts(out_s_handle.clone(), out_elems),
            BufferArg::from_raw_parts(out_d_handle.clone(), out_elems),
            u32::try_from(nworld).ok()?,
            u32::try_from(nr).ok()?,
            u32::try_from(np).ok()?,
            u32::try_from(nq).ok()?,
            u32::from(zero_starts),
        );
    }

    Some((
        wrap_f32(&client, &cube_device, [nworld, nr, 3], out_s_handle),
        wrap_f32(&client, &cube_device, [nworld, nr, 3], out_d_handle),
    ))
}

pub(crate) struct MetalRayScene {
    device: Device,
    cube_device: CubeDevice,
    client: Client,
    ngeom: usize,
    geom_meta: Handle,
    geom_meta_len: usize,
    geom_f32: Handle,
    geom_f32_len: usize,
    mesh_bvh_root: Handle,
    mesh_bvh_root_len: usize,
    bvh_bounds: Handle,
    bvh_bounds_len: usize,
    bvh_meta: Handle,
    bvh_meta_len: usize,
    tri_verts: Handle,
    tri_verts_len: usize,
    hf_meta: Handle,
    hf_meta_len: usize,
    hf_size: Handle,
    hf_size_len: usize,
    hf_data: Handle,
    hf_data_len: usize,
    dummy_f32: Handle,
    dummy_i32: Handle,
}

impl MetalRayScene {
    pub(crate) fn try_upload(
        device: &Device,
        geoms: &[RayGeom],
        mesh_bvh_root: &[i32],
        bvh_bounds: &[f32],
        bvh_meta: &[i32],
        tri_verts: &[f32],
        hfields: &[CompiledHField],
        hfield_data_flat: &[f32],
    ) -> Option<Self> {
        let base_dev = device.clone().without_autodiff();
        let cube_device = match base_dev.as_dispatch() {
            DispatchDevice::Cube(cd @ CubeDevice::Metal(_)) => cd.clone(),
            _ => return None,
        };
        let client = cube_device.client();

        let mut gmeta = Vec::with_capacity((geoms.len() * 4).max(1));
        let mut gf32 = Vec::with_capacity((geoms.len() * 12).max(1));
        for g in geoms {
            let mut tag = geom_tag(g.kind);
            if tag == TAG_MESH && (g.dataid < 0 || (g.dataid as usize) >= mesh_bvh_root.len()) {
                tag = TAG_SKIP;
            }
            if tag == TAG_HFIELD && (g.dataid < 0 || (g.dataid as usize) >= hfields.len()) {
                tag = TAG_SKIP;
            }
            gmeta.push(tag);
            gmeta.push(i32::try_from(g.body).ok()?);
            gmeta.push(g.group);
            gmeta.push(g.dataid);
            gf32.extend_from_slice(&g.pos);
            gf32.extend_from_slice(&g.quat);
            gf32.extend_from_slice(&g.size);
            gf32.push(g.rbound);
            gf32.push(0.0);
        }
        if gmeta.is_empty() {
            gmeta.push(TAG_SKIP);
        }
        if gf32.is_empty() {
            gf32.push(0.0);
        }

        let roots: Vec<i32> = if mesh_bvh_root.is_empty() {
            vec![-1]
        } else {
            mesh_bvh_root.to_vec()
        };
        let bounds: Vec<f32> = if bvh_bounds.is_empty() {
            vec![0.0]
        } else {
            bvh_bounds.to_vec()
        };
        let bmeta: Vec<i32> = if bvh_meta.is_empty() {
            vec![-1]
        } else {
            bvh_meta.to_vec()
        };
        let tverts: Vec<f32> = if tri_verts.is_empty() {
            vec![0.0]
        } else {
            tri_verts.to_vec()
        };

        let mut hmeta = Vec::with_capacity((hfields.len() * 4).max(1));
        let mut hsize = Vec::with_capacity((hfields.len() * 6).max(1));
        for hf in hfields {
            hmeta.push(u32::try_from(hf.nrow).ok()?);
            hmeta.push(u32::try_from(hf.ncol).ok()?);
            hmeta.push(u32::try_from(hf.data_offset).ok()?);
            hmeta.push(0u32);
            hsize.extend_from_slice(&hf.size);
            hsize.push(hf.z_max);
            hsize.push(0.0);
        }
        if hmeta.is_empty() {
            hmeta.push(0);
        }
        if hsize.is_empty() {
            hsize.push(0.0);
        }
        let hdata: Vec<f32> = if hfield_data_flat.is_empty() {
            vec![0.0]
        } else {
            hfield_data_flat.to_vec()
        };

        Some(Self {
            device: base_dev,
            cube_device,
            geom_meta: client.create_from_slice(i32::as_bytes(&gmeta)),
            geom_meta_len: gmeta.len(),
            geom_f32: client.create_from_slice(f32::as_bytes(&gf32)),
            geom_f32_len: gf32.len(),
            mesh_bvh_root: client.create_from_slice(i32::as_bytes(&roots)),
            mesh_bvh_root_len: roots.len(),
            bvh_bounds: client.create_from_slice(f32::as_bytes(&bounds)),
            bvh_bounds_len: bounds.len(),
            bvh_meta: client.create_from_slice(i32::as_bytes(&bmeta)),
            bvh_meta_len: bmeta.len(),
            tri_verts: client.create_from_slice(f32::as_bytes(&tverts)),
            tri_verts_len: tverts.len(),
            hf_meta: client.create_from_slice(u32::as_bytes(&hmeta)),
            hf_meta_len: hmeta.len(),
            hf_size: client.create_from_slice(f32::as_bytes(&hsize)),
            hf_size_len: hsize.len(),
            hf_data: client.create_from_slice(f32::as_bytes(&hdata)),
            hf_data_len: hdata.len(),
            dummy_f32: client.create_from_slice(f32::as_bytes(&[0.0f32])),
            dummy_i32: client.create_from_slice(i32::as_bytes(&[-1i32])),
            client,
            ngeom: geoms.len(),
        })
    }

    pub(crate) fn geom_poses(&self, pose: &RayPose) -> Option<(Tensor<3>, Tensor<3>)> {
        if pose.xpos.device().without_autodiff() != self.device
            || pose.xquat.device().without_autodiff() != self.device
        {
            return None;
        }
        let [n, nb, _] = pose.xpos.dims();
        let xpos_c = to_f32(&pose.xpos)?;
        let xquat_c = to_f32(&pose.xquat)?;
        let total = n.checked_mul(self.ngeom)?;
        let pos_elems = total.checked_mul(3)?;
        let quat_elems = total.checked_mul(4)?;
        let pos_handle = self
            .client
            .empty(pos_elems.checked_mul(size_of::<f32>())?.max(4));
        let quat_handle = self
            .client
            .empty(quat_elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(total).ok()?.div_ceil(256);

        unsafe {
            geom_poses_kernel::launch_unchecked(
                &self.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(self.geom_meta.clone(), self.geom_meta_len),
                BufferArg::from_raw_parts(self.geom_f32.clone(), self.geom_f32_len),
                BufferArg::from_raw_parts(xpos_c.handle, n * nb * 3),
                BufferArg::from_raw_parts(xquat_c.handle, n * nb * 4),
                BufferArg::from_raw_parts(pos_handle.clone(), pos_elems),
                BufferArg::from_raw_parts(quat_handle.clone(), quat_elems),
                u32::try_from(n).ok()?,
                u32::try_from(nb).ok()?,
                u32::try_from(self.ngeom).ok()?,
            );
        }

        Some((
            wrap_f32(
                &self.client,
                &self.cube_device,
                [n, self.ngeom, 3],
                pos_handle,
            ),
            wrap_f32(
                &self.client,
                &self.cube_device,
                [n, self.ngeom, 4],
                quat_handle,
            ),
        ))
    }

    pub(crate) fn rays(
        &self,
        nworld: usize,
        pnt: &Tensor<3>,
        vec: &Tensor<3>,
        gpose: Option<(&Tensor<3>, &Tensor<3>)>,
        filter: &RayFilter,
        bodyexclude: Option<&Tensor<1, BurnInt>>,
    ) -> Option<RayOutput> {
        if pnt.device().without_autodiff() != self.device
            || vec.device().without_autodiff() != self.device
        {
            return None;
        }
        let [np, nr, _] = pnt.dims();
        let [nv, _, _] = vec.dims();
        let pnt_c = to_f32(pnt)?;
        let vec_c = to_f32(vec)?;

        let (has_gpose, gpose_worlds, gp_handle, gp_len, gq_handle, gq_len) =
            if let Some((gp, gq)) = gpose {
                if gp.device().without_autodiff() != self.device
                    || gq.device().without_autodiff() != self.device
                {
                    return None;
                }
                let ngw = gp.dims()[0];
                let gp_c = to_f32(gp)?;
                let gq_c = to_f32(gq)?;
                (
                    1u32,
                    u32::try_from(ngw).ok()?,
                    gp_c.handle,
                    ngw * self.ngeom * 3,
                    gq_c.handle,
                    ngw * self.ngeom * 4,
                )
            } else {
                (
                    0u32,
                    1u32,
                    self.dummy_f32.clone(),
                    1usize,
                    self.dummy_f32.clone(),
                    1usize,
                )
            };

        let (has_excl, excl_len, excl_handle) = if let Some(ex) = bodyexclude {
            if ex.device().without_autodiff() != self.device {
                return None;
            }
            let el = ex.dims()[0];
            let ex_c = to_i32(ex)?;
            (1u32, el, ex_c.handle)
        } else {
            (0u32, 1usize, self.dummy_i32.clone())
        };

        let total = nworld.checked_mul(nr)?;
        let dist_handle = self
            .client
            .empty(total.checked_mul(size_of::<f32>())?.max(4));
        let geom_handle = self
            .client
            .empty(total.checked_mul(size_of::<i32>())?.max(4));
        let (norm_elems, norm_handle) = if filter.compute_normal {
            let elems = total.checked_mul(3)?;
            (
                elems,
                self.client
                    .empty(elems.checked_mul(size_of::<f32>())?.max(4)),
            )
        } else {
            (1usize, self.dummy_f32.clone())
        };

        let group_mask = match filter.geomgroup {
            None => 0xffff_ffffu32,
            Some(flags) => {
                let mut m = 0u32;
                for (i, &on) in flags.iter().enumerate() {
                    if on {
                        m |= 1u32 << i;
                    }
                }
                m
            }
        };
        let max_dist = if filter.max_dist.is_finite() {
            filter.max_dist
        } else {
            1.0e30f32
        };

        let blocks = u32::try_from(total).ok()?.div_ceil(256);

        unsafe {
            raycast_kernel::launch_unchecked(
                &self.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(self.geom_meta.clone(), self.geom_meta_len),
                BufferArg::from_raw_parts(self.geom_f32.clone(), self.geom_f32_len),
                BufferArg::from_raw_parts(gp_handle, gp_len),
                BufferArg::from_raw_parts(gq_handle, gq_len),
                BufferArg::from_raw_parts(self.mesh_bvh_root.clone(), self.mesh_bvh_root_len),
                BufferArg::from_raw_parts(self.bvh_bounds.clone(), self.bvh_bounds_len),
                BufferArg::from_raw_parts(self.bvh_meta.clone(), self.bvh_meta_len),
                BufferArg::from_raw_parts(self.tri_verts.clone(), self.tri_verts_len),
                BufferArg::from_raw_parts(self.hf_meta.clone(), self.hf_meta_len),
                BufferArg::from_raw_parts(self.hf_size.clone(), self.hf_size_len),
                BufferArg::from_raw_parts(self.hf_data.clone(), self.hf_data_len),
                BufferArg::from_raw_parts(pnt_c.handle, np * nr * 3),
                BufferArg::from_raw_parts(vec_c.handle, nv * nr * 3),
                BufferArg::from_raw_parts(excl_handle, excl_len),
                BufferArg::from_raw_parts(dist_handle.clone(), total),
                BufferArg::from_raw_parts(geom_handle.clone(), total),
                BufferArg::from_raw_parts(norm_handle.clone(), norm_elems),
                u32::try_from(nworld).ok()?,
                u32::try_from(nr).ok()?,
                u32::try_from(self.ngeom).ok()?,
                u32::try_from(np).ok()?,
                u32::try_from(nv).ok()?,
                gpose_worlds,
                has_gpose,
                has_excl,
                u32::try_from(excl_len).ok()?,
                u32::from(filter.flg_static),
                group_mask,
                max_dist,
                u32::from(filter.compute_normal),
            );
        }

        Some(RayOutput {
            dist: wrap_f32(&self.client, &self.cube_device, [nworld, nr], dist_handle),
            geomid: wrap_i32(&self.client, &self.cube_device, [nworld, nr], geom_handle),
            normal: filter.compute_normal.then(|| {
                wrap_f32(
                    &self.client,
                    &self.cube_device,
                    [nworld, nr, 3],
                    norm_handle,
                )
            }),
        })
    }
}
