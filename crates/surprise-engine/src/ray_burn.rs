use burn::tensor::{Bool, Int, Tensor, TensorData};
use surprise_model::GeomType;

use crate::Result;
use crate::ray::{CompiledHField, RayFilter, RayGeom, RayOutput, RayPose, RenderContext};

type Vec3T = (Tensor<2>, Tensor<2>, Tensor<2>);
type HitOut = (Tensor<2, Bool>, Tensor<2>, Option<Vec3T>);

struct RayBatch<'a> {
    ox: &'a Tensor<2>,
    oy: &'a Tensor<2>,
    oz: &'a Tensor<2>,
    dx: &'a Tensor<2>,
    dy: &'a Tensor<2>,
    dz: &'a Tensor<2>,
}

fn split_vec3(t: &Tensor<3>) -> Vec3T {
    let [n, r, _] = t.dims();
    let x = t.clone().slice([0..n, 0..r, 0..1]).squeeze_dim::<2>(2);
    let y = t.clone().slice([0..n, 0..r, 1..2]).squeeze_dim::<2>(2);
    let z = t.clone().slice([0..n, 0..r, 2..3]).squeeze_dim::<2>(2);
    (x, y, z)
}

fn split_quat(t: &Tensor<3>) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let [n, r, _] = t.dims();
    let w = t.clone().slice([0..n, 0..r, 0..1]).squeeze_dim::<2>(2);
    let x = t.clone().slice([0..n, 0..r, 1..2]).squeeze_dim::<2>(2);
    let y = t.clone().slice([0..n, 0..r, 2..3]).squeeze_dim::<2>(2);
    let z = t.clone().slice([0..n, 0..r, 3..4]).squeeze_dim::<2>(2);
    (w, x, y, z)
}

fn join_vec3(x: Tensor<2>, y: Tensor<2>, z: Tensor<2>) -> Tensor<3> {
    Tensor::cat(
        vec![
            x.unsqueeze_dim::<3>(2),
            y.unsqueeze_dim::<3>(2),
            z.unsqueeze_dim::<3>(2),
        ],
        2,
    )
}

fn join_quat(w: Tensor<2>, x: Tensor<2>, y: Tensor<2>, z: Tensor<2>) -> Tensor<3> {
    Tensor::cat(
        vec![
            w.unsqueeze_dim::<3>(2),
            x.unsqueeze_dim::<3>(2),
            y.unsqueeze_dim::<3>(2),
            z.unsqueeze_dim::<3>(2),
        ],
        2,
    )
}

fn quat_rotate_components(
    q: (&Tensor<2>, &Tensor<2>, &Tensor<2>, &Tensor<2>),
    v: (&Tensor<2>, &Tensor<2>, &Tensor<2>),
) -> Vec3T {
    let (qw, qx, qy, qz) = q;
    let (vx, vy, vz) = v;
    let tx = (qy.clone() * vz.clone() - qz.clone() * vy.clone()).mul_scalar(2.0);
    let ty = (qz.clone() * vx.clone() - qx.clone() * vz.clone()).mul_scalar(2.0);
    let tz = (qx.clone() * vy.clone() - qy.clone() * vx.clone()).mul_scalar(2.0);
    let rx =
        vx.clone() + qw.clone() * tx.clone() + qy.clone() * tz.clone() - qz.clone() * ty.clone();
    let ry =
        vy.clone() + qw.clone() * ty.clone() + qz.clone() * tx.clone() - qx.clone() * tz.clone();
    let rz = vz.clone() + qw.clone() * tz + qx.clone() * ty - qy.clone() * tx;
    (rx, ry, rz)
}

pub(crate) fn quat_rotate_tensor3(q: &Tensor<3>, v: &Tensor<3>) -> Tensor<3> {
    let (qw, qx, qy, qz) = split_quat(q);
    let (vx, vy, vz) = split_vec3(v);
    let (rx, ry, rz) = quat_rotate_components((&qw, &qx, &qy, &qz), (&vx, &vy, &vz));
    join_vec3(rx, ry, rz)
}

pub(crate) fn quat_mul_tensor3(a: &Tensor<3>, b: &Tensor<3>) -> Tensor<3> {
    let (aw, ax, ay, az) = split_quat(a);
    let (bw, bx, by, bz) = split_quat(b);
    let w = aw.clone() * bw.clone()
        - ax.clone() * bx.clone()
        - ay.clone() * by.clone()
        - az.clone() * bz.clone();
    let x = aw.clone() * bx.clone() + ax.clone() * bw.clone() + ay.clone() * bz.clone()
        - az.clone() * by.clone();
    let y = aw.clone() * by.clone() - ax.clone() * bz.clone()
        + ay.clone() * bw.clone()
        + az.clone() * bx.clone();
    let z = aw * bz + ax * by - ay * bx + az * bw;
    let inv = (w.clone().square() + x.clone().square() + y.clone().square() + z.clone().square())
        .clamp_min(1e-24)
        .sqrt()
        .recip();
    join_quat(w * inv.clone(), x * inv.clone(), y * inv.clone(), z * inv)
}

pub(crate) fn transform_rays_burn(
    n: usize,
    pos_w: &Tensor<2>,
    quat_w: &Tensor<2>,
    local_starts: &Tensor<2>,
    local_dirs: &Tensor<2>,
    zero_starts: bool,
) -> (Tensor<3>, Tensor<3>) {
    let [np, _] = pos_w.dims();
    let [nq, _] = quat_w.dims();
    let [r, _] = local_dirs.dims();
    let p3 = pos_w.clone().unsqueeze_dim::<3>(1);
    let q_raw = quat_w.clone().unsqueeze_dim::<3>(1);
    let (qw, qx, qy, qz) = split_quat(&q_raw);
    let q_inv =
        (qw.clone().square() + qx.clone().square() + qy.clone().square() + qz.clone().square())
            .clamp_min(1e-24)
            .sqrt()
            .recip();
    let qw = qw * q_inv.clone();
    let qx = qx * q_inv.clone();
    let qy = qy * q_inv.clone();
    let qz = qz * q_inv;
    let q_norm = join_quat(qw, qx, qy, qz);
    let q_b = if nq == 1 && n > 1 {
        q_norm.repeat_dim(0, n)
    } else {
        q_norm
    };
    let ld3 = local_dirs.clone().unsqueeze_dim::<3>(0);
    let world_dirs = quat_rotate_tensor3(&q_b, &ld3);
    let world_starts = if zero_starts {
        let p_b = if np == 1 && n > 1 {
            p3.repeat_dim(0, n)
        } else {
            p3
        };
        p_b.repeat_dim(1, r)
    } else {
        let ls3 = local_starts.clone().unsqueeze_dim::<3>(0);
        p3 + quat_rotate_tensor3(&q_b, &ls3)
    };
    (world_starts, world_dirs)
}

pub(crate) fn geom_poses_burn(geoms: &[RayGeom], pose: &RayPose) -> (Tensor<3>, Tensor<3>) {
    let n = pose.xpos.dims()[0];
    let g = geoms.len();
    let dev = pose.xpos.device();

    let mut body_ids = Vec::with_capacity(g);
    let mut lpos = Vec::with_capacity(g * 3);
    let mut lquat = Vec::with_capacity(g * 4);
    let mut is_dyn = Vec::with_capacity(g);
    for geom in geoms {
        body_ids.push(geom.body as i32);
        lpos.extend_from_slice(&geom.pos);
        lquat.extend_from_slice(&geom.quat);
        is_dyn.push(if geom.body > 0 { 1.0f32 } else { 0.0f32 });
    }

    let body_idx = Tensor::<1, Int>::from_data(TensorData::new(body_ids, [g]), &dev);
    let bpos = pose.xpos.clone().select(1, body_idx.clone());
    let bquat = pose.xquat.clone().select(1, body_idx);
    let lpos_t = Tensor::<3>::from_data(TensorData::new(lpos, [1, g, 3]), &dev);
    let lquat_t = Tensor::<3>::from_data(TensorData::new(lquat, [1, g, 4]), &dev);

    let dyn_pos = bpos + quat_rotate_tensor3(&bquat, &lpos_t);
    let dyn_quat = quat_mul_tensor3(&bquat, &lquat_t);
    let mask = Tensor::<3>::from_data(TensorData::new(is_dyn, [1, g, 1]), &dev);
    let inv_mask = mask.clone().neg().add_scalar(1.0);

    let gpos = dyn_pos * mask.clone() + lpos_t.repeat_dim(0, n) * inv_mask.clone();
    let gquat = dyn_quat * mask + lquat_t.repeat_dim(0, n) * inv_mask;
    (gpos, gquat)
}

fn normalize_vec2(x: Tensor<2>, y: Tensor<2>, z: Tensor<2>) -> Vec3T {
    let inv = (x.clone().square() + y.clone().square() + z.clone().square())
        .clamp_min(1e-24)
        .sqrt()
        .recip();
    (x * inv.clone(), y * inv.clone(), z * inv)
}

fn group_included(group: i32, geomgroup: Option<[bool; 6]>) -> bool {
    match geomgroup {
        None => true,
        Some(flags) => {
            if (0..6).contains(&group) {
                flags[group as usize]
            } else {
                false
            }
        }
    }
}

fn intersect_plane(ray: &RayBatch<'_>, size: [f32; 3], compute_normal: bool) -> HitOut {
    let front = ray.dz.clone().lower_elem(-1e-6);
    let safe_dz = ray.dz.clone().mask_fill(front.clone().bool_not(), -1.0);
    let t = ray.oz.clone().neg() / safe_dz;
    let mut hit = front.bool_and(t.clone().greater_equal_elem(0.0));
    if size[0] > 0.0 {
        let px = ray.ox.clone() + t.clone() * ray.dx.clone();
        hit = hit.bool_and(px.abs().lower_equal_elem(size[0]));
    }
    if size[1] > 0.0 {
        let py = ray.oy.clone() + t.clone() * ray.dy.clone();
        hit = hit.bool_and(py.abs().lower_equal_elem(size[1]));
    }
    let normal = compute_normal.then(|| {
        let zeros = ray.ox.zeros_like();
        let ones = ray.ox.ones_like();
        (zeros.clone(), zeros, ones)
    });
    (hit, t, normal)
}

fn intersect_sphere(ray: &RayBatch<'_>, radius: f32, compute_normal: bool) -> HitOut {
    let b = ray.ox.clone() * ray.dx.clone()
        + ray.oy.clone() * ray.dy.clone()
        + ray.oz.clone() * ray.dz.clone();
    let c = ray.ox.clone().square() + ray.oy.clone().square() + ray.oz.clone().square()
        - radius * radius;
    let disc = b.clone().square() - c;
    let valid_disc = disc.clone().greater_equal_elem(0.0);
    let s = disc.clamp_min(0.0).sqrt();
    let t0 = b.clone().neg() - s.clone();
    let t1 = b.neg() + s;
    let use_t0 = t0.clone().greater_equal_elem(0.0);
    let t = t1.mask_where(use_t0, t0);
    let hit = valid_disc.bool_and(t.clone().greater_equal_elem(0.0));
    let normal = compute_normal.then(|| {
        let px = ray.ox.clone() + t.clone() * ray.dx.clone();
        let py = ray.oy.clone() + t.clone() * ray.dy.clone();
        let pz = ray.oz.clone() + t.clone() * ray.dz.clone();
        normalize_vec2(px, py, pz)
    });
    (hit, t, normal)
}

fn intersect_cylinder_wall(
    ray: &RayBatch<'_>,
    radius: f32,
    half_len: f32,
) -> (Tensor<2, Bool>, Tensor<2>) {
    let a = ray.dx.clone().square() + ray.dy.clone().square();
    let b = ray.ox.clone() * ray.dx.clone() + ray.oy.clone() * ray.dy.clone();
    let c = ray.ox.clone().square() + ray.oy.clone().square() - radius * radius;
    let disc = b.clone().square() - a.clone() * c;
    let a_ok = a.clone().greater_elem(1e-12);
    let safe_a = a.mask_fill(a_ok.clone().bool_not(), 1.0);
    let disc_ok = a_ok.bool_and(disc.clone().greater_equal_elem(0.0));
    let s = disc.clamp_min(0.0).sqrt();
    let t0 = (b.clone().neg() - s.clone()) / safe_a.clone();
    let t1 = (b.neg() + s) / safe_a;
    let z0 = ray.oz.clone() + t0.clone() * ray.dz.clone();
    let z1 = ray.oz.clone() + t1.clone() * ray.dz.clone();
    let hit0 = disc_ok
        .clone()
        .bool_and(t0.clone().greater_equal_elem(0.0))
        .bool_and(z0.abs().lower_equal_elem(half_len));
    let hit1 = disc_ok
        .bool_and(t1.clone().greater_equal_elem(0.0))
        .bool_and(z1.abs().lower_equal_elem(half_len));
    let hit = hit0.clone().bool_or(hit1);
    let t = t1.mask_where(hit0, t0);
    (hit, t)
}

fn intersect_capsule(
    ray: &RayBatch<'_>,
    radius: f32,
    half_len: f32,
    compute_normal: bool,
) -> HitOut {
    let (hit_w, t_w) = intersect_cylinder_wall(ray, radius, half_len);

    let mut best_t = ray
        .ox
        .full_like(f32::INFINITY)
        .mask_where(hit_w.clone(), t_w);
    let mut best_hit = hit_w.clone();
    let mut nx_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut ny_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut nz_opt = compute_normal.then(|| ray.ox.zeros_like());

    if let (Some(nx), Some(ny), Some(nz)) = (nx_opt.as_mut(), ny_opt.as_mut(), nz_opt.as_mut()) {
        let safe_t = best_t.clone().mask_fill(hit_w.clone().bool_not(), 0.0);
        let px = ray.ox.clone() + safe_t.clone() * ray.dx.clone();
        let py = ray.oy.clone() + safe_t * ray.dy.clone();
        let (wnx, wny, wnz) = normalize_vec2(px, py, ray.ox.zeros_like());
        *nx = nx.clone().mask_where(hit_w.clone(), wnx);
        *ny = ny.clone().mask_where(hit_w.clone(), wny);
        *nz = nz.clone().mask_where(hit_w, wnz);
    }

    for sign in [1.0f32, -1.0f32] {
        let zc = sign * half_len;
        let oz_s = ray.oz.clone().sub_scalar(zc);
        let b = ray.ox.clone() * ray.dx.clone()
            + ray.oy.clone() * ray.dy.clone()
            + oz_s.clone() * ray.dz.clone();
        let c = ray.ox.clone().square() + ray.oy.clone().square() + oz_s.square() - radius * radius;
        let disc = b.clone().square() - c;
        let d_ok = disc.clone().greater_equal_elem(0.0);
        let s = disc.clamp_min(0.0).sqrt();
        let t0 = b.clone().neg() - s.clone();
        let t1 = b.neg() + s;
        let z0 = ray.oz.clone() + t0.clone() * ray.dz.clone();
        let z1 = ray.oz.clone() + t1.clone() * ray.dz.clone();
        let cap0 = if sign > 0.0 {
            z0.greater_equal_elem(half_len)
        } else {
            z0.lower_equal_elem(-half_len)
        };
        let cap1 = if sign > 0.0 {
            z1.greater_equal_elem(half_len)
        } else {
            z1.lower_equal_elem(-half_len)
        };
        let h0 = d_ok
            .clone()
            .bool_and(t0.clone().greater_equal_elem(0.0))
            .bool_and(cap0);
        let h1 = d_ok
            .bool_and(t1.clone().greater_equal_elem(0.0))
            .bool_and(cap1);
        let h = h0.clone().bool_or(h1);
        let t_c = t1.mask_where(h0, t0);
        let better = h.bool_and(t_c.clone().lower(best_t.clone()));
        best_hit = best_hit.bool_or(better.clone());
        best_t = best_t.mask_where(better.clone(), t_c.clone());
        if let (Some(nx), Some(ny), Some(nz)) = (nx_opt.as_mut(), ny_opt.as_mut(), nz_opt.as_mut())
        {
            let safe_t = t_c.mask_fill(better.clone().bool_not(), 0.0);
            let px = ray.ox.clone() + safe_t.clone() * ray.dx.clone();
            let py = ray.oy.clone() + safe_t.clone() * ray.dy.clone();
            let pz = ray.oz.clone() + safe_t * ray.dz.clone() - zc;
            let (cnx, cny, cnz) = normalize_vec2(px, py, pz);
            *nx = nx.clone().mask_where(better.clone(), cnx);
            *ny = ny.clone().mask_where(better.clone(), cny);
            *nz = nz.clone().mask_where(better, cnz);
        }
    }

    let normal = match (nx_opt, ny_opt, nz_opt) {
        (Some(nx), Some(ny), Some(nz)) => Some((nx, ny, nz)),
        _ => None,
    };
    (best_hit, best_t, normal)
}

fn intersect_cylinder(
    ray: &RayBatch<'_>,
    radius: f32,
    half_len: f32,
    compute_normal: bool,
) -> HitOut {
    let (hit_w, t_w) = intersect_cylinder_wall(ray, radius, half_len);
    let mut best_t = ray
        .ox
        .full_like(f32::INFINITY)
        .mask_where(hit_w.clone(), t_w);
    let mut best_hit = hit_w.clone();
    let mut nx_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut ny_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut nz_opt = compute_normal.then(|| ray.ox.zeros_like());

    if let (Some(nx), Some(ny), Some(nz)) = (nx_opt.as_mut(), ny_opt.as_mut(), nz_opt.as_mut()) {
        let safe_t = best_t.clone().mask_fill(hit_w.clone().bool_not(), 0.0);
        let px = ray.ox.clone() + safe_t.clone() * ray.dx.clone();
        let py = ray.oy.clone() + safe_t * ray.dy.clone();
        let (wnx, wny, wnz) = normalize_vec2(px, py, ray.ox.zeros_like());
        *nx = nx.clone().mask_where(hit_w.clone(), wnx);
        *ny = ny.clone().mask_where(hit_w.clone(), wny);
        *nz = nz.clone().mask_where(hit_w, wnz);
    }

    let dz_ok = ray.dz.clone().abs().greater_elem(1e-12);
    let safe_dz = ray.dz.clone().mask_fill(dz_ok.clone().bool_not(), 1.0);
    let r2 = radius * radius;
    for sign in [1.0f32, -1.0f32] {
        let zc = sign * half_len;
        let t_d = (ray.oz.clone().neg().add_scalar(zc)) / safe_dz.clone();
        let px = ray.ox.clone() + t_d.clone() * ray.dx.clone();
        let py = ray.oy.clone() + t_d.clone() * ray.dy.clone();
        let h_d = dz_ok
            .clone()
            .bool_and(t_d.clone().greater_equal_elem(0.0))
            .bool_and((px.square() + py.square()).lower_equal_elem(r2));
        let better = h_d.bool_and(t_d.clone().lower(best_t.clone()));
        best_hit = best_hit.bool_or(better.clone());
        best_t = best_t.mask_where(better.clone(), t_d);
        if let (Some(nx), Some(ny), Some(nz)) = (nx_opt.as_mut(), ny_opt.as_mut(), nz_opt.as_mut())
        {
            *nx = nx.clone().mask_fill(better.clone(), 0.0);
            *ny = ny.clone().mask_fill(better.clone(), 0.0);
            *nz = nz.clone().mask_fill(better, sign);
        }
    }

    let normal = match (nx_opt, ny_opt, nz_opt) {
        (Some(nx), Some(ny), Some(nz)) => Some((nx, ny, nz)),
        _ => None,
    };
    (best_hit, best_t, normal)
}

fn slab_axis(
    o: &Tensor<2>,
    d: &Tensor<2>,
    bmin: f32,
    bmax: f32,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let nz = d.clone().abs().greater_elem(1e-12);
    let safe_d = d.clone().mask_fill(nz.clone().bool_not(), 1.0);
    let t1 = (o.clone().neg().add_scalar(bmin)) / safe_d.clone();
    let t2 = (o.clone().neg().add_scalar(bmax)) / safe_d;
    let swap = t1.clone().greater(t2.clone());
    let mut tmin = t1.clone().mask_where(swap.clone(), t2.clone());
    let mut tmax = t2.mask_where(swap.clone(), t1);
    let par = nz.bool_not();
    let inside = o
        .clone()
        .greater_equal_elem(bmin)
        .bool_and(o.clone().lower_equal_elem(bmax));
    let par_miss = par.clone().bool_and(inside.bool_not());
    let par_hit = par.bool_and(par_miss.clone().bool_not());
    tmin = tmin.mask_fill(par_hit.clone(), f32::NEG_INFINITY);
    tmax = tmax.mask_fill(par_hit, f32::INFINITY);
    tmin = tmin.mask_fill(par_miss.clone(), f32::INFINITY);
    tmax = tmax.mask_fill(par_miss, f32::NEG_INFINITY);
    let enter_sign = o.full_like(-1.0).mask_fill(swap.clone(), 1.0);
    let exit_sign = o.full_like(1.0).mask_fill(swap, -1.0);
    (tmin, tmax, enter_sign, exit_sign)
}

fn intersect_box(ray: &RayBatch<'_>, size: [f32; 3], compute_normal: bool) -> HitOut {
    let (tmin_x, tmax_x, enx, exx) = slab_axis(ray.ox, ray.dx, -size[0], size[0]);
    let (tmin_y, tmax_y, eny, exy) = slab_axis(ray.oy, ray.dy, -size[1], size[1]);
    let (tmin_z, tmax_z, enz, exz) = slab_axis(ray.oz, ray.dz, -size[2], size[2]);

    let t_enter = tmin_x
        .clone()
        .max_pair(tmin_y.clone())
        .max_pair(tmin_z.clone());
    let t_exit = tmax_x
        .clone()
        .min_pair(tmax_y.clone())
        .min_pair(tmax_z.clone());
    let hit = t_exit.clone().greater_equal(t_enter.clone().clamp_min(0.0));
    let use_enter = t_enter.clone().greater_equal_elem(0.0);
    let t = t_exit
        .clone()
        .mask_where(use_enter.clone(), t_enter.clone());

    let normal = compute_normal.then(|| {
        let zeros = ray.ox.zeros_like();
        let ex_is_x = tmin_x
            .clone()
            .greater_equal(tmin_y.clone())
            .bool_and(tmin_x.greater_equal(tmin_z.clone()));
        let ex_is_y = ex_is_x
            .clone()
            .bool_not()
            .bool_and(tmin_y.greater_equal(tmin_z));
        let ex_is_z = ex_is_x
            .clone()
            .bool_not()
            .bool_and(ex_is_y.clone().bool_not());
        let nx_e = zeros.clone().mask_where(ex_is_x, enx);
        let ny_e = zeros.clone().mask_where(ex_is_y, eny);
        let nz_e = zeros.clone().mask_where(ex_is_z, enz);

        let lx_is_x = tmax_x
            .clone()
            .lower_equal(tmax_y.clone())
            .bool_and(tmax_x.lower_equal(tmax_z.clone()));
        let lx_is_y = lx_is_x
            .clone()
            .bool_not()
            .bool_and(tmax_y.lower_equal(tmax_z));
        let lx_is_z = lx_is_x
            .clone()
            .bool_not()
            .bool_and(lx_is_y.clone().bool_not());
        let nx_l = zeros.clone().mask_where(lx_is_x, exx);
        let ny_l = zeros.clone().mask_where(lx_is_y, exy);
        let nz_l = zeros.mask_where(lx_is_z, exz);

        (
            nx_l.mask_where(use_enter.clone(), nx_e),
            ny_l.mask_where(use_enter.clone(), ny_e),
            nz_l.mask_where(use_enter, nz_e),
        )
    });
    (hit, t, normal)
}

fn intersect_ellipsoid(ray: &RayBatch<'_>, size: [f32; 3], compute_normal: bool) -> HitOut {
    if size[0] <= 1e-12 || size[1] <= 1e-12 || size[2] <= 1e-12 {
        return (
            ray.ox.clone().lower_elem(f32::NEG_INFINITY),
            ray.ox.full_like(f32::INFINITY),
            compute_normal.then(|| {
                (
                    ray.ox.zeros_like(),
                    ray.ox.zeros_like(),
                    ray.ox.zeros_like(),
                )
            }),
        );
    }
    let irx = 1.0 / size[0];
    let iry = 1.0 / size[1];
    let irz = 1.0 / size[2];
    let osx = ray.ox.clone().mul_scalar(irx);
    let osy = ray.oy.clone().mul_scalar(iry);
    let osz = ray.oz.clone().mul_scalar(irz);
    let dsx = ray.dx.clone().mul_scalar(irx);
    let dsy = ray.dy.clone().mul_scalar(iry);
    let dsz = ray.dz.clone().mul_scalar(irz);

    let a = dsx.clone().square() + dsy.clone().square() + dsz.clone().square();
    let b = osx.clone() * dsx + osy.clone() * dsy + osz.clone() * dsz;
    let c = osx.square() + osy.square() + osz.square() - 1.0;
    let disc = b.clone().square() - a.clone() * c;
    let a_ok = a.clone().greater_elem(1e-12);
    let safe_a = a.mask_fill(a_ok.clone().bool_not(), 1.0);
    let d_ok = a_ok.bool_and(disc.clone().greater_equal_elem(0.0));
    let s = disc.clamp_min(0.0).sqrt();
    let t0 = (b.clone().neg() - s.clone()) / safe_a.clone();
    let t1 = (b.neg() + s) / safe_a;
    let use_t0 = t0.clone().greater_equal_elem(0.0);
    let t = t1.mask_where(use_t0, t0);
    let hit = d_ok.bool_and(t.clone().greater_equal_elem(0.0));
    let normal = compute_normal.then(|| {
        let px = (ray.ox.clone() + t.clone() * ray.dx.clone()).mul_scalar(irx * irx);
        let py = (ray.oy.clone() + t.clone() * ray.dy.clone()).mul_scalar(iry * iry);
        let pz = (ray.oz.clone() + t.clone() * ray.dz.clone()).mul_scalar(irz * irz);
        normalize_vec2(px, py, pz)
    });
    (hit, t, normal)
}

fn eval_hfield_height_and_normal(
    hf: &CompiledHField,
    hf_tensor: &Tensor<1>,
    px: &Tensor<2>,
    py: &Tensor<2>,
    need_normal: bool,
) -> (Tensor<2>, Option<Vec3T>) {
    let [n, c] = px.dims();
    let nc = hf.ncol;
    let nr = hf.nrow;
    let dx_cell = (2.0 * hf.size[0]) / ((nc - 1) as f32);
    let dy_cell = (2.0 * hf.size[1]) / ((nr - 1) as f32);
    let elev_z = hf.size[2];

    let gx = (px.clone().add_scalar(hf.size[0]))
        .div_scalar(dx_cell)
        .clamp(0.0, (nc - 1) as f32 - 1e-5);
    let gy = (py.clone().add_scalar(hf.size[1]))
        .div_scalar(dy_cell)
        .clamp(0.0, (nr - 1) as f32 - 1e-5);

    let cx_f = gx.clone().floor();
    let cy_f = gy.clone().floor();
    let u = gx - cx_f.clone();
    let v = gy - cy_f.clone();

    let cx = cx_f.int().clamp(0, (nc - 2) as i32);
    let cy = cy_f.int().clamp(0, (nr - 2) as i32);
    let nc_i = nc as i32;
    let flat_base = (cy * nc_i + cx).reshape([n * c]);

    let h00 = hf_tensor
        .clone()
        .select(0, flat_base.clone())
        .reshape([n, c])
        .mul_scalar(elev_z);
    let h10 = hf_tensor
        .clone()
        .select(0, flat_base.clone().add_scalar(1))
        .reshape([n, c])
        .mul_scalar(elev_z);
    let h01 = hf_tensor
        .clone()
        .select(0, flat_base.clone().add_scalar(nc_i))
        .reshape([n, c])
        .mul_scalar(elev_z);
    let h11 = hf_tensor
        .clone()
        .select(0, flat_base.add_scalar(nc_i + 1))
        .reshape([n, c])
        .mul_scalar(elev_z);

    let tri1 = u.clone().greater_equal(v.clone());
    let h_tri1 = h00.clone()
        + u.clone() * (h10.clone() - h00.clone())
        + v.clone() * (h11.clone() - h10.clone());
    let h_tri2 = h00.clone() + u * (h11.clone() - h01.clone()) + v * (h01.clone() - h00.clone());
    let h = h_tri2.mask_where(tri1.clone(), h_tri1);

    let normal = need_normal.then(|| {
        let nx1 = (h00.clone() - h10.clone()).div_scalar(dx_cell);
        let ny1 = (h10 - h11.clone()).div_scalar(dy_cell);
        let nx2 = (h01.clone() - h11).div_scalar(dx_cell);
        let ny2 = (h00 - h01).div_scalar(dy_cell);
        let nx = nx2.mask_where(tri1.clone(), nx1);
        let ny = ny2.mask_where(tri1, ny1);
        normalize_vec2(nx, ny, px.ones_like())
    });

    (h, normal)
}

fn intersect_hfield(
    hf: &CompiledHField,
    ray: &RayBatch<'_>,
    max_dist: f32,
    compute_normal: bool,
) -> HitOut {
    let (tmin_x, tmax_x, _, _) = slab_axis(ray.ox, ray.dx, -hf.size[0], hf.size[0]);
    let (tmin_y, tmax_y, _, _) = slab_axis(ray.oy, ray.dy, -hf.size[1], hf.size[1]);
    let (tmin_z, tmax_z, _, _) = slab_axis(ray.oz, ray.dz, -hf.size[3].abs(), hf.z_max);

    let t_enter = tmin_x.max_pair(tmin_y).max_pair(tmin_z);
    let t_exit = tmax_x.min_pair(tmax_y).min_pair(tmax_z);
    let aabb_hit = t_exit.clone().greater_equal(t_enter.clone().clamp_min(0.0));

    let dev = ray.ox.device();
    let hf_tensor = if hf.tensor.device() == dev {
        hf.tensor.clone()
    } else {
        hf.tensor.clone().to_device(&dev)
    };

    let cap = if max_dist.is_finite() { max_dist } else { 1e6 };
    let t0 = t_enter
        .clamp_min(0.0)
        .mask_fill(aabb_hit.clone().bool_not(), 0.0);
    let t1 = t_exit
        .clamp_max(cap)
        .max_pair(t0.clone())
        .mask_fill(aabb_hit.clone().bool_not(), 0.0);

    let horiz_sq = ray.dx.clone().square() + ray.dy.clone().square();
    let is_vert = horiz_sq
        .lower_elem(1e-10)
        .bool_and(ray.dz.clone().abs().greater_elem(1e-12));
    let (h_vert, _) = eval_hfield_height_and_normal(hf, &hf_tensor, ray.ox, ray.oy, false);
    let safe_dz = ray.dz.clone().mask_fill(is_vert.clone().bool_not(), -1.0);
    let t_vert = (h_vert - ray.oz.clone()) / safe_dz;
    let vert_hit = aabb_hit
        .clone()
        .bool_and(is_vert.clone())
        .bool_and(t_vert.clone().greater_equal_elem(0.0))
        .bool_and(t_vert.clone().lower_equal_elem(cap));

    let steps = (hf.nrow.max(hf.ncol) * 2).clamp(32, 256);
    let dt = (t1 - t0.clone()).div_scalar(steps as f32);

    let mut found = ray.ox.clone().lower_elem(f32::NEG_INFINITY);
    let mut lo = t0.clone();
    let mut hi = t0.clone();

    let px0 = ray.ox.clone() + t0.clone() * ray.dx.clone();
    let py0 = ray.oy.clone() + t0.clone() * ray.dy.clone();
    let pz0 = ray.oz.clone() + t0.clone() * ray.dz.clone();
    let (h0, _) = eval_hfield_height_and_normal(hf, &hf_tensor, &px0, &py0, false);
    let mut prev_diff = pz0 - h0;
    let mut prev_t = t0;

    for _ in 1..=steps {
        let cur_t = prev_t.clone() + dt.clone();
        let px = ray.ox.clone() + cur_t.clone() * ray.dx.clone();
        let py = ray.oy.clone() + cur_t.clone() * ray.dy.clone();
        let pz = ray.oz.clone() + cur_t.clone() * ray.dz.clone();
        let (h, _) = eval_hfield_height_and_normal(hf, &hf_tensor, &px, &py, false);
        let diff = pz - h;
        let crossed = aabb_hit
            .clone()
            .bool_and(is_vert.clone().bool_not())
            .bool_and(found.clone().bool_not())
            .bool_and(
                (prev_diff
                    .clone()
                    .greater_equal_elem(0.0)
                    .bool_and(diff.clone().lower_equal_elem(0.0)))
                .bool_or(
                    prev_diff
                        .lower_equal_elem(0.0)
                        .bool_and(diff.clone().greater_equal_elem(0.0)),
                ),
            );
        lo = lo.mask_where(crossed.clone(), prev_t);
        hi = hi.mask_where(crossed.clone(), cur_t.clone());
        found = found.bool_or(crossed);
        prev_diff = diff;
        prev_t = cur_t;
    }

    let px_lo = ray.ox.clone() + lo.clone() * ray.dx.clone();
    let py_lo = ray.oy.clone() + lo.clone() * ray.dy.clone();
    let pz_lo = ray.oz.clone() + lo.clone() * ray.dz.clone();
    let (h_lo, _) = eval_hfield_height_and_normal(hf, &hf_tensor, &px_lo, &py_lo, false);
    let lo_above = (pz_lo - h_lo).greater_equal_elem(0.0);

    for _ in 0..10 {
        let mid = (lo.clone() + hi.clone()).mul_scalar(0.5);
        let px = ray.ox.clone() + mid.clone() * ray.dx.clone();
        let py = ray.oy.clone() + mid.clone() * ray.dy.clone();
        let pz = ray.oz.clone() + mid.clone() * ray.dz.clone();
        let (h, _) = eval_hfield_height_and_normal(hf, &hf_tensor, &px, &py, false);
        let mid_above = (pz - h).greater_equal_elem(0.0);
        let same_side = mid_above.equal(lo_above.clone());
        lo = lo.mask_where(same_side.clone(), mid.clone());
        hi = hi.mask_where(same_side.bool_not(), mid);
    }

    let t_march = (lo + hi).mul_scalar(0.5);
    let hit = found.bool_or(vert_hit.clone());
    let t = t_march.mask_where(vert_hit, t_vert);

    let normal = compute_normal.then(|| {
        let safe_t = t.clone().mask_fill(hit.clone().bool_not(), 0.0);
        let px = ray.ox.clone() + safe_t.clone() * ray.dx.clone();
        let py = ray.oy.clone() + safe_t * ray.dy.clone();
        let (_, n_opt) = eval_hfield_height_and_normal(hf, &hf_tensor, &px, &py, true);
        let (nx, ny, nz) = n_opt.unwrap();
        let dot =
            nx.clone() * ray.dx.clone() + ny.clone() * ray.dy.clone() + nz.clone() * ray.dz.clone();
        let flip = dot.greater_elem(0.0);
        (
            nx.clone().mask_where(flip.clone(), nx.neg()),
            ny.clone().mask_where(flip.clone(), ny.neg()),
            nz.clone().mask_where(flip, nz.neg()),
        )
    });

    (hit, t, normal)
}

fn intersect_mesh(
    tri_verts: &[f32],
    tri_range: (usize, usize),
    aabb: [f32; 6],
    ray: &RayBatch<'_>,
    compute_normal: bool,
) -> HitOut {
    let (tri_start, tri_count) = tri_range;
    let mut best_hit = ray.ox.clone().lower_elem(f32::NEG_INFINITY);
    let mut best_t = ray.ox.full_like(f32::INFINITY);
    let mut nx_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut ny_opt = compute_normal.then(|| ray.ox.zeros_like());
    let mut nz_opt = compute_normal.then(|| ray.ox.zeros_like());

    if tri_count == 0 {
        return (
            best_hit,
            best_t,
            match (nx_opt, ny_opt, nz_opt) {
                (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                _ => None,
            },
        );
    }

    let (tmin_x, tmax_x, _, _) = slab_axis(ray.ox, ray.dx, aabb[0], aabb[3]);
    let (tmin_y, tmax_y, _, _) = slab_axis(ray.oy, ray.dy, aabb[1], aabb[4]);
    let (tmin_z, tmax_z, _, _) = slab_axis(ray.oz, ray.dz, aabb[2], aabb[5]);
    let t_enter = tmin_x.max_pair(tmin_y).max_pair(tmin_z);
    let t_exit = tmax_x.min_pair(tmax_y).min_pair(tmax_z);
    let aabb_hit = t_exit.greater_equal(t_enter.clamp_min(0.0));

    for ti in tri_start..(tri_start + tri_count) {
        let base = ti * 9;
        let v0x = tri_verts[base];
        let v0y = tri_verts[base + 1];
        let v0z = tri_verts[base + 2];
        let e1x = tri_verts[base + 3] - v0x;
        let e1y = tri_verts[base + 4] - v0y;
        let e1z = tri_verts[base + 5] - v0z;
        let e2x = tri_verts[base + 6] - v0x;
        let e2y = tri_verts[base + 7] - v0y;
        let e2z = tri_verts[base + 8] - v0z;

        let pvx = ray.dy.clone().mul_scalar(e2z) - ray.dz.clone().mul_scalar(e2y);
        let pvy = ray.dz.clone().mul_scalar(e2x) - ray.dx.clone().mul_scalar(e2z);
        let pvz = ray.dx.clone().mul_scalar(e2y) - ray.dy.clone().mul_scalar(e2x);

        let det =
            pvx.clone().mul_scalar(e1x) + pvy.clone().mul_scalar(e1y) + pvz.clone().mul_scalar(e1z);
        let det_ok = aabb_hit
            .clone()
            .bool_and(det.clone().abs().greater_elem(1e-12));
        let safe_det = det.clone().mask_fill(det_ok.clone().bool_not(), 1.0);
        let inv_det = safe_det.recip();

        let tvx = ray.ox.clone().sub_scalar(v0x);
        let tvy = ray.oy.clone().sub_scalar(v0y);
        let tvz = ray.oz.clone().sub_scalar(v0z);

        let u = (tvx.clone() * pvx + tvy.clone() * pvy + tvz.clone() * pvz) * inv_det.clone();
        let qvx = tvy.clone().mul_scalar(e1z) - tvz.clone().mul_scalar(e1y);
        let qvy = tvz.mul_scalar(e1x) - tvx.clone().mul_scalar(e1z);
        let qvz = tvx.mul_scalar(e1y) - tvy.mul_scalar(e1x);

        let v = (ray.dx.clone() * qvx.clone()
            + ray.dy.clone() * qvy.clone()
            + ray.dz.clone() * qvz.clone())
            * inv_det.clone();
        let t = (qvx.mul_scalar(e2x) + qvy.mul_scalar(e2y) + qvz.mul_scalar(e2z)) * inv_det;

        let uv_ok = u
            .clone()
            .greater_equal_elem(-1e-6)
            .bool_and(u.clone().lower_equal_elem(1.0 + 1e-6))
            .bool_and(v.clone().greater_equal_elem(-1e-6))
            .bool_and((u + v).lower_equal_elem(1.0 + 1e-6));
        let better = det_ok
            .bool_and(uv_ok)
            .bool_and(t.clone().greater_equal_elem(0.0))
            .bool_and(t.clone().lower(best_t.clone()));

        best_hit = best_hit.bool_or(better.clone());
        best_t = best_t.mask_where(better.clone(), t);

        if let (Some(nx), Some(ny), Some(nz)) = (nx_opt.as_mut(), ny_opt.as_mut(), nz_opt.as_mut())
        {
            let fnx = e1y * e2z - e1z * e2y;
            let fny = e1z * e2x - e1x * e2z;
            let fnz = e1x * e2y - e1y * e2x;
            let flen = (fnx * fnx + fny * fny + fnz * fnz).sqrt();
            let (unx, uny, unz) = if flen > 1e-12 {
                (fnx / flen, fny / flen, fnz / flen)
            } else {
                (0.0, 0.0, 1.0)
            };
            let neg_det = det.lower_elem(0.0);
            let tnx = ray.ox.full_like(unx).mask_fill(neg_det.clone(), -unx);
            let tny = ray.ox.full_like(uny).mask_fill(neg_det.clone(), -uny);
            let tnz = ray.ox.full_like(unz).mask_fill(neg_det, -unz);
            *nx = nx.clone().mask_where(better.clone(), tnx);
            *ny = ny.clone().mask_where(better.clone(), tny);
            *nz = nz.clone().mask_where(better, tnz);
        }
    }

    let normal = match (nx_opt, ny_opt, nz_opt) {
        (Some(a), Some(b), Some(c)) => Some((a, b, c)),
        _ => None,
    };
    (best_hit, best_t, normal)
}

pub(crate) fn rays_burn(
    rc: &RenderContext,
    n: usize,
    pnt: &Tensor<3>,
    vec: &Tensor<3>,
    gpose: Option<(&Tensor<3>, &Tensor<3>)>,
    filter: &RayFilter,
    bodyexclude: Option<&Tensor<1, Int>>,
) -> Result<RayOutput> {
    let [np, r_total, _] = pnt.dims();
    let [nv, _, _] = vec.dims();
    let dev = pnt.device();

    let chunk_r = (65_536 / n.max(1)).clamp(1, r_total.max(1));
    let mut dist_chunks = Vec::new();
    let mut geom_chunks = Vec::new();
    let mut norm_chunks = Vec::new();

    let mut r_start = 0usize;
    while r_start < r_total {
        let r_end = (r_start + chunk_r).min(r_total);
        let c = r_end - r_start;

        let pnt_c = pnt.clone().slice([0..np, r_start..r_end, 0..3]);
        let vec_c = vec.clone().slice([0..nv, r_start..r_end, 0..3]);
        let pnt_b = if np == 1 && n > 1 {
            pnt_c.repeat_dim(0, n)
        } else {
            pnt_c
        };
        let vec_b = if nv == 1 && n > 1 {
            vec_c.repeat_dim(0, n)
        } else {
            vec_c
        };

        let (owx, owy, owz) = split_vec3(&pnt_b);
        let (rwx, rwy, rwz) = split_vec3(&vec_b);
        let dir_norm_sq = rwx.clone().square() + rwy.clone().square() + rwz.clone().square();
        let valid_ray = dir_norm_sq.clone().greater_elem(1e-24);
        let inv_dn = dir_norm_sq.clamp_min(1e-24).sqrt().recip();
        let dwx = rwx * inv_dn.clone();
        let dwy = rwy * inv_dn.clone();
        let dwz = rwz * inv_dn;

        let excl_chunk = bodyexclude.map(|ex| {
            let [el] = ex.dims();
            let s = if el == 1 {
                ex.clone().repeat_dim(0, c)
            } else {
                ex.clone().slice(r_start..r_end)
            };
            s.unsqueeze_dim::<2>(0).repeat_dim(0, n)
        });

        let mut best_t = Tensor::<2>::full([n, c], f32::INFINITY, &dev);
        let mut has_hit = best_t.clone().lower_elem(0.0);
        let mut best_geom = Tensor::<2, Int>::full([n, c], -1i32, &dev);
        let mut best_nx = filter
            .compute_normal
            .then(|| Tensor::<2>::zeros([n, c], &dev));
        let mut best_ny = filter
            .compute_normal
            .then(|| Tensor::<2>::zeros([n, c], &dev));
        let mut best_nz = filter
            .compute_normal
            .then(|| Tensor::<2>::zeros([n, c], &dev));

        for (gi, geom) in rc.geoms.iter().enumerate() {
            if !filter.flg_static && geom.body == 0 {
                continue;
            }
            if !group_included(geom.group, filter.geomgroup) {
                continue;
            }
            if matches!(geom.kind, GeomType::Sdf | GeomType::BoxTerrain) {
                continue;
            }

            let (gpx, gpy, gpz, gqw, gqx, gqy, gqz) = if let Some((gp, gq)) = gpose {
                let ngw = gp.dims()[0];
                let mut gp_g = gp.clone().slice([0..ngw, gi..gi + 1, 0..3]);
                let mut gq_g = gq.clone().slice([0..ngw, gi..gi + 1, 0..4]);
                if gp_g.device() != dev {
                    gp_g = gp_g.to_device(&dev);
                }
                if gq_g.device() != dev {
                    gq_g = gq_g.to_device(&dev);
                }
                let (px, py, pz) = split_vec3(&gp_g);
                let (qw, qx, qy, qz) = split_quat(&gq_g);
                (px, py, pz, qw, qx, qy, qz)
            } else {
                (
                    Tensor::<2>::full([1, 1], geom.pos[0], &dev),
                    Tensor::<2>::full([1, 1], geom.pos[1], &dev),
                    Tensor::<2>::full([1, 1], geom.pos[2], &dev),
                    Tensor::<2>::full([1, 1], geom.quat[0], &dev),
                    Tensor::<2>::full([1, 1], geom.quat[1], &dev),
                    Tensor::<2>::full([1, 1], geom.quat[2], &dev),
                    Tensor::<2>::full([1, 1], geom.quat[3], &dev),
                )
            };

            let rel_x = owx.clone() - gpx;
            let rel_y = owy.clone() - gpy;
            let rel_z = owz.clone() - gpz;
            let iqx = gqx.clone().neg();
            let iqy = gqy.clone().neg();
            let iqz = gqz.clone().neg();

            let (ox, oy, oz) =
                quat_rotate_components((&gqw, &iqx, &iqy, &iqz), (&rel_x, &rel_y, &rel_z));
            let (dx, dy, dz) = quat_rotate_components((&gqw, &iqx, &iqy, &iqz), (&dwx, &dwy, &dwz));
            let local_ray = RayBatch {
                ox: &ox,
                oy: &oy,
                oz: &oz,
                dx: &dx,
                dy: &dy,
                dz: &dz,
            };

            let (g_hit, g_t, g_norm) = match geom.kind {
                GeomType::Plane => intersect_plane(&local_ray, geom.size, filter.compute_normal),
                GeomType::Sphere => {
                    intersect_sphere(&local_ray, geom.size[0], filter.compute_normal)
                }
                GeomType::Capsule => intersect_capsule(
                    &local_ray,
                    geom.size[0],
                    geom.size[1],
                    filter.compute_normal,
                ),
                GeomType::Cylinder => intersect_cylinder(
                    &local_ray,
                    geom.size[0],
                    geom.size[1],
                    filter.compute_normal,
                ),
                GeomType::Box => intersect_box(&local_ray, geom.size, filter.compute_normal),
                GeomType::Ellipsoid => {
                    intersect_ellipsoid(&local_ray, geom.size, filter.compute_normal)
                }
                GeomType::Hfield => {
                    let Some(hf) = usize::try_from(geom.dataid)
                        .ok()
                        .and_then(|id| rc.hfields.get(id))
                    else {
                        continue;
                    };
                    intersect_hfield(hf, &local_ray, filter.max_dist, filter.compute_normal)
                }
                GeomType::Mesh => {
                    let Some(mid) = usize::try_from(geom.dataid).ok() else {
                        continue;
                    };
                    let Some(&tri_range) = rc.mesh_tri_range.get(mid) else {
                        continue;
                    };
                    let aabb = rc.mesh_aabb[mid];
                    intersect_mesh(
                        &rc.tri_verts,
                        tri_range,
                        aabb,
                        &local_ray,
                        filter.compute_normal,
                    )
                }
                GeomType::Sdf | GeomType::BoxTerrain => continue,
            };

            let mut accept = valid_ray
                .clone()
                .bool_and(g_hit)
                .bool_and(g_t.clone().greater_equal_elem(0.0))
                .bool_and(g_t.clone().lower(best_t.clone()));
            if filter.max_dist.is_finite() {
                accept = accept.bool_and(g_t.clone().lower_equal_elem(filter.max_dist));
            }
            if let Some(ref ex) = excl_chunk {
                accept = accept.bool_and(ex.clone().not_equal_elem(geom.body as i32));
            }

            has_hit = has_hit.bool_or(accept.clone());
            best_t = best_t.mask_where(accept.clone(), g_t);
            best_geom = best_geom.mask_fill(accept.clone(), gi as i32);

            if let (Some((lnx, lny, lnz)), Some(bnx), Some(bny), Some(bnz)) =
                (g_norm, best_nx.as_mut(), best_ny.as_mut(), best_nz.as_mut())
            {
                let (wnx, wny, wnz) =
                    quat_rotate_components((&gqw, &gqx, &gqy, &gqz), (&lnx, &lny, &lnz));
                *bnx = bnx.clone().mask_where(accept.clone(), wnx);
                *bny = bny.clone().mask_where(accept.clone(), wny);
                *bnz = bnz.clone().mask_where(accept, wnz);
            }
        }

        let dist_c = best_t.mask_fill(has_hit.bool_not(), -1.0);
        dist_chunks.push(dist_c);
        geom_chunks.push(best_geom);
        if let (Some(nx), Some(ny), Some(nz)) = (best_nx, best_ny, best_nz) {
            norm_chunks.push(join_vec3(nx, ny, nz));
        }

        r_start = r_end;
    }

    let dist = if dist_chunks.len() == 1 {
        dist_chunks.pop().unwrap()
    } else {
        Tensor::cat(dist_chunks, 1)
    };
    let geomid = if geom_chunks.len() == 1 {
        geom_chunks.pop().unwrap()
    } else {
        Tensor::cat(geom_chunks, 1)
    };
    let normal = if filter.compute_normal {
        Some(if norm_chunks.len() == 1 {
            norm_chunks.pop().unwrap()
        } else {
            Tensor::cat(norm_chunks, 1)
        })
    } else {
        None
    };

    Ok(RayOutput {
        dist,
        geomid,
        normal,
    })
}
