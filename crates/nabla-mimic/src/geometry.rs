use crate::model::Model;
use candle_core::{D, DType, Device, Result, Tensor};

pub(crate) fn part(x: &Tensor, i: usize, n: usize) -> Result<Tensor> {
    x.narrow(D::Minus1, i, n)
}
fn cat(v: &[&Tensor]) -> Result<Tensor> {
    Tensor::cat(v, D::Minus1)
}
pub(crate) fn con(q: &Tensor) -> Result<Tensor> {
    cat(&[&part(q, 0, 1)?, &part(q, 1, 3)?.neg()?])
}
pub(crate) fn cross(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (ax, ay, az) = (part(a, 0, 1)?, part(a, 1, 1)?, part(a, 2, 1)?);
    let (bx, by, bz) = (part(b, 0, 1)?, part(b, 1, 1)?, part(b, 2, 1)?);
    cat(&[
        &(ay.broadcast_mul(&bz)? - az.broadcast_mul(&by)?)?,
        &(az.broadcast_mul(&bx)? - ax.broadcast_mul(&bz)?)?,
        &(ax.broadcast_mul(&by)? - ay.broadcast_mul(&bx)?)?,
    ])
}
pub(crate) fn mulq(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (w, v) = (part(a, 0, 1)?, part(a, 1, 3)?);
    let (z, u) = (part(b, 0, 1)?, part(b, 1, 3)?);
    cat(&[
        &(w.broadcast_mul(&z)? - v.broadcast_mul(&u)?.sum_keepdim(D::Minus1)?)?,
        &((w.broadcast_mul(&u)? + z.broadcast_mul(&v)?)? + cross(&v, &u)?)?,
    ])
}
pub(crate) fn rotate(q: &Tensor, x: &Tensor) -> Result<Tensor> {
    let u = part(q, 1, 3)?;
    let t = cross(&u, x)?.affine(2., 0.)?;
    x.broadcast_add(&(part(q, 0, 1)?.broadcast_mul(&t)? + cross(&u, &t)?)?)
}
pub(crate) fn gravity(q: &Tensor) -> Result<Tensor> {
    let g = Tensor::new(&[0f32, 0., -1.], q.device())?;
    rotate(&con(q)?, &g)
}
pub(crate) fn yaw(q: &Tensor) -> Result<Tensor> {
    let (w, x, y, z) = (
        part(q, 0, 1)?,
        part(q, 1, 1)?,
        part(q, 2, 1)?,
        part(q, 3, 1)?,
    );
    let a = ((&w * &z)? + (&x * &y)?)?.affine(2., 0.)?;
    let b = (y.sqr()? + z.sqr()?)?.affine(-2., 1.)?;
    let n = (a.sqr()? + b.sqr()?)?.sqrt()?;
    let pos = b.ge(0.)?;
    let real = pos.where_cond(&(&n + &b)?, &a)?;
    let imag = pos.where_cond(&a, &(&n - &b)?)?;
    let norm = (real.sqr()? + imag.sqr()?)?.sqrt()?.maximum(1e-20f32)?;
    let zero = real.zeros_like()?;
    cat(&[&(&real / &norm)?, &zero, &zero, &(&imag / &norm)?])
}
pub(crate) fn columns(q: &Tensor) -> Result<Tensor> {
    let d = q.device();
    cat(&[
        &rotate(q, &Tensor::new(&[1f32, 0., 0.], d)?)?,
        &rotate(q, &Tensor::new(&[0f32, 1., 0.], d)?)?,
    ])
}
pub(crate) fn angle_squared(q: &Tensor, r: &Tensor) -> Result<Tensor> {
    let e = mulq(q, &con(r)?)?;
    let a = part(&e, 0, 1)?.abs()?;
    let b = part(&e, 1, 3)?
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .affine(1., 1e-12)?
        .sqrt()?;
    // Two half-angle reductions keep atan's argument below tan(pi/8).
    let t = (&b / ((a.sqr()? + b.sqr()?)?.sqrt()? + &a)?)?;
    let x = (&t / (t.sqr()?.affine(1., 1.)?.sqrt()?.affine(1., 1.)?))?;
    let x2 = x.sqr()?;
    let mut p = x2.ones_like()?.affine(1. / 17., 0.)?;
    for k in (0..8).rev() {
        let c = if k % 2 == 0 { 1. } else { -1. } / f64::from(2 * k + 1);
        p = (&p * &x2)?.affine(1., c)?;
    }
    (&x * p)?.affine(8., 0.)?.sqr()?.squeeze(D::Minus1)
}

struct Layer {
    index: Tensor,
    axis: Tensor,
    offset: Tensor,
    rotation: Tensor,
}
pub(crate) struct Kinematics {
    layers: Vec<Layer>,
    waist_offset: Tensor,
}
impl Kinematics {
    pub fn new(model: &Model, d: &Device) -> Result<Self> {
        let paths: Vec<_> = model
            .tracked
            .iter()
            .map(|&id| {
                let mut id = id;
                let mut path = Vec::new();
                while id != 0 {
                    path.push(id);
                    id = model.links[id].parent
                }
                path.reverse();
                path
            })
            .collect();
        let mut layers = Vec::new();
        for depth in 0..paths.iter().map(Vec::len).max().unwrap_or(0) {
            let mut index = Vec::new();
            let mut axis = Vec::new();
            let mut offset = Vec::new();
            let mut rot = Vec::new();
            for p in &paths {
                let id = p.get(depth).copied().unwrap_or(0);
                let link = &model.links[id];
                index.push(if id == 0 {
                    29u32
                } else {
                    u32::try_from(id - 1)?
                });
                axis.extend(link.axis.map(|v| v as f32));
                offset.extend(link.offset.map(|v| v as f32));
                rot.extend(
                    crate::model::wxyz(crate::model::quat(&link.rotation)).map(|v| v as f32),
                );
            }
            layers.push(Layer {
                index: Tensor::from_vec(index, 14, d)?,
                axis: Tensor::from_vec(axis, (14, 3), d)?,
                offset: Tensor::from_vec(offset, (14, 3), d)?,
                rotation: Tensor::from_vec(rot, (14, 4), d)?,
            });
        }
        let waist_offset = Tensor::from_slice(&model.links[14].offset.map(|v| v as f32), 3, d)?;
        Ok(Self {
            layers,
            waist_offset,
        })
    }
    pub fn torso_pose(&self, qpos: &Tensor) -> Result<Tensor> {
        let root = part(qpos, 3, 4)?;
        let root = root.broadcast_div(&root.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-20f32)?)?;
        let q = part(qpos, 19, 3)?.affine(0.5, 0.)?;
        let (c, s) = (q.cos()?, q.sin()?);
        let z = part(&s, 0, 1)?.zeros_like()?;
        let yaw = cat(&[&part(&c, 0, 1)?, &z, &z, &part(&s, 0, 1)?])?;
        let roll = cat(&[&part(&c, 1, 1)?, &part(&s, 1, 1)?, &z, &z])?;
        let pitch = cat(&[&part(&c, 2, 1)?, &z, &part(&s, 2, 1)?, &z])?;
        let waist = mulq(&root, &yaw)?;
        cat(&[
            &(part(qpos, 0, 3)? + rotate(&waist, &self.waist_offset)?)?,
            &mulq(&waist, &mulq(&roll, &pitch)?)?,
        ])
    }
    pub fn bodies(&self, qpos: &Tensor, qvel: &Tensor) -> Result<Tensor> {
        let n = qpos.dim(0)?;
        let d = qpos.device();
        let pad = Tensor::zeros((n, 1), DType::F32, d)?;
        let angles = Tensor::cat(&[&part(qpos, 7, 29)?, &pad], 1)?;
        let speeds = Tensor::cat(&[&part(qvel, 6, 29)?, &pad], 1)?;
        let mut pos = part(qpos, 0, 3)?.unsqueeze(1)?;
        let root = part(qpos, 3, 4)?;
        let norm = root.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-20f32)?;
        let mut q = root.broadcast_div(&norm)?.unsqueeze(1)?;
        let mut v = part(qvel, 0, 3)?.unsqueeze(1)?;
        let mut w = rotate(&q, &part(qvel, 3, 3)?.unsqueeze(1)?)?;
        for l in &self.layers {
            let delta = rotate(&q, &l.offset)?;
            pos = pos.broadcast_add(&delta)?;
            v = v.broadcast_add(&cross(&w, &delta)?)?;
            let start = mulq(&q, &l.rotation)?;
            let theta = angles
                .index_select(&l.index, 1)?
                .unsqueeze(2)?
                .affine(0.5, 0.)?;
            let vel = speeds.index_select(&l.index, 1)?.unsqueeze(2)?;
            w = w.broadcast_add(&rotate(&start, &l.axis)?.broadcast_mul(&vel)?)?;
            q = mulq(
                &start,
                &cat(&[&theta.cos()?, &theta.sin()?.broadcast_mul(&l.axis)?])?,
            )?;
        }
        cat(&[&pos, &q, &v, &w])
    }
}
