use candle_core::{D, Result, Tensor};

pub(crate) fn part(value: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    value.narrow(D::Minus1, start, len)
}

pub(crate) fn cross(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let ay = a.roll(-1, D::Minus1)?;
    let by = b.roll(-1, D::Minus1)?;
    let az = a.roll(1, D::Minus1)?;
    let bz = b.roll(1, D::Minus1)?;
    ay.broadcast_mul(&bz)? - az.broadcast_mul(&by)?
}

pub(crate) fn unit(q: &Tensor) -> Result<Tensor> {
    q.broadcast_div(&q.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?)
}

pub fn conjugate(q: &Tensor) -> Result<Tensor> {
    Tensor::cat(&[part(q, 0, 1)?, part(q, 1, 3)?.neg()?], D::Minus1)
}

pub fn multiply(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (w, x) = (part(a, 0, 1)?, part(a, 1, 3)?);
    let (s, y) = (part(b, 0, 1)?, part(b, 1, 3)?);
    let real = (w.broadcast_mul(&s)? - x.broadcast_mul(&y)?.sum_keepdim(D::Minus1)?)?;
    let imag = ((w.broadcast_mul(&y)? + s.broadcast_mul(&x)?)? + cross(&x, &y)?)?;
    Tensor::cat(&[real, imag], D::Minus1)
}

pub fn rotate(q: &Tensor, v: &Tensor) -> Result<Tensor> {
    let x = part(q, 1, 3)?;
    let t = (cross(&x, v)? * 2.)?;
    v.broadcast_add(&part(q, 0, 1)?.broadcast_mul(&t)?)? + cross(&x, &t)?
}

pub fn inverse_rotate(q: &Tensor, v: &Tensor) -> Result<Tensor> {
    rotate(&conjugate(q)?, v)
}

/// Converts wxyz quaternions to row-major 3×3 rotation matrices.
pub fn matrix(q: &Tensor) -> Result<Tensor> {
    let w = part(q, 0, 1)?;
    let x = part(q, 1, 1)?;
    let y = part(q, 2, 1)?;
    let z = part(q, 3, 1)?;
    let scale = (2. / q.sqr()?.sum_keepdim(D::Minus1)?)?;
    let pair = |a: &Tensor, b: &Tensor| &scale * (a * b)?;
    let (xx, yy, zz) = (pair(&x, &x)?, pair(&y, &y)?, pair(&z, &z)?);
    let (xy, xz, yz) = (pair(&x, &y)?, pair(&x, &z)?, pair(&y, &z)?);
    let (wx, wy, wz) = (pair(&w, &x)?, pair(&w, &y)?, pair(&w, &z)?);
    let rows = [
        Tensor::cat(
            &[(1. - (&yy + &zz)?)?, (&xy - &wz)?, (&xz + &wy)?],
            D::Minus1,
        )?,
        Tensor::cat(
            &[(&xy + &wz)?, (1. - (&xx + &zz)?)?, (&yz - &wx)?],
            D::Minus1,
        )?,
        Tensor::cat(
            &[(&xz - &wy)?, (&yz + &wx)?, (1. - (&xx + &yy)?)?],
            D::Minus1,
        )?,
    ];
    Tensor::stack(&rows, D::Minus2)
}

pub(crate) fn integrate(q: &Tensor, world_omega: &Tensor, dt: f64) -> Result<Tensor> {
    let angle = (world_omega * dt)?;
    let norm = (angle.sqr()?.sum_keepdim(D::Minus1)? + 1e-8)?.sqrt()?;
    let half = (&norm * 0.5)?;
    let delta = Tensor::cat(
        &[half.cos()?, angle.broadcast_mul(&(half.sin()? / norm)?)?],
        D::Minus1,
    )?;
    unit(&multiply(&delta, q)?)
}
