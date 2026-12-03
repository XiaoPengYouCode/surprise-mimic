use crate::GenCoord;
use candle_core::{D, Tensor};

type Output<G> = Result<<G as Ops>::Value, <G as Ops>::Error>;

/// Elementwise operations broadcast. Slices, concatenation and sums use the last axis.
pub trait Ops: Sized {
    type Value: Clone;
    type Error;

    fn part(&self, x: &Self::Value, start: usize, len: usize) -> Output<Self>;
    fn cat(&self, values: &[Self::Value]) -> Output<Self>;
    fn add(&self, a: &Self::Value, b: &Self::Value) -> Output<Self>;
    fn sub(&self, a: &Self::Value, b: &Self::Value) -> Output<Self>;
    fn mul(&self, a: &Self::Value, b: &Self::Value) -> Output<Self>;
    fn div(&self, a: &Self::Value, b: &Self::Value) -> Output<Self>;
    fn affine(&self, x: &Self::Value, scale: f64, bias: f64) -> Output<Self>;
    fn sum(&self, x: &Self::Value) -> Output<Self>;
    fn sqrt(&self, x: &Self::Value) -> Output<Self>;
    fn sin(&self, x: &Self::Value) -> Output<Self>;
    fn cos(&self, x: &Self::Value) -> Output<Self>;
    fn down(&self, like: &Self::Value) -> Output<Self>;
    fn reshape(&self, x: &Self::Value, shape: &[usize]) -> Output<Self>;
    fn transpose(&self, x: &Self::Value, a: usize, b: usize) -> Output<Self>;
    fn matmul(&self, a: &Self::Value, b: &Self::Value) -> Output<Self>;

    fn scalar_over(&self, numerator: f64, x: &Self::Value) -> Output<Self> {
        self.div(&self.affine(x, 0., numerator)?, x)
    }

    fn square(&self, x: &Self::Value) -> Output<Self> {
        self.mul(x, x)
    }

    fn cycle3(&self, x: &Self::Value, left: bool) -> Output<Self> {
        let shift = if left { 1 } else { 2 };
        self.cat(&[self.part(x, shift, 3 - shift)?, self.part(x, 0, shift)?])
    }
}

pub struct Candle;

impl Ops for Candle {
    type Value = Tensor;
    type Error = candle_core::Error;

    fn part(&self, x: &Tensor, start: usize, len: usize) -> Output<Self> {
        x.narrow(D::Minus1, start, len)
    }
    fn cat(&self, values: &[Tensor]) -> Output<Self> {
        Tensor::cat(values, D::Minus1)
    }
    fn add(&self, a: &Tensor, b: &Tensor) -> Output<Self> {
        a.broadcast_add(b)
    }
    fn sub(&self, a: &Tensor, b: &Tensor) -> Output<Self> {
        a.broadcast_sub(b)
    }
    fn mul(&self, a: &Tensor, b: &Tensor) -> Output<Self> {
        a.broadcast_mul(b)
    }
    fn div(&self, a: &Tensor, b: &Tensor) -> Output<Self> {
        a.broadcast_div(b)
    }
    fn affine(&self, x: &Tensor, scale: f64, bias: f64) -> Output<Self> {
        x.affine(scale, bias)
    }
    fn scalar_over(&self, numerator: f64, x: &Tensor) -> Output<Self> {
        numerator / x
    }
    fn square(&self, x: &Tensor) -> Output<Self> {
        x.sqr()
    }
    fn sum(&self, x: &Tensor) -> Output<Self> {
        x.sum_keepdim(D::Minus1)
    }
    fn sqrt(&self, x: &Tensor) -> Output<Self> {
        x.sqrt()
    }
    fn sin(&self, x: &Tensor) -> Output<Self> {
        x.sin()
    }
    fn cos(&self, x: &Tensor) -> Output<Self> {
        x.cos()
    }
    fn down(&self, like: &Tensor) -> Output<Self> {
        Tensor::new(&[0f32, 0., -1.], like.device())?.to_dtype(like.dtype())
    }
    fn reshape(&self, x: &Tensor, shape: &[usize]) -> Output<Self> {
        x.reshape(shape)
    }
    fn transpose(&self, x: &Tensor, a: usize, b: usize) -> Output<Self> {
        x.transpose(a, b)
    }
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Output<Self> {
        a.broadcast_matmul(b)
    }
    fn cycle3(&self, x: &Tensor, left: bool) -> Output<Self> {
        x.roll(if left { -1 } else { 1 }, D::Minus1)
    }
}

pub(crate) fn cross<G: Ops>(g: &G, a: &G::Value, b: &G::Value) -> Output<G> {
    let first = g.mul(&g.cycle3(a, true)?, &g.cycle3(b, false)?)?;
    let second = g.mul(&g.cycle3(a, false)?, &g.cycle3(b, true)?)?;
    g.sub(&first, &second)
}

pub(crate) fn conjugate<G: Ops>(g: &G, q: &G::Value) -> Output<G> {
    g.cat(&[g.part(q, 0, 1)?, g.affine(&g.part(q, 1, 3)?, -1., 0.)?])
}

pub(crate) fn multiply<G: Ops>(g: &G, a: &G::Value, b: &G::Value) -> Output<G> {
    let (w, x) = (g.part(a, 0, 1)?, g.part(a, 1, 3)?);
    let (s, y) = (g.part(b, 0, 1)?, g.part(b, 1, 3)?);
    let real = g.sub(&g.mul(&w, &s)?, &g.sum(&g.mul(&x, &y)?)?)?;
    let imag = g.add(
        &g.add(&g.mul(&w, &y)?, &g.mul(&s, &x)?)?,
        &cross(g, &x, &y)?,
    )?;
    g.cat(&[real, imag])
}

pub(crate) fn rotate<G: Ops>(g: &G, q: &G::Value, v: &G::Value) -> Output<G> {
    let x = g.part(q, 1, 3)?;
    let t = g.affine(&cross(g, &x, v)?, 2., 0.)?;
    let linear = g.add(v, &g.mul(&g.part(q, 0, 1)?, &t)?)?;
    g.add(&linear, &cross(g, &x, &t)?)
}

pub(crate) fn inverse_rotate<G: Ops>(g: &G, q: &G::Value, v: &G::Value) -> Output<G> {
    rotate(g, &conjugate(g, q)?, v)
}

pub(crate) fn gravity<G: Ops>(g: &G, q: &G::Value) -> Output<G> {
    inverse_rotate(g, q, &g.down(q)?)
}

pub(crate) fn matrix_elements<G: Ops>(g: &G, q: &G::Value) -> Output<G> {
    let (w, x, y, z) = (
        g.part(q, 0, 1)?,
        g.part(q, 1, 1)?,
        g.part(q, 2, 1)?,
        g.part(q, 3, 1)?,
    );
    let norm_sq = g.sum(&g.square(q)?)?;
    let scale = g.scalar_over(2., &norm_sq)?;
    let pair = |a, b| g.mul(&scale, &g.mul(a, b)?);
    let (xx, yy, zz) = (pair(&x, &x)?, pair(&y, &y)?, pair(&z, &z)?);
    let (xy, xz, yz) = (pair(&x, &y)?, pair(&x, &z)?, pair(&y, &z)?);
    let (wx, wy, wz) = (pair(&w, &x)?, pair(&w, &y)?, pair(&w, &z)?);
    let diagonal = |a, b| g.affine(&g.add(a, b)?, -1., 1.);
    g.cat(&[
        diagonal(&yy, &zz)?,
        g.sub(&xy, &wz)?,
        g.add(&xz, &wy)?,
        g.add(&xy, &wz)?,
        diagonal(&xx, &zz)?,
        g.sub(&yz, &wx)?,
        g.sub(&xz, &wy)?,
        g.add(&yz, &wx)?,
        diagonal(&xx, &yy)?,
    ])
}

pub(crate) fn unit<G: Ops>(g: &G, q: &G::Value) -> Output<G> {
    g.div(q, &g.sqrt(&g.sum(&g.square(q)?)?)?)
}

fn integrate<G: Ops>(g: &G, q: &G::Value, world_omega: &G::Value, dt: f64) -> Output<G> {
    let angle = g.affine(world_omega, dt, 0.)?;
    let squared = g.sum(&g.square(&angle)?)?;
    let norm = g.sqrt(&g.affine(&squared, 1., 1e-8)?)?;
    let half = g.affine(&norm, 0.5, 0.)?;
    let delta = g.cat(&[
        g.cos(&half)?,
        g.mul(&angle, &g.div(&g.sin(&half)?, &norm)?)?,
    ])?;
    let next = multiply(g, &delta, q)?;
    unit(g, &next)
}

impl GenCoord {
    pub fn apply_with<G: Ops>(
        &self,
        g: &G,
        aux: &G::Value,
        rep: &G::Value,
        prediction: &G::Value,
    ) -> Result<(G::Value, G::Value), G::Error> {
        let j = self.joints;
        let q = g.part(aux, 3, 4)?;
        let v = g.part(rep, 4, 3)?;
        let w = g.part(rep, 7, 3)?;
        let vj = g.part(rep, 10 + j, j)?;
        let dv = g.part(prediction, 0, 3)?;
        let dw = g.part(prediction, 3, 3)?;
        let dj = g.part(prediction, 6, j)?;
        let step_velocity = |v, dv| g.add(v, &g.affine(dv, self.substep_coeff, 0.)?);
        let advance = |v, dv| g.affine(&step_velocity(v, dv)?, self.dt, 0.);
        let pos = g.add(&g.part(aux, 0, 3)?, &rotate(g, &q, &advance(&v, &dv)?)?)?;
        let world_w = rotate(g, &q, &step_velocity(&w, &dw)?)?;
        let next_q = integrate(g, &q, &world_w, self.dt)?;
        let next_velocity = |v, dv| inverse_rotate(g, &next_q, &rotate(g, &q, &g.add(v, dv)?)?);
        let next_j = g.add(&g.part(rep, 10, j)?, &advance(&vj, &dj)?)?;
        let next_rep = g.cat(&[
            g.part(&pos, 2, 1)?,
            gravity(g, &next_q)?,
            next_velocity(&v, &dv)?,
            next_velocity(&w, &dw)?,
            next_j,
            g.add(&vj, &dj)?,
        ])?;
        Ok((g.cat(&[pos, next_q])?, next_rep))
    }
}

/// Returns the current inverse root basis [B, 1, 3, 3] and relative target orientations [B, 60].
pub fn goal_bases<G: Ops>(
    g: &G,
    batch: usize,
    root: &G::Value,
    targets: &G::Value,
) -> Result<(G::Value, G::Value), G::Error> {
    let root_basis = g.reshape(
        &matrix_elements(g, &g.part(root, 3, 4)?)?,
        &[batch, 1, 3, 3],
    )?;
    let inverse = g.transpose(&root_basis, 2, 3)?;
    let target_basis = g.reshape(
        &matrix_elements(g, &g.part(targets, 3, 4)?)?,
        &[batch, 10, 3, 3],
    )?;
    let relative = g.matmul(&inverse, &target_basis)?;
    let rotations = g.reshape(&g.part(&relative, 0, 2)?, &[batch, 60])?;
    Ok((inverse, rotations))
}

pub fn relative_goal_rotation<G: Ops>(
    g: &G,
    batch: usize,
    root: &G::Value,
    targets: &G::Value,
) -> Output<G> {
    Ok(goal_bases(g, batch, root, targets)?.1)
}

pub fn world_error<G: Ops>(
    g: &G,
    aux: &G::Value,
    rep: &G::Value,
    target_aux: &G::Value,
    target_rep: &G::Value,
    j: usize,
) -> Output<G> {
    let error = |a, b| g.sum(&g.square(&g.sub(&a, &b)?)?);
    let p = error(g.part(aux, 0, 3)?, g.part(target_aux, 0, 3)?)?;
    let r = error(
        matrix_elements(g, &g.part(aux, 3, 4)?)?,
        matrix_elements(g, &g.part(target_aux, 3, 4)?)?,
    )?;
    let q = error(g.part(rep, 10, j)?, g.part(target_rep, 10, j)?)?;
    let v = error(g.part(rep, 10 + j, j)?, g.part(target_rep, 10 + j, j)?)?;
    let root = g.add(
        &g.affine(&p, 1. / 0.01f64.powi(2), 0.)?,
        &g.affine(&r, 0.5 / 0.02f64.powi(2), 0.)?,
    )?;
    // The upstream nominal angular speed is exactly 3.14 rad/s.
    let joint = g.add(
        &g.affine(&q, 1. / 0.1f64.powi(2), 0.)?,
        &g.affine(&v, 1. / (314f64 / 100.).powi(2), 0.)?,
    )?;
    g.affine(&g.add(&root, &joint)?, 1. / (12 + 2 * j) as f64, 0.)
}
