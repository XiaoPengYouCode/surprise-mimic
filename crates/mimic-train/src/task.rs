use candle_core::{D, Result, Tensor};
use mimic_gencoord::{Bodies, State};

pub fn rotation_error(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let trace = a.mul(b)?.sum((D::Minus2, D::Minus1))?;
    let x = ((trace - 1.)? * 0.5)?.clamp(-1. + 1e-7, 1. - 1e-7)?;
    // Two half-angle reductions bound the atan series argument by sqrt(2)-1.
    let magnitude = x.abs()?;
    let t = ((1. - &magnitude)? / (&magnitude + 1.)?)?.sqrt()?;
    let u = (&t / ((t.sqr()? + 1.)?.sqrt()? + 1.)?)?;
    let neg_square = u.sqr()?.neg()?;
    let mut series = (u.zeros_like()? + 1. / 23.)?;
    for k in (0..11).rev() {
        series = ((&series * &neg_square)? + 1. / f64::from(2 * k + 1))?;
    }
    let acute = (series * u)?.affine(4., 0.)?;
    x.ge(0.)?
        .where_cond(&acute, &(std::f64::consts::PI - &acute)?)
}

fn yaw_matrix(q: &Tensor, r: &Tensor) -> Result<Tensor> {
    let c = |v: &Tensor, i| v.narrow(1, i, 1);
    let (w, x, y, z) = (c(q, 0)?, c(q, 1)?, c(q, 2)?, c(q, 3)?);
    let (a, b, c, d) = (c(r, 0)?, c(r, 1)?.neg()?, c(r, 2)?.neg()?, c(r, 3)?.neg()?);
    let qw = (((&w * &a)? - (&x * &b)?)? - (&y * &c)?)?.sub(&(&z * &d)?)?;
    let qx = (((&w * &b)? + (&x * &a)?)? + (&y * &d)?)?.sub(&(&z * &c)?)?;
    let qy = (((&w * &c)? - (&x * &d)?)? + (&y * &a)?)?.add(&(&z * &b)?)?;
    let qz = (((&w * &d)? + (&x * &c)?)? - (&y * &b)?)?.add(&(&z * &a)?)?;
    let s = ((&qw * &qz)? + (&qx * &qy)?)?.affine(2., 0.)?;
    let c = (qy.sqr()? + qz.sqr()?)?.affine(-2., 1.)?;
    let norm = (s.sqr()? + c.sqr()?)?
        .clamp(1e-20, f32::MAX as f64)?
        .sqrt()?;
    let (s, c) = ((&s / &norm)?, (&c / &norm)?);
    let zero = s.zeros_like()?;
    let one = s.ones_like()?;
    Tensor::cat(
        &[&c, &s.neg()?, &zero, &s, &c, &zero, &zero, &zero, &one],
        1,
    )?
    .reshape((s.dim(0)?, 3, 3))
}

pub struct Tracking {
    lower: Tensor,
    upper: Tensor,
}
impl Tracking {
    pub fn new(lower: Tensor, upper: Tensor) -> Self {
        Self { lower, upper }
    }
    pub fn reward(
        &self,
        s: &State,
        actual: &Bodies,
        target: &Bodies,
        act: &Tensor,
        prev: &Tensor,
    ) -> Result<Tensor> {
        let pos = target.position.narrow(1, 0, 1)?;
        let r = yaw_matrix(
            &s.aux.narrow(1, 3, 4)?,
            &target.quaternion.narrow(1, 0, 1)?.squeeze(1)?,
        )?;
        let rotate = |v: &Tensor| v.broadcast_matmul(&r.transpose(1, 2)?);
        let translation = Tensor::cat(
            &[s.aux.narrow(1, 0, 2)?, pos.narrow(2, 2, 1)?.squeeze(1)?],
            1,
        )?
        .unsqueeze(1)?;
        let aligned = rotate(&target.position.broadcast_sub(&pos)?)?.broadcast_add(&translation)?;
        let ori = r.unsqueeze(1)?.broadcast_matmul(&target.rotation)?;
        let gauss = |m: &Tensor, std: f64, weight: f64| {
            m.affine(-1. / (std * std), 0.)?.exp()?.affine(weight, 0.)
        };
        let dist = |a: &Tensor, b: &Tensor| (a - b)?.sqr()?.sum(D::Minus1)?.mean_keepdim(1);
        let terms = [
            gauss(&dist(&actual.position.narrow(1, 0, 1)?, &pos)?, 0.3, 0.5)?,
            gauss(
                &rotation_error(
                    &actual.rotation.narrow(1, 0, 1)?,
                    &target.rotation.narrow(1, 0, 1)?,
                )?
                .sqr()?,
                0.4,
                0.5,
            )?,
            gauss(&dist(&actual.position, &aligned)?, 0.3, 1.)?,
            gauss(
                &rotation_error(&actual.rotation, &ori)?
                    .sqr()?
                    .mean_keepdim(1)?,
                0.4,
                1.,
            )?,
            gauss(
                &dist(&actual.linear_velocity, &rotate(&target.linear_velocity)?)?,
                1.,
                1.,
            )?,
            gauss(
                &dist(&actual.angular_velocity, &rotate(&target.angular_velocity)?)?,
                314. / 100.,
                1.,
            )?,
        ];
        let q = s.rep.narrow(1, 10, 29)?;
        let violation = (self.lower.broadcast_sub(&q)?.relu()?
            + q.broadcast_sub(&self.upper)?.relu()?)?
        .sum_keepdim(1)?;
        let rate = (act - prev)?.sqr()?.sum_keepdim(1)?;
        let mut reward = (&rate * (-0.1))?.sub(&(violation * 2.)?)?;
        for term in terms {
            reward = (&reward + term)?;
        }
        reward * 0.02
    }
}
pub fn termination(s: &State, pose: &Tensor) -> Result<Tensor> {
    let z = (s.aux.narrow(1, 2, 1)? - pose.narrow(1, 2, 1)?)?
        .abs()?
        .affine(4., 0.)?;
    let ref_g = pose
        .narrow(1, 4, 2)?
        .sqr()?
        .sum_keepdim(1)?
        .affine(2., -1.)?;
    let tilt = (s.rep.narrow(1, 3, 1)? - ref_g)?
        .abs()?
        .affine(1. / 0.8, 0.)?;
    z.maximum(&tilt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    #[test]
    fn angles_match_standard_library() -> Result<()> {
        let ident = Tensor::from_slice(
            &[1f32, 0., 0., 0., 1., 0., 0., 0., 1.],
            (1, 3, 3),
            &Device::Cpu,
        )?;
        for theta in [0.001f32, 0.25, 1., 1.57, 2.8, 3.1] {
            let (s, c) = theta.sin_cos();
            let rot =
                Tensor::from_slice(&[c, -s, 0., s, c, 0., 0., 0., 1.], (1, 3, 3), &Device::Cpu)?;
            assert!((rotation_error(&ident, &rot)?.to_vec1::<f32>()?[0] - theta).abs() < 0.0001);
        }
        Ok(())
    }
}
