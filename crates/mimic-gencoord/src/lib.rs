mod kinematics;
pub mod rotation;
pub use kinematics::{Bodies, Kinematics};

use candle_core::{D, Result, Tensor};
use rotation::{integrate, inverse_rotate, matrix, part, rotate};

#[derive(Clone, Debug)]
pub struct State {
    /// World root position followed by a wxyz quaternion.
    pub aux: Tensor,
    /// Height, projected gravity, body-frame twist, joint positions and velocities.
    pub rep: Tensor,
}

pub struct GenCoord {
    joints: usize,
    dt: f64,
    substep_coeff: f64,
}

fn width(data: &Tensor, expected: usize) -> Result<()> {
    if data.dim(D::Minus1)? != expected {
        candle_core::bail!("expected last dimension {expected}, got {:?}", data.dims());
    }
    Ok(())
}

fn gravity(q: &Tensor) -> Result<Tensor> {
    let down = Tensor::new(&[0f32, 0., -1.], q.device())?.to_dtype(q.dtype())?;
    inverse_rotate(q, &down)
}

impl GenCoord {
    pub fn new(joints: usize, dt: f64, decimation: usize) -> Result<Self> {
        if joints == 0 || !dt.is_finite() || dt <= 0. || decimation == 0 {
            candle_core::bail!("positive joint count, timestep and decimation required");
        }
        let n = u32::try_from(decimation).map_err(candle_core::Error::wrap)?;
        Ok(Self {
            joints,
            dt,
            substep_coeff: 0.5 * (1. + 1. / f64::from(n)),
        })
    }

    pub fn represent(&self, full: &Tensor) -> Result<State> {
        let j = self.joints;
        width(full, 13 + 2 * j)?;
        let aux = part(full, 0, 7)?;
        let q = part(full, 3, 4)?;
        let rep = Tensor::cat(
            &[
                part(full, 2, 1)?,
                gravity(&q)?,
                inverse_rotate(&q, &part(full, 7 + j, 3)?)?,
                inverse_rotate(&q, &part(full, 10 + j, 3)?)?,
                part(full, 7, j)?,
                part(full, 13 + j, j)?,
            ],
            D::Minus1,
        )?;
        Ok(State { aux, rep })
    }

    pub fn reconstruct(&self, state: &State) -> Result<Tensor> {
        let rep = &state.rep;
        let q = part(&state.aux, 3, 4)?;
        Tensor::cat(
            &[
                part(&state.aux, 0, 2)?,
                part(rep, 0, 1)?,
                q.clone(),
                part(rep, 10, self.joints)?,
                rotate(&q, &part(rep, 4, 3)?)?,
                rotate(&q, &part(rep, 7, 3)?)?,
                part(rep, 10 + self.joints, self.joints)?,
            ],
            D::Minus1,
        )
    }

    /// Predictions are velocity deltas in the current root frame, never accelerations.
    pub fn apply_prediction(&self, state: &State, prediction: &Tensor) -> Result<State> {
        let j = self.joints;
        width(prediction, 6 + j)?;
        width(&state.rep, 10 + 2 * j)?;
        let q = part(&state.aux, 3, 4)?;
        let v = part(&state.rep, 4, 3)?;
        let w = part(&state.rep, 7, 3)?;
        let vj = part(&state.rep, 10 + j, j)?;
        let dv = part(prediction, 0, 3)?;
        let dw = part(prediction, 3, 3)?;
        let dj = part(prediction, 6, j)?;
        let advance = |v: &Tensor, dv: &Tensor| (v + (dv * self.substep_coeff)?)? * self.dt;
        let pos = (part(&state.aux, 0, 3)? + rotate(&q, &advance(&v, &dv)?)?)?;
        let next_w = rotate(&q, &(&w + (&dw * self.substep_coeff)?)?)?;
        let next_q = integrate(&q, &next_w, self.dt)?;
        let next_v = inverse_rotate(&next_q, &rotate(&q, &(&v + dv)?)?)?;
        let next_twist = inverse_rotate(&next_q, &rotate(&q, &(&w + dw)?)?)?;
        let next_j = (part(&state.rep, 10, j)? + advance(&vj, &dj)?)?;
        let aux = Tensor::cat(&[&pos, &next_q], D::Minus1)?;
        let rep = Tensor::cat(
            &[
                part(&pos, 2, 1)?,
                gravity(&next_q)?,
                next_v,
                next_twist,
                next_j,
                (&vj + dj)?,
            ],
            D::Minus1,
        )?;
        Ok(State { aux, rep })
    }

    pub fn world_loss(&self, predicted: &State, target: &State) -> Result<Tensor> {
        let j = self.joints;
        let error = |a: Tensor, b: Tensor| (a - b)?.sqr()?.sum(D::Minus1)?.mean_all();
        let p = error(part(&predicted.aux, 0, 3)?, part(&target.aux, 0, 3)?)?;
        let r = error(
            matrix(&part(&predicted.aux, 3, 4)?)?.flatten_from(D::Minus2)?,
            matrix(&part(&target.aux, 3, 4)?)?.flatten_from(D::Minus2)?,
        )?;
        let q = error(part(&predicted.rep, 10, j)?, part(&target.rep, 10, j)?)?;
        let v = error(
            part(&predicted.rep, 10 + j, j)?,
            part(&target.rep, 10 + j, j)?,
        )?;
        let root = ((p / 0.01_f64.powi(2))? + (r * (0.5 / 0.02_f64.powi(2)))?)?;
        // The upstream nominal angular speed is exactly 3.14 rad/s.
        let joint = ((q / 0.1_f64.powi(2))? + (v / (314_f64 / 100.).powi(2))?)?;
        (root + joint)? / (12 + 2 * j) as f64
    }
}

#[cfg(test)]
mod tests;
