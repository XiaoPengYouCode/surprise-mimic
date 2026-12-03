pub mod graph;
mod kinematics;
pub mod rotation;
pub use kinematics::{Bodies, Kinematics};

use candle_core::{D, Result, Tensor};
use rotation::{inverse_rotate, part, rotate};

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

impl GenCoord {
    pub fn joint_count(&self) -> usize {
        self.joints
    }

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
                graph::gravity(&graph::Candle, &q)?,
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
        let batch = &prediction.dims()[..prediction.rank() - 1];
        if state.aux.dims().split_last().map(|(_, dims)| dims) != Some(batch)
            || &state.rep.dims()[..state.rep.rank() - 1] != batch
        {
            candle_core::bail!("state and prediction batch dimensions must match");
        }
        let (aux, rep) = self.apply_with(&graph::Candle, &state.aux, &state.rep, prediction)?;
        Ok(State { aux, rep })
    }

    pub fn world_loss(&self, predicted: &State, target: &State) -> Result<Tensor> {
        if predicted.aux.dims() != target.aux.dims() || predicted.rep.dims() != target.rep.dims() {
            candle_core::bail!("predicted and target state shapes must match");
        }
        graph::world_error(
            &graph::Candle,
            &predicted.aux,
            &predicted.rep,
            &target.aux,
            &target.rep,
            self.joints,
        )?
        .mean_all()
    }
}

#[cfg(test)]
mod tests;
