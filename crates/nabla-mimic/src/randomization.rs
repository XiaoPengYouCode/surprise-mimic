//! Tracking reset and observation distributions from NablaPO's TrackingEnv.
use crate::geometry::{cat, multiply, part};
use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData};
use nabla_random::Keys;

fn limits<const N: usize>(values: [f32; N], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values.to_vec(), [1, N]), device)
}

// The reset helper draws uniform(-limits, limits) directly. The sensor and
// goal helpers instead scale a draw from uniform(-1, 1), as in TrackingEnv.
fn perturb(keys: &Keys, limits: Tensor<2>) -> Result<Tensor<2>> {
    Ok(keys.uniform(limits.dims()[1])? * (limits.clone() * 2.) - limits)
}

pub(crate) struct Randomization {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
    pub bias: Tensor<2>,
}

impl Randomization {
    pub fn sample(
        keys: &Keys,
        q: Tensor<2>,
        v: Tensor<2>,
        lo: &Tensor<2>,
        hi: &Tensor<2>,
    ) -> Result<Self> {
        let d = q.device();
        let pose = keys.child(0)?;
        let position = part(&q, 0, 3) + perturb(&pose.child(0)?, limits([0.05, 0.05, 0.01], &d))?;
        let axis = perturb(&pose.child(1)?, limits([0.1, 0.1, 0.2], &d))?;
        let length = axis.clone().square().sum_dim(1).sqrt();
        let half = length.clone() * 0.5;
        let rotation = cat(vec![
            half.clone().cos(),
            axis / (length + 1e-9) * half.sin(),
        ]);
        let quat = multiply(&rotation, &part(&q, 3, 4));
        let joints = (part(&q, 7, 29) + (keys.child(2)?.uniform(29)? * 0.2 - 0.1))
            .max_pair(lo.clone())
            .min_pair(hi.clone());
        let root_vel = part(&v, 0, 6)
            + perturb(
                &keys.child(1)?,
                limits([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], &d),
            )?;
        let domain = keys.child(3)?;
        Ok(Self {
            qpos: cat(vec![position, quat, joints]),
            qvel: cat(vec![root_vel, part(&v, 6, 29)]),
            friction: (domain.child(0)?.uniform(1)? * f64::from(1.2f32 - 0.3f32) + 0.3)
                .squeeze_dim(1),
            bias: domain.child(1)?.uniform(29)? * 0.02 - 0.01,
            com: perturb(&domain.child(2)?, limits([0.025, 0.05, 0.05], &d))?,
        })
    }
}

pub(crate) fn sensor_noise(keys: &Keys) -> Result<Tensor<2>> {
    let u = keys.uniform(93)? * 2. - 1.;
    Ok(cat(vec![
        part(&u, 0, 29) * 0.01,
        part(&u, 29, 32) * 0.1,
        part(&u, 61, 3) * 0.05,
        part(&u, 64, 29) * 0.,
    ]))
}
