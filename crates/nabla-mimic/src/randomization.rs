//! Tracking reset and observation distributions driven by `nabla_env::EventManagerCfg`
//! and `nabla_env::ObservationManagerCfg`.
use crate::Result;
use crate::geometry::{cat, multiply, part};
use burn::tensor::{Device, Tensor, TensorData};
use nabla_env::{ResetRandomizationParams, SensorNoiseCfg};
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
        height_scale: f32,
        params: &ResetRandomizationParams,
    ) -> Result<Self> {
        let d = q.device();
        let nj = lo.dims()[1];
        let s = height_scale;
        let s_sqrt = height_scale.sqrt();
        let pose = keys.child(0)?;
        let position = part(&q, 0, 3)
            + perturb(
                &pose.child(0)?,
                limits(
                    [params.pos[0] * s, params.pos[1] * s, params.pos[2] * s],
                    &d,
                ),
            )?;
        let axis = perturb(
            &pose.child(1)?,
            limits(
                [
                    params.rot_axis[0] * s_sqrt,
                    params.rot_axis[1] * s_sqrt,
                    params.rot_axis[2] * s_sqrt,
                ],
                &d,
            ),
        )?;
        let length = axis.clone().square().sum_dim(1).sqrt();
        let half = length.clone() * 0.5;
        let rotation = cat(vec![
            half.clone().cos(),
            axis / (length + 1e-9) * half.sin(),
        ]);
        let quat = multiply(&rotation, &part(&q, 3, 4));
        let j_span = f64::from(params.joints);
        let joints = if j_span > 0.0 {
            (part(&q, 7, nj) + (keys.child(2)?.uniform(nj)? * (2. * j_span) - j_span))
                .max_pair(lo.clone())
                .min_pair(hi.clone())
        } else {
            part(&q, 7, nj)
        };
        let root_vel = part(&v, 0, 6)
            + perturb(
                &keys.child(1)?,
                limits(
                    [
                        params.lin_vel[0] * s,
                        params.lin_vel[1] * s,
                        params.lin_vel[2] * s,
                        params.ang_vel[0] * s_sqrt,
                        params.ang_vel[1] * s_sqrt,
                        params.ang_vel[2] * s_sqrt,
                    ],
                    &d,
                ),
            )?;
        let domain = keys.child(3)?;
        let (f_min, f_max) = params.friction;
        let b_span = f64::from(params.encoder_bias);
        Ok(Self {
            qpos: cat(vec![position, quat, joints]),
            qvel: cat(vec![root_vel, part(&v, 6, nj)]),
            friction: (domain.child(0)?.uniform(1)? * f64::from(f_max - f_min) + f64::from(f_min))
                .squeeze_dim(1),
            bias: domain.child(1)?.uniform(nj)? * (2. * b_span) - b_span,
            com: perturb(
                &domain.child(2)?,
                limits(
                    [params.com[0] * s, params.com[1] * s, params.com[2] * s],
                    &d,
                ),
            )?,
        })
    }
}

pub(crate) fn sensor_noise(keys: &Keys, joints: usize, cfg: &SensorNoiseCfg) -> Result<Tensor<2>> {
    let width = 3 * joints + 6;
    let u = keys.uniform(width)? * 2. - 1.;
    Ok(cat(vec![
        part(&u, 0, joints) * f64::from(cfg.joint_pos),
        part(&u, joints, joints + 3) * f64::from(cfg.joint_vel_and_ang_vel),
        part(&u, 2 * joints + 3, 3) * f64::from(cfg.gravity),
        part(&u, 2 * joints + 6, joints) * f64::from(cfg.previous_action),
    ]))
}
