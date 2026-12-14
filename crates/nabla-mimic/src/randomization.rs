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

pub struct Randomization {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
    pub bias: Tensor<2>,
}

/// Sampled per-world Sim-to-Real physical DR multipliers `[N, 6]`:
/// `[mass_scale, kp_scale, kv_scale, motor_strength_scale, joint_friction_scale, restitution]`.
#[derive(Clone, Debug)]
pub struct PhysicsDrBatch {
    pub params: Tensor<2>,
}

impl PhysicsDrBatch {
    /// Construct nominal (unperturbed) per-world physical DR multipliers `[1, 1, 1, 1, 1, 0]`.
    #[must_use]
    pub fn nominal(n: usize, device: &Device) -> Self {
        let mut vals = Vec::with_capacity(n * 6);
        for _ in 0..n {
            vals.extend_from_slice(&[1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0]);
        }
        Self {
            params: Tensor::from_data(TensorData::new(vals, [n, 6]), device),
        }
    }

    /// Sample per-world physical DR multipliers scaled by curriculum `dr_scale` in `[0, 1]`.
    pub fn sample(
        keys: &Keys,
        params: &nabla_env::PhysicsRandomizationParams,
        dr_scale: f32,
        device: &Device,
    ) -> Result<Self> {
        let s = dr_scale.clamp(0.0, 1.0);
        let scale_one = |[lo, hi]: [f32; 2]| -> (f32, f32) {
            let eff_lo = 1.0 + (lo - 1.0) * s;
            let eff_hi = 1.0 + (hi - 1.0) * s;
            (eff_lo, (eff_hi - eff_lo).max(0.0))
        };
        let (m_lo, m_sp) = scale_one(params.mass_scale);
        let (kp_lo, kp_sp) = scale_one(params.kp_scale);
        let (kv_lo, kv_sp) = scale_one(params.kv_scale);
        let (ms_lo, ms_sp) = scale_one(params.motor_strength_scale);
        let (jf_lo, jf_sp) = scale_one(params.joint_friction_scale);
        let r_lo = params.restitution_range[0] * s;
        let r_hi = params.restitution_range[1] * s;
        let r_sp = (r_hi - r_lo).max(0.0);

        let u = keys.uniform(6)?;
        let lo = limits([m_lo, kp_lo, kv_lo, ms_lo, jf_lo, r_lo], device);
        let sp = limits([m_sp, kp_sp, kv_sp, ms_sp, jf_sp, r_sp], device);
        Ok(Self {
            params: u * sp + lo,
        })
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use nabla_env::PhysicsRandomizationParams;
    use nabla_random::Key;

    fn sample_params() -> PhysicsRandomizationParams {
        PhysicsRandomizationParams {
            mass_scale: [0.8, 1.25],
            kp_scale: [0.7, 1.3],
            kv_scale: [0.6, 1.4],
            motor_strength_scale: [0.75, 1.15],
            joint_friction_scale: [0.5, 1.8],
            restitution_range: [0.05, 0.35],
        }
    }

    #[test]
    fn physics_dr_nominal_and_zero_scale() -> Result<()> {
        let device = Device::flex();
        let n = 16;
        let nom = PhysicsDrBatch::nominal(n, &device);
        assert_eq!(nom.params.dims(), [n, 6]);
        let nom_vals = nom.params.into_data().try_into_vec::<f32>().unwrap();

        let keys = Keys::root(Key::seed(7), &device).split(n)?;
        let zero = PhysicsDrBatch::sample(&keys, &sample_params(), 0.0, &device)?;
        assert_eq!(zero.params.dims(), [n, 6]);
        let zero_vals = zero.params.into_data().try_into_vec::<f32>().unwrap();

        assert_eq!(zero_vals, nom_vals);
        for row in zero_vals.as_chunks::<6>().0 {
            assert_eq!(*row, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
        }
        Ok(())
    }

    #[test]
    fn physics_dr_full_and_partial_scale_bounds() -> Result<()> {
        let device = Device::flex();
        let n = 64;
        let p = sample_params();
        let keys = Keys::root(Key::seed(42), &device).split(n)?;

        let full = PhysicsDrBatch::sample(&keys, &p, 1.0, &device)?;
        let full_vals = full.params.into_data().try_into_vec::<f32>().unwrap();
        let ranges = [
            p.mass_scale,
            p.kp_scale,
            p.kv_scale,
            p.motor_strength_scale,
            p.joint_friction_scale,
            p.restitution_range,
        ];
        for row in full_vals.as_chunks::<6>().0 {
            for (c, &[lo, hi]) in ranges.iter().enumerate() {
                assert!(
                    row[c] >= lo && row[c] <= hi,
                    "channel {c} value {} out of [{lo}, {hi}]",
                    row[c]
                );
            }
        }
        // Verify non-degenerate draws vary across worlds.
        assert!((full_vals[0] - full_vals[6]).abs() > 1e-6);

        let half = PhysicsDrBatch::sample(&keys, &p, 0.5, &device)?;
        let half_vals = half.params.into_data().try_into_vec::<f32>().unwrap();
        for row in half_vals.as_chunks::<6>().0 {
            for (c, &[lo, hi]) in ranges.iter().enumerate() {
                let (eff_lo, eff_hi) = if c < 5 {
                    (1.0 + (lo - 1.0) * 0.5, 1.0 + (hi - 1.0) * 0.5)
                } else {
                    (lo * 0.5, hi * 0.5)
                };
                assert!(
                    row[c] >= eff_lo && row[c] <= eff_hi,
                    "half-scale channel {c} value {} out of [{eff_lo}, {eff_hi}]",
                    row[c]
                );
            }
        }
        Ok(())
    }
}
