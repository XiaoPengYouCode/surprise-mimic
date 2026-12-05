use crate::{Mode, Model};
use glam::{DQuat, DVec3};
use rand::{Rng, RngExt, SeedableRng, rngs::SmallRng};

/// Domain parameters sampled alongside each randomized initial pose and velocity.
pub struct Randomization {
    pub friction: Vec<f32>,
    pub com: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Randomization {
    pub fn sample<Q: AsMut<[f32]>, V: AsMut<[f32]>>(
        qpos: &mut [Q],
        qvel: &mut [V],
        model: &Model,
        rng: &mut impl Rng,
    ) -> Self {
        let mut fr = Vec::with_capacity(qpos.len());
        let mut co = Vec::with_capacity(3 * qpos.len());
        let mut bi = Vec::with_capacity(29 * qpos.len());
        for (q, v) in qpos.iter_mut().zip(qvel) {
            let (q, v) = (q.as_mut(), v.as_mut());
            for (x, l) in q[..3].iter_mut().zip([0.05, 0.05, 0.01]) {
                *x += rng.random_range(-l..l);
            }
            let rpy = DVec3::new(
                rng.random_range(-0.1..0.1),
                rng.random_range(-0.1..0.1),
                rng.random_range(-0.2..0.2),
            );
            let ori = DQuat::from_scaled_axis(rpy)
                * crate::model::quat(&q[3..7].iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
            q[3..7].copy_from_slice(&crate::model::wxyz(ori).map(|x| x as f32));
            for (x, lim) in v[..6].iter_mut().zip([0.5, 0.5, 0.2, 0.52, 0.52, 0.78]) {
                *x += rng.random_range(-lim..lim);
            }
            for (i, x) in q[7..].iter_mut().enumerate() {
                *x = (*x + rng.random_range(-0.1..0.1))
                    .clamp(model.soft[0][i] as f32, model.soft[1][i] as f32);
            }
            fr.push(rng.random_range(0.3f32..1.2));
            co.extend([0.025f32, 0.05, 0.05].map(|l| rng.random_range(-l..l)));
            bi.extend((0..29).map(|_| rng.random_range(-0.01f32..0.01)));
        }
        Self {
            friction: fr,
            com: co,
            bias: bi,
        }
    }
}

/// Advance the per-world random streams and sample training observation noise.
pub fn sensor_noise(keys: &mut [u64], mode: Mode) -> Vec<f32> {
    let mut samples = Vec::new();
    if mode == Mode::Train {
        samples.reserve_exact(keys.len() * 93);
    }
    for key in keys {
        let mut rng = SmallRng::seed_from_u64(*key);
        *key = rng.random();
        if mode == Mode::Train {
            for (count, lim) in [(29, 0.01f32), (29, 0.1), (3, 0.1), (3, 0.05)] {
                samples.extend((0..count).map(|_| rng.random_range(-lim..lim)));
            }
            samples.resize(samples.len() + 29, 0.);
        }
    }
    samples
}
