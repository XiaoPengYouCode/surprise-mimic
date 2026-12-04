use crate::{
    MotionLibrary,
    geometry::{self, angle_squared, columns, con, gravity, mulq, part, rotate, yaw},
    model::Model,
};
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use glam::{DQuat, DVec3};
use rand::{Rng, SeedableRng, rngs::SmallRng};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}
pub fn sample_orientation_noise(worlds: usize, rng: &mut impl Rng) -> Vec<f32> {
    (0..6 * worlds)
        .map(|_| rng.random_range(-0.05f32..0.05))
        .collect()
}

pub struct SensorNoise {
    keys: Vec<u64>,
    samples: Option<Vec<f32>>,
}

impl SensorNoise {
    pub fn sample(mut keys: Vec<u64>, mode: Mode) -> Self {
        let mut samples = (mode == Mode::Train).then(|| Vec::with_capacity(keys.len() * 93));
        for key in &mut keys {
            let mut rng = SmallRng::seed_from_u64(*key);
            *key = rng.random();
            if let Some(samples) = &mut samples {
                for (count, lim) in [(29, 0.01f32), (29, 0.1), (3, 0.1), (3, 0.05)] {
                    samples.extend((0..count).map(|_| rng.random_range(-lim..lim)));
                }
                samples.resize(samples.len() + 29, 0.);
            }
        }
        Self { keys, samples }
    }
    fn apply(self, proprio: Tensor) -> Result<(Tensor, Vec<u64>)> {
        let worlds = proprio.dim(0)?;
        ensure!(
            self.keys.len() == worlds,
            "expected one sensor noise key per world"
        );
        let result = match self.samples {
            Some(noise) => {
                let delta = Tensor::from_vec(noise, (worlds, 93), proprio.device())?;
                (proprio + delta)?
            }
            None => proprio,
        };
        Ok((result, self.keys))
    }
}

#[derive(Clone)]
pub struct State {
    pub qpos: Tensor,
    pub qvel: Tensor,
    pub warm: Tensor,
    pub history: Tensor,
    pub previous: Tensor,
    pub friction: Tensor,
    pub com: Tensor,
    pub bias: Tensor,
    pub frames: Vec<u32>,
    pub steps: Vec<u32>,
    pub noise_keys: Vec<u64>,
}
pub struct Observation {
    pub history: Tensor,
    pub goal: Tensor,
    pub critic: Tensor,
}
pub const TERM_NAMES: [&str; 8] = [
    "body_pos",
    "body_ori",
    "body_lin_vel",
    "body_ang_vel",
    "root_pos",
    "root_ori",
    "action_rate",
    "joint_limit",
];
pub struct Terms {
    pub values: Tensor,
}
impl Terms {
    pub fn total(&self) -> Result<Tensor> {
        Ok(self.values.sum(1)?)
    }
}

struct Parameters {
    offset: Tensor,
    scale: Tensor,
    lo: Tensor,
    hi: Tensor,
    soft_lo: Tensor,
    soft_hi: Tensor,
}
pub struct TrackingTask {
    library: MotionLibrary,
    model: Model,
    kin: geometry::Kinematics,
    params: Parameters,
    engine: Option<std::sync::Arc<nabla_engine::Engine>>,
    tracked_ids: Tensor,
    device: Device,
}
impl TrackingTask {
    pub fn new(mut library: MotionLibrary, d: &Device) -> Result<Self> {
        let model = Model::new()?;
        let tensor = |x: &[f64; 29]| Tensor::from_slice(&x.map(|v| v as f32), 29, d);
        let params = Parameters {
            offset: tensor(&model.offset)?,
            scale: tensor(&model.scale)?,
            lo: tensor(&model.control[0])?,
            hi: tensor(&model.control[1])?,
            soft_lo: tensor(&model.soft[0])?,
            soft_hi: tensor(&model.soft[1])?,
        };
        let kin = geometry::Kinematics::new(&model, d)?;
        let tracked_ids = Tensor::from_vec(
            model
                .tracked
                .iter()
                .map(|&id| u32::try_from(id + 1))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            model.tracked.len(),
            d,
        )?;
        library.move_to_device(d)?;
        Ok(Self {
            library,
            model,
            kin,
            params,
            engine: None,
            tracked_ids,
            device: d.clone(),
        })
    }
    pub fn with_engine(mut self, engine: std::sync::Arc<nabla_engine::Engine>) -> Self {
        self.engine = Some(engine);
        self
    }
    pub fn library(&self) -> &MotionLibrary {
        &self.library
    }
    pub fn action_scale(&self) -> &Tensor {
        &self.params.scale
    }
    fn ids(&self, frames: &[u32]) -> Result<Tensor> {
        Ok(Tensor::from_slice(frames, frames.len(), &self.device)?)
    }
    fn next(&self, frames: &[u32]) -> Result<Vec<u32>> {
        frames
            .iter()
            .map(|&f| Ok((f + 1).min(self.library.clip_end(f)?)))
            .collect()
    }
    fn proprio(
        &self,
        qp: &Tensor,
        qv: &Tensor,
        bias: &Tensor,
        previous: &Tensor,
    ) -> Result<Tensor> {
        Ok(Tensor::cat(
            &[
                &(part(qp, 7, 29)?.broadcast_sub(&self.params.offset)? + bias)?,
                &part(qv, 6, 29)?.affine(0.2, 0.)?,
                &part(qv, 3, 3)?.affine(0.5, 0.)?,
                &gravity(&part(qp, 3, 4)?)?,
                previous,
            ],
            1,
        )?)
    }
    pub fn reset(&self, frames: &[u32], mode: Mode, rng: &mut impl Rng) -> Result<State> {
        ensure!(
            !frames.is_empty(),
            "an environment batch must contain a reference frame"
        );
        for &f in frames {
            self.library.clip_end(f)?;
        }
        let n = frames.len();
        let d = &self.device;
        let id = self.ids(frames)?;
        let mut qp = self.library.qpos.index_select(&id, 0)?;
        let mut qv = self.library.qvel.index_select(&id, 0)?;
        let (friction, com, bias) = if mode == Mode::Train {
            let mut qs = qp.to_vec2::<f32>()?;
            let mut vs = qv.to_vec2::<f32>()?;
            let mut fr = Vec::with_capacity(n);
            let mut co = Vec::with_capacity(3 * n);
            let mut bi = Vec::with_capacity(29 * n);
            for (q, v) in qs.iter_mut().zip(&mut vs) {
                for (x, l) in q[..3].iter_mut().zip([0.05, 0.05, 0.01]) {
                    *x += rng.random_range(-l..l);
                }
                let rpy = DVec3::new(
                    rng.random_range(-0.1..0.1),
                    rng.random_range(-0.1..0.1),
                    rng.random_range(-0.2..0.2),
                );
                let ori = DQuat::from_scaled_axis(rpy)
                    * crate::model::quat(
                        &q[3..7].iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                    );
                q[3..7].copy_from_slice(&crate::model::wxyz(ori).map(|x| x as f32));
                for (x, lim) in v[..6].iter_mut().zip([0.5, 0.5, 0.2, 0.52, 0.52, 0.78]) {
                    *x += rng.random_range(-lim..lim);
                }
                for (i, x) in q[7..].iter_mut().enumerate() {
                    *x = (*x + rng.random_range(-0.1..0.1))
                        .clamp(self.model.soft[0][i] as f32, self.model.soft[1][i] as f32);
                }
                fr.push(rng.random_range(0.3f32..1.2));
                co.extend([0.025f32, 0.05, 0.05].map(|l| rng.random_range(-l..l)));
                bi.extend((0..29).map(|_| rng.random_range(-0.01f32..0.01)));
            }
            qp = Tensor::from_vec(qs.into_iter().flatten().collect(), (n, 36), d)?;
            qv = Tensor::from_vec(vs.into_iter().flatten().collect(), (n, 35), d)?;
            (
                Tensor::from_vec(fr, n, d)?,
                Tensor::from_vec(co, (n, 3), d)?,
                Tensor::from_vec(bi, (n, 29), d)?,
            )
        } else {
            (
                Tensor::ones(n, DType::F32, d)?,
                Tensor::zeros((n, 3), DType::F32, d)?,
                Tensor::zeros((n, 29), DType::F32, d)?,
            )
        };
        let previous = Tensor::zeros((n, 29), DType::F32, d)?;
        let keys = (0..n).map(|_| rng.random()).collect();
        let (proprio, noise_keys) =
            SensorNoise::sample(keys, mode).apply(self.proprio(&qp, &qv, &bias, &previous)?)?;
        Ok(State {
            qpos: qp,
            qvel: qv,
            warm: Tensor::zeros((n, 35), DType::F32, d)?,
            history: proprio.unsqueeze(1)?.repeat((1, 10, 1))?,
            previous,
            friction,
            com,
            bias,
            frames: frames.to_owned(),
            steps: vec![0; n],
            noise_keys,
        })
    }
    fn base(&self, frames: &[u32]) -> Result<Tensor> {
        Ok(part(
            &self
                .library
                .qpos
                .index_select(&self.ids(&self.next(frames)?)?, 0)?,
            7,
            29,
        )?)
    }
    pub fn control(&self, s: &State, a: &Tensor) -> Result<Tensor> {
        self.ctrl(a, &self.base(&s.frames)?)
    }
    fn ctrl(&self, a: &Tensor, base: &Tensor) -> Result<Tensor> {
        Ok((a.broadcast_mul(&self.params.scale)? + base)?
            .broadcast_maximum(&self.params.lo)?
            .broadcast_minimum(&self.params.hi)?)
    }
    fn applied(&self, a: &Tensor, base: &Tensor) -> Result<Tensor> {
        Ok((self.ctrl(a, base)? - base)?.broadcast_div(&self.params.scale)?)
    }
    pub fn action_bounds(&self, s: &State) -> Result<(Tensor, Tensor)> {
        let base = self.base(&s.frames)?;
        Ok((
            self.params
                .lo
                .broadcast_sub(&base)?
                .broadcast_div(&self.params.scale)?,
            self.params
                .hi
                .broadcast_sub(&base)?
                .broadcast_div(&self.params.scale)?,
        ))
    }
    pub fn advance(
        &self,
        s: &State,
        a: &Tensor,
        physics: (Tensor, Tensor, Tensor),
        mode: Mode,
    ) -> Result<State> {
        self.advance_with_noise(
            s,
            a,
            physics,
            SensorNoise::sample(s.noise_keys.clone(), mode),
        )
    }

    pub fn advance_with_noise(
        &self,
        s: &State,
        a: &Tensor,
        physics: (Tensor, Tensor, Tensor),
        noise: SensorNoise,
    ) -> Result<State> {
        let (qpos, qvel, warm) = physics;
        let pa = self.applied(a, &self.base(&s.frames)?)?;
        let (p, noise_keys) = noise.apply(self.proprio(&qpos, &qvel, &s.bias, &pa)?)?;
        let history = Tensor::cat(&[&s.history.narrow(1, 1, 9)?, &p.unsqueeze(1)?], 1)?;
        Ok(State {
            qpos,
            qvel,
            warm,
            history,
            previous: a.clone(),
            friction: s.friction.clone(),
            com: s.com.clone(),
            bias: s.bias.clone(),
            frames: self.next(&s.frames)?,
            steps: s.steps.iter().map(|t| t + 1).collect(),
            noise_keys,
        })
    }
    pub fn bodies(&self, s: &State) -> Result<Tensor> {
        Ok(match &self.engine {
            Some(engine) => crate::native::bodies(engine, &self.tracked_ids, s)?,
            None => self.kin.bodies(&s.qpos, &s.qvel)?,
        })
    }
    fn static_goal(&self, frames: &[u32]) -> Result<Tensor> {
        let mut ids = Vec::with_capacity(frames.len() * 10);
        for &f in frames {
            let end = self.library.clip_end(f)?;
            ids.extend((0..10).map(|k| (f + k).min(end)));
        }
        Ok(self
            .library
            .goal
            .index_select(&self.ids(&ids)?, 0)?
            .reshape((frames.len(), 680))?)
    }
    fn anchor(&self, s: &State) -> Result<Tensor> {
        let ref_b = self
            .library
            .bodies
            .index_select(&self.ids(&s.frames)?, 0)?
            .narrow(1, 7, 1)?
            .squeeze(1)?;
        #[cfg(target_os = "macos")]
        if let Some(engine) = &self.engine {
            let offset = self.model.links[14].offset.map(|v| v as f32);
            return Ok(crate::native::anchor(engine, &s.qpos, &ref_b, offset)?);
        }
        let body = self.kin.torso_pose(&s.qpos)?;
        let inv = con(&part(&body, 3, 4)?)?;
        Ok(Tensor::cat(
            &[
                &rotate(&inv, &(part(&ref_b, 0, 3)? - part(&body, 0, 3)?)?)?,
                &columns(&mulq(&inv, &part(&ref_b, 3, 4)?)?)?,
            ],
            1,
        )?)
    }
    fn critic(&self, s: &State, anchor: &Tensor, goal: &Tensor) -> Result<Tensor> {
        let ref_q = self.library.qpos.index_select(&self.ids(&s.frames)?, 0)?;
        let prev_frames: Vec<_> = s.frames.iter().map(|f| f.saturating_sub(1)).collect();
        let pa = self.applied(&s.previous, &self.base(&prev_frames)?)?;
        let p = self.proprio(&s.qpos, &s.qvel, &s.bias, &pa)?;
        let lin = rotate(&con(&yaw(&part(&s.qpos, 3, 4)?)?)?, &part(&s.qvel, 0, 3)?)?;
        Ok(Tensor::cat(
            &[
                &p,
                goal,
                &(part(&s.qpos, 2, 1)? - part(&ref_q, 2, 1)?)?,
                &lin,
                anchor,
                &s.friction.unsqueeze(1)?.affine(1. / 0.45, -0.75 / 0.45)?,
                &s.bias.affine(100., 0.)?,
                &s.com.affine(20., 0.)?,
            ],
            1,
        )?)
    }
    pub fn critic_obs(&self, s: &State) -> Result<Tensor> {
        let anchor = self.anchor(s)?;
        let goal = Tensor::cat(&[&self.static_goal(&s.frames)?, &part(&anchor, 3, 6)?], 1)?;
        self.critic(s, &anchor, &goal)
    }
    fn orientation_noise(&self, orientation: Tensor, noise: Option<Vec<f32>>) -> Result<Tensor> {
        let n = orientation.dim(0)?;
        match noise {
            Some(values) => Ok((orientation + Tensor::from_vec(values, (n, 6), &self.device)?)?),
            None => Ok(orientation),
        }
    }
    pub fn actor_orientation(&self, s: &State, mode: Mode, rng: &mut impl Rng) -> Result<Tensor> {
        self.actor_orientation_with_noise(
            s,
            (mode == Mode::Train).then(|| sample_orientation_noise(s.frames.len(), rng)),
        )
    }
    pub fn actor_orientation_with_noise(
        &self,
        s: &State,
        noise: Option<Vec<f32>>,
    ) -> Result<Tensor> {
        self.orientation_noise(part(&self.anchor(s)?, 3, 6)?, noise)
    }
    pub fn observe(&self, s: &State, mode: Mode, rng: &mut impl Rng) -> Result<Observation> {
        self.observe_with_noise(
            s,
            (mode == Mode::Train).then(|| sample_orientation_noise(s.frames.len(), rng)),
        )
    }
    pub fn observe_with_noise(&self, s: &State, noise: Option<Vec<f32>>) -> Result<Observation> {
        let n = s.frames.len();
        let anchor = self.anchor(s)?;
        let ref_goal = self.static_goal(&s.frames)?;
        let orient = part(&anchor, 3, 6)?;
        let critic = self.critic(s, &anchor, &Tensor::cat(&[&ref_goal, &orient], 1)?)?;
        let orient = self.orientation_noise(orient, noise)?;
        Ok(Observation {
            history: s.history.reshape((n, 930))?,
            goal: Tensor::cat(&[&ref_goal, &orient], 1)?,
            critic,
        })
    }
    fn term_errors(&self, s: &State) -> Result<(Tensor, Tensor)> {
        let r = self.library.qpos.index_select(&self.ids(&s.frames)?, 0)?;
        Ok((
            (part(&s.qpos, 2, 1)? - part(&r, 2, 1)?)?
                .abs()?
                .squeeze(1)?,
            (part(&gravity(&part(&s.qpos, 3, 4)?)?, 2, 1)?
                - part(&gravity(&part(&r, 3, 4)?)?, 2, 1)?)?
            .abs()?
            .squeeze(1)?,
        ))
    }
    pub fn penalty(&self, s: &State) -> Result<Tensor> {
        let (z, tilt) = self.term_errors(s)?;
        Ok((z.affine(1., -0.08)?.relu()?.affine(1. / 0.17, 0.)?.sqr()?
            + tilt
                .affine(1., -0.10)?
                .relu()?
                .affine(1. / 0.70, 0.)?
                .sqr()?)?
        .affine(-0.04, 0.)?)
    }
    pub fn eval_errors(&self, s: &State) -> Result<(Tensor, Vec<Option<crate::Fall>>)> {
        let (height, tilt) = self.term_errors(s)?;
        let height = height.gt(0.25f32)?.to_vec1::<u8>()?;
        let tilt = tilt.gt(0.8f32)?.to_vec1::<u8>()?;
        let finite = Tensor::cat(&[&s.qpos, &s.qvel], 1)?
            .abs()?
            .le(f32::MAX)?
            .min(1)?
            .to_vec1::<u8>()?;
        let falls = height
            .into_iter()
            .zip(tilt)
            .zip(finite)
            .map(|((h, t), ok)| match (h != 0, t != 0, ok != 0) {
                (true, true, _) => Some(crate::Fall::Both),
                (true, false, _) => Some(crate::Fall::Height),
                (false, true, _) => Some(crate::Fall::Tilt),
                (false, false, false) => Some(crate::Fall::Nonfinite),
                (false, false, true) => None,
            })
            .collect();
        let reference = self.library.qpos.index_select(&self.ids(&s.frames)?, 0)?;
        Ok(((part(&s.qpos, 7, 29)? - part(&reference, 7, 29)?)?, falls))
    }
    pub fn ends(&self, s: &State) -> Result<(Tensor, Tensor)> {
        let (z, t) = self.term_errors(s)?;
        let finite = Tensor::cat(&[&s.qpos, &s.qvel], 1)?
            .abs()?
            .le(f32::MAX)?
            .min(1)?;
        let truncated: Vec<u8> = s
            .frames
            .iter()
            .map(|&f| u8::from(f >= self.library.last[f as usize]))
            .collect();
        Ok((
            ((z.gt(0.25f32)? + t.gt(0.8f32)?)? + finite.eq(0u8)?)?.gt(0u8)?,
            Tensor::from_vec(truncated, s.frames.len(), &self.device)?,
        ))
    }
    fn change(&self, s: &State, a: &Tensor) -> Result<Tensor> {
        let base = self.base(&s.frames)?;
        let now = part(
            &self.library.qpos.index_select(&self.ids(&s.frames)?, 0)?,
            7,
            29,
        )?;
        let fresh = Tensor::from_vec(
            s.steps.iter().map(|&x| u8::from(x == 0)).collect(),
            (s.steps.len(), 1),
            &self.device,
        )?;
        let same = s
            .history
            .broadcast_eq(&s.history.narrow(1, 0, 1)?)?
            .flatten_from(1)?
            .min_keepdim(1)?;
        let extra = (same * s.previous.eq(0f32)?.min_keepdim(1)?)?;
        let reset = (fresh + extra)?.gt(0u8)?.broadcast_as(a.shape())?;
        Ok(reset.where_cond(
            &(a + base
                .broadcast_sub(&self.params.offset)?
                .broadcast_div(&self.params.scale)?)?,
            &((a - &s.previous)? + (&base - now)?.broadcast_div(&self.params.scale)?)?,
        )?)
    }
    fn rotation_error(&self, q: &Tensor, r: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(target_os = "macos")]
        if let Some(engine) = &self.engine {
            return crate::native::rotation_error(engine, q, r);
        }
        angle_squared(q, r)
    }
    pub fn reward(&self, prev: &State, s: &State, a: &Tensor) -> Result<Terms> {
        let actual = self.bodies(s)?;
        let r = self.library.bodies.index_select(&self.ids(&s.frames)?, 0)?;
        let ap = part(&actual, 0, 3)?;
        let aq = part(&actual, 3, 4)?;
        let rp = part(&r, 0, 3)?;
        let rq = part(&r, 3, 4)?;
        let (pa, pr) = (ap.narrow(1, 7, 1)?, rp.narrow(1, 7, 1)?);
        let (qa, qr) = (aq.narrow(1, 7, 1)?, rq.narrow(1, 7, 1)?);
        let delta = yaw(&mulq(&qa, &con(&qr)?)?)?;
        let origin = Tensor::cat(&[&part(&pa, 0, 2)?, &part(&pr, 2, 1)?], 2)?;
        let pos = rotate(&delta, &rp.broadcast_sub(&pr)?)?.broadcast_add(&origin)?;
        let rot = mulq(&delta, &rq)?;
        let err = |a: &Tensor, b: &Tensor| -> candle_core::Result<Tensor> {
            (a - b)?.sqr()?.sum(D::Minus1)?.mean(1)
        };
        let term = |x: Tensor, std: f64, w: f64| -> candle_core::Result<Tensor> {
            x.affine(-1. / (std * std), 0.)?.exp()?.affine(0.02 * w, 0.)
        };
        let q = part(&s.qpos, 7, 29)?;
        let lim = (q.broadcast_sub(&self.params.soft_hi)?.relu()?
            + self.params.soft_lo.broadcast_sub(&q)?.relu()?)?
        .sum(1)?
        .affine(-0.04, 0.)?;
        let vals = [
            term(err(&ap, &pos)?, 0.3, 1.)?,
            term(self.rotation_error(&rot, &aq)?.mean(1)?, 0.4, 1.)?,
            term(err(&part(&actual, 7, 3)?, &part(&r, 7, 3)?)?, 1., 1.)?,
            term(
                err(&part(&actual, 10, 3)?, &part(&r, 10, 3)?)?,
                314. / 100.,
                1.,
            )?,
            term(err(&pa, &pr)?, 0.3, 0.5)?,
            term(self.rotation_error(&qa, &qr)?.squeeze(1)?, 0.4, 0.5)?,
            self.change(prev, a)?.sqr()?.sum(1)?.affine(-0.002, 0.)?,
            lim,
        ];
        Ok(Terms {
            values: Tensor::stack(&vals, 1)?,
        })
    }
}

#[cfg(test)]
mod sensor_tests {
    use super::*;

    #[test]
    fn prepared_proprioception_matches_serial_sampling_bit_for_bit() -> Result<()> {
        for mode in [Mode::Train, Mode::Eval] {
            let initial = [983, 69, 1, 983, 160];
            let worlds = initial.len();
            let mut keys = initial;
            let mut expected = vec![0f32; worlds * 93];
            for (row, key) in keys.iter_mut().enumerate() {
                let mut rng = SmallRng::seed_from_u64(*key);
                *key = rng.random();
                if mode == Mode::Train {
                    for (i, x) in expected[row * 93..row * 93 + 64].iter_mut().enumerate() {
                        let lim = match i {
                            0..29 => 0.01f32,
                            29..61 => 0.1,
                            _ => 0.05,
                        };
                        *x = rng.random_range(-lim..lim);
                    }
                }
            }
            let (got, next) = SensorNoise::sample(initial.to_vec(), mode).apply(Tensor::zeros(
                (worlds, 93),
                DType::F32,
                &Device::Cpu,
            )?)?;
            assert_eq!(next, keys);
            assert_eq!(got.flatten_all()?.to_vec1::<f32>()?, expected);
        }
        Ok(())
    }
}
