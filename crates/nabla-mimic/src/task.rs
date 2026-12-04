use crate::{
    MotionLibrary,
    geometry::{self, angle_squared, columns, con, gravity, mulq, part, rotate, yaw},
    model::Model,
};
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use glam::{DQuat, DVec3};
use rand::{Rng, SeedableRng, rngs::SmallRng};
mod reference;
pub use reference::ReferenceBatch;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}
#[derive(Clone)]
pub struct State<F = Vec<u32>, K = Vec<u64>> {
    pub qpos: Tensor,
    pub qvel: Tensor,
    pub warm: Tensor,
    pub history: Tensor,
    pub previous: Tensor,
    pub friction: Tensor,
    pub com: Tensor,
    pub bias: Tensor,
    pub frames: F,
    pub steps: F,
    pub noise_keys: K,
}
impl<F, K> State<F, K> {
    pub fn with_metadata<G, L>(&self, frames: G, steps: G, noise_keys: L) -> State<G, L> {
        State {
            qpos: self.qpos.clone(),
            qvel: self.qvel.clone(),
            warm: self.warm.clone(),
            history: self.history.clone(),
            previous: self.previous.clone(),
            friction: self.friction.clone(),
            com: self.com.clone(),
            bias: self.bias.clone(),
            frames,
            steps,
            noise_keys,
        }
    }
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
    tables: std::sync::OnceLock<reference::Tables>,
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
            tables: std::sync::OnceLock::new(),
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
    fn sensor_reading(&self, proprio: Tensor, keys: &mut [u64], mode: Mode) -> Result<Tensor> {
        let n = proprio.dim(0)?;
        ensure!(keys.len() == n, "expected one sensor noise key per world");
        let mut samples = Vec::new();
        if mode == Mode::Train {
            samples.reserve_exact(n * 93);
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
        if mode == Mode::Eval {
            return Ok(proprio);
        }
        Ok((proprio + Tensor::from_vec(samples, (n, 93), &self.device)?)?)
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
        let mut noise_keys = (0..n).map(|_| rng.random()).collect::<Vec<_>>();
        let proprio = self.sensor_reading(
            self.proprio(&qp, &qv, &bias, &previous)?,
            &mut noise_keys,
            mode,
        )?;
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
    fn base<F: ReferenceBatch>(&self, frames: &F) -> Result<Tensor> {
        self.base_at(&frames.next_frame(self)?.indices(self)?)
    }
    fn base_at(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(part(&self.library.qpos.index_select(ids, 0)?, 7, 29)?)
    }
    pub fn control<F: ReferenceBatch, K>(&self, s: &State<F, K>, a: &Tensor) -> Result<Tensor> {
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
    pub fn action_bounds<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<(Tensor, Tensor)> {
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
        self.advance_with_sensor(s, a, physics, |clean| {
            let mut keys = s.noise_keys.clone();
            let p = self.sensor_reading(clean, &mut keys, mode)?;
            Ok((p, keys))
        })
    }

    pub fn advance_with_sensor<F: ReferenceBatch, K, L>(
        &self,
        s: &State<F, K>,
        a: &Tensor,
        physics: (Tensor, Tensor, Tensor),
        apply_sensor: impl FnOnce(Tensor) -> Result<(Tensor, L)>,
    ) -> Result<State<F, L>> {
        let (qpos, qvel, warm) = physics;
        let pa = self.applied(a, &self.base(&s.frames)?)?;
        let (p, noise_keys) = apply_sensor(self.proprio(&qpos, &qvel, &s.bias, &pa)?)?;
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
            frames: s.frames.next_frame(self)?,
            steps: s.steps.increment_age(self)?,
            noise_keys,
        })
    }
    pub fn bodies<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<Tensor> {
        Ok(match &self.engine {
            Some(engine) => crate::native::bodies(engine, &self.tracked_ids, s)?,
            None => self.kin.bodies(&s.qpos, &s.qvel)?,
        })
    }
    fn static_goal<F: ReferenceBatch>(&self, frames: &F) -> Result<Tensor> {
        let ids = frames.lookahead_indices(self)?;
        Ok(self
            .library
            .goal
            .index_select(&ids, 0)?
            .reshape((ids.dim(0)? / 10, 680))?)
    }
    fn anchor<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<Tensor> {
        let ref_b = self
            .library
            .bodies
            .index_select(&s.frames.indices(self)?, 0)?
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
    fn critic<F: ReferenceBatch, K>(
        &self,
        s: &State<F, K>,
        anchor: &Tensor,
        goal: &Tensor,
    ) -> Result<Tensor> {
        let ref_q = self
            .library
            .qpos
            .index_select(&s.frames.indices(self)?, 0)?;
        let previous_base = self.base_at(&s.frames.previous_base_indices(self)?)?;
        let pa = self.applied(&s.previous, &previous_base)?;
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
    pub fn critic_obs<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<Tensor> {
        let anchor = self.anchor(s)?;
        let goal = Tensor::cat(&[&self.static_goal(&s.frames)?, &part(&anchor, 3, 6)?], 1)?;
        self.critic(s, &anchor, &goal)
    }
    fn orientation_noise(
        &self,
        orientation: Tensor,
        mode: Mode,
        rng: &mut impl Rng,
    ) -> Result<Tensor> {
        if mode == Mode::Eval {
            return Ok(orientation);
        }
        let n = orientation.dim(0)?;
        let noise = (0..6 * n)
            .map(|_| rng.random_range(-0.05f32..0.05))
            .collect::<Vec<_>>();
        Ok((orientation + Tensor::from_vec(noise, (n, 6), &self.device)?)?)
    }
    pub fn actor_orientation<F: ReferenceBatch, K>(
        &self,
        s: &State<F, K>,
        mode: Mode,
        rng: &mut impl Rng,
    ) -> Result<Tensor> {
        self.orientation_noise(part(&self.anchor(s)?, 3, 6)?, mode, rng)
    }
    pub fn observe<F: ReferenceBatch, K>(
        &self,
        s: &State<F, K>,
        mode: Mode,
        rng: &mut impl Rng,
    ) -> Result<Observation> {
        let n = s.qpos.dim(0)?;
        let anchor = self.anchor(s)?;
        let ref_goal = self.static_goal(&s.frames)?;
        let orient = part(&anchor, 3, 6)?;
        let critic = self.critic(s, &anchor, &Tensor::cat(&[&ref_goal, &orient], 1)?)?;
        let orient = self.orientation_noise(orient, mode, rng)?;
        Ok(Observation {
            history: s.history.reshape((n, 930))?,
            goal: Tensor::cat(&[&ref_goal, &orient], 1)?,
            critic,
        })
    }
    fn term_errors<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<(Tensor, Tensor)> {
        let r = self
            .library
            .qpos
            .index_select(&s.frames.indices(self)?, 0)?;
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
    pub fn penalty<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<Tensor> {
        let (z, tilt) = self.term_errors(s)?;
        Ok((z.affine(1., -0.08)?.relu()?.affine(1. / 0.17, 0.)?.sqr()?
            + tilt
                .affine(1., -0.10)?
                .relu()?
                .affine(1. / 0.70, 0.)?
                .sqr()?)?
        .affine(-0.04, 0.)?)
    }
    pub fn eval_errors<F: ReferenceBatch, K>(
        &self,
        s: &State<F, K>,
    ) -> Result<(Tensor, Vec<Option<crate::Fall>>)> {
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
        let reference = self
            .library
            .qpos
            .index_select(&s.frames.indices(self)?, 0)?;
        Ok(((part(&s.qpos, 7, 29)? - part(&reference, 7, 29)?)?, falls))
    }
    pub fn ends<F: ReferenceBatch, K>(&self, s: &State<F, K>) -> Result<(Tensor, Tensor)> {
        let (z, t) = self.term_errors(s)?;
        let finite = Tensor::cat(&[&s.qpos, &s.qvel], 1)?
            .abs()?
            .le(f32::MAX)?
            .min(1)?;
        Ok((
            ((z.gt(0.25f32)? + t.gt(0.8f32)?)? + finite.eq(0u8)?)?.gt(0u8)?,
            s.frames.at_clip_end(self)?,
        ))
    }
    fn change<F: ReferenceBatch, K>(&self, s: &State<F, K>, a: &Tensor) -> Result<Tensor> {
        let base = self.base(&s.frames)?;
        let now = part(
            &self
                .library
                .qpos
                .index_select(&s.frames.indices(self)?, 0)?,
            7,
            29,
        )?;
        let fresh = s.steps.fresh(self)?;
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
    pub fn reward<F: ReferenceBatch, K>(
        &self,
        prev: &State<F, K>,
        s: &State<F, K>,
        a: &Tensor,
    ) -> Result<Terms> {
        let actual = self.bodies(s)?;
        let r = self
            .library
            .bodies
            .index_select(&s.frames.indices(self)?, 0)?;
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
