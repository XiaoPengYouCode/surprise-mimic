use crate::Result;
use crate::{
    Fall, Model, MotionLibrary,
    geometry::{
        Kinematics, angle_squared, cat, columns, conjugate, cross, gravity, multiply, part, rotate,
        yaw,
    },
    randomization::{Randomization, sensor_noise},
};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation::relu};
use nabla_random::{Key, Keys};

#[cfg(feature = "metal")]
use {
    nabla_engine::{Domain, Engine, ForestEngine},
    std::sync::Arc,
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Train,
    Eval,
}

/// Batched simulation state, observation history, and episode metadata.
#[derive(Clone)]
pub struct State {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub warm: Tensor<2>,
    pub history: Tensor<3>,
    pub previous: Tensor<2>,
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
    pub bias: Tensor<2>,
    pub frames: Vec<u32>,
    pub steps: Vec<u32>,
    pub noise_keys: Keys,
}

/// Actor and critic inputs for the current tracking frame.
pub struct Observation {
    pub history: Tensor<2>,
    pub goal: Tensor<2>,
    pub critic: Tensor<2>,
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

/// Per-world rewards ordered by [`crate::TERM_NAMES`].
pub struct Terms {
    pub values: Tensor<2>,
}
impl Terms {
    pub fn total(&self) -> Result<Tensor<1>> {
        Ok(self.values.clone().sum_dim(1).squeeze_dim(1))
    }
}

/// Differentiable G1 tracking task using Burn on the supplied device.
pub struct TrackingTask {
    library: MotionLibrary,
    model: Model,
    kin: Kinematics,
    device: Device,
    offset: Tensor<2>,
    scale: Tensor<2>,
    lo: Tensor<2>,
    hi: Tensor<2>,
    soft_lo: Tensor<2>,
    soft_hi: Tensor<2>,
    #[cfg(feature = "metal")]
    engine: Option<Arc<Engine>>,
    #[cfg(feature = "metal")]
    forest: Option<Arc<ForestEngine>>,
    tracked_ids: Tensor<1, Int>,
    torso_tracked: usize,
}

fn data<const D: usize>(v: Vec<f32>, dims: [usize; D], d: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, dims), d)
}

impl TrackingTask {
    pub fn new(library: MotionLibrary, d: &Device) -> Result<Self> {
        Self::from_model(library, Model::new()?, d)
    }

    /// Construct a tracking task for an arbitrary [`Model`] (derived from any `EngineModel`/`Layout`).
    pub fn from_model(library: MotionLibrary, model: Model, d: &Device) -> Result<Self> {
        let parameter = |xs: &[f64]| data(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()], d);
        let torso_tracked = model
            .tracked
            .iter()
            .position(|&id| id == model.torso)
            .ok_or_else(|| crate::Error::Invalid("torso link is not tracked".into()))?;
        Ok(Self {
            kin: Kinematics::new(&model, d)?,
            offset: parameter(&model.offset),
            scale: parameter(&model.scale),
            lo: parameter(&model.control[0]),
            hi: parameter(&model.control[1]),
            soft_lo: parameter(&model.soft[0]),
            soft_hi: parameter(&model.soft[1]),
            #[cfg(feature = "metal")]
            engine: None,
            #[cfg(feature = "metal")]
            forest: None,
            tracked_ids: {
                let ids = model
                    .tracked
                    .iter()
                    .map(|id| i32::try_from(id + 1))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                Tensor::from_data(TensorData::new(ids, [model.tracked.len()]), d)
            },
            model,
            library: library.into_device(d),
            device: d.clone(),
            torso_tracked,
        })
    }

    /// Access the robot model metadata & derived observation/action dimensions.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Use the legacy G1 Metal kernels for tracking operations without a gradient graph.
    #[cfg(feature = "metal")]
    pub fn with_engine(mut self, engine: Arc<Engine>) -> Self {
        self.engine = Some(engine);
        self
    }

    /// Use the generic multi-robot [`ForestEngine`] Metal kernels for kinematics & rotation error.
    #[cfg(feature = "metal")]
    pub fn with_forest_engine(mut self, forest: Arc<ForestEngine>) -> Self {
        self.forest = Some(forest);
        self
    }

    pub fn library(&self) -> &MotionLibrary {
        &self.library
    }

    pub fn action_scale(&self) -> Tensor<1> {
        self.scale.clone().squeeze_dim(0)
    }

    fn ids(&self, frames: &[u32]) -> Tensor<1, Int> {
        Tensor::from_data(
            TensorData::new(frames.to_vec(), [frames.len()]),
            &self.device,
        )
    }

    fn next(&self, frames: &[u32]) -> Result<Vec<u32>> {
        frames
            .iter()
            .map(|&f| Ok(f.saturating_add(1).min(self.library.clip_end(f)?)))
            .collect()
    }

    fn proprio(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        bias: &Tensor<2>,
        previous: &Tensor<2>,
    ) -> Tensor<2> {
        let joints = self.model.joints();
        cat(vec![
            part(qpos, 7, joints) - self.offset.clone() + bias.clone(),
            part(qvel, 6, joints) * 0.2,
            part(qvel, 3, 3) * 0.5,
            gravity(&part(qpos, 3, 4)),
            previous.clone(),
        ])
    }

    pub fn reset(&self, frames: &[u32], mode: Mode, key: Key) -> Result<State> {
        if frames.is_empty() {
            return Err(crate::Error::Invalid(
                "an environment batch must contain a reference frame".into(),
            ));
        }
        for &frame in frames {
            self.library.clip_end(frame)?;
        }
        let n = frames.len();
        let d = &self.device;
        let joints = self.model.joints();
        let ids = self.ids(frames);
        let qpos = self.library.qpos.clone().select(0, ids.clone());
        let qvel = self.library.qvel.clone().select(0, ids);
        let keys = Keys::root(key, d).split(n)?;
        let (qpos, qvel, friction, com, bias) = match mode {
            Mode::Train => {
                let r = Randomization::sample(&keys, qpos, qvel, &self.soft_lo, &self.soft_hi)?;
                (r.qpos, r.qvel, r.friction, r.com, r.bias)
            }
            Mode::Eval => (
                qpos,
                qvel,
                Tensor::ones([n], d),
                Tensor::zeros([n, 3], d),
                Tensor::zeros([n, joints], d),
            ),
        };
        let previous = Tensor::zeros([n, joints], d);
        let mut reading = self.proprio(&qpos, &qvel, &bias, &previous);
        if mode == Mode::Train {
            reading = reading + sensor_noise(&keys.child(4)?, joints)?;
        }
        let noise_keys = keys.child(5)?;
        Ok(State {
            qpos,
            qvel,
            warm: Tensor::zeros([n, self.model.qvel()], d),
            history: reading.unsqueeze_dim(1).repeat_dim(1, 10),
            previous,
            friction,
            com,
            bias,
            frames: frames.to_owned(),
            steps: vec![0; n],
            noise_keys,
        })
    }

    fn base(&self, frames: &[u32]) -> Result<Tensor<2>> {
        Ok(part(
            &self
                .library
                .qpos
                .clone()
                .select(0, self.ids(&self.next(frames)?)),
            7,
            self.model.joints(),
        ))
    }

    fn ctrl(&self, action: &Tensor<2>, base: &Tensor<2>) -> Tensor<2> {
        (action.clone() * self.scale.clone() + base.clone())
            .max_pair(self.lo.clone())
            .min_pair(self.hi.clone())
    }

    fn applied(&self, action: &Tensor<2>, base: &Tensor<2>) -> Tensor<2> {
        (self.ctrl(action, base) - base.clone()) / self.scale.clone()
    }

    pub fn control(&self, state: &State, action: &Tensor<2>) -> Result<Tensor<2>> {
        Ok(self.ctrl(action, &self.base(&state.frames)?))
    }

    pub fn action_bounds(&self, state: &State) -> Result<(Tensor<2>, Tensor<2>)> {
        let base = self.base(&state.frames)?;
        Ok((
            (self.lo.clone() - base.clone()) / self.scale.clone(),
            (self.hi.clone() - base) / self.scale.clone(),
        ))
    }

    pub fn advance(
        &self,
        state: &State,
        action: &Tensor<2>,
        physics: (Tensor<2>, Tensor<2>, Tensor<2>),
        mode: Mode,
    ) -> Result<State> {
        let (qpos, qvel, warm) = physics;
        let frames = self.next(&state.frames)?;
        let applied = self.applied(
            action,
            &part(
                &self.library.qpos.clone().select(0, self.ids(&frames)),
                7,
                self.model.joints(),
            ),
        );
        let reading = self.proprio(&qpos, &qvel, &state.bias, &applied);
        let reading = match mode {
            Mode::Train => {
                reading + sensor_noise(&state.noise_keys.child(1)?, self.model.joints())?
            }
            Mode::Eval => reading,
        };
        let noise_keys = state.noise_keys.child(0)?;
        let history = Tensor::cat(
            vec![
                state.history.clone().slice_dim(1, 1..10),
                reading.unsqueeze_dim(1),
            ],
            1,
        );
        Ok(State {
            qpos,
            qvel,
            warm,
            history,
            previous: action.clone(),
            friction: state.friction.clone(),
            com: state.com.clone(),
            bias: state.bias.clone(),
            frames,
            steps: state.steps.iter().map(|step| step + 1).collect(),
            noise_keys,
        })
    }

    pub fn bodies(&self, state: &State) -> Result<Tensor<3>> {
        #[cfg(feature = "metal")]
        if !state.qpos.is_tracked() && !state.qvel.is_tracked() {
            let physical = nabla_engine::State {
                qpos: state.qpos.clone().inner(),
                qvel: state.qvel.clone().inner(),
                warm: state.warm.clone().inner(),
            };
            let domain = Domain {
                friction: state.friction.clone().inner(),
                com: state.com.clone().inner(),
            };
            if let Some(forest) = &self.forest {
                let k = forest.kinematics(&physical, &domain)?;
                return Ok(self.tracked_bodies(k.xpos, k.xquat, k.cvel, k.subtree_com));
            }
            if let Some(engine) = &self.engine {
                let k = engine.kinematics(&physical, &domain)?;
                return Ok(self.tracked_bodies(k.xpos, k.xquat, k.cvel, k.subtree_com));
            }
        }
        Ok(self.kin.bodies(&state.qpos, &state.qvel))
    }

    /// Select the tracked links and express their linear velocity at each body origin.
    pub fn tracked_bodies(
        &self,
        xpos: Tensor<3>,
        xquat: Tensor<3>,
        cvel: Tensor<3>,
        subtree_com: Tensor<3>,
    ) -> Tensor<3> {
        let root_com = subtree_com.slice_dim(1, 1..2);
        let ids = self.tracked_ids.clone();
        let pos = xpos.select(1, ids.clone());
        let q = xquat.select(1, ids.clone());
        let cvel = cvel.select(1, ids);
        let w = part(&cvel, 0, 3);
        let v = part(&cvel, 3, 3) - cross(&(pos.clone() - root_com), &w);
        cat(vec![pos, q, v, w])
    }

    /// Ten 68-channel reference frames padded with the clip's last frame.
    pub fn static_actor_goal(&self, frames: &[u32]) -> Result<Tensor<2>> {
        let mut ids = Vec::with_capacity(frames.len() * 10);
        for &frame in frames {
            let end = self.library.clip_end(frame)?;
            ids.extend((0..10).map(|offset| frame.saturating_add(offset).min(end)));
        }
        Ok(self
            .library
            .goal
            .clone()
            .select(0, self.ids(&ids))
            .reshape([frames.len(), 10 * self.model.goal_channels()]))
    }

    fn anchor(&self, state: &State) -> Result<Tensor<2>> {
        let reference = self
            .library
            .bodies
            .clone()
            .select(0, self.ids(&state.frames))
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim(1);
        #[cfg(feature = "metal")]
        if let Some(engine) = &self.engine
            && !state.qpos.is_tracked()
        {
            let offset = self.model.links[self.model.torso].offset.map(|v| v as f32);
            return Ok(engine.torso_anchor(
                &state.qpos.clone().inner(),
                &reference.inner(),
                offset,
            )?);
        }
        let (position, orientation) = self.kin.torso_pose(&state.qpos);
        let inv = conjugate(&orientation);
        Ok(cat(vec![
            rotate(&inv, &(part(&reference, 0, 3) - position)),
            columns(&multiply(&inv, &part(&reference, 3, 4))),
        ]))
    }

    fn critic(&self, state: &State, anchor: &Tensor<2>, goal: Tensor<2>) -> Result<Tensor<2>> {
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let prev_frames: Vec<_> = state.frames.iter().map(|f| f.saturating_sub(1)).collect();
        let applied = self.applied(&state.previous, &self.base(&prev_frames)?);
        let proprio = self.proprio(&state.qpos, &state.qvel, &state.bias, &applied);
        let linear = rotate(
            &conjugate(&yaw(&part(&state.qpos, 3, 4))),
            &part(&state.qvel, 0, 3),
        );
        Ok(cat(vec![
            proprio,
            goal,
            part(&state.qpos, 2, 1) - part(&reference, 2, 1),
            linear,
            anchor.clone(),
            (state.friction.clone().unsqueeze_dim(1) - 0.75) / 0.45,
            state.bias.clone() * 100.,
            state.com.clone() * 20.,
        ]))
    }

    pub fn critic_obs(&self, state: &State) -> Result<Tensor<2>> {
        let anchor = self.anchor(state)?;
        let goal = cat(vec![
            self.static_actor_goal(&state.frames)?,
            part(&anchor, 3, 6),
        ]);
        self.critic(state, &anchor, goal)
    }

    fn orientation_noise(&self, orientation: Tensor<2>, mode: Mode, key: Key) -> Result<Tensor<2>> {
        if mode == Mode::Eval {
            return Ok(orientation);
        }
        let keys = Keys::root(key, &self.device).split(orientation.dims()[0])?;
        Ok(orientation + (keys.uniform(6)? * 2. - 1.) * 0.05)
    }

    pub fn actor_orientation(&self, state: &State, mode: Mode, key: Key) -> Result<Tensor<2>> {
        self.orientation_noise(part(&self.anchor(state)?, 3, 6), mode, key)
    }

    pub fn eval_actor_inputs(&self, state: &State) -> Result<(Tensor<2>, Tensor<2>)> {
        let orientation = part(&self.anchor(state)?, 3, 6);
        let goal = cat(vec![self.static_actor_goal(&state.frames)?, orientation]);
        Ok((
            state
                .history
                .clone()
                .reshape([state.frames.len(), 10 * self.model.proprio_channels()]),
            goal,
        ))
    }

    pub fn observe(&self, state: &State, mode: Mode, key: Key) -> Result<Observation> {
        let anchor = self.anchor(state)?;
        let reference = self.static_actor_goal(&state.frames)?;
        let orientation = part(&anchor, 3, 6);
        let critic = self.critic(
            state,
            &anchor,
            cat(vec![reference.clone(), orientation.clone()]),
        )?;
        let orientation = self.orientation_noise(orientation, mode, key)?;
        Ok(Observation {
            history: state
                .history
                .clone()
                .reshape([state.frames.len(), 10 * self.model.proprio_channels()]),
            goal: cat(vec![reference, orientation]),
            critic,
        })
    }

    fn term_errors(&self, state: &State) -> (Tensor<1>, Tensor<1>) {
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let z = (part(&state.qpos, 2, 1) - part(&reference, 2, 1))
            .abs()
            .squeeze_dim(1);
        let tilt = (part(&gravity(&part(&state.qpos, 3, 4)), 2, 1)
            - part(&gravity(&part(&reference, 3, 4)), 2, 1))
        .abs()
        .squeeze_dim(1);
        (z, tilt)
    }

    fn finite(&self, state: &State) -> Tensor<1, Bool> {
        cat(vec![state.qpos.clone(), state.qvel.clone()])
            .is_finite()
            .all_dim(1)
            .squeeze_dim(1)
    }

    pub fn penalty(&self, state: &State) -> Result<Tensor<1>> {
        let (z, tilt) = self.term_errors(state);
        Ok(((relu(z - 0.08) / 0.17).square() + (relu(tilt - 0.10) / 0.70).square()) * -0.04)
    }

    pub fn ends(&self, state: &State) -> Result<(Tensor<1, Bool>, Tensor<1, Bool>)> {
        let (z, tilt) = self.term_errors(state);
        let terminated = z
            .greater_elem(0.25)
            .bool_or(tilt.greater_elem(0.8))
            .bool_or(self.finite(state).bool_not());
        let truncated = state
            .frames
            .iter()
            .map(|&f| Ok(f >= self.library.clip_end(f)?))
            .collect::<Result<Vec<_>>>()?;
        Ok((
            terminated,
            Tensor::from_data(
                TensorData::new(truncated, [state.frames.len()]),
                &self.device,
            ),
        ))
    }

    pub fn eval_errors(&self, state: &State) -> Result<(Tensor<2>, Vec<Option<Fall>>)> {
        let (height, tilt) = self.term_errors(state);
        let height = height
            .greater_elem(0.25)
            .try_into_data()?
            .try_into_vec_as::<bool>()?;
        let tilt = tilt
            .greater_elem(0.8)
            .try_into_data()?
            .try_into_vec_as::<bool>()?;
        let finite = self
            .finite(state)
            .try_into_data()?
            .try_into_vec_as::<bool>()?;
        let falls = height
            .into_iter()
            .zip(tilt)
            .zip(finite)
            .map(|((h, t), ok)| match (h, t, ok) {
                (true, true, _) => Some(Fall::Both),
                (true, false, _) => Some(Fall::Height),
                (false, true, _) => Some(Fall::Tilt),
                (false, false, false) => Some(Fall::Nonfinite),
                (false, false, true) => None,
            })
            .collect();
        let reference = self.library.qpos.clone().select(0, self.ids(&state.frames));
        let joints = self.model.joints();
        Ok((
            part(&state.qpos, 7, joints) - part(&reference, 7, joints),
            falls,
        ))
    }

    fn change(&self, state: &State, action: &Tensor<2>) -> Result<Tensor<2>> {
        let base = self.base(&state.frames)?;
        let now = part(
            &self.library.qpos.clone().select(0, self.ids(&state.frames)),
            7,
            self.model.joints(),
        );
        let fresh: Vec<_> = state.steps.iter().map(|&step| step == 0).collect();
        let fresh = Tensor::<2, Bool>::from_data(
            TensorData::new(fresh, [state.steps.len(), 1]),
            &self.device,
        );
        let same = state
            .history
            .clone()
            .equal(state.history.clone().slice_dim(1, 0..1))
            .reshape([state.steps.len(), 10 * self.model.proprio_channels()])
            .all_dim(1);
        let rest = state.previous.clone().equal_elem(0.).all_dim(1);
        let reset = fresh.bool_or(same.bool_and(rest));
        let first = action.clone() + (base.clone() - self.offset.clone()) / self.scale.clone();
        let running = action.clone() - state.previous.clone() + (base - now) / self.scale.clone();
        Ok(running.mask_where(reset.expand(action.dims()), first))
    }

    fn rotation_error(&self, q: &Tensor<3>, r: &Tensor<3>) -> Result<Tensor<3>> {
        #[cfg(feature = "metal")]
        if !q.is_tracked() && !r.is_tracked() {
            let [n, bodies, _] = q.dims();
            let q = q.clone().reshape([n * bodies, 4]).inner();
            let r = r.clone().reshape([n * bodies, 4]).inner();
            if let Some(forest) = &self.forest {
                return Ok(forest.rotation_error(&q, &r)?.reshape([n, bodies, 1]));
            }
            if let Some(engine) = &self.engine {
                return Ok(engine.rotation_error(&q, &r)?.reshape([n, bodies, 1]));
            }
        }
        Ok(angle_squared(q, r))
    }

    pub fn reward(&self, previous: &State, state: &State, action: &Tensor<2>) -> Result<Terms> {
        self.reward_from_bodies(previous, state, action, self.bodies(state)?)
    }

    /// Compute reward using the tracked links for the reached state.
    pub fn reward_from_bodies(
        &self,
        previous: &State,
        state: &State,
        action: &Tensor<2>,
        actual: Tensor<3>,
    ) -> Result<Terms> {
        let reference = self
            .library
            .bodies
            .clone()
            .select(0, self.ids(&state.frames));
        let (ap, aq) = (part(&actual, 0, 3), part(&actual, 3, 4));
        let (rp, rq) = (part(&reference, 0, 3), part(&reference, 3, 4));
        let torso = |x: &Tensor<3>| {
            x.clone()
                .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
        };
        let (pa, pr) = (torso(&ap), torso(&rp));
        let (qa, qr) = (torso(&aq), torso(&rq));
        let delta = yaw(&multiply(&qa, &conjugate(&qr)));
        let origin = cat(vec![part(&pa, 0, 2), part(&pr, 2, 1)]);
        let pos = rotate(&delta, &(rp - pr.clone())) + origin;
        let rot = multiply(&delta, &rq);
        let err =
            |a: Tensor<3>, b: Tensor<3>| (a - b).square().sum_dim(2).mean_dim(1).squeeze_dim(2);
        let term = |x: Tensor<2>, std: f64, w: f64| (x * (-1. / (std * std))).exp() * (0.02 * w);
        let q = part(&state.qpos, 7, self.model.joints());
        let limit = (relu(q.clone() - self.soft_hi.clone()) + relu(self.soft_lo.clone() - q))
            .sum_dim(1)
            * -0.04;
        let values = cat(vec![
            term(err(ap, pos), 0.3, 1.),
            term(
                self.rotation_error(&rot, &aq)?.mean_dim(1).squeeze_dim(2),
                0.4,
                1.,
            ),
            term(err(part(&actual, 7, 3), part(&reference, 7, 3)), 1., 1.),
            term(
                err(part(&actual, 10, 3), part(&reference, 10, 3)),
                314. / 100.,
                1.,
            ),
            term(err(pa, pr), 0.3, 0.5),
            term(self.rotation_error(&qa, &qr)?.squeeze_dim(2), 0.4, 0.5),
            self.change(previous, action)?.square().sum_dim(1) * -0.002,
            limit,
        ]);
        Ok(Terms { values })
    }
}
