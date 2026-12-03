use crate::{
    corpus::Corpus,
    replay::{Index, Replay, feature},
    task::{Tracking, termination},
};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use mimic_gencoord::{GenCoord, Kinematics, State};
use mimic_learn::{Actor, ActorCritic, Critic, Dynamics, Observation, Optimizer, Step};
use rand::Rng;

pub const BODIES: [&str; 14] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
];
pub const WB: usize = 2048;
pub const AB: usize = 4096;
const PREDICTIONS: usize = 8;

pub struct System {
    pub coord: GenCoord,
    pub fk: Kinematics,
    pub objective: Tracking,
    pub offset: Tensor,
    pub noise: Tensor,
}
impl System {
    pub fn sensor(&self, s: &State, ctx: &Tensor, previous: &Tensor) -> Result<Tensor> {
        let q = s.rep.narrow(1, 10, 29)?.broadcast_sub(&self.offset)?;
        let biased = (q + (ctx.narrow(1, 4, 29)? * 0.01)?)?;
        Ok(Tensor::cat(
            &[
                s.rep.narrow(1, 1, 3)?,
                s.rep.narrow(1, 7, 3)?,
                biased,
                s.rep.narrow(1, 39, 29)?,
                previous.clone(),
            ],
            1,
        )?)
    }
    pub fn with_noise(&self, s: &Tensor) -> Result<Tensor> {
        Ok((s + s.rand_like(-1., 1.)?.broadcast_mul(&self.noise)?)?)
    }
    fn observation(
        &self,
        c: &Corpus,
        ids: &[usize],
        s: &State,
        ctx: &Tensor,
        history: &Tensor,
    ) -> Result<Observation> {
        let g = c.goals(ids, &s.aux)?;
        Ok(Observation {
            sensor: history.clone(),
            goal: g.actor,
            critic: Tensor::cat(&[&s.rep, &g.world, ctx], 1)?,
        })
    }
}
pub fn rows<R: AsRef<[f32]>>(r: &[R], d: &Device) -> Result<Tensor> {
    let width = r[0].as_ref().len();
    Ok(Tensor::from_vec(
        r.iter().flat_map(|v| v.as_ref().iter().copied()).collect(),
        (r.len(), width),
        d,
    )?)
}
pub fn append(history: &Tensor, sensor: &Tensor) -> Result<Tensor> {
    Ok(Tensor::cat(
        &[history.narrow(1, 1, 9)?, sensor.unsqueeze(1)?],
        1,
    )?)
}

struct Batch<'a> {
    replay: &'a Replay,
    indices: &'a [Index],
    contexts: &'a [Vec<f32>],
    device: &'a Device,
}
impl Batch<'_> {
    fn tensor(
        &self,
        time: usize,
        width: usize,
        field: impl Fn(&crate::replay::Row) -> &[f32],
    ) -> Result<Tensor> {
        let mut buf = Vec::with_capacity(self.indices.len() * width);
        for &idx in self.indices {
            buf.extend_from_slice(feature(
                field(self.replay.row(Index {
                    time: idx.time + time,
                    env: idx.env,
                })),
                idx.env,
                width,
            ));
        }
        Ok(Tensor::from_vec(
            buf,
            (self.indices.len(), width),
            self.device,
        )?)
    }
    fn ctx(&self) -> Result<Tensor> {
        let r: Vec<_> = self
            .indices
            .iter()
            .map(|s| self.contexts[s.env].as_slice())
            .collect();
        rows(&r, self.device)
    }
    fn history(&self, task: &System) -> Result<Tensor> {
        let mut buf = Vec::with_capacity(self.indices.len() * 10 * 93);
        let mut shared = Vec::with_capacity(self.indices.len() * 10);
        for (b, &idx) in self.indices.iter().enumerate() {
            let times = self.replay.history(idx);
            let first = times.iter().rposition(|t| *t == times[0]).unwrap_or(0);
            for (i, time) in times.into_iter().enumerate() {
                buf.extend_from_slice(feature(
                    &self.replay.row(Index { time, env: idx.env }).sensor,
                    idx.env,
                    93,
                ));
                shared.push(u32::try_from(b * 10 + i.max(first))?);
            }
        }
        let b = self.indices.len();
        let noisy = task.with_noise(&Tensor::from_vec(buf, (b * 10, 93), self.device)?)?;
        Ok(noisy
            .index_select(&Tensor::from_vec(shared, b * 10, self.device)?, 0)?
            .reshape((b, 10, 93))?)
    }
    fn world_loss(&self, g: &GenCoord, wm: &Dynamics) -> Result<Tensor> {
        let ctx = self.ctx()?;
        let mut s = g.represent(&self.tensor(0, 71, |r| &r.full)?)?;
        let mut loss = Tensor::zeros((), DType::F32, self.device)?;
        for step in 0..PREDICTIONS {
            let a = self.tensor(step, 29, |r| &r.action)?;
            s = g.apply_prediction(&s, &wm.predict(&s.rep, &a, &ctx)?)?;
            let reference = g.represent(&self.tensor(step + 1, 71, |r| &r.full)?)?;
            loss = (loss + g.world_loss(&s, &reference)?)?;
        }
        Ok((loss / PREDICTIONS as f64)?)
    }
}

pub struct Learners {
    pub actor: Actor,
    pub world: Dynamics,
    pub critic: Critic,
    actor_opt: Optimizer,
    world_opt: Optimizer,
    critic_opt: Optimizer,
}
impl Learners {
    pub fn new(scale: &Tensor, offset: &Tensor, d: &Device) -> Result<Self> {
        let actor = Actor::new(93, d)?;
        let world = Dynamics::new(33, scale, offset)?;
        let critic = Critic::new(33, d)?;
        Ok(Self {
            actor_opt: actor.optimizer()?,
            world_opt: world.optimizer()?,
            critic_opt: critic.optimizer()?,
            actor,
            world,
            critic,
        })
    }
    pub fn save(&self, dir: &std::path::Path) -> Result<()> {
        self.actor.save(dir.join("actor.safetensors"))?;
        self.world.save(dir.join("dynamics.safetensors"))?;
        self.critic.save(dir.join("critic.safetensors"))?;
        self.actor_opt
            .save(dir.join("actor-optimizer.safetensors"))?;
        self.world_opt
            .save(dir.join("dynamics-optimizer.safetensors"))?;
        self.critic_opt
            .save(dir.join("critic-optimizer.safetensors"))?;
        Ok(())
    }
    pub fn restore(&mut self, dir: &std::path::Path) -> Result<()> {
        self.actor.load(dir.join("actor.safetensors"))?;
        self.world.load(dir.join("dynamics.safetensors"))?;
        self.critic.load(dir.join("critic.safetensors"))?;
        self.actor_opt
            .load(dir.join("actor-optimizer.safetensors"))?;
        self.world_opt
            .load(dir.join("dynamics-optimizer.safetensors"))?;
        self.critic_opt
            .load(dir.join("critic-optimizer.safetensors"))?;
        Ok(())
    }
    pub fn update(&mut self, update: &Update<'_>, rng: &mut impl Rng) -> Result<f32> {
        self.actor_opt.set_iteration(update.iteration);
        self.critic_opt.set_iteration(update.iteration);
        self.world_opt.set_iteration(update.iteration);
        let windows = update.pool.windows(PREDICTIONS + 1)?;
        let mut world_loss = Tensor::zeros((), DType::F32, update.d)?;
        let total = 10 * WB.div_ceil(update.world_chunk);
        let mut submitted = 0;
        update
            .progress
            .set(update.iteration, "world_model", submitted, total);
        for _ in 0..10 {
            let ids = windows.draw(WB, rng);
            for chunk in ids.chunks(update.world_chunk) {
                let b = Batch {
                    replay: update.pool,
                    indices: chunk,
                    contexts: update.ctx,
                    device: update.d,
                };
                let loss = b.world_loss(&update.system.coord, &self.world)?;
                let weight = chunk.len() as f64 / WB as f64;
                world_loss = (world_loss + loss.detach().affine(weight / 10., 0.)?)?;
                self.world_opt.accumulate(&loss, weight)?;
                submitted += 1;
                update
                    .progress
                    .set(update.iteration, "world_model", submitted, total);
            }
            self.world_opt.apply_accumulated()?;
        }
        let seeds = update.pool.starts(AB, rng);
        let frozen = self.world.frozen();
        let ranges = (0..AB)
            .step_by(update.actor_chunk)
            .map(|lo| lo..(lo + update.actor_chunk).min(AB));
        ActorCritic {
            actor: &self.actor,
            critic: &self.critic,
            actor_opt: &mut self.actor_opt,
            critic_opt: &mut self.critic_opt,
        }
        .update_chunks(
            ranges,
            |range| {
                let samples = &seeds[range];
                let b = Batch {
                    replay: update.pool,
                    indices: samples,
                    contexts: update.ctx,
                    device: update.d,
                };
                let mut env = Imagination::new(&b, update.system, update.corpus, &frozen)?;
                let first = env.observation()?;
                Ok((first, move |_: usize, action: &Tensor| env.step(action)))
            },
            0.1,
            rng,
            |stage, submitted, total| {
                update.progress.set(
                    update.iteration,
                    match stage {
                        mimic_learn::UpdateStage::Actor => "actor",
                        mimic_learn::UpdateStage::Critic => "critic",
                    },
                    submitted,
                    total,
                )
            },
        )?;
        Ok(world_loss.to_scalar()?)
    }
}
pub struct Update<'a> {
    pub progress: &'a crate::progress::Progress,
    pub system: &'a System,
    pub corpus: &'a Corpus,
    pub pool: &'a Replay,
    pub ctx: &'a [Vec<f32>],
    pub d: &'a Device,
    pub iteration: u64,
    pub world_chunk: usize,
    pub actor_chunk: usize,
}

struct Imagination<'a> {
    system: &'a System,
    corpus: &'a Corpus,
    dynamics: &'a Dynamics,
    state: State,
    history: Tensor,
    context: Tensor,
    previous: Tensor,
    frames: Vec<usize>,
}
impl<'a> Imagination<'a> {
    fn new(
        batch: &Batch<'_>,
        system: &'a System,
        corpus: &'a Corpus,
        dynamics: &'a Dynamics,
    ) -> Result<Self> {
        let state = system.coord.represent(&batch.tensor(0, 71, |r| &r.full)?)?;
        let frames = batch
            .indices
            .iter()
            .map(|&i| batch.replay.row(i).frame[i.env])
            .collect();
        Ok(Self {
            system,
            corpus,
            dynamics,
            state,
            history: batch.history(system)?,
            context: batch.ctx()?,
            previous: batch.tensor(0, 29, |r| &r.previous)?,
            frames,
        })
    }
    fn observation(&self) -> Result<Observation> {
        self.system.observation(
            self.corpus,
            &self.frames,
            &self.state,
            &self.context,
            &self.history,
        )
    }
    fn step(&mut self, action: &Tensor) -> Result<Step> {
        let prediction = self
            .dynamics
            .predict(&self.state.rep, action, &self.context)?;
        self.state = self
            .system
            .coord
            .apply_prediction(&self.state, &prediction)?;
        let target = self
            .system
            .coord
            .represent(&self.corpus.reference(&self.frames)?)?;
        let actual = self.system.fk.world_frame_bodies(&self.state)?;
        let reference = self.system.fk.world_frame_bodies(&target)?;
        let reward = self.system.objective.reward(
            &self.state,
            &actual,
            &reference,
            action,
            &self.previous,
        )?;
        let threshold = termination(&self.state, &target.aux)?;
        let done = candle_nn::ops::sigmoid(&threshold.affine(20., -20.)?)?;
        for i in &mut self.frames {
            *i = self.corpus.advance(*i);
        }
        let clean = self.system.sensor(&self.state, &self.context, action)?;
        self.history = append(&self.history, &self.system.with_noise(&clean)?)?;
        self.previous = action.clone();
        Ok(Step {
            observation: self.observation()?,
            reward,
            done,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Assets, Simulation,
        corpus::Corpus,
        flatten,
        replay::{End, Row},
        system,
    };
    use anyhow::{Result, ensure};
    use mimic_nexus::env::{Env, Randomization};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::path::Path;

    fn check_gradient(loss: &Tensor) -> Result<f32> {
        let grad = loss.backward()?;
        let mut norm = 0.;
        let mut count = 0;
        for id in grad.get_ids() {
            let part = grad
                .get_id(*id)
                .expect("ID from gradient store")
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?;
            ensure!(part.is_finite(), "non-finite parameter gradient");
            norm += part;
            count += 1;
        }
        ensure!(
            count > 4 && norm > 0. && norm.is_finite(),
            "missing dense-network gradients"
        );
        Ok(norm.sqrt())
    }

    #[test]
    #[ignore = "requires downloaded G1 MJCF and LAFAN1 assets; uses the selected GPU and does not update weights"]
    fn real_g1_world_and_policy_gradients() -> Result<()> {
        crate::on_training_thread(|| {
            pollster::block_on(async {
                let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
                let assets = Assets {
                    model: root.join(
                        "upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
                    ),
                    motions: root.join("data"),
                };
                let (backend, d) = crate::devices()?;
                if !matches!(d, Device::Cpu) {
                    d.set_seed(89)?;
                }
                let corpus =
                    Corpus::from_files(vec![assets.motions.join("walk1_subject1.csv")], &d)?;
                let env = Env::new(&assets.model, backend, 1, Randomization::Evaluation).await?;
                let task = system(&assets, &env, &d)?;
                let scale = Tensor::from_slice(&env.scale, (1, 29), &d)?;
                let mut rng = ChaCha8Rng::seed_from_u64(89);
                let mut sim =
                    Simulation::reset(env, &task, &corpus, vec![100], false, &mut rng, &d).await?;
                let model = Learners::new(&scale, &task.offset, &d)?;
                let mut replay = Replay::new(1, 16);
                let zero = Tensor::zeros((1, 29), DType::F32, &d)?;
                for i in 0..9 {
                    let outcome = sim.advance(&task, &corpus, &zero).await?;
                    ensure!(
                        outcome.ending == [End::Continue],
                        "reference episode ended during fixture: step={i}, frame={}, pose={:?}, ref={:?}",
                        sim.frame[0],
                        outcome.next.narrow(1, 0, 7)?.to_vec2::<f32>()?,
                        corpus
                            .reference(&sim.frame)?
                            .narrow(1, 0, 7)?
                            .to_vec2::<f32>()?
                    );
                    replay.push(Row {
                        full: flatten(&sim.full)?,
                        previous: flatten(&sim.previous)?,
                        action: flatten(&zero)?,
                        sensor: flatten(&sim.clean)?,
                        frame: sim.frame.clone(),
                        ending: outcome.ending.clone(),
                    });
                    sim.commit(&task, &corpus, &outcome, &zero, vec![], &mut rng)
                        .await?;
                }
                let indices = [Index { time: 0, env: 0 }];
                let batch = Batch {
                    replay: &replay,
                    indices: &indices,
                    contexts: sim.env.contexts(),
                    device: &d,
                };
                let world = check_gradient(&batch.world_loss(&task.coord, &model.world)?)?;
                let frozen = model.world.frozen();
                let critic = model.critic.frozen();
                let mut imagine = Imagination::new(&batch, &task, &corpus, &frozen)?;
                let mut obs = imagine.observation()?;
                let mut reach = Tensor::ones((1, 1), DType::F32, &d)?;
                let mut ret = reach.zeros_like()?;
                for _ in 0..32 {
                    let action = model.actor.forward(&obs.sensor, &obs.goal)?;
                    let next = imagine.step(&action)?;
                    ret = (ret + (&reach * &next.reward)?)?;
                    reach = (reach * ((1. - next.done)? * 0.99)?)?;
                    obs = next.observation;
                }
                let boot = critic.forward(&obs.critic)?.clamp(f32::MIN as f64, 10.)?;
                let actor = check_gradient(&(ret + (reach * boot)?)?.mean_all()?.neg()?)?;
                eprintln!("G1 fixture parameter gradient norms: dynamics={world}, actor={actor}");
                Ok(())
            })
        })
    }
}
