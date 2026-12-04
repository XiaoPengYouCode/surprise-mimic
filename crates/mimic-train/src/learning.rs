use crate::{
    corpus::Corpus,
    replay::{Index, Replay, feature},
    task::{Tracking, termination},
};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use mimic_gencoord::{GenCoord, Kinematics, State};
use mimic_learn::{
    Actor, ActorCritic, Critic, Dynamics, ImaginedEnvironment, Observation, Optimizer,
    autoreleasepool,
};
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
        self.sequence(time..time + 1, width, field)
    }
    fn sequence(
        &self,
        times: std::ops::Range<usize>,
        width: usize,
        field: impl Fn(&crate::replay::Row) -> &[f32],
    ) -> Result<Tensor> {
        let frames = self.indices.len() * times.len();
        let mut buf = Vec::with_capacity(frames * width);
        for time in times {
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
        }
        Ok(Tensor::from_vec(buf, (frames, width), self.device)?)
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
        let count = self.indices.len() * 10;
        let mut indices = Vec::with_capacity(count);
        let mut shared = Vec::with_capacity(count);
        for (b, &idx) in self.indices.iter().enumerate() {
            let times = self.replay.history(idx);
            let past = &times[..times.len() - 1];
            let first = past.iter().rposition(|t| *t == past[0]).unwrap_or(0);
            for (i, time) in times.into_iter().enumerate() {
                indices.push(Index { time, env: idx.env });
                shared.push(u32::try_from(b * 10 + i.max(first))?);
            }
        }
        let frames = Batch {
            indices: &indices,
            ..*self
        };
        let state = task.coord.represent(&frames.tensor(0, 71, |r| &r.full)?)?;
        let previous = frames.tensor(0, 29, |r| &r.previous)?;
        let clean = task.sensor(&state, &frames.ctx()?, &previous)?;
        let noisy = task.with_noise(&clean)?;
        Ok(noisy
            .index_select(&Tensor::from_vec(shared, count, self.device)?, 0)?
            .reshape((self.indices.len(), 10, 93))?)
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
    #[cfg(all(target_os = "macos", feature = "metal-graph"))]
    segments: std::collections::BTreeMap<usize, mimic_metal::Segment>,
    #[cfg(all(target_os = "macos", feature = "metal-graph"))]
    worlds: std::collections::BTreeMap<usize, mimic_metal::World>,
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
            #[cfg(all(target_os = "macos", feature = "metal-graph"))]
            segments: Default::default(),
            #[cfg(all(target_os = "macos", feature = "metal-graph"))]
            worlds: Default::default(),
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
    fn accumulate_world(
        &mut self,
        batch: &Batch<'_>,
        coord: &GenCoord,
        weight: f64,
    ) -> Result<Tensor> {
        #[cfg(all(target_os = "macos", feature = "metal-graph"))]
        if batch.device.is_metal() {
            let weights = metal_world::weights(&self.world);
            let size = batch.indices.len();
            let graph = match self.worlds.entry(size) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => entry.insert(
                    mimic_metal::World::new(batch.device, coord, &weights, size, PREDICTIONS)?,
                ),
            };
            let (loss, gradients) = metal_world::loss_gradient(graph, &weights, batch, coord)?;
            self.world_opt.accumulate_named(&gradients, weight)?;
            return Ok(loss);
        }
        let loss = batch.world_loss(coord, &self.world)?;
        self.world_opt.accumulate(&loss, weight)?;
        Ok(loss.detach())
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
                world_loss = autoreleasepool(|| -> Result<Tensor> {
                    let b = Batch {
                        replay: update.pool,
                        indices: chunk,
                        contexts: update.ctx,
                        device: update.d,
                    };
                    let weight = chunk.len() as f64 / WB as f64;
                    let loss = self.accumulate_world(&b, &update.system.coord, weight)?;
                    Ok((&world_loss + loss.affine(weight / 10., 0.)?)?)
                })?;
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
        let batch = |range: std::ops::Range<usize>| Batch {
            replay: update.pool,
            indices: &seeds[range],
            contexts: update.ctx,
            device: update.d,
        };
        let mut learner = ActorCritic {
            actor: &self.actor,
            critic: &self.critic,
            actor_opt: &mut self.actor_opt,
            critic_opt: &mut self.critic_opt,
        };
        let report = |stage, submitted, total| {
            update.progress.set(
                update.iteration,
                match stage {
                    mimic_learn::UpdateStage::Actor => "actor",
                    mimic_learn::UpdateStage::Critic => "critic",
                },
                submitted,
                total,
            )
        };
        #[cfg(all(target_os = "macos", feature = "metal-graph"))]
        if update.d.is_metal() {
            let weights = metal_rollout::weights(&self.actor, &self.world);
            learner.update_external_chunks(
                ranges,
                |range, critic, vmax| {
                    let batch = batch(range);
                    let init = Imagination::new(&batch, update.system, update.corpus, &frozen)?;
                    let segment = match self.segments.entry(batch.indices.len()) {
                        std::collections::btree_map::Entry::Occupied(s) => s.into_mut(),
                        std::collections::btree_map::Entry::Vacant(s) => {
                            s.insert(mimic_metal::Segment::new(
                                update.d,
                                &update.system.coord,
                                batch.indices.len(),
                                &weights,
                            )?)
                        }
                    };
                    metal_rollout::rollout(segment, &weights, init, critic, vmax)
                },
                0.1,
                rng,
                report,
            )?;
            return Ok(world_loss.to_scalar()?);
        }
        learner.update_chunks(
            ranges,
            |range| Imagination::new(&batch(range), update.system, update.corpus, &frozen),
            0.1,
            rng,
            report,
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

struct Trajectory {
    states: Vec<State>,
    actions: Vec<Tensor>,
    references: Vec<usize>,
    first_previous: Tensor,
}

impl Trajectory {
    fn scores(self, system: &System, corpus: &Corpus) -> Result<(Tensor, Tensor)> {
        let aux = Tensor::stack(&self.states.iter().map(|s| &s.aux).collect::<Vec<_>>(), 0)?;
        let rep = Tensor::stack(&self.states.iter().map(|s| &s.rep).collect::<Vec<_>>(), 0)?;
        let actions = Tensor::stack(&self.actions, 0)?;
        trajectory_scores(
            system,
            corpus,
            &aux,
            &rep,
            &actions,
            &self.first_previous,
            &self.references,
        )
    }
}

fn trajectory_scores(
    system: &System,
    corpus: &Corpus,
    aux: &Tensor,
    rep: &Tensor,
    actions: &Tensor,
    first_previous: &Tensor,
    references: &[usize],
) -> Result<(Tensor, Tensor)> {
    let (steps, batch, _) = actions.dims3()?;
    let state = State {
        aux: aux.flatten_to(1)?,
        rep: rep.flatten_to(1)?,
    };
    let previous = Tensor::cat(
        &[
            first_previous.unsqueeze(0)?,
            actions.narrow(0, 0, steps - 1)?,
        ],
        0,
    )?;
    let target = system.coord.represent(&corpus.reference(references)?)?;
    let actual = system.fk.world_frame_bodies(&state)?;
    let reference = system.fk.world_frame_bodies(&target)?;
    let reward = system.objective.reward(
        &state,
        &actual,
        &reference,
        &actions.flatten_to(1)?,
        &previous.flatten_to(1)?,
    )?;
    let done = candle_nn::ops::sigmoid(&termination(&state, &target.aux)?.affine(20., -20.)?)?;
    Ok((
        reward.reshape((steps, batch, 1))?,
        done.reshape((steps, batch, 1))?,
    ))
}

struct Imagination<'a> {
    system: &'a System,
    corpus: &'a Corpus,
    dynamics: &'a Dynamics,
    state: State,
    history: Tensor,
    context: Tensor,
    trajectory: Trajectory,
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
            trajectory: Trajectory {
                states: Vec::new(),
                actions: Vec::new(),
                references: Vec::new(),
                first_previous: batch.tensor(0, 29, |r| &r.previous)?,
            },
            frames,
        })
    }
}

impl ImaginedEnvironment for Imagination<'_> {
    fn observation(&self) -> Result<Observation> {
        self.system.observation(
            self.corpus,
            &self.frames,
            &self.state,
            &self.context,
            &self.history,
        )
    }
    fn advance(&mut self, action: &Tensor) -> Result<Observation> {
        let prediction = self
            .dynamics
            .predict(&self.state.rep, action, &self.context)?;
        self.state = self
            .system
            .coord
            .apply_prediction(&self.state, &prediction)?;
        self.trajectory.states.push(self.state.clone());
        self.trajectory.actions.push(action.clone());
        self.trajectory.references.extend_from_slice(&self.frames);
        for i in &mut self.frames {
            *i = self.corpus.advance(*i);
        }
        let clean = self.system.sensor(&self.state, &self.context, action)?;
        self.history = append(&self.history, &self.system.with_noise(&clean)?)?;
        self.observation()
    }

    fn scores(self) -> Result<(Tensor, Tensor)> {
        self.trajectory.scores(self.system, self.corpus)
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

    #[test]
    fn replay_reconstructs_collected_sensors_and_shares_reset_noise() -> Result<()> {
        let d = &Device::Cpu;
        let zeros = Tensor::zeros((1, 29), DType::F32, d)?;
        let xml = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root.xml");
        let mut task = System {
            coord: GenCoord::new(29, 0.02, 4)?,
            fk: Kinematics::from_mjcf(&xml, &[], &["root"], d)?,
            objective: Tracking::new(zeros.clone(), zeros.clone()),
            offset: zeros.affine(1., 0.5)?,
            noise: Tensor::zeros((1, 93), DType::F32, d)?,
        };
        let contexts = vec![vec![0.25; 33], vec![-0.75; 33]];
        let ctx = rows(&contexts, d)?;
        let mut replay = Replay::new(2, 4);
        let mut collected = Vec::new();
        for t in 0..4 {
            let mut full = vec![0.; 2 * 71];
            let mut previous = vec![0.; 2 * 29];
            for env in 0..2 {
                let tag = (2 * t + env) as f32;
                let f = &mut full[env * 71..(env + 1) * 71];
                (f[4], f[3]) = (tag * 0.2).sin_cos();
                for (j, v) in f[7..].iter_mut().enumerate() {
                    *v = tag + j as f32 * 0.125;
                }
                previous[env * 29..(env + 1) * 29].fill(-tag);
            }
            let state = task
                .coord
                .represent(&Tensor::from_slice(&full, (2, 71), d)?)?;
            collected.push(
                task.sensor(&state, &ctx, &Tensor::from_slice(&previous, (2, 29), d)?)?
                    .to_vec2::<f32>()?,
            );
            replay.push(Row {
                full,
                previous,
                action: vec![],
                frame: vec![t; 2],
                ending: vec![
                    End::Continue,
                    if t == 1 { End::Clip } else { End::Continue },
                ],
            });
        }
        let indices = [
            Index { time: 3, env: 1 },
            Index { time: 3, env: 0 },
            Index { time: 2, env: 1 },
        ];
        let batch = Batch {
            replay: &replay,
            indices: &indices,
            contexts: &contexts,
            device: d,
        };
        let histories = batch.history(&task)?.to_vec3::<f32>()?;
        for (row, (idx, times)) in indices
            .iter()
            .zip([
                [2, 2, 2, 2, 2, 2, 2, 2, 2, 3],
                [0, 0, 0, 0, 0, 0, 0, 1, 2, 3],
                [2; 10],
            ])
            .enumerate()
        {
            for (t, time) in times.into_iter().enumerate() {
                assert_eq!(histories[row][t], collected[time][idx.env]);
            }
        }
        task.noise = task.noise.ones_like()?;
        let noisy = batch.history(&task)?.to_vec3::<f32>()?;
        assert!(noisy[0][..9].iter().all(|v| v == &noisy[0][8]));
        assert!(noisy[1][..7].iter().all(|v| v == &noisy[1][6]));
        assert_ne!(noisy[0][8], histories[0][8]);
        assert_ne!(noisy[0][8][..3], noisy[0][9][..3]);
        assert!(noisy[2][..9].iter().all(|v| v == &noisy[2][8]));
        assert_ne!(noisy[2][8], noisy[2][9]);
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "metal-graph"))]
    pub(super) fn compare_adam(
        network: &str,
        eager_loss: &Tensor,
        actual: &mimic_metal::Weights,
        mut eager_opt: Optimizer,
        mut native_opt: Optimizer,
    ) -> Result<f64> {
        eager_opt.set_lr(0.)?;
        native_opt.set_lr(0.)?;
        eager_opt.accumulate(eager_loss, 1.)?;
        native_opt.accumulate_named(actual, 1.)?;
        let eager_norm = eager_opt.apply_accumulated()?.to_scalar::<f32>()?;
        let native_norm = native_opt.apply_accumulated()?.to_scalar::<f32>()?;
        ensure!(eager_norm.is_finite() && eager_norm > 0.);
        ensure!(
            (native_norm / eager_norm - 1.).abs() < 2e-4,
            "gradient norm mismatch"
        );
        let moments = |opt: &mimic_learn::Optimizer, name: &str| -> Result<_> {
            let path = std::env::temp_dir().join(format!(
                "surprise-mimic-{network}-{name}-{}.safetensors",
                std::process::id()
            ));
            opt.save(&path)?;
            let tensors = candle_core::safetensors::load(&path, &candle_core::Device::Cpu)?;
            std::fs::remove_file(path)?;
            Ok(tensors)
        };
        let expected = moments(&eager_opt, "eager")?;
        let observed = moments(&native_opt, "compiled")?;
        let mut error = 0.;
        let mut norm = 0.;
        for name in actual.keys() {
            let key = format!("{name}.m");
            let a = &expected[&key];
            let b = &observed[&key];
            error += f64::from((a - b)?.sqr()?.sum_all()?.to_scalar::<f32>()?);
            norm += f64::from(a.sqr()?.sum_all()?.to_scalar::<f32>()?);
        }
        let relative = (error / norm).sqrt();
        ensure!(relative < 2e-4, "relative first-moment error {relative}");
        Ok(relative)
    }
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
    #[ignore = "requires downloaded G1 MJCF and LAFAN1 assets"]
    fn time_batched_scores_match_stepwise_values_and_gradients() -> Result<()> {
        use candle_core::Var;
        use mimic_nexus::motion::NAMES;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model =
            root.join("upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml");
        let d = &Device::Cpu;
        let corpus = Corpus::from_files(vec![root.join("data/walk1_subject1.csv")], d)?;
        let bounds = Tensor::ones((1, 29), DType::F32, d)?;
        let system = System {
            coord: GenCoord::new(29, 0.02, 4)?,
            fk: Kinematics::from_mjcf(&model, &NAMES, &BODIES, d)?,
            objective: Tracking::new(bounds.neg()?, bounds),
            offset: Tensor::zeros((1, 29), DType::F32, d)?,
            noise: Tensor::zeros((1, 93), DType::F32, d)?,
        };
        let batch = 2;
        let steps = 32;
        let frames: Vec<_> = (0..steps).flat_map(|t| [68 + 7 * t, 321 - 3 * t]).collect();
        let predicted = Var::from_tensor(&corpus.reference(&frames)?)?;
        let actions = Var::from_tensor(
            &Tensor::arange(0f32, (steps * batch * 29) as f32, d)?
                .cos()?
                .reshape((steps, batch, 29))?,
        )?;
        let previous = Var::zeros((batch, 29), DType::F32, d)?;
        let mut trajectory = Trajectory {
            states: Vec::new(),
            actions: Vec::new(),
            references: Vec::new(),
            first_previous: previous.as_tensor().clone(),
        };
        let mut prev = previous.as_tensor().clone();
        let mut rewards = Vec::new();
        let mut dones = Vec::new();
        let mut ids = [180, corpus.last(0) - 2];
        for t in 0..steps {
            let predicted = system
                .coord
                .represent(&predicted.narrow(0, t * batch, batch)?)?;
            let actual = system.fk.world_frame_bodies(&predicted)?;
            let target = system.coord.represent(&corpus.reference(&ids)?)?;
            let reference = system.fk.world_frame_bodies(&target)?;
            let action = actions.get(t)?;
            rewards.push(
                system
                    .objective
                    .reward(&predicted, &actual, &reference, &action, &prev)?,
            );
            dones.push(candle_nn::ops::sigmoid(
                &termination(&predicted, &target.aux)?.affine(20., -20.)?,
            )?);
            trajectory.states.push(predicted);
            trajectory.actions.push(action.clone());
            trajectory.references.extend(ids);
            ids = ids.map(|i| corpus.advance(i));
            prev = action;
        }
        let (reward, done) = trajectory.scores(&system, &corpus)?;
        let close = |a: &Tensor, b: &Tensor| -> Result<()> {
            let error = a.sub(b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            ensure!(error < 2e-5, "maximum absolute error {error}");
            Ok(())
        };
        let expected_reward = Tensor::stack(&rewards, 0)?;
        let expected_done = Tensor::stack(&dones, 0)?;
        close(&reward, &expected_reward)?;
        close(&done, &expected_done)?;
        let loss = |r: &Tensor, d: &Tensor| r.add(d)?.sum_all();
        let expected = loss(&expected_reward, &expected_done)?.backward()?;
        let actual = loss(&reward, &done)?.backward()?;
        for v in [&predicted, &actions, &previous] {
            let gradient = actual.get(v).unwrap();
            ensure!(gradient.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
            close(gradient, expected.get(v).unwrap())?;
        }
        Ok(())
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
                let env = Imagination::new(&batch, &task, &corpus, &frozen)?;
                let rollout = mimic_learn::imagine(&model.actor, &critic, env, 10.)?;
                let actor = check_gradient(&rollout.returns.mean_all()?.neg()?)?;
                eprintln!("G1 fixture parameter gradient norms: dynamics={world}, actor={actor}");
                Ok(())
            })
        })
    }
}

#[cfg(all(target_os = "macos", feature = "metal-graph"))]
#[path = "metal_rollout.rs"]
mod metal_rollout;

#[cfg(all(target_os = "macos", feature = "metal-graph"))]
#[path = "metal_world.rs"]
mod metal_world;
