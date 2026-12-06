use super::transition::{Action, Observation};
use crate::rollout::{domain, physics, tracking_step};
use burn::rl::{Environment, EnvironmentInit, StepResult};
use nabla_engine::Engine;
use nabla_mimic::{Mode, State, TrackingTask};
use nabla_random::Key;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct TrackingWorlds {
    pub engine: Arc<Engine>,
    pub task: Arc<TrackingTask>,
    pub seed: Key,
}

pub(super) struct TrackingEnv {
    worlds: TrackingWorlds,
    state: State,
    key: Key,
}

impl EnvironmentInit<TrackingEnv> for TrackingWorlds {
    fn init(&self) -> TrackingEnv {
        let state = self
            .task
            .reset(
                &[self.task.library().clips[0].start],
                Mode::Train,
                self.seed,
            )
            .expect("initialize tracking world");
        TrackingEnv {
            worlds: self.clone(),
            state,
            key: self.seed,
        }
    }
}

impl Environment for TrackingEnv {
    type State = Observation;
    type Action = Action;
    const MAX_STEPS: usize = 500;
    fn state(&self) -> Observation {
        let obs = self
            .worlds
            .task
            .observe(&self.state, Mode::Train, self.key)
            .expect("observe tracking world");
        Observation::current(obs.history, obs.goal, obs.critic)
    }
    fn step(&mut self, action: Action) -> StepResult<Observation> {
        let control = action.into_control();
        let task = &self.worlds.task;
        let ctrl = task
            .control(&self.state, &control)
            .expect("compute joint targets");
        let p = self
            .worlds
            .engine
            .forward(&physics(&self.state), &ctrl, &domain(&self.state))
            .expect("advance tracking physics");
        let step = tracking_step(task, &self.state, &control, &p).expect("finish tracking step");
        self.state = step.state;
        self.key = self.key.child(0);
        StepResult {
            next_state: self.state(),
            reward: f64::from(step.reward.into_scalar::<f32>()),
            done: step.terminal.into_scalar::<bool>(),
            truncated: step.truncated.into_scalar::<bool>(),
        }
    }
    fn reset(&mut self) {
        self.key = self.key.child(1);
        self.state = self
            .worlds
            .task
            .reset(
                &[self.worlds.task.library().clips[0].start],
                Mode::Train,
                self.key,
            )
            .expect("reset tracking world");
    }
}
