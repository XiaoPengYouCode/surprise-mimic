use super::transition::{Action, Observation, window};
use crate::continuation::TrainingRun;
use burn::{
    backend::ExecutionError,
    rl::{LearnerTransitionBatch, Policy, PolicyLearner, PolicyState, RLTrainOutput},
    store::{RecordError, burn_pack::Reader},
    tensor::{Bytes, Device, Tensor},
    train::{
        ItemLazy,
        checkpoint::{Checkpoint, CheckpointerError},
    },
};
use nabla_po::{ActorPolicy, Update};
use nabla_random::Key;
use std::path::PathBuf;

pub(super) struct Record(nabla_po::Checkpoint);

impl Checkpoint for Record {
    fn save(self, path: PathBuf) -> Result<(), CheckpointerError> {
        self.0
            .into_writer()
            .write_to_file(path)
            .map_err(|e| CheckpointerError::Record(e.into()))
    }
    fn load(path: PathBuf) -> Result<Self, CheckpointerError> {
        nabla_po::Checkpoint::open(path)
            .map(Self)
            .map_err(|e| CheckpointerError::Unknown(e.to_string()))
    }
    fn checkpoint_from_bytes(bytes: Bytes) -> Result<Self, RecordError> {
        nabla_po::Checkpoint::from_reader(Reader::from_bytes(bytes)?)
            .map(Self)
            .map_err(|e| RecordError::Validation(e.to_string()))
    }
    fn checkpoint_into_bytes(self) -> Result<Bytes, RecordError> {
        Ok(self.0.into_writer().into_bytes()?)
    }
}

#[derive(Clone)]
pub(super) struct TrackingPolicy {
    actor: ActorPolicy,
    exploration: Key,
}

impl PolicyState for TrackingPolicy {
    type Record = Record;
    fn into_record(self) -> Record {
        Record(self.actor.checkpoint())
    }
    fn load_record(&self, record: Record) -> Self {
        Self {
            actor: self
                .actor
                .clone()
                .load_checkpoint(&record.0)
                .expect("apply tracking actor weights"),
            exploration: self.exploration,
        }
    }
}

impl Policy for TrackingPolicy {
    type Observation = Observation;
    type ActionDistribution = Action;
    type Action = Action;
    type ActionContext = ();
    type PolicyState = Self;

    fn forward(&mut self, obs: Observation) -> Action {
        let [history, goal, _] = obs.actor_inputs().expect("tracking actor observations");
        Action::control(
            self.actor
                .act(&history, &goal)
                .expect("tracking actor inputs"),
        )
    }
    fn action(&mut self, obs: Observation, deterministic: bool) -> (Action, Vec<()>) {
        let mut control = self.forward(obs).into_control();
        let shape = control.dims();
        if !deterministic {
            let noise = crate::rollout::noise(shape, &control.device(), self.exploration.child(1))
                .expect("tracking action noise");
            self.exploration = self.exploration.child(0);
            control = control + noise;
        }
        (Action::control(control), vec![(); shape[0]])
    }
    fn state(&self) -> Self {
        self.clone()
    }
    fn update(&mut self, policy: Self) {
        *self = policy
    }
    fn to_device(mut self, device: &Device) -> Self {
        self.actor = self.actor.to_device(device);
        self
    }
    fn load_record(self, record: Record) -> Self {
        PolicyState::load_record(&self, record)
    }
}

#[derive(Clone)]
pub(super) struct WindowUpdate(pub Result<Update, String>);

impl ItemLazy for WindowUpdate {
    fn sync(self) -> Result<Self, ExecutionError> {
        Ok(self)
    }
}

pub(super) struct Agent {
    pub run: TrainingRun,
    pub scale: Tensor<1>,
    pub chunk_rows: usize,
}

impl PolicyLearner for Agent {
    type TrainContext = WindowUpdate;
    type InnerPolicy = TrackingPolicy;
    type Record = Record;
    fn train(
        &mut self,
        input: LearnerTransitionBatch<TrackingPolicy>,
    ) -> RLTrainOutput<WindowUpdate, TrackingPolicy> {
        let dims = self.run.dimensions;
        let result = window(input, dims.horizon, dims.worlds).and_then(|batch| {
            Ok(self.run.learner.update_with_regression_rows(
                &batch,
                &self.scale,
                self.chunk_rows,
                dims.regression_rows,
            )?)
        });
        RLTrainOutput {
            policy: self.policy(),
            item: WindowUpdate(result.map_err(|e| e.to_string())),
        }
    }
    fn policy(&self) -> TrackingPolicy {
        TrackingPolicy {
            actor: self.run.learner.actor_policy(),
            exploration: self.run.learner.actor_step_key(),
        }
    }
    fn update_policy(&mut self, policy: TrackingPolicy) {
        self.run.learner.set_actor_policy(policy.actor)
    }
    fn record(&self) -> Record {
        Record(self.run.checkpoint())
    }
    fn load_record(mut self, record: Record) -> Self {
        let layout = self.run.learner.action_layout().clone();
        self.run = TrainingRun::from_checkpoint(&record.0, &self.device())
            .expect("apply training checkpoint");
        self.run
            .learner
            .set_action_layout(layout)
            .expect("restore action layout");
        self
    }
    fn device(&self) -> Device {
        self.scale.device()
    }
}
