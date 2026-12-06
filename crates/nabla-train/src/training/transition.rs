//! Keep the time-major window on device as it passes through Burn's transition interface.
use crate::{Error, Result};
use burn::{
    rl::{Batchable, SliceAccess, ToAction, ToObservation, TransitionBatch},
    tensor::{Device, Int, Tensor},
};
use nabla_po::WindowBatch;

/// A group of GPU tensors sharing their batch axis. The layout identifies which
/// quantities were recorded before or after the simulator's reverse pass.
#[derive(Clone)]
pub(super) struct Rows<L> {
    layout: L,
    fields: Vec<Tensor<2>>,
}

impl<L: Copy + Eq> Rows<L> {
    fn new<const N: usize>(layout: L, fields: [Tensor<2>; N]) -> Self {
        Self {
            layout,
            fields: fields.into(),
        }
    }

    fn unpack<const N: usize>(self, layout: L) -> Result<[Tensor<2>; N]> {
        if self.layout != layout {
            return Err(Error::Invalid(
                "unexpected tracking transition layout".into(),
            ));
        }
        self.fields
            .try_into()
            .map_err(|_| Error::Invalid("invalid tracking transition fields".into()))
    }

    fn map(&self, mut f: impl FnMut(usize, &Tensor<2>) -> Tensor<2>) -> Self {
        Self {
            layout: self.layout,
            fields: self
                .fields
                .iter()
                .enumerate()
                .map(|(i, t)| f(i, t))
                .collect(),
        }
    }

    fn on_device(&self, device: &Device) -> Self {
        self.map(|_, t| t.clone().to_device(device))
    }
}

impl<L: Copy + Eq> Batchable for Rows<L> {
    fn batch(items: Vec<Self>) -> Self {
        let first = items
            .first()
            .expect("cannot batch zero observations or actions");
        assert!(
            items.iter().all(|item| item.layout == first.layout),
            "inconsistent tracking batch"
        );
        first.map(|i, _| Tensor::cat(items.iter().map(|item| item.fields[i].clone()).collect(), 0))
    }

    fn unbatch(self) -> Vec<Self> {
        (0..self.fields[0].dims()[0])
            .map(|row| self.map(|_, t| t.clone().narrow(0, row, 1)))
            .collect()
    }
}

impl<L: Copy + Eq> SliceAccess for Rows<L> {
    fn zeros_like(sample: &Self, capacity: usize, device: &Device) -> Self {
        sample.map(|_, t| Tensor::zeros([capacity, t.dims()[1]], (device, t.dtype())))
    }
    fn select(self, dim: usize, indices: Tensor<1, Int>) -> Self {
        self.map(|_, t| t.clone().select(dim, indices.clone()))
    }
    fn slice_assign_inplace(&mut self, index: usize, value: Self) {
        assert!(self.layout == value.layout, "inconsistent tracking storage");
        for (dst, src) in self.fields.iter_mut().zip(value.fields) {
            dst.slice_assign_inplace(index, src);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ObservationLayout {
    Current,
    Bootstrap,
}
pub(super) type Observation = Rows<ObservationLayout>;

impl Observation {
    pub(super) fn current(history: Tensor<2>, goal: Tensor<2>, critic: Tensor<2>) -> Self {
        Self::new(ObservationLayout::Current, [history, goal, critic])
    }
    pub(super) fn actor_inputs(self) -> Result<[Tensor<2>; 3]> {
        self.unpack(ObservationLayout::Current)
    }
}

impl ToObservation<Observation> for Observation {
    fn to_observation(&self, device: &Device) -> Self {
        self.on_device(device)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ActionLayout {
    Control,
    Differentiated,
}
pub(super) type Action = Rows<ActionLayout>;

impl Action {
    pub(super) fn control(control: Tensor<2>) -> Self {
        Self::new(ActionLayout::Control, [control])
    }
    pub(super) fn into_control(self) -> Tensor<2> {
        self.fields
            .into_iter()
            .next()
            .expect("tracking action contains the control tensor")
    }
}

impl ToAction<Action> for Action {
    fn to_action(&self, device: &Device) -> Self {
        self.on_device(device)
    }
}

pub(super) fn transitions(w: WindowBatch) -> TransitionBatch<Observation, Action> {
    let [h, n] = w.reward.dims();
    let rows = h * n;
    let flatten = |x: Tensor<3>| {
        let width = x.dims()[2];
        x.reshape([rows, width])
    };
    TransitionBatch {
        states: Observation::current(flatten(w.history), flatten(w.goal), flatten(w.critic_pre)),
        next_states: Observation::new(
            ObservationLayout::Bootstrap,
            [
                flatten(w.critic_post),
                w.terminal.float().reshape([rows, 1]),
                w.next_value.reshape([rows, 1]),
            ],
        ),
        actions: Action::new(
            ActionLayout::Differentiated,
            [flatten(w.action), flatten(w.raw_loss_action_grad)],
        ),
        rewards: w.reward.reshape([rows, 1]),
        dones: w.done.float().reshape([rows, 1]),
    }
}

pub(super) fn window(
    batch: TransitionBatch<Observation, Action>,
    h: usize,
    n: usize,
) -> Result<WindowBatch> {
    let [history, goal, critic_pre] = batch.states.actor_inputs()?;
    let [critic_post, terminal, next_value] =
        batch.next_states.unpack(ObservationLayout::Bootstrap)?;
    let [action, raw_loss_action_grad] = batch.actions.unpack(ActionLayout::Differentiated)?;
    if batch.rewards.dims() != [h * n, 1] || batch.dones.dims() != [h * n, 1] {
        return Err(Error::Invalid(
            "expected one complete rollout window".into(),
        ));
    }
    let restore = |x: Tensor<2>| {
        let width = x.dims()[1];
        x.reshape([h, n, width])
    };
    Ok(WindowBatch {
        history: restore(history),
        goal: restore(goal),
        critic_pre: restore(critic_pre),
        critic_post: restore(critic_post),
        action: restore(action),
        raw_loss_action_grad: restore(raw_loss_action_grad),
        terminal: terminal.reshape([h, n]).bool(),
        next_value: next_value.reshape([h, n]),
        reward: batch.rewards.reshape([h, n]),
        done: batch.dones.reshape([h, n]).bool(),
    })
}
