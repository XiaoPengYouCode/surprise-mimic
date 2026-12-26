use crate::random::Key;
use burn::tensor::{Bool, DType, Device, Tensor, TensorData};

use crate::network::{
    Actor, Critic, FRAMES, LATENT, TAIL, expand_policy_frame_grad, policy_frames,
};
use crate::optim::{Accumulator, LrScheduleCfg, Optimizer, ema};
use crate::window::{ActionLayout, action_targets_grouped, indices};
use crate::{Error, PolicyArch, PolicySpec, Result, RobotMetadata, td_lambda};

const REGRESSION_ROWS: u32 = 8192;
const ACTOR_STEPS: u32 = 8;
const CRITIC_EPOCHS: u32 = 5;
const CRITIC_MINIBATCHES: usize = 4;

/// A time-major rollout consumed by one learner update.
pub struct WindowBatch {
    pub history: Tensor<3>,
    pub goal: Tensor<3>,
    pub action: Tensor<3>,
    pub raw_loss_action_grad: Tensor<3>,
    pub critic_pre: Tensor<3>,
    pub critic_post: Tensor<3>,
    pub reward: Tensor<2>,
    pub terminal: Tensor<2, Bool>,
    pub done: Tensor<2, Bool>,
    pub next_value: Tensor<2>,
}

fn validate_window_dims(
    reward: &Tensor<2>,
    terminal: &Tensor<2, Bool>,
    done: &Tensor<2, Bool>,
    next_value: &Tensor<2>,
    tensors: &[(&'static str, &Tensor<3>, usize)],
) -> Result<(usize, usize, u32)> {
    let [h, n] = reward.dims();
    let rows = h
        .checked_mul(n)
        .and_then(|m| u32::try_from(m).ok())
        .filter(|m| *m > 0 && m.is_multiple_of(CRITIC_MINIBATCHES as u32))
        .ok_or_else(|| {
            Error::Invalid("window must contain four equal nonempty critic minibatches".into())
        })?;
    for &(context, tensor, width) in tensors {
        if tensor.dims() != [h, n, width] {
            return Err(Error::ShapeMismatch {
                context,
                expected: format!("[{h}, {n}, {width}]"),
                actual: format!("{:?}", tensor.dims()),
            });
        }
    }
    for (context, shape) in [
        ("window terminal", terminal.dims()),
        ("window done", done.dims()),
        ("window next_value", next_value.dims()),
    ] {
        if shape != [h, n] {
            return Err(Error::ShapeMismatch {
                context,
                expected: format!("[{h}, {n}]"),
                actual: format!("{shape:?}"),
            });
        }
    }
    Ok((h, n, rows))
}

impl WindowBatch {
    fn shape(&self, spec: PolicySpec) -> Result<(usize, usize, u32)> {
        if spec.arch() != PolicyArch::MimicDualStream {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream",
                actual: format!("{:?}", spec.arch()),
            });
        }
        let compact_hist = FRAMES * spec.hist_channels();
        let hist_w = self.history.dims()[2];
        let expected_hist = if hist_w == compact_hist {
            compact_hist
        } else {
            spec.history_dim
        };
        validate_window_dims(
            &self.reward,
            &self.terminal,
            &self.done,
            &self.next_value,
            &[
                ("window history", &self.history, expected_hist),
                ("window goal", &self.goal, spec.goal_dim),
                ("window action", &self.action, spec.joints),
                (
                    "window raw_loss_action_grad",
                    &self.raw_loss_action_grad,
                    spec.joints,
                ),
                ("window critic_pre", &self.critic_pre, spec.critic_dim),
                ("window critic_post", &self.critic_post, spec.critic_dim),
            ],
        )
    }
}

/// Compact per-step dual-stream outputs with knot frames already extracted (for `linear-frames`).
pub struct CompactActorStep {
    pub action: Tensor<2>,
    pub latent: Tensor<2>,
    pub history_frames: Tensor<2>,
    pub goal_compact: Tensor<2>,
    pub dynamic_goal: Tensor<2>,
    pub decoder_prods: Option<Vec<(Tensor<2>, Option<Tensor<2>>)>>,
}

/// Per-step recurrent actor outputs with optional cached visual encoder latent.
pub struct RecurrentActorStep {
    pub action: Tensor<2>,
    pub next_hidden: Tensor<2>,
    pub visual_latent: Option<Tensor<2>>,
}

/// A time-major rollout consumed by one feed-forward learner update (non-Mimic tasks).
pub struct FeedForwardBatch {
    pub obs: Tensor<3>,
    pub action: Tensor<3>,
    pub raw_loss_action_grad: Tensor<3>,
    pub critic_pre: Tensor<3>,
    pub critic_post: Tensor<3>,
    pub reward: Tensor<2>,
    pub terminal: Tensor<2, Bool>,
    pub done: Tensor<2, Bool>,
    pub next_value: Tensor<2>,
}

impl FeedForwardBatch {
    fn shape(&self, spec: PolicySpec) -> Result<(usize, usize, u32)> {
        if spec.arch() != PolicyArch::FeedForward {
            return Err(Error::UnsupportedArch {
                expected: "FeedForward",
                actual: format!("{:?}", spec.arch()),
            });
        }
        validate_window_dims(
            &self.reward,
            &self.terminal,
            &self.done,
            &self.next_value,
            &[
                ("window obs", &self.obs, spec.history_dim),
                ("window action", &self.action, spec.joints),
                (
                    "window raw_loss_action_grad",
                    &self.raw_loss_action_grad,
                    spec.joints,
                ),
                ("window critic_pre", &self.critic_pre, spec.critic_dim),
                ("window critic_post", &self.critic_post, spec.critic_dim),
            ],
        )
    }
}

/// A time-major rollout consumed by one recurrent GRU learner update.
pub struct RecurrentBatch {
    pub obs: Tensor<3>,
    pub initial_hidden: Tensor<2>,
    pub action: Tensor<3>,
    pub raw_loss_action_grad: Tensor<3>,
    pub critic_pre: Tensor<3>,
    pub critic_post: Tensor<3>,
    pub reward: Tensor<2>,
    pub terminal: Tensor<2, Bool>,
    pub done: Tensor<2, Bool>,
    pub next_value: Tensor<2>,
}

impl RecurrentBatch {
    fn shape(&self, spec: PolicySpec) -> Result<(usize, usize, u32)> {
        if spec.arch() != PolicyArch::Recurrent {
            return Err(Error::UnsupportedArch {
                expected: "Recurrent",
                actual: format!("{:?}", spec.arch()),
            });
        }
        let (h, n, rows) = validate_window_dims(
            &self.reward,
            &self.terminal,
            &self.done,
            &self.next_value,
            &[
                ("window obs", &self.obs, spec.history_dim),
                ("window action", &self.action, spec.joints),
                (
                    "window raw_loss_action_grad",
                    &self.raw_loss_action_grad,
                    spec.joints,
                ),
                ("window critic_pre", &self.critic_pre, spec.critic_dim),
                ("window critic_post", &self.critic_post, spec.critic_dim),
            ],
        )?;
        if self.initial_hidden.dims() != [n, spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "initial_hidden",
                expected: format!("[{n}, {}]", spec.recurrent_hidden),
                actual: format!("{:?}", self.initial_hidden.dims()),
            });
        }
        Ok((h, n, rows))
    }
}

/// The TD targets and mean losses for a complete window.
#[derive(Clone)]
pub struct Update {
    pub targets: Tensor<2>,
    pub actor_loss: f32,
    pub critic_loss: f32,
}

fn rollout_precision(device: &Device) -> DType {
    if device.supports_dtype(DType::BF16) {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Owns the live actor, its evaluation EMA, and the critic and optimizer states.
#[derive(Clone)]
pub struct Learner {
    pub(crate) spec: PolicySpec,
    pub(crate) action_layout: ActionLayout,
    pub(crate) lr_schedule: LrScheduleCfg,
    pub(crate) robot: Option<RobotMetadata>,
    pub(crate) actor: Actor,
    pub(crate) ema: Actor,
    pub(crate) critic: Critic,
    pub(crate) actor_opt: Optimizer,
    pub(crate) critic_opt: Optimizer,
    pub(crate) seed: u64,
    pub(crate) key: Key,
    pub(crate) iteration: u32,
    pub(crate) env_steps: u64,
    precision: DType,
}

impl Learner {
    /// Initializes the actor and critic for G1 using the reference Threefry initialization.
    pub fn new(seed: u64, device: &Device) -> Result<Self> {
        Self::with_spec(seed, PolicySpec::g1(), device)
    }

    /// Initializes the actor and critic for an arbitrary robot [`PolicySpec`].
    pub fn with_spec(seed: u64, spec: PolicySpec, device: &Device) -> Result<Self> {
        spec.validate()?;
        let action_layout = ActionLayout::uniform_position(spec.joints)?;
        let device = device.clone().without_autodiff();
        let precision = rollout_precision(&device);
        let root = Key::seed(seed);
        let actor = Actor::with_spec(spec, root.child(1), &device)?;
        let critic = Critic::with_spec(spec, root.child(2), &device)?;
        let ema = actor.clone();
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        Ok(Self {
            spec,
            action_layout,
            lr_schedule: LrScheduleCfg::from_scratch(),
            robot: None,
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision,
        })
    }

    pub fn with_robot_metadata(mut self, metadata: RobotMetadata) -> Self {
        self.robot = Some(metadata);
        self
    }

    pub fn set_robot_metadata(&mut self, metadata: RobotMetadata) {
        self.robot = Some(metadata);
    }

    /// Configures per-group action isolation (for example, separating position joints from velocity wheels).
    pub fn with_action_layout(mut self, layout: ActionLayout) -> Result<Self> {
        self.set_action_layout(layout)?;
        Ok(self)
    }

    /// Replaces the active [`ActionLayout`], verifying its joint count matches [`Self::spec`].
    pub fn set_action_layout(&mut self, layout: ActionLayout) -> Result<()> {
        if layout.joints() != self.spec.joints {
            return Err(Error::ShapeMismatch {
                context: "action layout joints",
                expected: self.spec.joints.to_string(),
                actual: layout.joints().to_string(),
            });
        }
        self.action_layout = layout;
        Ok(())
    }

    #[must_use]
    pub fn action_layout(&self) -> &ActionLayout {
        &self.action_layout
    }

    /// Configures the learning-rate and policy trust-region schedule.
    pub fn with_lr_schedule(mut self, schedule: LrScheduleCfg) -> Result<Self> {
        self.set_lr_schedule(schedule)?;
        Ok(self)
    }

    /// Replaces the active [`LrScheduleCfg`] after validating its bounds.
    pub fn set_lr_schedule(&mut self, schedule: LrScheduleCfg) -> Result<()> {
        schedule.validate()?;
        self.lr_schedule = schedule;
        Ok(())
    }

    #[must_use]
    pub fn lr_schedule(&self) -> &LrScheduleCfg {
        &self.lr_schedule
    }

    pub fn spec(&self) -> PolicySpec {
        self.spec
    }

    /// Width of the static 10-frame reference portion of the actor goal.
    #[must_use]
    pub const fn static_goal_dim(&self) -> usize {
        self.spec.static_goal_dim()
    }

    pub fn robot_metadata(&self) -> Option<&RobotMetadata> {
        self.robot.as_ref()
    }

    /// Key passed to the upstream actor step for the upcoming update.
    pub fn actor_step_key(&self) -> Key {
        self.key.child(1)
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the number of completed learner updates.
    pub fn iteration(&self) -> u32 {
        self.iteration
    }

    /// Returns total environment steps accumulated across updates.
    #[must_use]
    pub fn env_steps(&self) -> u64 {
        self.env_steps
    }

    fn check_obs_input_for(spec: PolicySpec, obs: &Tensor<2>) -> Result<()> {
        if spec.arch() != PolicyArch::FeedForward {
            return Err(Error::UnsupportedArch {
                expected: "FeedForward",
                actual: format!("{:?}", spec.arch()),
            });
        }
        if obs.dims()[1] != spec.history_dim {
            return Err(Error::ShapeMismatch {
                context: "actor obs",
                expected: format!("[B, {}]", spec.history_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        Ok(())
    }

    /// Forward pass for a single-stream [`PolicyArch::FeedForward`] actor (training / BPTT).
    pub fn act_obs(&self, obs: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_obs_input_for(self.spec, obs)?;
        Ok(self.actor.apply_obs(obs, self.precision))
    }

    /// Evaluation forward pass for a single-stream [`PolicyArch::FeedForward`] EMA actor.
    pub fn eval_act_obs(&self, obs: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_obs_input_for(self.spec, obs)?;
        Ok(self.ema.apply_obs(obs, DType::F32))
    }

    /// Returns whether EMA actor observation normalization is enabled on this learner.
    #[must_use]
    pub fn obs_normalization_enabled(&self) -> bool {
        self.spec.obs_norm
    }

    /// Allocates a zero-initialized GRU hidden state `[batch, recurrent_hidden]`.
    pub fn init_hidden(&self, batch: usize, device: &Device) -> Result<Tensor<2>> {
        if self.spec.arch() != PolicyArch::Recurrent {
            return Err(Error::UnsupportedArch {
                expected: "Recurrent",
                actual: format!("{:?}", self.spec.arch()),
            });
        }
        Ok(Tensor::zeros(
            [batch, self.spec.recurrent_hidden],
            (device, DType::F32),
        ))
    }

    fn check_recurrent_inputs_for(
        spec: PolicySpec,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
    ) -> Result<()> {
        if spec.arch() != PolicyArch::Recurrent {
            return Err(Error::UnsupportedArch {
                expected: "Recurrent",
                actual: format!("{:?}", spec.arch()),
            });
        }
        let [batch, obs_dim] = obs.dims();
        if obs_dim != spec.history_dim {
            return Err(Error::ShapeMismatch {
                context: "recurrent obs",
                expected: format!("[{batch}, {}]", spec.history_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        if hidden.dims() != [batch, spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "recurrent hidden",
                expected: format!("[{batch}, {}]", spec.recurrent_hidden),
                actual: format!("{:?}", hidden.dims()),
            });
        }
        Ok(())
    }

    /// Training / BPTT forward pass for a [`PolicyArch::Recurrent`] actor returning `(action, next_hidden)`.
    pub fn act_recurrent(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Self::check_recurrent_inputs_for(self.spec, obs, hidden)?;
        Ok(self.actor.apply_recurrent(obs, hidden, self.precision))
    }

    /// Training / BPTT forward pass for a [`PolicyArch::Recurrent`] actor returning action,
    /// next hidden state, and detached visual encoder latent (when depth CNN is enabled).
    pub fn act_recurrent_with_visual_cache(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
    ) -> Result<RecurrentActorStep> {
        Self::check_recurrent_inputs_for(self.spec, obs, hidden)?;
        let (action, next_hidden, visual_latent) =
            self.actor
                .apply_recurrent_with_visual(obs, hidden, self.precision);
        Ok(RecurrentActorStep {
            action,
            next_hidden,
            visual_latent: visual_latent.map(Tensor::without_autodiff),
        })
    }

    /// Evaluation FP32 forward pass for a [`PolicyArch::Recurrent`] EMA actor returning `(action, next_hidden)`.
    pub fn eval_act_recurrent(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Self::check_recurrent_inputs_for(self.spec, obs, hidden)?;
        Ok(self.ema.apply_recurrent(obs, hidden, DType::F32))
    }

    /// Performs one Muon/Adam actor + TD(λ) critic update for a [`PolicyArch::Recurrent`] learner.
    pub fn update_recurrent(
        &mut self,
        batch: &RecurrentBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let mut candidate = self.clone();
        let update =
            candidate.fit_recurrent_window(batch, action_scale, chunk_rows, regression_rows)?;
        *self = candidate;
        Ok(update)
    }

    fn check_actor_inputs_for(
        spec: PolicySpec,
        history: &Tensor<2>,
        goal: &Tensor<2>,
    ) -> Result<()> {
        if spec.arch() != PolicyArch::MimicDualStream {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream",
                actual: format!("{:?}", spec.arch()),
            });
        }
        let [rows, width] = history.dims();
        if width != spec.history_dim {
            return Err(Error::ShapeMismatch {
                context: "actor history",
                expected: format!("[{rows}, {}]", spec.history_dim),
                actual: format!("{:?}", history.dims()),
            });
        }
        if goal.dims() != [rows, spec.goal_dim] {
            return Err(Error::ShapeMismatch {
                context: "actor goal",
                expected: format!("[{rows}, {}]", spec.goal_dim),
                actual: format!("{:?}", goal.dims()),
            });
        }
        Ok(())
    }

    fn check_actor_inputs(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<()> {
        Self::check_actor_inputs_for(self.spec, history, goal)
    }

    /// Runs the live actor at rollout precision.
    pub fn act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        self.check_actor_inputs(history, goal)?;
        Ok(self.actor.apply(history, goal, self.precision))
    }

    /// Runs the live dual-stream actor and returns compact knot-extracted history/goal tensors,
    /// optionally saving decoder pre-activations (`prod`) for analytical VJP reuse in
    /// [`Self::actor_vjp_from_latent_compact_cached`].
    pub fn act_with_latent_compact_with_cache(
        &self,
        history: &Tensor<2>,
        goal: &Tensor<2>,
        save_decoder_prods: bool,
    ) -> Result<CompactActorStep> {
        self.check_actor_inputs(history, goal)?;
        let static_dim = self.spec.static_goal_dim();
        let history_frames = policy_frames(history, self.spec.hist_channels());
        let static_goal = goal.clone().slice_dim(1, 0..static_dim).without_autodiff();
        let dynamic_goal = goal.clone().slice_dim(1, static_dim..self.spec.goal_dim);
        let latent = self
            .actor
            .encode_frames(&static_goal, self.precision)
            .without_autodiff();
        let (action, decoder_prods) = if save_decoder_prods {
            let (action, prods) = self.actor.decode_frames_saving_prods(
                &latent,
                &history_frames,
                &dynamic_goal,
                self.precision,
            );
            (action, Some(prods))
        } else {
            let action =
                self.actor
                    .decode_frames(&latent, &history_frames, &dynamic_goal, self.precision);
            (action, None)
        };
        Ok(CompactActorStep {
            action,
            latent,
            history_frames,
            goal_compact: goal.clone(),
            dynamic_goal,
            decoder_prods,
        })
    }

    /// Pre-allocates the zero gap tensor used by [`Self::actor_vjp_from_latent_compact_cached`] to
    /// expand 4-knot history gradients back to the full 10-frame history width.
    #[must_use]
    pub fn history_gap_zeros(&self, batch: usize, device: &Device) -> Tensor<2> {
        Tensor::zeros([batch, 2 * self.spec.hist_channels()], (device, DType::F32))
    }

    /// Runs the EMA actor at rollout precision.
    pub fn ema_act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        self.check_actor_inputs(history, goal)?;
        Ok(self.ema.apply(history, goal, self.precision))
    }

    /// Runs the EMA actor with FP32 matrices for official evaluation.
    pub fn eval_act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        self.check_actor_inputs(history, goal)?;
        Ok(self.ema.apply(history, goal, DType::F32))
    }

    /// Estimates values for critic observations.
    pub fn value(&self, obs: &Tensor<2>) -> Result<Tensor<1>> {
        if obs.dims()[1] != self.spec.critic_dim {
            return Err(Error::ShapeMismatch {
                context: "critic obs",
                expected: format!("[B, {}]", self.spec.critic_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        Ok(self.critic.value(obs, self.precision))
    }

    /// Returns the critic value cotangent projected into the critic observation input.
    ///
    /// Uses double-where sanitization: non-finite inputs and cotangents are replaced with zero
    /// before differentiation (preventing `0 * NaN = NaN` through activation backwards), and any
    /// row with non-finite inputs, predictions, cotangents, or gradients is zeroed out.
    pub fn value_vjp(&self, obs: &Tensor<2>, cotangent: &Tensor<1>) -> Result<Tensor<2>> {
        let batch = obs.dims()[0];
        if obs.dims()[1] != self.spec.critic_dim {
            return Err(Error::ShapeMismatch {
                context: "critic obs",
                expected: format!("[{batch}, {}]", self.spec.critic_dim),
                actual: format!("{:?}", obs.dims()),
            });
        }
        if cotangent.dims() != [batch] {
            return Err(Error::ShapeMismatch {
                context: "value cotangent",
                expected: format!("[{batch}]"),
                actual: format!("{:?}", cotangent.dims()),
            });
        }
        let (obs_safe, bad_obs_row) = sanitize_2d(obs.clone().without_autodiff());
        let cot_raw = cotangent.clone().without_autodiff();
        let bad_cot = cot_raw.clone().is_finite().bool_not();
        let cot_safe = cot_raw.mask_fill(bad_cot.clone(), 0.0);

        let x = obs_safe.autodiff().require_grad();
        let v = self.critic.value(&x, self.precision);
        let bad_row = bad_obs_row
            .bool_or(v.clone().inner().is_finite().bool_not())
            .bool_or(bad_cot);
        let v = v.mask_fill(bad_row.clone().autodiff(), 0.0);
        let mut grads = (v * cot_safe.autodiff()).sum().backward();
        let grad = x
            .grad_remove(&mut grads)
            .unwrap_or_else(|| x.zeros_like().inner());
        Ok(sanitize_grad_2d(grad, &bad_row))
    }

    /// Encodes the static portion of an actor goal at rollout precision.
    pub fn encode(&self, static_goal: &Tensor<2>) -> Result<Tensor<2>> {
        if self.spec.arch() != PolicyArch::MimicDualStream {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream",
                actual: format!("{:?}", self.spec.arch()),
            });
        }
        let expected = self.spec.static_goal_dim();
        if static_goal.dims()[1] != expected {
            return Err(Error::ShapeMismatch {
                context: "static goal",
                expected: format!("[B, {expected}]"),
                actual: format!("{:?}", static_goal.dims()),
            });
        }
        Ok(self.actor.encode(static_goal, self.precision))
    }

    /// Decodes an action from cached goal latents and current actor observations.
    pub fn decode(
        &self,
        latent: &Tensor<2>,
        history: &Tensor<2>,
        tail: &Tensor<2>,
    ) -> Result<Tensor<2>> {
        if self.spec.arch() != PolicyArch::MimicDualStream {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream",
                actual: format!("{:?}", self.spec.arch()),
            });
        }
        let [rows, width] = history.dims();
        if width != self.spec.history_dim {
            return Err(Error::ShapeMismatch {
                context: "decoder history",
                expected: format!("[{rows}, {}]", self.spec.history_dim),
                actual: format!("{:?}", history.dims()),
            });
        }
        if latent.dims() != [rows, LATENT] {
            return Err(Error::ShapeMismatch {
                context: "decoder latent",
                expected: format!("[{rows}, {LATENT}]"),
                actual: format!("{:?}", latent.dims()),
            });
        }
        if tail.dims() != [rows, TAIL] {
            return Err(Error::ShapeMismatch {
                context: "decoder tail",
                expected: format!("[{rows}, {TAIL}]"),
                actual: format!("{:?}", tail.dims()),
            });
        }
        Ok(self.actor.decode(latent, history, tail, self.precision))
    }

    /// Returns the action cotangent projected into the observation input for a
    /// [`PolicyArch::FeedForward`] actor, zeroing rows with non-finite inputs, outputs, or
    /// cotangents via double-where sanitization.
    pub fn actor_vjp_obs(&self, obs: &Tensor<2>, cotangent: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_obs_input_for(self.spec, obs)?;
        if cotangent.dims() != [obs.dims()[0], self.spec.joints] {
            return Err(Error::ShapeMismatch {
                context: "actor cotangent",
                expected: format!("[{}, {}]", obs.dims()[0], self.spec.joints),
                actual: format!("{:?}", cotangent.dims()),
            });
        }
        let (obs_safe, bad_obs_row) = sanitize_2d(obs.clone().without_autodiff());
        let (cot_safe, bad_cot_row) = sanitize_2d(cotangent.clone().without_autodiff());
        let x = obs_safe.autodiff().require_grad();
        let out = self.act_obs(&x)?;
        let bad_out_row = out
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_row = bad_obs_row.bool_or(bad_cot_row).bool_or(bad_out_row);
        let bad_out_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(out.dims())
            .autodiff();
        let mut grads = (out.mask_fill(bad_out_mask, 0.0) * cot_safe.autodiff())
            .sum()
            .backward();
        let grad = x
            .grad_remove(&mut grads)
            .ok_or(Error::MissingGradient("actor obs"))?;
        Ok(sanitize_grad_2d(grad, &bad_row))
    }

    /// Returns action and next-hidden cotangents projected into `(obs, hidden)` for a
    /// [`PolicyArch::Recurrent`] actor, zeroing rows with non-finite inputs, outputs, or
    /// cotangents via double-where sanitization.
    pub fn actor_vjp_recurrent(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
        d_action: &Tensor<2>,
        d_next_hidden: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Self::check_recurrent_inputs_for(self.spec, obs, hidden)?;
        let batch = obs.dims()[0];
        if d_action.dims() != [batch, self.spec.joints] {
            return Err(Error::ShapeMismatch {
                context: "d_action",
                expected: format!("[{batch}, {}]", self.spec.joints),
                actual: format!("{:?}", d_action.dims()),
            });
        }
        if d_next_hidden.dims() != [batch, self.spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "d_next_hidden",
                expected: format!("[{batch}, {}]", self.spec.recurrent_hidden),
                actual: format!("{:?}", d_next_hidden.dims()),
            });
        }
        let (obs_safe, bad_obs) = sanitize_2d(obs.clone().without_autodiff());
        let (h_safe, bad_h) = sanitize_2d(hidden.clone().without_autodiff());
        let (da_safe, bad_da) = sanitize_2d(d_action.clone().without_autodiff());
        let (dh_safe, bad_dh) = sanitize_2d(d_next_hidden.clone().without_autodiff());
        let x = obs_safe.autodiff().require_grad();
        let h = h_safe.autodiff().require_grad();
        let (action, next_hidden) = self.act_recurrent(&x, &h)?;
        let bad_act = action
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_nh = next_hidden
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_row = bad_obs
            .bool_or(bad_h)
            .bool_or(bad_da)
            .bool_or(bad_dh)
            .bool_or(bad_act)
            .bool_or(bad_nh);
        let act_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(action.dims())
            .autodiff();
        let nh_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(next_hidden.dims())
            .autodiff();
        let loss = (action.mask_fill(act_mask, 0.0) * da_safe.autodiff()).sum()
            + (next_hidden.mask_fill(nh_mask, 0.0) * dh_safe.autodiff()).sum();
        let mut grads = loss.backward();
        let grad_x = x
            .grad_remove(&mut grads)
            .ok_or(Error::MissingGradient("actor obs"))?;
        let grad_h = h
            .grad_remove(&mut grads)
            .ok_or(Error::MissingGradient("actor hidden"))?;
        Ok((
            sanitize_grad_2d(grad_x, &bad_row),
            sanitize_grad_2d(grad_h, &bad_row),
        ))
    }

    /// Returns action and next-hidden cotangents projected into `(obs, hidden)` for a
    /// [`PolicyArch::Recurrent`] actor, reusing a cached detached `visual_latent` to skip CNN
    /// backprop during BPTT (zeroing the trailing depth gradient slice).
    pub fn actor_vjp_recurrent_from_visual(
        &self,
        obs: &Tensor<2>,
        visual_latent: Option<&Tensor<2>>,
        hidden: &Tensor<2>,
        d_action: &Tensor<2>,
        d_next_hidden: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let Some(z) = visual_latent.filter(|_| self.spec.has_depth_cnn()) else {
            return self.actor_vjp_recurrent(obs, hidden, d_action, d_next_hidden);
        };
        Self::check_recurrent_inputs_for(self.spec, obs, hidden)?;
        let batch = obs.dims()[0];
        if z.dims() != [batch, self.spec.depth_latent_dim] {
            return Err(Error::ShapeMismatch {
                context: "visual_latent",
                expected: format!("[{batch}, {}]", self.spec.depth_latent_dim),
                actual: format!("{:?}", z.dims()),
            });
        }
        if d_action.dims() != [batch, self.spec.joints] {
            return Err(Error::ShapeMismatch {
                context: "d_action",
                expected: format!("[{batch}, {}]", self.spec.joints),
                actual: format!("{:?}", d_action.dims()),
            });
        }
        if d_next_hidden.dims() != [batch, self.spec.recurrent_hidden] {
            return Err(Error::ShapeMismatch {
                context: "d_next_hidden",
                expected: format!("[{batch}, {}]", self.spec.recurrent_hidden),
                actual: format!("{:?}", d_next_hidden.dims()),
            });
        }
        let (obs_safe, bad_obs) = sanitize_2d(obs.clone().without_autodiff());
        let (z_safe, bad_z) = sanitize_2d(z.clone().without_autodiff());
        let (h_safe, bad_h) = sanitize_2d(hidden.clone().without_autodiff());
        let (da_safe, bad_da) = sanitize_2d(d_action.clone().without_autodiff());
        let (dh_safe, bad_dh) = sanitize_2d(d_next_hidden.clone().without_autodiff());
        let p = self.spec.proprio_dim();
        let proprio = obs_safe.slice_dim(1, 0..p).autodiff().require_grad();
        let h_ad = h_safe.autodiff().require_grad();
        let z_ad = z_safe.autodiff();
        let (action, next_hidden) =
            self.actor
                .apply_recurrent_from_visual(&proprio, Some(&z_ad), &h_ad, self.precision);
        let bad_act = action
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_nh = next_hidden
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_row = bad_obs
            .bool_or(bad_z)
            .bool_or(bad_h)
            .bool_or(bad_da)
            .bool_or(bad_dh)
            .bool_or(bad_act)
            .bool_or(bad_nh);
        let act_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(action.dims())
            .autodiff();
        let nh_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(next_hidden.dims())
            .autodiff();
        let loss = (action.mask_fill(act_mask, 0.0) * da_safe.autodiff()).sum()
            + (next_hidden.mask_fill(nh_mask, 0.0) * dh_safe.autodiff()).sum();
        let mut grads = loss.backward();
        let grad_proprio = sanitize_grad_2d(
            proprio
                .grad_remove(&mut grads)
                .ok_or(Error::MissingGradient("actor proprio"))?,
            &bad_row,
        );
        let grad_h = sanitize_grad_2d(
            h_ad.grad_remove(&mut grads)
                .ok_or(Error::MissingGradient("actor hidden"))?,
            &bad_row,
        );
        let device = grad_proprio.device();
        let depth_zeros = Tensor::zeros(
            [batch, self.spec.depth_dim()],
            (&device, grad_proprio.dtype()),
        );
        let grad_obs = Tensor::cat(vec![grad_proprio, depth_zeros], 1);
        Ok((grad_obs, grad_h))
    }

    /// Reference autodiff VJP used in unit tests to verify analytical/compact actor VJPs.
    #[cfg(test)]
    fn actor_vjp(
        &self,
        history: &Tensor<2>,
        goal: &Tensor<2>,
        cotangent: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        if cotangent.dims() != [history.dims()[0], self.spec.joints] {
            return Err(Error::ShapeMismatch {
                context: "actor cotangent",
                expected: format!("[{}, {}]", history.dims()[0], self.spec.joints),
                actual: format!("{:?}", cotangent.dims()),
            });
        }
        let h = history.clone().without_autodiff().autodiff().require_grad();
        let g = goal.clone().without_autodiff().autodiff().require_grad();
        let mut grads = (self.act(&h, &g)? * cotangent.clone().without_autodiff())
            .sum()
            .backward();
        let observation_grad = |grads: &mut _, leaf: &Tensor<2>, name: &'static str| {
            leaf.grad_remove(grads).ok_or(Error::MissingGradient(name))
        };
        Ok((
            observation_grad(&mut grads, &h, "actor history")?,
            observation_grad(&mut grads, &g, "actor goal")?,
        ))
    }

    /// Computes the dual-stream action cotangent projected into `(history, dynamic_goal)` from
    /// compact knot-extracted `history_frames`, reusing forward-cached `decoder_prods` for an
    /// autodiff-free analytical VJP on Metal when available and falling back to Burn autodiff
    /// otherwise.
    pub fn actor_vjp_from_latent_compact_cached(
        &self,
        history_frames: &Tensor<2>,
        latent: &Tensor<2>,
        dynamic_goal: &Tensor<2>,
        decoder_prods: Option<&[(Tensor<2>, Option<Tensor<2>>)]>,
        cotangent: &Tensor<2>,
        zeros_gap: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        if self.spec.arch() != PolicyArch::MimicDualStream {
            return Err(Error::UnsupportedArch {
                expected: "MimicDualStream",
                actual: format!("{:?}", self.spec.arch()),
            });
        }
        let batch = history_frames.dims()[0];
        let compact_hist = FRAMES * self.spec.hist_channels();
        if history_frames.dims() != [batch, compact_hist] {
            return Err(Error::ShapeMismatch {
                context: "compact actor history",
                expected: format!("[{batch}, {compact_hist}]"),
                actual: format!("{:?}", history_frames.dims()),
            });
        }
        if latent.dims() != [batch, LATENT] {
            return Err(Error::ShapeMismatch {
                context: "actor latent",
                expected: format!("[{batch}, {LATENT}]"),
                actual: format!("{:?}", latent.dims()),
            });
        }
        if dynamic_goal.dims() != [batch, TAIL] {
            return Err(Error::ShapeMismatch {
                context: "actor dynamic goal",
                expected: format!("[{batch}, {TAIL}]"),
                actual: format!("{:?}", dynamic_goal.dims()),
            });
        }
        if cotangent.dims() != [batch, self.spec.joints] {
            return Err(Error::ShapeMismatch {
                context: "actor cotangent",
                expected: format!("[{batch}, {}]", self.spec.joints),
                actual: format!("{:?}", cotangent.dims()),
            });
        }
        let (h_safe, bad_h) = sanitize_2d(history_frames.clone().without_autodiff());
        let (lat_safe, bad_lat) = sanitize_2d(latent.clone().without_autodiff());
        let (dg_safe, bad_dg) = sanitize_2d(dynamic_goal.clone().without_autodiff());
        let (cot_safe, bad_cot) = sanitize_2d(cotangent.clone().without_autodiff());
        let bad_in = bad_h.bool_or(bad_lat).bool_or(bad_dg).bool_or(bad_cot);

        if let Some(prods) = decoder_prods
            && let Some(d_in) =
                self.actor
                    .decode_input_vjp_from_prods(prods, &cot_safe, self.precision)
        {
            let d_in = sanitize_grad_2d(d_in, &bad_in);
            let d_h_compact = d_in.clone().slice_dim(1, LATENT..LATENT + compact_hist);
            let d_dg = d_in.slice_dim(1, LATENT + compact_hist..LATENT + compact_hist + TAIL);
            let d_h = expand_policy_frame_grad(&d_h_compact, self.spec.hist_channels(), zeros_gap);
            return Ok((d_h, d_dg));
        }
        let h = h_safe.autodiff().require_grad();
        let dg = dg_safe.autodiff().require_grad();
        let out = self.actor.decode_frames(&lat_safe, &h, &dg, self.precision);
        let bad_out = out
            .clone()
            .inner()
            .is_finite()
            .bool_not()
            .any_dim(1)
            .squeeze_dim::<1>(1);
        let bad_row = bad_in.bool_or(bad_out);
        let out_mask = bad_row
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(out.dims())
            .autodiff();
        let mut grads = (out.mask_fill(out_mask, 0.0) * cot_safe.autodiff())
            .sum()
            .backward();
        let d_h_compact = sanitize_grad_2d(
            h.grad_remove(&mut grads)
                .ok_or(Error::MissingGradient("actor history"))?,
            &bad_row,
        );
        let d_dg = sanitize_grad_2d(
            dg.grad_remove(&mut grads)
                .ok_or(Error::MissingGradient("actor dynamic goal"))?,
            &bad_row,
        );
        let d_h = expand_policy_frame_grad(&d_h_compact, self.spec.hist_channels(), zeros_gap);
        Ok((d_h, d_dg))
    }

    /// Fits the actor and critic with the reference per-update regression sample count.
    pub fn update(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
    ) -> Result<Update> {
        self.update_with_regression_rows(batch, action_scale, chunk_rows, REGRESSION_ROWS)
    }

    /// Performs one Muon/Adam actor + TD(λ) critic update for a [`PolicyArch::FeedForward`] learner.
    pub fn update_feedforward(
        &mut self,
        batch: &FeedForwardBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let mut candidate = self.clone();
        let update =
            candidate.fit_feedforward_window(batch, action_scale, chunk_rows, regression_rows)?;
        *self = candidate;
        Ok(update)
    }

    fn begin_window(&self, rows: u32, chunk_rows: usize) -> Result<u64> {
        if chunk_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk rows must be positive".into(),
            ));
        }
        if self.iteration >= u32::MAX / (CRITIC_EPOCHS * CRITIC_MINIBATCHES as u32) {
            return Err(Error::Invalid("learner step count exhausted".into()));
        }
        self.env_steps
            .checked_add(u64::from(rows))
            .ok_or_else(|| Error::Invalid("environment step count exhausted".into()))
    }

    fn regression_weight(&self, scale: &Tensor<1>, device: &Device) -> Tensor<1> {
        if self.action_layout.is_single_default_position() {
            scale.clone()
        } else {
            let factors = Tensor::from_data(
                TensorData::new(
                    self.action_layout.regression_scale_factors(),
                    [self.spec.joints],
                ),
                device,
            );
            scale.clone() * factors
        }
    }

    fn update_actor_ema(&mut self) {
        let decay =
            0.999f64.min((1. + f64::from(self.iteration)) / (10. + f64::from(self.iteration)));
        for (old, new) in self.ema.params_mut().zip(self.actor.params()) {
            old.value = ema(&old.value, &new.value, decay);
        }
    }

    fn update_obs_normalizer(&mut self, obs_f32: &Tensor<2>, chunk_rows: usize) {
        if self.spec.obs_norm
            && let (Some(actor_mean), Some(actor_var)) =
                (&mut self.actor.obs_mean, &mut self.actor.obs_var)
        {
            let proprio;
            let data = if self.spec.has_depth_cnn() {
                proprio = obs_f32.clone().slice_dim(1, 0..self.spec.proprio_dim());
                &proprio
            } else {
                obs_f32
            };
            let (mean, var) = compute_batch_mean_var(data, chunk_rows, actor_mean, actor_var);
            *actor_mean = ema(actor_mean, &mean, 0.99);
            *actor_var = ema(actor_var, &var, 0.99);
            self.ema.obs_mean = Some(actor_mean.clone());
            self.ema.obs_var = Some(actor_var.clone());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_critic_and_step(
        &mut self,
        critic_pre: &Tensor<3>,
        critic_post: &Tensor<3>,
        reward: &Tensor<2>,
        terminal: &Tensor<2, Bool>,
        done: &Tensor<2, Bool>,
        next_value: &Tensor<2>,
        rows: u32,
        m: usize,
        chunk_rows: usize,
        env_steps: u64,
        actor_loss: Tensor<1>,
        device: &Device,
    ) -> Result<Update> {
        let targets = td_lambda(
            &reward.clone().without_autodiff(),
            &terminal.clone().without_autodiff(),
            &done.clone().without_autodiff(),
            &next_value.clone().without_autodiff(),
        )?;
        let y_raw = targets.clone().reshape([m]);
        let y_bad = y_raw.clone().is_finite().bool_not();
        let y = y_raw.mask_fill(y_bad.clone(), 0.0);
        let (pre_safe, pre_bad) = sanitize_2d(
            critic_pre
                .clone()
                .without_autodiff()
                .reshape([m, self.spec.critic_dim]),
        );
        let valid_critic = pre_bad.bool_or(y_bad).bool_not().float();
        let pre_norm = self.critic.normalize(&pre_safe).cast(self.precision);
        let post = critic_post
            .clone()
            .without_autodiff()
            .reshape([m, self.spec.critic_dim]);
        let critic_key = self.key.child(2);
        let mini = m / CRITIC_MINIBATCHES;
        let mut losses = Vec::new();
        for epoch in 0..CRITIC_EPOCHS {
            let perm = critic_key.child(epoch).permutation(rows);
            for ids in perm.chunks_exact(mini) {
                let model = self.critic.trainable(self.precision);
                let ids_t = indices(ids, device);
                let mask = valid_critic.clone().select(0, ids_t.clone());
                let divisor = mask.clone().sum().clamp_min(1.0);
                let mut gradients = Accumulator::default();
                for (chunk, subset) in ids.chunks(chunk_rows).enumerate() {
                    let row = chunk * chunk_rows;
                    let ix = ids_t.clone().slice_dim(0, row..row + subset.len());
                    let pred = model
                        .value_normalized(&pre_norm.clone().select(0, ix.clone()), self.precision);
                    let err = (pred - y.clone().select(0, ix)).square();
                    let loss = (err * mask.clone().slice_dim(0, row..row + subset.len())).sum()
                        / divisor.clone();
                    gradients.add(&loss, model.net.params())?;
                    losses.push(loss.without_autodiff());
                }
                self.critic_opt.step(
                    self.critic.net.params_mut(),
                    gradients,
                    &self.lr_schedule,
                    self.precision,
                )?;
            }
        }
        let critic_loss =
            mean_loss_tensor(losses, f64::from(CRITIC_EPOCHS) * CRITIC_MINIBATCHES as f64);
        let (mean, var) =
            compute_batch_mean_var(&post, chunk_rows, &self.critic.mean, &self.critic.var);
        self.critic.mean = ema(&self.critic.mean, &mean, 0.99);
        self.critic.var = ema(&self.critic.var, &var, 0.99);
        let loss_pair = Tensor::cat(vec![actor_loss, critic_loss], 0)
            .try_into_data()?
            .try_into_vec::<f32>()
            .map_err(|err| Error::Invalid(format!("failed to read learner losses: {err:?}")))?;
        let [actor_loss, critic_loss] = loss_pair.as_slice() else {
            return Err(Error::Invalid(format!(
                "expected 2 scalar losses, got {}",
                loss_pair.len()
            )));
        };
        self.key = self.key.child(0);
        self.iteration += 1;
        self.env_steps = env_steps;
        Ok(Update {
            targets,
            actor_loss: *actor_loss,
            critic_loss: *critic_loss,
        })
    }

    fn fit_feedforward_window(
        &mut self,
        batch: &FeedForwardBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let spec = self.spec;
        let (history, worlds, rows) = batch.shape(spec)?;
        if regression_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk and regression rows must be positive".into(),
            ));
        }
        let env_steps = self.begin_window(rows, chunk_rows)?;
        let m = history * worlds;
        let t =
            u32::try_from(history).map_err(|_| Error::Invalid("too many rollout frames".into()))?;
        let w =
            u32::try_from(worlds).map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let device = batch.action.device().without_autodiff();
        let scale = action_scale.clone().without_autodiff();
        let (target, live) = action_targets_grouped(
            &batch
                .action
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &batch
                .raw_loss_action_grad
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &scale,
            self.iteration,
            &self.action_layout,
            &self.lr_schedule,
        )?;
        let reg_weight = self.regression_weight(&scale, &device);
        let obs_raw = batch
            .obs
            .clone()
            .without_autodiff()
            .reshape([m, spec.history_dim])
            .cast(DType::F32);
        let (obs_f32, bad_obs) = sanitize_2d(obs_raw.clone());
        let live = live.mask_fill(bad_obs, 0.0);
        let obs = if self.spec.obs_norm {
            obs_f32.clone()
        } else {
            obs_f32.clone().cast(self.precision)
        };
        let reg_key = self.key.child(1).child(2);
        let mut losses = Vec::new();
        for step in 0..ACTOR_STEPS {
            let model = self.actor.trainable(self.precision);
            let ids = reg_key
                .child(step)
                .regression_indices(regression_rows, t, w);
            let ids_t = indices(&ids, &device);
            let mask = live.clone().select(0, ids_t.clone());
            let divisor = mask.clone().sum().clamp_min(1.);
            let mut gradients = Accumulator::default();
            for (chunk, subset) in ids.chunks(chunk_rows).enumerate() {
                let row = chunk * chunk_rows;
                let ix = ids_t.clone().slice_dim(0, row..row + subset.len());
                let x = obs.clone().select(0, ix.clone());
                let y = target.clone().select(0, ix);
                let err = ((model.apply_obs(&x, self.precision) - y)
                    * reg_weight.clone().unsqueeze_dim(0))
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
                let loss = (err * mask.clone().slice_dim(0, row..row + subset.len())).sum()
                    / divisor.clone();
                gradients.add(&loss, model.params())?;
                losses.push(loss.without_autodiff());
            }
            self.actor_opt.step(
                self.actor.params_mut(),
                gradients,
                &self.lr_schedule,
                self.precision,
            )?;
        }
        let actor_loss = mean_loss_tensor(losses, f64::from(ACTOR_STEPS));
        self.update_actor_ema();
        self.update_obs_normalizer(&obs_raw, chunk_rows);
        self.finish_critic_and_step(
            &batch.critic_pre,
            &batch.critic_post,
            &batch.reward,
            &batch.terminal,
            &batch.done,
            &batch.next_value,
            rows,
            m,
            chunk_rows,
            env_steps,
            actor_loss,
            &device,
        )
    }

    fn fit_recurrent_window(
        &mut self,
        batch: &RecurrentBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let spec = self.spec;
        let (history, worlds, rows) = batch.shape(spec)?;
        if regression_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk and regression rows must be positive".into(),
            ));
        }
        let env_steps = self.begin_window(rows, chunk_rows)?;
        let m = history * worlds;
        let device = batch.action.device().without_autodiff();
        let scale = action_scale.clone().without_autodiff();
        let (target, live) = action_targets_grouped(
            &batch
                .action
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &batch
                .raw_loss_action_grad
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &scale,
            self.iteration,
            &self.action_layout,
            &self.lr_schedule,
        )?;
        let target = target.reshape([history, worlds, spec.joints]);
        let live = live.reshape([history, worlds]);
        let reg_weight = self.regression_weight(&scale, &device);
        let obs_flat_raw = batch
            .obs
            .clone()
            .without_autodiff()
            .reshape([m, spec.history_dim])
            .cast(DType::F32);
        let (obs_flat_safe, bad_obs) = sanitize_2d(obs_flat_raw.clone());
        let (initial_hidden, bad_init_h) = sanitize_2d(
            batch
                .initial_hidden
                .clone()
                .without_autodiff()
                .cast(DType::F32),
        );
        let obs = obs_flat_safe
            .clone()
            .reshape([history, worlds, spec.history_dim]);
        let bad_obs_hw = bad_obs.reshape([history, worlds]);
        let bad_init_hw = bad_init_h.unsqueeze_dim::<2>(0).expand([history, worlds]);
        let live = live.mask_fill(bad_obs_hw.bool_or(bad_init_hw), 0.0);
        let done = batch.done.clone().without_autodiff();
        let full_divisor = live.clone().sum().clamp_min(1.0);
        let mb_worlds = (regression_rows as usize / history.max(1)).clamp(1, worlds);
        let use_minibatch = mb_worlds < worlds;
        let batches_per_epoch = worlds.div_ceil(mb_worlds);
        let worlds_u32 =
            u32::try_from(worlds).map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let reg_key = self.key.child(1).child(2);
        let mut cached_epoch: Option<(usize, Vec<u32>)> = None;
        let mut world_chunk = chunk_rows.max(1);
        if spec.has_depth_cnn() {
            let max_worlds =
                (20_000_000usize / history.saturating_mul(spec.depth_dim()).max(1)).max(1);
            world_chunk = world_chunk.min(max_worlds);
        }
        let mut losses = Vec::new();
        for step in 0..ACTOR_STEPS {
            let (obs_step, target_step, live_step, done_step, init_h_step, step_worlds, divisor) =
                if use_minibatch {
                    let step_idx = step as usize;
                    let epoch = step_idx / batches_per_epoch;
                    let slot = step_idx % batches_per_epoch;
                    if cached_epoch.as_ref().is_none_or(|(e, _)| *e != epoch) {
                        let epoch_u32 = u32::try_from(epoch)
                            .map_err(|_| Error::Invalid("too many regression epochs".into()))?;
                        cached_epoch =
                            Some((epoch, reg_key.child(epoch_u32).permutation(worlds_u32)));
                    }
                    let perm = &cached_epoch.as_ref().unwrap().1;
                    let start = slot * mb_worlds;
                    let end = (start + mb_worlds).min(worlds);
                    let mb_ids = indices(&perm[start..end], &device);
                    let live_mb = live.clone().select(1, mb_ids.clone());
                    let mb_divisor = live_mb.clone().sum().clamp_min(1.0);
                    (
                        obs.clone().select(1, mb_ids.clone()),
                        target.clone().select(1, mb_ids.clone()),
                        live_mb,
                        done.clone().select(1, mb_ids.clone()),
                        initial_hidden.clone().select(0, mb_ids),
                        end - start,
                        mb_divisor,
                    )
                } else {
                    (
                        obs.clone(),
                        target.clone(),
                        live.clone(),
                        done.clone(),
                        initial_hidden.clone(),
                        worlds,
                        full_divisor.clone(),
                    )
                };
            let model = self.actor.trainable(self.precision);
            let mut gradients = Accumulator::default();
            for w0 in (0..step_worlds).step_by(world_chunk) {
                let w1 = (w0 + world_chunk).min(step_worlds);
                let cw = w1 - w0;
                let obs_chunk = obs_step.clone().slice_dim(1, w0..w1);
                let gru_in_chunk = model.encode_recurrent_sequence(&obs_chunk);
                let target_chunk = target_step.clone().slice_dim(1, w0..w1);
                let live_chunk = live_step.clone().slice_dim(1, w0..w1);
                let done_chunk = done_step.clone().slice_dim(1, w0..w1);
                let mut h = init_h_step.clone().slice_dim(0, w0..w1);
                let mut chunk_loss: Option<Tensor<1>> = None;
                for t in 0..history {
                    if t > 0 {
                        let done_prev = done_chunk
                            .clone()
                            .slice_dim(0, (t - 1)..t)
                            .transpose()
                            .expand([cw, spec.recurrent_hidden]);
                        h = h.mask_fill(done_prev, 0.0);
                    }
                    let gru_in_t = gru_in_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<2>(0);
                    let target_t = target_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<2>(0);
                    let live_t = live_chunk
                        .clone()
                        .slice_dim(0, t..t + 1)
                        .squeeze_dim::<1>(0);
                    let (pred, h_next) =
                        model.step_recurrent_encoded(&gru_in_t, &h, self.precision);
                    let err = ((pred - target_t) * reg_weight.clone().unsqueeze_dim(0))
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1);
                    let step_loss = (err * live_t).sum() / divisor.clone();
                    chunk_loss = Some(match chunk_loss {
                        Some(acc) => acc + step_loss,
                        None => step_loss,
                    });
                    h = h_next;
                }
                if let Some(loss) = chunk_loss {
                    gradients.add(&loss, model.params())?;
                    losses.push(loss.without_autodiff());
                }
            }
            self.actor_opt.step(
                self.actor.params_mut(),
                gradients,
                &self.lr_schedule,
                self.precision,
            )?;
        }
        let actor_loss = mean_loss_tensor(losses, f64::from(ACTOR_STEPS));
        self.update_actor_ema();
        if self.spec.obs_norm {
            self.update_obs_normalizer(&obs_flat_raw, chunk_rows);
        }
        self.finish_critic_and_step(
            &batch.critic_pre,
            &batch.critic_post,
            &batch.reward,
            &batch.terminal,
            &batch.done,
            &batch.next_value,
            rows,
            m,
            chunk_rows,
            env_steps,
            actor_loss,
            &device,
        )
    }

    /// Fits the actor and critic with a caller-selected actor sample count.
    pub fn update_with_regression_rows(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let mut candidate = self.clone();
        let update = candidate.fit_window(batch, action_scale, chunk_rows, regression_rows)?;
        *self = candidate;
        Ok(update)
    }

    fn fit_window(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let spec = self.spec;
        let (history, worlds, rows) = batch.shape(spec)?;
        if regression_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk and regression rows must be positive".into(),
            ));
        }
        let env_steps = self.begin_window(rows, chunk_rows)?;
        let m = history * worlds;
        let t =
            u32::try_from(history).map_err(|_| Error::Invalid("too many rollout frames".into()))?;
        let w =
            u32::try_from(worlds).map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let device = batch.action.device().without_autodiff();
        let scale = action_scale.clone().without_autodiff();
        let (target, live) = action_targets_grouped(
            &batch
                .action
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &batch
                .raw_loss_action_grad
                .clone()
                .without_autodiff()
                .reshape([m, spec.joints]),
            &scale,
            self.iteration,
            &self.action_layout,
            &self.lr_schedule,
        )?;
        let reg_weight = self.regression_weight(&scale, &device);
        let compact_hist = FRAMES * spec.hist_channels();
        let hist_w = batch.history.dims()[2];
        let history_raw = batch
            .history
            .clone()
            .without_autodiff()
            .reshape([m, hist_w])
            .cast(self.precision);
        let history_compact = if hist_w == compact_hist {
            history_raw
        } else {
            policy_frames(&history_raw, spec.hist_channels())
        };
        let (history, bad_hist) = sanitize_2d(history_compact);
        let (goal, bad_goal) = sanitize_2d(
            batch
                .goal
                .clone()
                .without_autodiff()
                .reshape([m, spec.goal_dim])
                .cast(self.precision),
        );
        let live = live.mask_fill(bad_hist.bool_or(bad_goal), 0.0);
        let reg_key = self.key.child(1).child(2);
        let mut losses = Vec::new();
        for step in 0..ACTOR_STEPS {
            let model = self.actor.trainable(self.precision);
            let ids = reg_key
                .child(step)
                .regression_indices(regression_rows, t, w);
            let ids_t = indices(&ids, &device);
            let mask = live.clone().select(0, ids_t.clone());
            let divisor = mask.clone().sum().clamp_min(1.);
            let mut gradients = Accumulator::default();
            for (chunk, subset) in ids.chunks(chunk_rows).enumerate() {
                let row = chunk * chunk_rows;
                let ix = ids_t.clone().slice_dim(0, row..row + subset.len());
                let x = history.clone().select(0, ix.clone());
                let g = goal.clone().select(0, ix.clone());
                let y = target.clone().select(0, ix);
                let err = ((model.apply_compact(&x, &g, self.precision) - y)
                    * reg_weight.clone().unsqueeze_dim(0))
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
                let loss = (err * mask.clone().slice_dim(0, row..row + subset.len())).sum()
                    / divisor.clone();
                gradients.add(&loss, model.params())?;
                losses.push(loss.without_autodiff());
            }
            self.actor_opt.step(
                self.actor.params_mut(),
                gradients,
                &self.lr_schedule,
                self.precision,
            )?;
        }
        let actor_loss = mean_loss_tensor(losses, f64::from(ACTOR_STEPS));
        self.update_actor_ema();
        self.finish_critic_and_step(
            &batch.critic_pre,
            &batch.critic_post,
            &batch.reward,
            &batch.terminal,
            &batch.done,
            &batch.next_value,
            rows,
            m,
            chunk_rows,
            env_steps,
            actor_loss,
            &device,
        )
    }
}

/// Replaces non-finite elements with `0.0` and returns `(sanitized, row_is_bad)`.
fn sanitize_2d(x: Tensor<2>) -> (Tensor<2>, Tensor<1, Bool>) {
    let bad_elem = x.clone().is_finite().bool_not();
    let bad_row = bad_elem.clone().any_dim(1).squeeze_dim::<1>(1);
    let safe = x.mask_fill(bad_elem, 0.0);
    (safe, bad_row)
}

/// Zeroes rows flagged by `bad_row` as well as any non-finite gradient element.
fn sanitize_grad_2d(grad: Tensor<2>, bad_row: &Tensor<1, Bool>) -> Tensor<2> {
    let dims = grad.dims();
    let bad = grad
        .clone()
        .is_finite()
        .bool_not()
        .bool_or(bad_row.clone().unsqueeze_dim::<2>(1).expand(dims));
    grad.mask_fill(bad, 0.0)
}

fn compute_batch_mean_var(
    data: &Tensor<2>,
    chunk_rows: usize,
    prev_mean: &Tensor<1>,
    prev_var: &Tensor<1>,
) -> (Tensor<1>, Tensor<1>) {
    let [m, cols] = data.dims();
    let device = prev_mean.device();
    let mut sum = prev_mean.zeros_like();
    let mut square = sum.clone();
    let mut valid_count = Tensor::<1>::zeros([1], &device);
    for offset in (0..m).step_by(chunk_rows) {
        let end = (offset + chunk_rows).min(m);
        let values = data.clone().slice_dim(0, offset..end);
        let bad_elem = values.clone().is_finite().bool_not();
        let valid_row = bad_elem.clone().any_dim(1).bool_not().float();
        let safe = values.mask_fill(bad_elem, 0.0) * valid_row.clone();
        sum = sum + safe.clone().sum_dim(0).squeeze_dim(0);
        square = square + safe.square().sum_dim(0).squeeze_dim(0);
        valid_count = valid_count + valid_row.sum();
    }
    let has_valid = valid_count.clone().greater_elem(0.5);
    let denom = valid_count.clamp_min(1.0);
    let mean = sum / denom.clone();
    let var = (square / denom - mean.clone().square()).clamp_min(1e-6);
    let mean_ok = mean
        .clone()
        .is_finite()
        .bool_and(has_valid.clone().expand([cols]));
    let var_ok = var.clone().is_finite().bool_and(has_valid.expand([cols]));
    let safe_mean = prev_mean.clone().mask_where(mean_ok, mean);
    let safe_var = prev_var.clone().mask_where(var_ok, var);
    (safe_mean, safe_var)
}

fn mean_loss_tensor(losses: Vec<Tensor<1>>, count: f64) -> Tensor<1> {
    Tensor::cat(losses, 0).sum() / count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_with_multiple_chunks_and_reuses_actor_for_vjps() -> Result<()> {
        exercise_update(&Device::flex())
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn metal_updates_with_multiple_chunks_and_reuses_actor_for_vjps() -> Result<()> {
        exercise_update(&Device::metal(Default::default()))
    }

    fn exercise_update(d: &Device) -> Result<()> {
        exercise_update_for_spec(PolicySpec::g1(), d)
    }

    fn exercise_update_for_spec(spec: PolicySpec, d: &Device) -> Result<()> {
        let root = Key::seed(1);
        let actor = Actor::small_for_test_with_spec(spec, root.child(1), d)?;
        let ema = actor.clone();
        let critic = Critic::with_spec(spec, root.child(2), d)?;
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        let mut learner = Learner {
            spec,
            action_layout: ActionLayout::uniform_position(spec.joints)?,
            lr_schedule: LrScheduleCfg::from_scratch(),
            robot: None,
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed: 1,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision: DType::BF16,
        };
        let batch = WindowBatch {
            history: Tensor::ones([2, 2, spec.history_dim], d) * 0.1,
            goal: Tensor::ones([2, 2, spec.goal_dim], d) * 0.2,
            action: Tensor::zeros([2, 2, spec.joints], d),
            raw_loss_action_grad: Tensor::ones([2, 2, spec.joints], d),
            critic_pre: Tensor::ones([2, 2, spec.critic_dim], d) * 0.1,
            critic_post: Tensor::ones([2, 2, spec.critic_dim], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([spec.joints], d);
        let update = learner.update_with_regression_rows(&batch, &scale, 2, 4)?;
        assert!(update.actor_loss > 0. && update.actor_loss.is_finite());
        assert!(update.critic_loss > 0. && update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert_eq!(learner.actor_opt.count, ACTOR_STEPS);
        assert_eq!(
            learner.critic_opt.count,
            CRITIC_EPOCHS * u32::try_from(CRITIC_MINIBATCHES).unwrap()
        );
        assert_eq!(learner.env_steps, 4);
        let h = batch.history.reshape([4, spec.history_dim]);
        let g = batch.goal.reshape([4, spec.goal_dim]);
        let cotangent = Tensor::ones([4, spec.joints], d);
        let action = learner.act(&h, &g)?;
        let eval = learner.eval_act(&h, &g)?;
        let static_dim = spec.static_goal_dim();
        let latent = learner.encode(&g.clone().slice_dim(1, 0..static_dim))?;
        let tail = g.clone().slice_dim(1, static_dim..spec.goal_dim);
        let decoded = learner.decode(&latent, &h, &tail)?;
        assert!((action.clone() - decoded).abs().max().into_scalar::<f32>() < 1e-6);
        assert!(action.clone().abs().max().into_scalar::<f32>() > 0.);
        assert!(eval.abs().max().into_scalar::<f32>() > 0.);
        for _ in 0..2 {
            let (dh, dg) = learner.actor_vjp(&h, &g, &cotangent)?;
            assert!(dh.abs().max().into_scalar::<f32>() > 0.);
            assert!(dg.abs().max().into_scalar::<f32>() > 0.);
        }
        Ok(())
    }

    #[test]
    fn actor_vjp_obs_matches_finite_differences() -> Result<()> {
        let d = &Device::flex();
        let spec = PolicySpec::feed_forward(6, 8, 4)
            .with_actor_hidden([16, 12, 0])
            .with_critic_hidden([16, 12, 0]);
        let learner = Learner::with_spec(17, spec, d)?;

        let x_vec: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.37 - 0.5).sin()).collect();
        let cot_vec: Vec<f32> = (0..8).map(|i| ((i as f32) * 0.53 + 0.2).cos()).collect();
        let x = Tensor::<2>::from_data(TensorData::new(x_vec.clone(), [2, 6]), d);
        let cot = Tensor::<2>::from_data(TensorData::new(cot_vec.clone(), [2, 4]), d);

        let grad_x = learner
            .actor_vjp_obs(&x, &cot)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(grad_x.len(), 12);

        let eps = 1e-3f32;
        let eval_dot = |v: &[f32]| -> Result<f32> {
            let xt = Tensor::<2>::from_data(TensorData::new(v.to_vec(), [2, 6]), d);
            let out = learner
                .act_obs(&xt)?
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            Ok(out.iter().zip(&cot_vec).map(|(a, b)| a * b).sum())
        };
        let mut max_err = 0.0f32;
        for i in 0..x_vec.len() {
            let mut xp = x_vec.clone();
            let mut xm = x_vec.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_dot(&xp)? - eval_dot(&xm)?) / (2.0 * eps);
            max_err = max_err.max((grad_x[i] - fd).abs());
        }
        assert!(
            max_err < 1e-3,
            "actor_vjp_obs FD mismatch: max_err={max_err}"
        );
        Ok(())
    }

    #[test]
    fn obs_norm_updates_statistics_changes_output_and_round_trips() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obs_norm_ff.bpk");
        let d = &Device::flex();
        let spec = PolicySpec::feed_forward(6, 10, 3)
            .with_actor_hidden([16, 8, 0])
            .with_critic_hidden([12, 6, 0])
            .with_obs_norm(true);
        let mut learner = Learner::with_spec(21, spec, d)?;
        assert!(learner.obs_normalization_enabled());

        // Observations with non-zero mean (10.0) and non-unit variance.
        let mut obs_vals = Vec::with_capacity(2 * 2 * 6);
        for row in 0..4 {
            let base = if row < 2 { 8.0f32 } else { 12.0f32 };
            for col in 0..6 {
                obs_vals.push(base + col as f32 * 0.5);
            }
        }
        let batch = FeedForwardBatch {
            obs: Tensor::from_data(TensorData::new(obs_vals, [2, 2, 6]), d),
            action: Tensor::zeros([2, 2, 3], d),
            raw_loss_action_grad: Tensor::ones([2, 2, 3], d),
            critic_pre: Tensor::ones([2, 2, 10], d) * 0.1,
            critic_post: Tensor::ones([2, 2, 10], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([3], d);
        let update = learner.update_feedforward(&batch, &scale, 2, 4)?;
        assert!(update.actor_loss.is_finite());

        // Mean of [8+0.5c, 8+0.5c, 12+0.5c, 12+0.5c] is 10+0.5c; variance is 4.0.
        let mean_vals = learner
            .actor
            .obs_mean
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let var_vals = learner
            .actor
            .obs_var
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (c, (&m, &v)) in mean_vals.iter().zip(var_vals.iter()).enumerate() {
            let expected_m = 0.01 * (10.0 + 0.5 * c as f32);
            let expected_v = 0.99 * 1.0 + 0.01 * 4.0;
            assert!(
                (m - expected_m).abs() < 1e-5,
                "mean[{c}]: {m} vs {expected_m}"
            );
            assert!(
                (v - expected_v).abs() < 1e-5,
                "var[{c}]: {v} vs {expected_v}"
            );
        }
        assert_eq!(
            learner.ema.obs_mean.as_ref().unwrap().clone().into_data(),
            learner.actor.obs_mean.as_ref().unwrap().clone().into_data()
        );

        let probe = Tensor::from_data([[15.0f32, -5.0, 3.0, 20.0, -10.0, 8.0]], d);
        let out_normed = learner.eval_act_obs(&probe)?.into_data();

        // Changing obs_mean/obs_var must change the actor output.
        let mut unnormed_probe_learner = learner.clone();
        unnormed_probe_learner.ema.obs_mean = Some(Tensor::zeros([6], d));
        unnormed_probe_learner.ema.obs_var = Some(Tensor::ones([6], d));
        let out_unnormed = unnormed_probe_learner.eval_act_obs(&probe)?.into_data();
        assert_ne!(out_normed, out_unnormed);

        // Full learner checkpoint round-trip.
        learner.save(&path)?;
        let restored = Learner::load(&path, d)?;
        assert_eq!(restored.spec(), spec);
        assert_eq!(restored.eval_act_obs(&probe)?.into_data(), out_normed);

        // Warm-start into different critic_dim + critic_hidden succeeds and preserves obs_norm stats.
        let rough_spec = PolicySpec::feed_forward(6, 24, 3)
            .with_actor_hidden([16, 8, 0])
            .with_critic_hidden([32, 16, 8])
            .with_obs_norm(true);
        let mut rough = Learner::with_spec(99, rough_spec, d)?;
        rough.load_policy(&path)?;
        assert_eq!(rough.eval_act_obs(&probe)?.into_data(), out_normed);
        Ok(())
    }

    #[test]
    fn recurrent_vjp_matches_finite_differences() -> Result<()> {
        let d = &Device::flex();
        for obs_norm in [false, true] {
            let spec = PolicySpec::recurrent(4, 6, 3, 5)
                .with_actor_hidden([8, 4, 0])
                .with_critic_hidden([8, 0, 0])
                .with_obs_norm(obs_norm);
            let mut learner = Learner::with_spec(33, spec, d)?;
            let batch = RecurrentBatch {
                obs: Tensor::from_data(
                    TensorData::new(
                        (0..16).map(|i| (i as f32 * 0.37).sin()).collect(),
                        [2, 2, 4],
                    ),
                    d,
                ),
                initial_hidden: Tensor::from_data(
                    TensorData::new(
                        (0..10).map(|i| (i as f32 * 0.29).cos() * 0.5).collect(),
                        [2, 5],
                    ),
                    d,
                ),
                action: Tensor::zeros([2, 2, 3], d),
                raw_loss_action_grad: Tensor::from_data(
                    TensorData::new(
                        (0..12).map(|i| (i as f32 * 0.41).sin()).collect(),
                        [2, 2, 3],
                    ),
                    d,
                ),
                critic_pre: Tensor::ones([2, 2, 6], d) * 0.1,
                critic_post: Tensor::ones([2, 2, 6], d) * 0.2,
                reward: Tensor::ones([2, 2], d),
                terminal: Tensor::zeros([2, 2], d),
                done: Tensor::zeros([2, 2], d),
                next_value: Tensor::zeros([2, 2], d),
            };
            let scale = Tensor::ones([3], d);
            learner.update_recurrent(&batch, &scale, 2, 4)?;
            // Check that default (BF16) VJP also runs cleanly and produces finite gradients.
            let bf16_obs = Tensor::from_data(
                TensorData::new(
                    (0..8).map(|i| (i as f32 * 0.53).cos() * 0.4).collect(),
                    [2, 4],
                ),
                d,
            );
            let bf16_hid = Tensor::from_data(
                TensorData::new(
                    (0..10).map(|i| (i as f32 * 0.61).sin() * 0.3).collect(),
                    [2, 5],
                ),
                d,
            );
            let bf16_d_act = Tensor::from_data(
                TensorData::new((0..6).map(|i| (i as f32 * 0.71).sin()).collect(), [2, 3]),
                d,
            );
            let bf16_d_hid = Tensor::from_data(
                TensorData::new((0..10).map(|i| (i as f32 * 0.83).cos()).collect(), [2, 5]),
                d,
            );
            let (bf16_gx, bf16_gh) =
                learner.actor_vjp_recurrent(&bf16_obs, &bf16_hid, &bf16_d_act, &bf16_d_hid)?;
            assert!(bf16_gx.is_finite().all().into_scalar::<bool>());
            assert!(bf16_gh.is_finite().all().into_scalar::<bool>());

            // Run exact finite-difference verification in FP32 so BF16 quantization doesn't alias eps.
            learner.precision = DType::F32;

            let obs_vec: Vec<f32> = (0..8).map(|i| (i as f32 * 0.53).cos() * 0.4).collect();
            let hid_vec: Vec<f32> = (0..10).map(|i| (i as f32 * 0.61).sin() * 0.3).collect();
            let d_act_vec: Vec<f32> = (0..6).map(|i| (i as f32 * 0.71).sin()).collect();
            let d_hid_vec: Vec<f32> = (0..10).map(|i| (i as f32 * 0.83).cos()).collect();

            let obs = Tensor::from_data(TensorData::new(obs_vec.clone(), [2, 4]), d);
            let hid = Tensor::from_data(TensorData::new(hid_vec.clone(), [2, 5]), d);
            let d_act = Tensor::from_data(TensorData::new(d_act_vec, [2, 3]), d);
            let d_hid = Tensor::from_data(TensorData::new(d_hid_vec, [2, 5]), d);

            let (grad_obs, grad_hid) = learner.actor_vjp_recurrent(&obs, &hid, &d_act, &d_hid)?;
            let got_obs = grad_obs.into_data().try_into_vec::<f32>().unwrap();
            let got_hid = grad_hid.into_data().try_into_vec::<f32>().unwrap();
            assert!(got_obs.iter().any(|v| v.abs() > 1e-4));
            assert!(got_hid.iter().any(|v| v.abs() > 1e-4));

            let eval_objective = |o: &[f32], h: &[f32]| -> Result<f32> {
                let o_t = Tensor::from_data(TensorData::new(o.to_vec(), [2, 4]), d);
                let h_t = Tensor::from_data(TensorData::new(h.to_vec(), [2, 5]), d);
                let (a, hn) = learner.act_recurrent(&o_t, &h_t)?;
                let obj = (a * d_act.clone()).sum() + (hn * d_hid.clone()).sum();
                Ok(obj.into_scalar())
            };

            let eps = 1e-3f32;
            for idx in 0..obs_vec.len() {
                let mut plus = obs_vec.clone();
                let mut minus = obs_vec.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let fd = (eval_objective(&plus, &hid_vec)? - eval_objective(&minus, &hid_vec)?)
                    / (2.0 * eps);
                assert!(
                    (got_obs[idx] - fd).abs() < 1e-3,
                    "obs_norm={obs_norm} grad_obs[{idx}]: analytic={} fd={fd}",
                    got_obs[idx]
                );
            }
            for idx in 0..hid_vec.len() {
                let mut plus = hid_vec.clone();
                let mut minus = hid_vec.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let fd = (eval_objective(&obs_vec, &plus)? - eval_objective(&obs_vec, &minus)?)
                    / (2.0 * eps);
                assert!(
                    (got_hid[idx] - fd).abs() < 1e-3,
                    "obs_norm={obs_norm} grad_hid[{idx}]: analytic={} fd={fd}",
                    got_hid[idx]
                );
            }

            // Dimension mismatch checks.
            assert!(
                learner
                    .actor_vjp_recurrent(&obs, &hid, &Tensor::ones([2, 2], d), &d_hid)
                    .is_err()
            );
            assert!(
                learner
                    .actor_vjp_recurrent(&obs, &hid, &d_act, &Tensor::ones([2, 4], d))
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn recurrent_update_resets_hidden_on_done_and_round_trips_checkpoint() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recurrent_learner.bpk");
        let d = &Device::flex();
        let spec = PolicySpec::recurrent(6, 10, 3, 5)
            .with_actor_hidden([12, 6, 0])
            .with_critic_hidden([16, 8, 0])
            .with_obs_norm(true);
        assert_eq!(spec.arch(), PolicyArch::Recurrent);

        let mut base = Learner::with_spec(51, spec, d)?;
        // First do one step so head weights are non-zero.
        let warmup_batch = RecurrentBatch {
            obs: Tensor::from_data(
                TensorData::new(
                    (0..24).map(|i| (i as f32 * 0.21).sin()).collect(),
                    [2, 2, 6],
                ),
                d,
            ),
            initial_hidden: Tensor::from_data(
                TensorData::new((0..10).map(|i| (i as f32 * 0.13).cos()).collect(), [2, 5]),
                d,
            ),
            action: Tensor::zeros([2, 2, 3], d),
            raw_loss_action_grad: Tensor::ones([2, 2, 3], d),
            critic_pre: Tensor::ones([2, 2, 10], d) * 0.1,
            critic_post: Tensor::ones([2, 2, 10], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([3], d);
        let warmup_update = base.update_recurrent(&warmup_batch, &scale, 1, 4)?;
        assert!(warmup_update.actor_loss.is_finite());
        assert!(warmup_update.critic_loss > 0. && warmup_update.critic_loss.is_finite());
        assert_eq!(base.iteration(), 1);
        assert_eq!(base.env_steps(), 4);

        // Verify `done[0, w]` resets `h` at `t=1` to 0:
        // Keep t=0 gradient zero for world 0 and set done[0, 0] = true; then varying
        // initial_hidden[0] and obs[0, 0] (with obs_norm=false so obs_norm doesn't see obs[0,0])
        // must yield identical actor_loss and actor weights!
        let no_norm_spec = spec.with_obs_norm(false);
        let mut l_a = Learner::with_spec(51, no_norm_spec, d)?;
        l_a.update_recurrent(&warmup_batch, &scale, 1, 4)?;
        let mut l_b = l_a.clone();

        // t=0 live=0 (grad=0) on world 0, live=1 on t=1 for all worlds.
        let grad_data = [
            // t=0: world 0 has 0 grad, world 1 has 1 grad
            0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, // t=1: both worlds have 1 grad
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let done_mask = Tensor::from_data([[true, false], [false, false]], d);
        let obs_a = Tensor::from_data(
            TensorData::new(
                vec![
                    // t=0: w0, w1
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                    // t=1: w0, w1
                    0.7, 0.8, 0.9, 1.0, 1.1, 1.2, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6,
                ],
                [2, 2, 6],
            ),
            d,
        );
        let obs_b = Tensor::from_data(
            TensorData::new(
                vec![
                    // t=0: w0 completely different, w1 identical
                    -50.0, 40.0, -30.0, 20.0, -10.0, 99.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                    // t=1: identical
                    0.7, 0.8, 0.9, 1.0, 1.1, 1.2, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6,
                ],
                [2, 2, 6],
            ),
            d,
        );
        let hid_a = Tensor::from_data([[0.5f32; 5], [0.2; 5]], d);
        let hid_b = Tensor::from_data([[-9.0f32; 5], [0.2; 5]], d);

        let batch_a = RecurrentBatch {
            obs: obs_a,
            initial_hidden: hid_a,
            action: Tensor::zeros([2, 2, 3], d),
            raw_loss_action_grad: Tensor::from_data(
                TensorData::new(grad_data.to_vec(), [2, 2, 3]),
                d,
            ),
            critic_pre: Tensor::ones([2, 2, 10], d) * 0.1,
            critic_post: Tensor::ones([2, 2, 10], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: done_mask.clone(),
            next_value: Tensor::zeros([2, 2], d),
        };
        let batch_b = RecurrentBatch {
            obs: obs_b,
            initial_hidden: hid_b,
            action: Tensor::zeros([2, 2, 3], d),
            raw_loss_action_grad: Tensor::from_data(
                TensorData::new(grad_data.to_vec(), [2, 2, 3]),
                d,
            ),
            critic_pre: Tensor::ones([2, 2, 10], d) * 0.1,
            critic_post: Tensor::ones([2, 2, 10], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: done_mask,
            next_value: Tensor::zeros([2, 2], d),
        };
        let upd_a = l_a.update_recurrent(&batch_a, &scale, 1, 4)?;
        let upd_b = l_b.update_recurrent(&batch_b, &scale, 1, 4)?;
        assert!((upd_a.actor_loss - upd_b.actor_loss).abs() < 1e-6);

        // If done[0, 0] is false instead, actor_loss must differ because hid_b[0] leaks into t=1.
        let mut l_c = Learner::with_spec(51, no_norm_spec, d)?;
        l_c.update_recurrent(&warmup_batch, &scale, 1, 4)?;
        let batch_c = RecurrentBatch {
            done: Tensor::zeros([2, 2], d),
            ..batch_b
        };
        let upd_c = l_c.update_recurrent(&batch_c, &scale, 1, 4)?;
        assert!((upd_a.actor_loss - upd_c.actor_loss).abs() > 1e-5);

        // Save/load round-trip on the obs_norm=true recurrent learner preserves exact FP32 outputs.
        base.save(&path)?;
        let restored = Learner::load(&path, d)?;
        assert_eq!(restored.spec(), spec);
        let probe_x = Tensor::from_data([[0.3f32, -0.4, 0.5, -0.6, 0.7, -0.8]], d);
        let probe_h = base.init_hidden(1, d)?;
        let (exp_a, exp_h) = base.eval_act_recurrent(&probe_x, &probe_h)?;
        let (got_a, got_h) = restored.eval_act_recurrent(&probe_x, &probe_h)?;
        assert_eq!(got_a.into_data(), exp_a.clone().into_data());
        assert_eq!(got_h.into_data(), exp_h.clone().into_data());

        // load_policy warm-start onto a different critic_dim + critic_hidden succeeds.
        let rough_spec = PolicySpec::recurrent(6, 20, 3, 5)
            .with_actor_hidden([12, 6, 0])
            .with_critic_hidden([24, 12, 6])
            .with_obs_norm(true);
        let mut rough = Learner::with_spec(88, rough_spec, d)?;
        rough.load_policy(&path)?;
        let (warm_a, warm_h) = rough.eval_act_recurrent(&probe_x, &probe_h)?;
        assert_eq!(warm_a.into_data(), exp_a.into_data());
        assert_eq!(warm_h.into_data(), exp_h.into_data());
        Ok(())
    }

    #[test]
    fn value_vjp_matches_finite_differences_and_masks_non_finite_values() -> Result<()> {
        let d = &Device::flex();
        let spec = PolicySpec::feed_forward(4, 6, 3)
            .with_actor_hidden([8, 4, 0])
            .with_critic_hidden([8, 4, 0]);
        let mut learner = Learner::with_spec(41, spec, d)?;
        let batch = FeedForwardBatch {
            obs: Tensor::from_data(
                TensorData::new(
                    (0..16).map(|i| (i as f32 * 0.27).sin() * 0.5).collect(),
                    [2, 2, 4],
                ),
                d,
            ),
            action: Tensor::zeros([2, 2, 3], d),
            raw_loss_action_grad: Tensor::ones([2, 2, 3], d),
            critic_pre: Tensor::from_data(
                TensorData::new(
                    (0..24).map(|i| (i as f32 * 0.31).cos() * 0.5).collect(),
                    [2, 2, 6],
                ),
                d,
            ),
            critic_post: Tensor::from_data(
                TensorData::new(
                    (0..24).map(|i| (i as f32 * 0.19).sin() * 0.5).collect(),
                    [2, 2, 6],
                ),
                d,
            ),
            reward: Tensor::from_data([[1.0f32, -0.5], [0.75, 1.25]], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([3], d);
        learner.update_feedforward(&batch, &scale, 2, 4)?;
        learner.precision = DType::F32;

        let obs_vec: Vec<f32> = (0..12).map(|i| (i as f32 * 0.43).sin() * 0.5).collect();
        let cot_vec = vec![1.3f32, -0.7];
        let obs = Tensor::from_data(TensorData::new(obs_vec.clone(), [2, 6]), d);
        let cot = Tensor::from_data(TensorData::new(cot_vec, [2]), d);

        let grad_obs = learner.value_vjp(&obs, &cot)?;
        assert_eq!(grad_obs.dims(), [2, 6]);
        let got = grad_obs.into_data().try_into_vec::<f32>().unwrap();
        assert!(
            got.iter().any(|v| v.abs() > 1e-5),
            "expected non-zero critic input gradient, got {got:?}"
        );

        let eval_objective = |o: &[f32]| -> Result<f32> {
            let o_t = Tensor::from_data(TensorData::new(o.to_vec(), [2, 6]), d);
            let v = learner.value(&o_t)?;
            Ok((v * cot.clone()).sum().into_scalar())
        };

        let eps = 1e-3f32;
        for idx in 0..obs_vec.len() {
            let mut plus = obs_vec.clone();
            let mut minus = obs_vec.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let fd = (eval_objective(&plus)? - eval_objective(&minus)?) / (2.0 * eps);
            assert!(
                (got[idx] - fd).abs() < 1e-3,
                "value_vjp grad[{idx}]: analytic={} fd={fd}",
                got[idx]
            );
        }

        // Non-finite critic predictions (Inf and NaN) must be masked to zero without NaN gradients.
        for bad_bias in [f32::INFINITY, f32::NAN] {
            let mut bad_learner = learner.clone();
            let out_bias = bad_learner.critic.net.params_mut().last().unwrap();
            assert_eq!(out_bias.value.dims(), [1, 1]);
            out_bias.value = Tensor::from_data([[bad_bias]], d);
            let raw_v = bad_learner
                .value(&obs)?
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            assert!(raw_v.iter().all(|v| !v.is_finite()));

            let grad_bad = bad_learner.value_vjp(&obs, &cot)?;
            let got_bad = grad_bad.into_data().try_into_vec::<f32>().unwrap();
            assert!(
                got_bad.iter().all(|v| v.is_finite() && *v == 0.0),
                "expected finite zero gradients for non-finite critic ({bad_bias}), got {got_bad:?}"
            );
        }

        // Dimension mismatches return structured ShapeMismatch errors.
        assert!(matches!(
            learner.value_vjp(&Tensor::zeros([2, 5], d), &cot),
            Err(Error::ShapeMismatch {
                context: "critic obs",
                ..
            })
        ));
        assert!(matches!(
            learner.value_vjp(&obs, &Tensor::ones([3], d)),
            Err(Error::ShapeMismatch {
                context: "value cotangent",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn act_with_latent_and_vjp_from_latent_match_full_actor_on_cpu() -> Result<()> {
        check_latent_vjp_parity(&Device::flex())
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn act_with_latent_and_vjp_from_latent_match_full_actor_on_metal() -> Result<()> {
        check_latent_vjp_parity(&Device::metal(Default::default()))
    }

    fn check_latent_vjp_parity(d: &Device) -> Result<()> {
        let spec = PolicySpec::g1();
        let root = Key::seed(13);
        let actor = Actor::small_for_test_with_spec(spec, root.child(1), d)?;
        let ema = actor.clone();
        let critic = Critic::with_spec(spec, root.child(2), d)?;
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        let mut learner = Learner {
            spec,
            action_layout: ActionLayout::uniform_position(spec.joints)?,
            lr_schedule: LrScheduleCfg::from_scratch(),
            robot: None,
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed: 13,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision: rollout_precision(d),
        };
        assert_eq!(learner.static_goal_dim(), spec.static_goal_dim());
        assert_eq!(spec.goal_dim - learner.static_goal_dim(), TAIL);

        // Run one update so decoder output weights are non-zero.
        let batch = WindowBatch {
            history: Tensor::ones([2, 2, spec.history_dim], d) * 0.1,
            goal: Tensor::ones([2, 2, spec.goal_dim], d) * 0.2,
            action: Tensor::zeros([2, 2, spec.joints], d),
            raw_loss_action_grad: Tensor::ones([2, 2, spec.joints], d),
            critic_pre: Tensor::ones([2, 2, spec.critic_dim], d) * 0.1,
            critic_post: Tensor::ones([2, 2, spec.critic_dim], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([spec.joints], d);
        learner.update_with_regression_rows(&batch, &scale, 2, 4)?;

        let n = 4;
        let h_vals: Vec<f32> = (0..n * spec.history_dim)
            .map(|i| (i as f32 * 0.031).sin() * 0.5)
            .collect();
        let g_vals: Vec<f32> = (0..n * spec.goal_dim)
            .map(|i| (i as f32 * 0.019).cos() * 0.4)
            .collect();
        let cot_vals: Vec<f32> = (0..n * spec.joints)
            .map(|i| (i as f32 * 0.17).sin() * 0.7)
            .collect();
        let h = Tensor::from_data(TensorData::new(h_vals, [n, spec.history_dim]), d);
        let g = Tensor::from_data(TensorData::new(g_vals, [n, spec.goal_dim]), d);
        let cotangent = Tensor::from_data(TensorData::new(cot_vals, [n, spec.joints]), d);
        let static_dim = learner.static_goal_dim();
        let dyn_goal = g.clone().slice_dim(1, static_dim..spec.goal_dim);

        let gap_zeros = learner.history_gap_zeros(n, d);

        for precision in [DType::F32, rollout_precision(d)] {
            learner.precision = precision;
            let expected_action = learner.act(&h, &g)?;
            let (expected_dh, expected_dg) = learner.actor_vjp(&h, &g, &cotangent)?;
            let expected_ddyn = expected_dg.slice_dim(1, static_dim..spec.goal_dim);

            let compact = learner.act_with_latent_compact_with_cache(&h, &g, false)?;
            assert!(!compact.latent.is_autodiff());
            assert_eq!(compact.latent.dims(), [n, LATENT]);
            assert!(compact.decoder_prods.is_none());
            let (compact_dh, compact_ddyn) = learner.actor_vjp_from_latent_compact_cached(
                &compact.history_frames,
                &compact.latent,
                &compact.dynamic_goal,
                None,
                &cotangent,
                &gap_zeros,
            )?;
            assert_eq!(compact_dh.dims(), [n, spec.history_dim]);
            assert_eq!(compact_ddyn.dims(), [n, spec.goal_dim - static_dim]);
            assert!(compact_dh.clone().abs().max().into_scalar::<f32>() > 1e-6);
            assert!(compact_ddyn.clone().abs().max().into_scalar::<f32>() > 1e-6);
            let c_act_err = (compact.action - expected_action.clone())
                .abs()
                .max()
                .into_scalar::<f32>();
            let c_dh_err = (compact_dh.clone() - expected_dh.clone())
                .abs()
                .max()
                .into_scalar::<f32>();
            let c_ddyn_err = (compact_ddyn.clone() - expected_ddyn.clone())
                .abs()
                .max()
                .into_scalar::<f32>();
            assert!(
                c_act_err < 1e-6 && c_dh_err < 1e-6 && c_ddyn_err < 1e-6,
                "precision={precision:?}: compact mismatch act={c_act_err} dh={c_dh_err} ddyn={c_ddyn_err}"
            );

            let cached = learner.act_with_latent_compact_with_cache(&h, &g, true)?;
            let prods = cached
                .decoder_prods
                .as_deref()
                .expect("cached decoder prods");
            assert_eq!(prods.len(), 2);
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
            if matches!(
                d.clone().without_autodiff().as_dispatch(),
                burn_dispatch::DispatchDevice::Cube(cubecl::Device::Metal(_))
            ) {
                assert!(
                    learner
                        .actor
                        .decode_input_vjp_from_prods(prods, &cotangent, precision)
                        .is_some(),
                    "precision={precision:?}: expected analytical Metal VJP fast path"
                );
            }
            let (cached_dh, cached_ddyn) = learner.actor_vjp_from_latent_compact_cached(
                &cached.history_frames,
                &cached.latent,
                &cached.dynamic_goal,
                Some(prods),
                &cotangent,
                &gap_zeros,
            )?;
            let cached_act_err = (cached.action - expected_action)
                .abs()
                .max()
                .into_scalar::<f32>();
            let cached_dh_err = (cached_dh - compact_dh).abs().max().into_scalar::<f32>();
            let cached_ddyn_err = (cached_ddyn - compact_ddyn)
                .abs()
                .max()
                .into_scalar::<f32>();
            assert!(
                cached_act_err == 0.0 && cached_dh_err == 0.0 && cached_ddyn_err == 0.0,
                "precision={precision:?}: cached analytical VJP mismatch act={cached_act_err} dh={cached_dh_err} ddyn={cached_ddyn_err}"
            );
        }

        // Shape mismatch checks on actor_vjp_from_latent_compact_cached.
        let step = learner.act_with_latent_compact_with_cache(&h, &g, false)?;
        assert!(matches!(
            learner.actor_vjp_from_latent_compact_cached(
                &step.history_frames,
                &Tensor::zeros([n, LATENT - 1], d),
                &dyn_goal,
                None,
                &cotangent,
                &gap_zeros,
            ),
            Err(Error::ShapeMismatch {
                context: "actor latent",
                ..
            })
        ));
        assert!(matches!(
            learner.actor_vjp_from_latent_compact_cached(
                &step.history_frames,
                &step.latent,
                &Tensor::zeros([n, TAIL - 1], d),
                None,
                &cotangent,
                &gap_zeros,
            ),
            Err(Error::ShapeMismatch {
                context: "actor dynamic goal",
                ..
            })
        ));
        assert!(matches!(
            learner.actor_vjp_from_latent_compact_cached(
                &step.history_frames,
                &step.latent,
                &dyn_goal,
                None,
                &Tensor::zeros([n, spec.joints - 1], d),
                &gap_zeros,
            ),
            Err(Error::ShapeMismatch {
                context: "actor cotangent",
                ..
            })
        ));
        Ok(())
    }
}
