use super::{Window, choose};
use anyhow::Result;
use candle_core::Tensor;
use nabla_mimic::{Mode, ReferenceBatch, State, TrackingTask};

pub(super) type WindowState<F> = State<F, <F as WindowFrames>::Keys>;

pub(super) trait WindowFrames: ReferenceBatch {
    type Keys: Clone;
    type Bootstrap;

    fn advance(
        window: &Window<'_>,
        state: &WindowState<Self>,
        action: &Tensor,
        physics: (Tensor, Tensor, Tensor),
    ) -> Result<WindowState<Self>>;
    fn truncation(
        task: &TrackingTask,
        reached: &WindowState<Self>,
        clip_end: &Tensor,
    ) -> Result<(Tensor, Self::Bootstrap)>;
    fn splice(
        done: &Tensor,
        reset: &WindowState<Self>,
        reached: WindowState<Self>,
    ) -> Result<WindowState<Self>>;
    fn finish(
        state: WindowState<Self>,
        frames: Vec<Self>,
        bootstrap: Vec<Self::Bootstrap>,
    ) -> Result<(State, Vec<u32>, Vec<bool>)>;
}

fn splice_tensors<F, K>(
    done: &Tensor,
    reset: &State<F, K>,
    reached: &mut State<F, K>,
) -> Result<()> {
    reached.qpos = choose(done, &reset.qpos, &reached.qpos)?;
    reached.qvel = choose(done, &reset.qvel, &reached.qvel)?;
    reached.warm = choose(done, &reset.warm, &reached.warm)?;
    reached.history = choose(done, &reset.history, &reached.history)?;
    reached.previous = choose(done, &reset.previous, &reached.previous)?;
    reached.friction = choose(done, &reset.friction, &reached.friction)?;
    reached.com = choose(done, &reset.com, &reached.com)?;
    reached.bias = choose(done, &reset.bias, &reached.bias)?;
    Ok(())
}

impl WindowFrames for Vec<u32> {
    type Keys = Vec<u64>;
    type Bootstrap = bool;

    fn advance(
        window: &Window<'_>,
        state: &State,
        action: &Tensor,
        physics: (Tensor, Tensor, Tensor),
    ) -> Result<State> {
        window.task.advance(state, action, physics, Mode::Train)
    }

    fn truncation(
        task: &TrackingTask,
        reached: &State,
        clip_end: &Tensor,
    ) -> Result<(Tensor, bool)> {
        let ages: Vec<_> = reached.steps.iter().map(|&t| u8::from(t >= 500)).collect();
        let mut any = ages.contains(&1);
        if !any {
            for &frame in &reached.frames {
                if frame == task.library().clip_end(frame)? {
                    any = true;
                    break;
                }
            }
        }
        let timeout = Tensor::from_vec(ages, reached.steps.len(), clip_end.device())?;
        Ok((clip_end.maximum(&timeout)?, any))
    }

    fn splice(done: &Tensor, reset: &State, mut reached: State) -> Result<State> {
        let mask = done.to_vec1::<u8>()?;
        if mask.iter().all(|&v| v == 0) {
            return Ok(reached);
        }
        for (i, &v) in mask.iter().enumerate() {
            if v != 0 {
                reached.frames[i] = reset.frames[i];
                reached.steps[i] = reset.steps[i];
                reached.noise_keys[i] = reset.noise_keys[i];
            }
        }
        splice_tensors(done, reset, &mut reached)?;
        Ok(reached)
    }

    fn finish(
        state: State,
        frames: Vec<Self>,
        bootstrap: Vec<bool>,
    ) -> Result<(State, Vec<u32>, Vec<bool>)> {
        Ok((state, frames.concat(), bootstrap))
    }
}

#[cfg(feature = "device-window")]
pub(super) fn upload(s: &State) -> Result<WindowState<Tensor>> {
    let device = s.qpos.device();
    let n = s.qpos.dim(0)?;
    Ok(s.with_metadata(
        Tensor::from_slice(&s.frames, n, device)?,
        Tensor::from_slice(&s.steps, n, device)?,
        nabla_engine::pack_sensor_keys(&s.noise_keys, device)?,
    ))
}

#[cfg(feature = "device-window")]
impl WindowFrames for Tensor {
    type Keys = Tensor;
    type Bootstrap = Tensor;

    fn advance(
        window: &Window<'_>,
        state: &WindowState<Self>,
        action: &Tensor,
        physics: (Tensor, Tensor, Tensor),
    ) -> Result<WindowState<Self>> {
        window
            .task
            .advance_with_sensor(state, action, physics, |clean| {
                let (noise, keys) = window.engine.sensor_noise(&state.noise_keys)?;
                Ok(((&clean + noise)?, keys))
            })
    }

    fn truncation(
        _: &TrackingTask,
        reached: &WindowState<Self>,
        clip_end: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let truncated = clip_end.maximum(&reached.steps.ge(500u32)?)?;
        Ok((truncated.clone(), truncated))
    }

    fn splice(
        done: &Tensor,
        reset: &WindowState<Self>,
        mut reached: WindowState<Self>,
    ) -> Result<WindowState<Self>> {
        reached.frames = done.where_cond(&reset.frames, &reached.frames)?;
        reached.steps = done.where_cond(&reset.steps, &reached.steps)?;
        reached.noise_keys = choose(done, &reset.noise_keys, &reached.noise_keys)?;
        splice_tensors(done, reset, &mut reached)?;
        Ok(reached)
    }

    fn finish(
        state: WindowState<Self>,
        frames: Vec<Self>,
        bootstrap: Vec<Tensor>,
    ) -> Result<(State, Vec<u32>, Vec<bool>)> {
        let reached = Tensor::cat(&frames, 0)?;
        let flags = Tensor::stack(&bootstrap, 0)?
            .max(1)?
            .to_dtype(candle_core::DType::U32)?;
        let keys = state.noise_keys.flatten_all()?;
        let packed = Tensor::cat(&[&reached, &state.frames, &state.steps, &keys, &flags], 0)?
            .to_device(&candle_core::Device::Cpu)?;
        let t = reached.elem_count();
        let n = state.qpos.dim(0)?;
        let state = state.with_metadata(
            packed.narrow(0, t, n)?.to_vec1()?,
            packed.narrow(0, t + n, n)?.to_vec1()?,
            nabla_engine::unpack_sensor_keys(
                &packed.narrow(0, t + 2 * n, 2 * n)?.reshape((n, 2))?,
            )?,
        );
        let bootstrap = packed
            .narrow(0, t + 4 * n, flags.elem_count())?
            .to_vec1::<u32>()?
            .into_iter()
            .map(|flag| flag != 0)
            .collect();
        Ok((state, packed.narrow(0, 0, t)?.to_vec1()?, bootstrap))
    }
}
