use super::*;
use anyhow::Context;
use nabla_mimic::MotionLibrary;
use std::path::PathBuf;
use std::sync::Arc;

#[test]
#[ignore = "requires LAFAN1_G1_DIR, a trained NABLA_TEST_LEARNER and an Apple Metal GPU"]
fn window_encoder_matches_stepwise_rollout_across_resets() -> Result<()> {
    let data = std::env::var_os("LAFAN1_G1_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data"));
    let checkpoint = std::env::var_os("NABLA_TEST_LEARNER")
        .context("set NABLA_TEST_LEARNER to a trained full checkpoint's learner.safetensors")?;
    let d = Device::new_metal(0)?;
    let engine = Arc::new(Engine::new(&d)?);
    let task = TrackingTask::new(MotionLibrary::load(&data)?, &d)?.with_engine(engine.clone());
    let learner = Learner::load(checkpoint, &d)?;
    let window = Window {
        engine: &engine,
        task: &task,
        learner: &learner,
    };

    let clips = &task.library().clips;
    let walk = |name: &str| {
        clips
            .iter()
            .find(|c| c.name == name)
            .context("missing walking clip")
    };
    let walking = walk("walk1_subject1")?.start + 123;
    let left = walk("walk1_subject2")?;
    let left_end = left.start + left.frames - 1;
    let right = walk("walk1_subject5")?;
    let right_end = right.start + right.frames - 1;
    let fresh = walk("walk2_subject1")?.start + 321;
    let mut reset_rng = ChaCha8Rng::seed_from_u64(73);
    let mut state = task.reset(
        &[walking, walking, left_end - 1, right_end - 2],
        Mode::Eval,
        &mut reset_rng,
    )?;
    state.steps[1] = 499;
    let reset = task.reset(
        &[fresh, left_end - 1, right_end - 2, fresh],
        Mode::Eval,
        &mut reset_rng,
    )?;

    let mut rng = ChaCha8Rng::seed_from_u64(41);
    let mut other_rng = rng.clone();
    let reference = window.run_encoded(state.clone(), &reset, 3, &mut rng, false)?;
    let encoded = window.run_encoded(state, &reset, 3, &mut other_rng, true)?;
    assert_eq!(rng.random::<u64>(), other_rng.random::<u64>());
    assert_eq!(
        reference.frames,
        [
            walking + 1,
            walking + 1,
            left_end,
            right_end - 1,
            walking + 2,
            left_end,
            right_end - 1,
            right_end,
            walking + 3,
            left_end,
            right_end,
            fresh + 1,
        ]
    );
    assert_eq!(reference.frames, encoded.frames);
    let old = &reference.batch;
    let new = &encoded.batch;
    assert_eq!(
        old.done.to_vec2::<u8>()?,
        [[0, 1, 1, 0], [0, 1, 0, 1], [0, 1, 1, 0]]
    );
    assert_eq!(old.done.to_vec2::<u8>()?, new.done.to_vec2::<u8>()?);
    assert_eq!(old.terminal.to_vec2::<u8>()?, new.terminal.to_vec2::<u8>()?);
    assert_eq!(reference.state.frames, encoded.state.frames);
    assert_eq!(reference.state.steps, encoded.state.steps);
    assert_eq!(reference.state.noise_keys, encoded.state.noise_keys);
    ensure!(
        old.action.abs()?.max_all()?.to_scalar::<f32>()? > 1e-3,
        "actor head must be trained"
    );
    ensure!(
        old.raw_loss_action_grad
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            > 1e-6,
        "action cotangent must be nonzero"
    );
    let o = &reference.state;
    let n = &encoded.state;
    let mut mismatches = Vec::new();
    for (name, lhs, rhs) in [
        ("action", &old.action, &new.action),
        (
            "action cotangent",
            &old.raw_loss_action_grad,
            &new.raw_loss_action_grad,
        ),
        ("history", &old.history, &new.history),
        ("goal", &old.goal, &new.goal),
        ("critic pre", &old.critic_pre, &new.critic_pre),
        ("critic post", &old.critic_post, &new.critic_post),
        ("reward", &old.reward, &new.reward),
        ("next value", &old.next_value, &new.next_value),
        ("qpos", &o.qpos, &n.qpos),
        ("qvel", &o.qvel, &n.qvel),
        ("warm", &o.warm, &n.warm),
        ("last history", &o.history, &n.history),
        ("previous", &o.previous, &n.previous),
        ("friction", &o.friction, &n.friction),
        ("com", &o.com, &n.com),
        ("bias", &o.bias, &n.bias),
    ] {
        assert_eq!(lhs.dims(), rhs.dims(), "{name}");
        assert_eq!(lhs.dtype(), rhs.dtype(), "{name}");
        let delta = lhs
            .to_dtype(DType::F32)?
            .sub(&rhs.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        if delta != 0. {
            mismatches.push(format!("{name} {delta:e}"));
        }
    }
    if reference.loss != encoded.loss {
        mismatches.push(format!("loss {:e}", (reference.loss - encoded.loss).abs()));
    }
    ensure!(
        mismatches.is_empty(),
        "maximum absolute differences: {}",
        mismatches.join(", ")
    );
    Ok(())
}
