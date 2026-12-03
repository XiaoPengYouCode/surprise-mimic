use super::*;
use candle_core::{Device, Var};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

fn close(x: &Tensor, values: &[f32]) -> Result<()> {
    let xs = x.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(xs.len(), values.len());
    for (a, b) in xs.iter().zip(values) {
        assert!((a - b).abs() < 2e-5, "{a} != {b}");
    }
    Ok(())
}

fn input(device: &Device) -> Result<Tensor> {
    Tensor::new(
        &[[
            2_f32,
            -1.,
            1.,
            FRAC_1_SQRT_2,
            0.,
            0.,
            FRAC_1_SQRT_2,
            0.2 + FRAC_PI_2,
            1.,
            2.,
            3.,
            0.,
            0.,
            0.3,
            2.,
        ]],
        device,
    )
}

#[test]
fn world_error_keeps_each_trajectory_and_time_index() -> Result<()> {
    let d = &Device::Cpu;
    let model = GenCoord::new(1, 0.02, 4)?;
    let full = input(d)?.reshape((1, 1, 15))?.repeat((2, 2, 1))?;
    let target = model.represent(&full)?;
    let dx = Var::from_tensor(&Tensor::from_slice(&[0f32, 1., 2., 3.], (2, 2, 1), d)?)?;
    let predicted = State {
        aux: Tensor::cat(
            &[
                (part(&target.aux, 0, 1)? + (dx.as_tensor() * 0.01)?)?,
                part(&target.aux, 1, 6)?,
            ],
            D::Minus1,
        )?,
        rep: target.rep.clone(),
    };
    let error = graph::world_error(
        &graph::Candle,
        &predicted.aux,
        &predicted.rep,
        &target.aux,
        &target.rep,
        1,
    )?;
    assert_eq!(error.dims(), [2, 2, 1]);
    close(&error, &[0., 1. / 14., 4. / 14., 9. / 14.])?;
    let loss = model.world_loss(&predicted, &target)?;
    close(&loss, &[0.25])?;
    close(
        loss.backward()?.get(&dx).unwrap(),
        &[0., 1. / 28., 2. / 28., 3. / 28.],
    )?;
    Ok(())
}

#[test]
fn state_updates_and_losses_reject_mismatched_batches() -> Result<()> {
    let model = GenCoord::new(1, 0.02, 4)?;
    let full = input(&Device::Cpu)?;
    let predicted = model.represent(&full.repeat((2, 1))?)?;
    let target = model.represent(&full)?;
    assert!(model.world_loss(&predicted, &target).is_err());
    let delta = Tensor::zeros((1, 7), candle_core::DType::F32, &Device::Cpu)?;
    assert!(model.apply_prediction(&predicted, &delta).is_err());
    Ok(())
}

#[test]
fn integration_and_bryson_loss_match_analytic_reference() -> Result<()> {
    let d = Device::Cpu;
    let model = GenCoord::new(1, 0.02, 4)?;
    let full = input(&d)?;
    let initial = model.represent(&full)?;
    close(
        &initial.rep,
        &[
            1.,
            0.,
            0.,
            -1.,
            2.,
            -1.,
            3.,
            0.,
            0.,
            0.3,
            0.2 + FRAC_PI_2,
            2.,
        ],
    )?;
    close(
        &model.reconstruct(&initial)?,
        &full.flatten_all()?.to_vec1::<f32>()?,
    )?;
    let delta = Tensor::new(&[[0.4f32, 0.2, -0.6, 0., 0., 0.4, 1.6]], &d)?;
    let predicted = model.apply_prediction(&initial, &delta)?;
    let angle = FRAC_PI_2 + (0.3 + 0.625 * 0.4) * 0.02;
    let expected = [
        2. + 0.02 * (1. - 0.625 * 0.2),
        -1. + 0.02 * (2. + 0.625 * 0.4),
        1. + 0.02 * (3. - 0.625 * 0.6),
        (angle / 2.).cos(),
        0.,
        0.,
        (angle / 2.).sin(),
        0.2 + FRAC_PI_2 + 0.02 * (2. + 0.625 * 1.6),
        0.8,
        2.4,
        2.4,
        0.,
        0.,
        0.7,
        3.6,
    ];
    close(&model.reconstruct(&predicted)?, &expected)?;
    let different = Tensor::new(
        &[[
            2.1f32,
            -1.,
            1.,
            1.,
            0.,
            0.,
            0.,
            0.2 + FRAC_PI_2 + 0.2,
            1.,
            2.,
            3.,
            0.,
            0.,
            0.3,
            3.,
        ]],
        &d,
    )?;
    let loss = model
        .world_loss(&model.represent(&different)?, &initial)?
        .to_scalar::<f32>()?;
    let expected = (0.1_f64.powi(2) / 0.01_f64.powi(2)
        + 2. / 0.02_f64.powi(2)
        + 4.
        + 1. / (314_f64 / 100.).powi(2))
        / 14.;
    assert!((f64::from(loss) - expected).abs() < 0.0002);
    Ok(())
}

fn fixture(device: &Device) -> anyhow::Result<()> {
    let xml = r#"<mujoco><compiler angle="radian"/><worldbody><body name="root"><freejoint/><body name="arm" pos="1 0 0"><joint name="elbow" axis="0 0 1" pos=".25 0 0" ref=".2"/><body name="tip" pos="1 0 0"/></body></body></worldbody></mujoco>"#;
    let model = mjcf_rs::Model::from_str(xml, ".")?;
    let fk = Kinematics::from_model(&model, &["elbow"], &["root", "tip", "arm"], device)?;
    let gen_coord = GenCoord::new(1, 0.02, 4)?;
    let x = Var::from_tensor(&input(device)?)?;
    let state = gen_coord.represent(&x)?;
    let body = fk.world_frame_bodies(&state)?;
    close(
        &body.position,
        &[2., -1., 1., 1.25, 0.25, 1., 2.25, 0.25, 1.],
    )?;
    close(
        &body.linear_velocity,
        &[1., 2., 3., 0.625, 0.275, 3., 0.625, 2.575, 3.],
    )?;
    close(
        &body.angular_velocity,
        &[0., 0., 0.3, 0., 0., 2.3, 0., 0., 2.3],
    )?;
    close(
        &body.rotation.narrow(1, 1, 1)?,
        &[-1., 0., 0., 0., -1., 0., 0., 0., 1.],
    )?;
    let tip_y = body.position.narrow(1, 1, 1)?.narrow(2, 1, 1)?.sum_all()?;
    let grads = tip_y.backward()?;
    let grad = grads.get(&x).expect("tip pose depends on hinge angle");
    close(&grad.narrow(1, 7, 1)?, &[-0.75])?;
    let delta = Var::zeros((1, 7), candle_core::DType::F32, device)?;
    let imagined = gen_coord.apply_prediction(&state, &delta)?;
    let objective = fk.world_frame_bodies(&imagined)?.position.sum_all()?;
    let gradients = objective.backward()?;
    let grad = gradients
        .get(&delta)
        .expect("predicted velocity changes the next pose")
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(grad.iter().all(|x| x.is_finite()));
    assert!(grad.iter().any(|x| x.abs() > 1e-4));
    Ok(())
}

#[test]
fn floating_hinge_and_offset_tip_have_world_twists_and_gradients() -> anyhow::Result<()> {
    fixture(&Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_matches_analytic_cpu_fixture() -> anyhow::Result<()> {
    fixture(&Device::new_metal(0)?)
}
