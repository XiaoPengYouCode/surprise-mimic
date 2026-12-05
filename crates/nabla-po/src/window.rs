use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};

use crate::optim::fraction;
use crate::{Error, Result};

/// Clips each row's norm to three times the median norm of nonzero rows.
pub fn clip_cotangents(rows: &Tensor<2>) -> Result<Tensor<2>> {
    if rows.dtype() != DType::F32 {
        return Err(Error::Invalid("action cotangents must be FP32".into()));
    }
    if rows.dims()[0] == 0 {
        return Ok(rows.clone());
    }
    let norms = rows.clone().square().sum_dim(1).sqrt();
    let data = norms
        .clone()
        .without_autodiff()
        .try_into_data()
        .map_err(|e| Error::TensorData(e.to_string()))?;
    let values = data
        .try_into_vec::<f32>()
        .map_err(|e| Error::TensorData(e.to_string()))?;
    let mut live: Vec<_> = values.into_iter().filter(|value| *value > 0.).collect();
    if live.is_empty() {
        return Ok(rows.clone());
    }
    let mid = live.len() / 2;
    let even = live.len().is_multiple_of(2);
    let (lower, center, _) = live.select_nth_unstable_by(mid, f32::total_cmp);
    let median = if even {
        (*center + lower.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
    } else {
        *center
    };
    let cap = 3. * median;
    if !cap.is_finite() {
        return Ok(rows.clone());
    }
    // The median is fixed for reverse mode. Keep the derivative of the row's own norm.
    let nan = norms.clone().is_nan();
    let scale = ((norms + 1e-30).recip() * cap)
        .clamp_max(1.)
        .mask_fill(nan, f32::NAN);
    Ok(rows.clone() * scale)
}

/// Computes TD(lambda) targets for a time-major window.
pub fn td_lambda(
    reward: &Tensor<2>,
    terminal: &Tensor<2, Bool>,
    done: &Tensor<2, Bool>,
    next_value: &Tensor<2>,
) -> Result<Tensor<2>> {
    let [horizon, worlds] = reward.dims();
    if horizon == 0
        || worlds == 0
        || [terminal.dims(), done.dims(), next_value.dims()]
            .iter()
            .any(|shape| *shape != reward.dims())
    {
        return Err(Error::Invalid(
            "TD(lambda) requires matching nonempty time-major windows".into(),
        ));
    }
    let row = |tensor: &Tensor<2>, time| {
        tensor
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0)
    };
    let mut next = row(next_value, horizon - 1);
    let mut targets = Vec::with_capacity(horizon);
    for time in (0..horizon).rev() {
        let value = row(next_value, time);
        let done = done
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0);
        let term = terminal
            .clone()
            .slice_dim(0, time..time + 1)
            .squeeze_dim::<1>(0)
            .float()
            .cast(DType::F32);
        let boot = value.clone() * 0.05 + next.mask_where(done, value) * 0.95;
        next = row(reward, time) + boot * (term * -0.99 + 0.99);
        targets.push(next.clone());
    }
    targets.reverse();
    Ok(Tensor::stack(targets, 0))
}

pub(crate) fn action_targets(
    actions: &Tensor<2>,
    grads: &Tensor<2>,
    scale: &Tensor<1>,
    update: u32,
) -> Result<(Tensor<2>, Tensor<1>)> {
    let [_, joints] = actions.dims();
    if grads.dims() != actions.dims() || scale.dims() != [joints] {
        return Err(Error::Invalid("invalid action-target dimensions".into()));
    }
    let g = grads.clone().neg();
    let g = g.clone().mask_fill(g.is_finite().bool_not(), 0.);
    let live = g
        .clone()
        .square()
        .sum_dim(1)
        .squeeze_dim::<1>(1)
        .greater_scalar(0.)
        .float()
        .cast(DType::F32);
    let g = clip_cotangents(&g)?;
    let n = live.clone().sum().clamp_min(1.)
        * f64::from(u32::try_from(joints).map_err(|_| Error::Invalid("too many joints".into()))?);
    let sum_square = (g.clone() * scale.clone().unsqueeze_dim(0)).square().sum();
    let rms = (sum_square / n + 1e-30).sqrt().unsqueeze_dim(0);
    let delta = 0.03 * fraction(f64::from(update), 0.3);
    Ok((actions.clone() + g / rms * delta, live))
}

pub(crate) fn indices(indices: &[u32], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(
        TensorData::new(
            indices.iter().copied().map(i64::from).collect(),
            [indices.len()],
        ),
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_and_clipping_match_reference_examples() -> Result<()> {
        let d = &Device::flex();
        let input = Tensor::from_data([[0f32, 0.], [1., 0.], [0., 2.], [0., 3.], [100., 0.]], d);
        let got = clip_cotangents(&input)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(&got[..8], &[0., 0., 1., 0., 0., 2., 0., 3.]);
        assert!((got[8] - 7.5).abs() < 1e-6);

        let action = Tensor::zeros([4, 2], d);
        let grad = Tensor::from_data([[0f32, 0.], [1., 1.], [1., 1.], [100., 100.]], d);
        let scale = Tensor::from_data([2f32, 0.5], d);
        let (target, live) = action_targets(&action, &grad, &scale, 0)?;
        assert_eq!(
            live.into_data().try_into_vec::<f32>().unwrap(),
            [0., 1., 1., 1.]
        );
        let rms = ((target.clone() * scale.unsqueeze_dim(0)).square().sum() / 6.)
            .sqrt()
            .into_scalar::<f32>();
        assert!((rms - 0.03).abs() < 1e-7);
        let target = target.into_data().try_into_vec::<f32>().unwrap();
        assert!(target[2] < 0.);
        assert!((target[6] / target[2] - 3.).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn td_lambda_matches_reference_for_falls_and_time_limits() -> Result<()> {
        let d = &Device::flex();
        let reward = Tensor::from_data([[1f32, 2.], [3., 4.], [5., 6.]], d);
        let next_value = Tensor::from_data([[3f32, 1.], [5., 2.], [0.5, 4.]], d);
        let terminal = Tensor::from_data([[false, false], [true, false], [false, false]], d);
        let done = Tensor::from_data([[false, false], [true, true], [false, false]], d);
        let got = td_lambda(&reward, &terminal, &done, &next_value)?
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (value, expected) in got.into_iter().zip([3.97, 7.67369, 3., 5.98, 5.495, 9.96]) {
            assert!((value - expected).abs() < 1e-6);
        }
        Ok(())
    }
}
