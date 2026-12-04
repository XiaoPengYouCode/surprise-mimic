use crate::optim::fraction;
use candle_core::{DType, Device, Result, Tensor};

pub fn clip_cotangents(rows: &Tensor) -> Result<Tensor> {
    rows.dims2()?;
    if rows.dtype() != DType::F32 {
        candle_core::bail!("action cotangents must be FP32")
    }
    let norms = rows.sqr()?.sum(1)?.sqrt()?;
    #[cfg(all(target_os = "macos", feature = "fused-activation"))]
    if !rows.track_op() && norms.device().is_metal() && norms.elem_count() == crate::WORLDS {
        let scale = crate::activation::live_median_scales(&norms)?;
        return rows.broadcast_mul(&scale.unsqueeze(1)?);
    }
    let mut live: Vec<_> = norms
        .to_vec1::<f32>()?
        .into_iter()
        .filter(|x| *x > 0.)
        .collect();
    if live.is_empty() {
        return Ok(rows.clone());
    }
    let mid = live.len() / 2;
    let median = *live.select_nth_unstable_by(mid, f32::total_cmp).1;
    let median = if live.len().is_multiple_of(2) {
        (median
            + live[..mid]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max))
            * 0.5
    } else {
        median
    };
    let cap = 3. * median;
    if !cap.is_finite() {
        return Ok(rows.clone());
    }
    let scale = (norms + 1e-30)?
        .recip()?
        .affine(f64::from(cap), 0.)?
        .minimum(1f32)?;
    rows.broadcast_mul(&scale.unsqueeze(1)?)
}

pub fn td_lambda(r: &Tensor, term: &Tensor, done: &Tensor, v2: &Tensor) -> Result<Tensor> {
    let (h, n) = r.dims2()?;
    if h == 0 || n == 0 || [term, done, v2].iter().any(|t| t.dims() != r.dims()) {
        candle_core::bail!("TD(lambda) requires matching nonempty time-major windows")
    }
    let mut next = v2.get(h - 1)?;
    let mut targets = Vec::with_capacity(h);
    for t in (0..h).rev() {
        let v = v2.get(t)?;
        let boot = (v.affine(0.05, 0.)? + done.get(t)?.where_cond(&v, &next)?.affine(0.95, 0.)?)?;
        let keep = term.get(t)?.to_dtype(DType::F32)?.affine(-0.99, 0.99)?;
        next = (r.get(t)? + (&boot * &keep)?)?;
        targets.push(next.clone());
    }
    targets.reverse();
    Tensor::stack(&targets, 0)
}

pub(crate) fn action_targets(
    actions: &Tensor,
    grads: &Tensor,
    scale: &Tensor,
    update: u32,
) -> Result<(Tensor, Tensor)> {
    let (rows, joints) = actions.dims2()?;
    if grads.dims() != actions.dims() || scale.dims() != [joints] {
        candle_core::bail!("invalid action-target dimensions")
    }
    let g = grads.neg()?;
    let finite = g.abs()?.le(f32::MAX)?;
    let g = finite.where_cond(&g, &g.zeros_like()?)?;
    let live = g.sqr()?.sum(1)?.gt(0f32)?.to_dtype(DType::F32)?;
    let g = clip_cotangents(&g)?;
    let cnt = live.sum_all()?.maximum(1f32)?.affine(joints as f64, 0.)?;
    let ss = g.broadcast_mul(scale)?.sqr()?.sum_all()?;
    let rms = ((ss / cnt)? + 1e-30)?.sqrt()?;
    let delta = 0.03 * fraction(f64::from(update), 0.3);
    let target = (actions + g.broadcast_div(&rms)?.affine(delta, 0.)?)?;
    debug_assert_eq!(target.dims(), [rows, joints]);
    Ok((target, live))
}

pub(crate) fn indices(v: &[u32], d: &Device) -> Result<Tensor> {
    Tensor::from_slice(v, v.len(), d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_rejects_non_fp32_or_non_matrix_input() -> Result<()> {
        let host = Device::Cpu;
        assert!(clip_cotangents(&Tensor::zeros((2048, 1), DType::BF16, &host)?).is_err());
        assert!(clip_cotangents(&Tensor::zeros((1024, 1, 2), DType::F32, &host)?).is_err());
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "fused-activation"))]
    #[test]
    #[ignore = "requires Metal"]
    fn clipping_preserves_row_norm_derivatives() -> Result<()> {
        let mut data = vec![1f32; crate::WORLDS * 2];
        data[0] = 100.;
        let row_grad = |device: &Device| -> Result<Vec<f32>> {
            let v = candle_core::Var::from_vec(data.clone(), (crate::WORLDS, 2), device)?;
            let g = clip_cotangents(&v)?
                .narrow(0, 0, 1)?
                .sum_all()?
                .backward()?;
            g.get(&v)
                .expect("row gradient")
                .narrow(0, 0, 1)?
                .flatten_all()?
                .to_vec1()
        };
        let expected = row_grad(&Device::Cpu)?;
        let actual = row_grad(&Device::new_metal(0)?)?;
        for (g, e) in actual.iter().zip(expected) {
            assert!((g - e).abs() < 1e-6);
        }
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "fused-activation"))]
    #[test]
    #[ignore = "requires Metal"]
    fn device_median_matches_nonzero_row_clipping() -> Result<()> {
        let metal = Device::new_metal(0)?;
        for positives in [0, 1, 1023, 1024, 2048] {
            let mut values = vec![0f32; 2048];
            for i in 0..positives {
                values[(i * 401) % 2048] = if i % 13 == 0 {
                    10000.
                } else {
                    (i % 97 + 1) as f32
                };
            }
            let host = Tensor::from_vec(values, (2048, 1), &Device::Cpu)?;
            let target = clip_cotangents(&host)?.flatten_all()?.to_vec1::<f32>()?;
            let got = clip_cotangents(&host.to_device(&metal)?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (a, b) in target.iter().zip(got) {
                assert!((a - b).abs() < 2e-5 * a.abs().max(1.));
            }
        }
        let mut values = vec![1f32; crate::WORLDS * 2];
        values[..2].copy_from_slice(&[f32::NAN, 7.]);
        let input = Tensor::from_vec(values, (crate::WORLDS, 2), &Device::Cpu)?;
        for device in [Device::Cpu, metal] {
            let first = clip_cotangents(&input.to_device(&device)?)?
                .narrow(0, 0, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(first.iter().all(|value| value.is_nan()));
        }
        Ok(())
    }

    #[test]
    fn clips_against_median_of_nonzero_rows() -> Result<()> {
        let rows = Tensor::new(
            &[[0f32, 0.], [1., 0.], [0., 2.], [0., 3.], [100., 0.]],
            &Device::Cpu,
        )?;
        let got = clip_cotangents(&rows)?.to_vec2::<f32>()?;
        assert_eq!(
            &got[..4],
            &[vec![0., 0.], vec![1., 0.], vec![0., 2.], vec![0., 3.]]
        );
        assert!((got[4][0] - 7.5000005).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn td_lambda_separates_time_limits_from_falls() -> Result<()> {
        let d = &Device::Cpu;
        let r = Tensor::new(&[[1f32, 2.], [3., 4.], [5., 6.]], d)?;
        let v = Tensor::new(&[[3f32, 1.], [5., 2.], [0.5, 4.]], d)?;
        let term = Tensor::new(&[[0u8, 0], [1, 0], [0, 0]], d)?;
        let done = Tensor::new(&[[0u8, 0], [1, 1], [0, 0]], d)?;
        let expected = Tensor::new(&[[3.97f32, 7.67369], [3., 5.98], [5.495, 9.96]], d)?;
        let err = (td_lambda(&r, &term, &done, &v)? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err < 1e-6);
        Ok(())
    }

    #[test]
    fn targets_follow_ascent_with_the_scheduled_joint_rms() -> Result<()> {
        let d = &Device::Cpu;
        let a = Tensor::zeros((4, 2), DType::F32, d)?;
        let g = Tensor::new(&[[0f32, 0.], [1., 1.], [1., 1.], [100., 100.]], d)?;
        let scale = Tensor::new(&[2f32, 0.5], d)?;
        let (t, w) = action_targets(&a, &g, &scale, 0)?;
        assert_eq!(w.to_vec1::<f32>()?, vec![0., 1., 1., 1.]);
        let z = t.to_vec2::<f32>()?;
        assert!(z[1][0] < 0.);
        assert!((z[3][0] / z[1][0] - 3.).abs() < 1e-5);
        let rms = t
            .broadcast_mul(&scale)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert!(((rms / 6.).sqrt() - 0.03).abs() < 1e-7);
        Ok(())
    }
}
