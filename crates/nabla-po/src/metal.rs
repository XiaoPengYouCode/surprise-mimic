use candle_core::{DType, Layout, MetalStorage, Result, Shape, Tensor, backend::BackendStorage};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLCompileOptions, MTLDevice, MTLGPUFamily, MTLLanguageVersion, MTLSize};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub(super) fn supported(x: &Tensor, w: &Tensor) -> bool {
    let ([m, k], [k2, n]) = (x.dims(), w.dims()) else {
        return false;
    };
    objc2::available!(macos = 26.1)
        && x.dtype() == DType::BF16
        && w.dtype() == DType::BF16
        && k == k2
        && *k >= 32
        && *m >= 64
        && *n >= 64
        && m.checked_mul(*n).is_some_and(|v| i32::try_from(v).is_ok())
        && matrix_layout(x)
        && matrix_layout(w)
        && x.device()
            .as_metal_device()
            .is_ok_and(|dev| dev.device().as_ref().supportsFamily(MTLGPUFamily::Apple10))
}

fn matrix_layout(t: &Tensor) -> bool {
    let ([rows, cols], [sr, sc]) = (t.dims(), t.stride()) else {
        return false;
    };
    let fits = (rows - 1)
        .checked_mul(*sr)
        .zip((cols - 1).checked_mul(*sc))
        .and_then(|(a, b)| a.checked_add(b))
        .is_some_and(|v| i32::try_from(v).is_ok());
    fits && ((*sc == 1 && sr >= cols) || (*sr == 1 && sc >= rows))
}

fn pipeline(x: &MetalStorage) -> Result<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
    let device = x.device().device();
    let mut pipelines = PIPELINES
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| candle_core::Error::Msg("M5 pipeline cache poisoned".into()))?;
    if let Some(p) = pipelines.get(&device.registry_id()) {
        return Ok(p.clone());
    }
    let opt = MTLCompileOptions::new();
    opt.setLanguageVersion(MTLLanguageVersion::Version4_0);
    let lib = device
        .new_library_with_source(include_str!("metal/gemm.metal"), Some(&opt))
        .map_err(candle_core::Error::wrap)?;
    let p = device
        .new_compute_pipeline_state_with_function(
            &lib.get_function("nabla_bf16_gemm", None)
                .map_err(candle_core::Error::wrap)?,
        )
        .map_err(candle_core::Error::wrap)?;
    pipelines.insert(device.registry_id(), p.clone());
    Ok(p)
}

pub(super) fn gemm(
    x: &MetalStorage,
    a: &Layout,
    w: &MetalStorage,
    b: &Layout,
) -> Result<(MetalStorage, Shape)> {
    let (m, k) = a.shape().dims2()?;
    let (_, n) = b.shape().dims2()?;
    let raw = [
        m,
        n,
        k,
        a.stride()[0],
        a.stride()[1],
        b.stride()[0],
        b.stride()[1],
    ];
    let mut params = [0i32; 7];
    for (p, v) in params.iter_mut().zip(raw) {
        *p = i32::try_from(v).map_err(candle_core::Error::wrap)?;
    }
    let d = x.device();
    let output = d.new_buffer(m * n, DType::BF16, "nabla-m5-gemm")?;
    let p = pipeline(x)?;
    let guard = d.command_encoder()?;
    let enc = guard.as_ref();
    enc.set_compute_pipeline_state(&p);
    enc.set_input_buffer(0, Some(x.buffer()), a.start_offset() * 2);
    enc.set_input_buffer(1, Some(w.buffer()), b.start_offset() * 2);
    enc.set_output_buffer(2, Some(&output), 0);
    enc.set_bytes(3, &params);
    enc.dispatch_thread_groups(
        MTLSize {
            width: n.div_ceil(64),
            height: m.div_ceil(64),
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        MetalStorage::new(output, d.clone(), m * n, DType::BF16),
        (m, n).into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::matmul;
    use candle_core::{Device, Var};
    use std::time::Instant;

    fn values(r: usize, c: usize, d: &Device) -> Result<Tensor> {
        let data = (0..r * c)
            .map(|i| (((i * 13 + i / 17) % 23) as f32 - 11.) / 16.)
            .collect();
        Tensor::from_vec(data, (r, c), d)?.to_dtype(DType::BF16)
    }

    #[test]
    fn m5_shapes_strides_and_both_gradients() -> Result<()> {
        let d = Device::new_metal(0)?;
        let a_base = Var::from_tensor(&values(128, 528, &d)?)?;
        let b_base = Var::from_tensor(&values(64, 512, &d)?)?;
        let a = a_base.narrow(1, 8, 512)?;
        let b = b_base.t()?;
        assert_eq!(a.layout().start_offset(), 8);
        assert_eq!(a.stride(), [528, 1]);
        assert_eq!(b.stride(), [1, 512]);
        if !supported(&a, &b) {
            return Ok(());
        }
        let y = matmul(&a, &b)?;
        let reference = a.contiguous()?.matmul(&b.contiguous()?)?;
        let target = values(128, 64, &d)?;
        let grads = y
            .mul(&target)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .backward()?;
        let expected = reference
            .mul(&target)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .backward()?;
        for (label, native, baseline) in [
            ("value", &y, &reference),
            (
                "dx",
                grads.get(&a_base).unwrap(),
                expected.get(&a_base).unwrap(),
            ),
            (
                "dw",
                grads.get(&b_base).unwrap(),
                expected.get(&b_base).unwrap(),
            ),
        ] {
            let error = native
                .to_dtype(DType::F32)?
                .sub(&baseline.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(error, 0., "{label}");
        }
        Ok(())
    }

    fn assert_exact(lhs: &Tensor, rhs: &Tensor, operation: &str) -> Result<()> {
        let difference = lhs
            .to_dtype(DType::F32)?
            .sub(&rhs.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(difference, 0., "{operation}");
        Ok(())
    }

    fn strided_operand(
        rows: usize,
        cols: usize,
        transposed: bool,
        d: &Device,
    ) -> Result<(Var, Tensor)> {
        let (r, c) = if transposed {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let backing = Var::from_tensor(&values(r + 2, c + 9, d)?)?;
        let view = backing.narrow(0, 1, r)?.narrow(1, 3, c)?;
        let view = if transposed { view.t()? } else { view };
        assert_eq!(view.layout().start_offset() % 2, 1);
        Ok((backing, view))
    }

    #[test]
    fn partial_m5_tiles_support_offset_views_and_both_adjoints() -> Result<()> {
        let d = Device::new_metal(0)?;
        let probe = values(64, 64, &d)?;
        if !supported(&probe, &probe) {
            return Ok(());
        }
        for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
            let (xa, a) = strided_operand(65, 83, ta, &d)?;
            let (xb, b) = strided_operand(83, 129, tb, &d)?;
            assert!(supported(&a, &b));
            let y = matmul(&a, &b)?;
            let reference = a.contiguous()?.matmul(&b.contiguous()?)?;
            assert_exact(&y, &reference, "forward: rectangular corner")?;
            let cot = values(65, 129, &d)?;
            assert!(supported(&a.t()?, &cot));
            assert!(supported(&cot, &b.t()?));
            let vjp = |output: &Tensor| {
                output
                    .mul(&cot)?
                    .to_dtype(DType::F32)?
                    .sum_all()?
                    .backward()
            };
            let fast = vjp(&y)?;
            let old = vjp(&reference)?;
            assert_exact(
                fast.get(&xa).unwrap(),
                old.get(&xa).unwrap(),
                "dA: offset view",
            )?;
            assert_exact(
                fast.get(&xb).unwrap(),
                old.get(&xb).unwrap(),
                "dB: offset view",
            )?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "M5 policy and critic gradients at the production 4096-row chunk"]
    fn m5_gradient_edges_at_training_shapes() -> Result<()> {
        let d = Device::new_metal(0)?;
        for (input, output, needs_dx) in [(680, 2048, false), (968, 2048, true), (825, 256, false)]
        {
            let x = values(4096, input, &d)?;
            let x = if needs_dx {
                Var::from_tensor(&x)?.into_inner()
            } else {
                x
            };
            let w = Var::from_tensor(&values(input, output, &d)?)?;
            let cot = values(4096, output, &d)?;
            assert!(supported(&x.t()?, &cot));
            let out = matmul(&x, &w)?;
            let reference = x.matmul(&w)?;
            assert_exact(&out, &reference, "forward")?;
            let vjp = |output: &Tensor| {
                output
                    .mul(&cot)?
                    .to_dtype(DType::F32)?
                    .sum_all()?
                    .backward()
            };
            let fast = vjp(&out)?;
            let old = vjp(&reference)?;
            assert_exact(
                fast.get(&w).unwrap(),
                old.get(&w).unwrap(),
                "dW: transposed lhs",
            )?;
            if needs_dx {
                assert!(supported(&cot, &w.t()?));
                assert_exact(
                    fast.get(&x).unwrap(),
                    old.get(&x).unwrap(),
                    "dX: transposed rhs",
                )?;
            } else {
                assert!(fast.get(&x).is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn critic_odd_inner_dimension_matches_cpu_fp32_accumulation() -> Result<()> {
        let d = Device::new_metal(0)?;
        let a = values(64, 825, &Device::Cpu)?;
        let b = values(825, 64, &Device::Cpu)?;
        let (ag, bg) = (a.to_device(&d)?, b.to_device(&d)?);
        if !supported(&ag, &bg) {
            return Ok(());
        }
        let gpu = matmul(&ag, &bg)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        let cpu = a
            .to_dtype(DType::F32)?
            .matmul(&b.to_dtype(DType::F32)?)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        assert_eq!(gpu.sub(&cpu)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    }

    #[test]
    fn mixed_mantissas_match_a_float_accumulator_with_bf16_rounding() -> Result<()> {
        let d = Device::new_metal(0)?;
        let a = Tensor::randn(0f32, 0.1, (128, 968), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let b = Tensor::randn(0f32, 0.1, (968, 256), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let (ag, bg) = (a.to_device(&d)?, b.to_device(&d)?);
        if !supported(&ag, &bg) {
            return Ok(());
        }
        let cpu = a
            .to_dtype(DType::F32)?
            .matmul(&b.to_dtype(DType::F32)?)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let y = matmul(&ag, &bg)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        let err = y.sub(&cpu)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let norm = cpu.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let changed = y
            .ne(&cpu)?
            .to_dtype(DType::F32)?
            .mean_all()?
            .to_scalar::<f32>()?;
        eprintln!(
            "relative L2 {:.6}, differing BF16 values {:.4}%",
            (err / norm).sqrt(),
            100. * changed
        );
        assert!((err / norm).sqrt() < 0.001);
        Ok(())
    }

    #[test]
    #[ignore = "short M5 Metal timing check"]
    fn timings() -> Result<()> {
        let d = Device::new_metal(0)?;
        for (m, k, n, orientation) in [
            (1024, 2048, 1024, "nn"),
            (2048, 680, 2048, "nn"),
            (1024, 1024, 2048, "nt"),
            (2048, 1024, 1024, "tn"),
            (2048, 968, 2048, "nn"),
            (1024, 825, 256, "nn"),
            (680, 4096, 2048, "tn"),
            (968, 4096, 2048, "tn"),
            (4096, 2048, 968, "nt"),
            (825, 4096, 256, "tn"),
        ] {
            let a = if orientation == "tn" {
                values(k, m, &d)?.t()?
            } else {
                values(m, k, &d)?
            };
            let b = if orientation == "nt" {
                values(n, k, &d)?.t()?
            } else {
                values(k, n, &d)?
            };
            assert!(supported(&a, &b));
            for fast in [false, true] {
                let exec = || if fast { matmul(&a, &b) } else { a.matmul(&b) };
                let _ = exec()?;
                d.synchronize()?;
                let mut ms = Vec::new();
                for _ in 0..3 {
                    let now = Instant::now();
                    let y = exec()?;
                    d.synchronize()?;
                    ms.push(now.elapsed().as_secs_f64() * 1000.);
                    std::hint::black_box(y);
                }
                ms.sort_by(f64::total_cmp);
                eprintln!(
                    "{m}x{k}x{n} {orientation} {} {:.3}ms",
                    if fast { "MPP" } else { "Candle" },
                    ms[1]
                );
            }
        }
        Ok(())
    }
}
