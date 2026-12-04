use std::{cell::RefCell, sync::Arc};

use candle_core::{
    CpuStorage, CustomOp3, DType, Error, Layout, MetalDevice, MetalStorage, Result, Shape, Storage,
    Tensor, backend::BackendStorage, op::BackpropOp,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLCompileOptions, MTLSize};

struct Program {
    fwd: ComputePipeline,
    bwd: ComputePipeline,
    params: ComputePipeline,
    live_median: ComputePipeline,
}

thread_local! {
    static PROGRAM: RefCell<Option<(MetalDevice, Arc<Program>)>> = const { RefCell::new(None) };
}

fn program(d: &MetalDevice) -> Result<Arc<Program>> {
    PROGRAM.with_borrow_mut(|cached| -> Result<_> {
        if let Some((dev, p)) = cached
            && dev.id() == d.id()
        {
            return Ok(Arc::clone(p));
        }
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let lib = d
            .device()
            .new_library_with_source(
                concat!(
                    include_str!("../kernels/activation.metal"),
                    "\n",
                    include_str!("../kernels/median.metal")
                ),
                Some(&options),
            )
            .map_err(Error::wrap)?;
        let make = |name| -> Result<_> {
            let f = lib.get_function(name, None).map_err(Error::wrap)?;
            d.device()
                .new_compute_pipeline_state_with_function(&f)
                .map_err(Error::wrap)
        };
        let program = Arc::new(Program {
            fwd: make("ln_silu")?,
            bwd: make("ln_silu_vjp")?,
            params: make("ln_silu_params")?,
            live_median: make("live_median_scales")?,
        });
        *cached = Some((d.clone(), program.clone()));
        Ok(program)
    })
}

pub(crate) fn live_median_scales(norms: &Tensor) -> Result<Tensor> {
    if norms.dtype() != DType::F32 || norms.dims() != [crate::WORLDS] || !norms.is_contiguous() {
        candle_core::bail!("expected 2048 contiguous FP32 norms")
    }
    let dev = norms.device().as_metal_device()?;
    let program = program(dev)?;
    let output = empty(dev, 2048)?;
    let (input, layout) = norms.storage_and_layout();
    let Storage::Metal(input) = &*input else {
        candle_core::bail!("expected Metal norms")
    };
    let guard = dev.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&program.live_median);
    encoder.set_input_buffer(0, Some(input.buffer()), layout.start_offset() * 4);
    encoder.set_output_buffer(1, Some(output.buffer()), 0);
    encoder.dispatch_thread_groups(size(1), size(256));
    Ok(tensor(output, 2048))
}

pub(crate) fn apply(h: &Tensor, gain: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let program = program(h.device().as_metal_device()?)?;
    h.contiguous()?.apply_op3(
        &gain.contiguous()?,
        &bias.contiguous()?,
        Activation(program),
    )
}

struct Activation(Arc<Program>);

fn empty(dev: &MetalDevice, size: usize) -> Result<MetalStorage> {
    let buf = dev.new_buffer(size, DType::F32, "Nabla activation")?;
    Ok(MetalStorage::new(buf, dev.clone(), size, DType::F32))
}

fn tensor(storage: MetalStorage, shape: impl Into<Shape>) -> Tensor {
    Tensor::from_storage(Storage::Metal(storage), shape, BackpropOp::none(), false)
}

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

impl CustomOp3 for Activation {
    fn name(&self) -> &'static str {
        "ln1p-silu"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal operation on CPU")
    }

    fn metal_fwd(
        &self,
        h: &MetalStorage,
        l: &Layout,
        g: &MetalStorage,
        lg: &Layout,
        b: &MetalStorage,
        lb: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (rows, width) = l.shape().dims2()?;
        let dev = h.device();
        let out = empty(dev, rows * width)?;
        let guard = dev.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(&self.0.fwd);
        for (i, (s, l)) in [(h, l), (g, lg), (b, lb)].into_iter().enumerate() {
            enc.set_input_buffer(i, Some(s.buffer()), l.start_offset() * 4);
        }
        enc.set_output_buffer(3, Some(out.buffer()), 0);
        enc.set_bytes(4, &u32::try_from(width).map_err(Error::wrap)?);
        enc.dispatch_thread_groups(size(rows), size(256));
        Ok((out, l.shape().clone()))
    }

    fn bwd(
        &self,
        h: &Tensor,
        g: &Tensor,
        b: &Tensor,
        _: &Tensor,
        cot: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let cot = cot.contiguous()?;
        let dev = h.device().as_metal_device()?;
        let (rows, width) = h.dims2()?;
        let train = g.track_op() || b.track_op();
        let dx = empty(dev, rows * width)?;
        let partial = empty(dev, if train { 2 * rows * width } else { 2 })?;
        let w = u32::try_from(width).map_err(Error::wrap)?;
        let n = u32::try_from(rows).map_err(Error::wrap)?;
        {
            let guard = dev.command_encoder()?;
            let enc = guard.as_ref();
            enc.set_compute_pipeline_state(&self.0.bwd);
            for (i, t) in [h, g, b, &cot].into_iter().enumerate() {
                let (s, l) = t.storage_and_layout();
                let Storage::Metal(s) = &*s else {
                    candle_core::bail!("expected Metal storage")
                };
                enc.set_input_buffer(i, Some(s.buffer()), l.start_offset() * 4);
            }
            enc.set_output_buffer(4, Some(dx.buffer()), 0);
            enc.set_output_buffer(5, Some(partial.buffer()), 0);
            enc.set_bytes(6, &[w, u32::from(train)]);
            enc.dispatch_thread_groups(size(rows), size(256));
        }
        let dx = h.track_op().then(|| tensor(dx, (rows, width)));
        if !train {
            return Ok((dx, None, None));
        }
        let dg = empty(dev, width)?;
        let db = empty(dev, width)?;
        {
            let guard = dev.command_encoder()?;
            let enc = guard.as_ref();
            enc.set_compute_pipeline_state(&self.0.params);
            enc.set_input_buffer(0, Some(partial.buffer()), 0);
            enc.set_output_buffer(1, Some(dg.buffer()), 0);
            enc.set_output_buffer(2, Some(db.buffer()), 0);
            enc.set_bytes(3, &[w, n]);
            enc.dispatch_thread_groups(size(width.div_ceil(32)), size(256));
        }
        Ok((
            dx,
            g.track_op().then(|| tensor(dg, width)),
            b.track_op().then(|| tensor(db, width)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::reference_activation;
    use candle_core::{Device, Var};
    use std::time::Instant;

    #[test]
    #[ignore = "requires an Apple Metal GPU"]
    fn compare_activation_on_metal() -> Result<()> {
        let d = Device::new_metal(0)?;
        for (rows, width) in [(37, 128), (1024, 2048)] {
            let values = (0..rows * width)
                .map(|i| ((i as f32 * 0.013).sin() + (i as f32 * 0.123).cos()) * 1.1)
                .collect::<Vec<_>>();
            let h = Var::from_vec(values, (rows, width), &d)?;
            let g = Var::from_tensor(&Tensor::arange(0., width as f32, &d)?.affine(0.001, 0.4)?)?;
            let b = Var::from_tensor(&Tensor::arange(0., width as f32, &d)?.affine(-0.001, 0.5)?)?;
            let cot = h.as_detached_tensor().affine(0.24, -0.1)?.cos()?;
            let run = |f: fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor>| -> Result<_> {
                let y = f(&h, &g, &b)?;
                let grads = (&y * &cot)?.sum_all()?.backward()?;
                Ok([
                    y,
                    grads.get(&h).unwrap().clone(),
                    grads.get(&g).unwrap().clone(),
                    grads.get(&b).unwrap().clone(),
                ])
            };
            let gold = run(reference_activation)?;
            let got = run(apply)?;
            let mut errors = Vec::new();
            for (i, (a, z)) in got.iter().zip(&gold).enumerate() {
                let diff = (a - z)?;
                let rel = (diff.sqr()?.sum_all()? / z.sqr()?.sum_all()?.maximum(1e-20f32)?)?
                    .sqrt()?
                    .to_scalar::<f32>()?;
                errors.push(rel);
                assert!(rel < 1e-4, "{i} {rows}x{width} rel L2 {rel}");
            }
            let mut timings = [Vec::new(), Vec::new()];
            for pass in 0..6 {
                for k in [pass % 2, 1 - pass % 2] {
                    d.synchronize()?;
                    let tic = Instant::now();
                    crate::scoped(|| run([reference_activation, apply][k]))?;
                    d.synchronize()?;
                    timings[k].push(tic.elapsed().as_secs_f64() * 1000.);
                }
            }
            for samples in &mut timings {
                samples.sort_by(f64::total_cmp);
            }
            eprintln!(
                "{rows}x{width}: rel L2 (out,dx,dg,db) {errors:?}, median ms reference {:.3} fused {:.3}",
                timings[0][3], timings[1][3]
            );
        }
        Ok(())
    }
}
