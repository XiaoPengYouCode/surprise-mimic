//! CubeCL Metal fused kernels for TD(lambda), Adam/Muon optimizer steps, Newton-Schulz linear
//! combinations, and EMA updates.
use burn::backend::Wgpu;
use burn::tensor::{Bool, BoolStore, DType, Tensor, bf16};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::{
    Device as CubeDevice,
    prelude::{CubeCount, CubeDim},
};

mod kernels;

const LANES: u32 = 256;

fn is_metal_device<const D: usize>(tensor: &Tensor<D>) -> bool {
    matches!(
        tensor.device().without_autodiff().as_dispatch(),
        DispatchDevice::Cube(CubeDevice::Metal(_))
    )
}

fn empty<const D: usize>(template: &CubeTensor, shape: [usize; D], dtype: DType) -> CubeTensor {
    let count: usize = shape.into_iter().product();
    let elem_bytes = match dtype {
        DType::BF16 => size_of::<bf16>(),
        _ => size_of::<f32>(),
    };
    CubeTensor::new_contiguous(
        template.client.clone(),
        template.device.clone(),
        shape.into(),
        template.client.empty(count.max(1) * elem_bytes),
        dtype,
    )
}

fn to_cube<const D: usize>(t: &Tensor<D>) -> CubeTensor {
    into_contiguous(
        t.clone()
            .without_autodiff()
            .try_into_primitive::<Wgpu>()
            .expect("native Metal tensor"),
    )
}

fn to_cube_bool<const D: usize>(t: &Tensor<D, Bool>) -> CubeTensor {
    into_contiguous(
        t.clone()
            .try_into_primitive::<Wgpu>()
            .expect("native Metal bool tensor"),
    )
}

fn grid_1d(n: usize) -> CubeCount {
    let n_u32 = u32::try_from(n).expect("tensor element count fits in u32");
    CubeCount::Static(n_u32.div_ceil(LANES).max(1), 1, 1)
}

/// Fused single-kernel TD(lambda) on Apple Metal; returns `None` if unsupported (falls back to Burn).
pub(crate) fn try_td_lambda(
    reward: &Tensor<2>,
    terminal: &Tensor<2, Bool>,
    done: &Tensor<2, Bool>,
    next_value: &Tensor<2>,
) -> Option<Tensor<2>> {
    let [horizon, worlds] = reward.dims();
    if horizon == 0
        || worlds == 0
        || u32::try_from(horizon).is_err()
        || u32::try_from(worlds).is_err()
        || horizon.checked_mul(worlds).is_none()
        || reward.is_autodiff()
        || next_value.is_autodiff()
        || reward.dtype() != DType::F32
        || next_value.dtype() != DType::F32
        || !is_metal_device(reward)
    {
        return None;
    }
    let rew_c = to_cube(reward);
    let client = rew_c.client.clone();
    let term_c = to_cube_bool(terminal);
    let done_c = to_cube_bool(done);
    let next_c = to_cube(next_value);
    let out_c = empty(&rew_c, [horizon, worlds], DType::F32);
    let grid = grid_1d(worlds);
    let dim = CubeDim::new_1d(LANES);
    let h_u32 = horizon as u32;
    let w_u32 = worlds as u32;
    match (term_c.dtype, done_c.dtype) {
        (DType::Bool(BoolStore::U32), DType::Bool(BoolStore::U32)) => {
            kernels::td_lambda::launch::<u32>(
                &client,
                grid,
                dim,
                rew_c.into_tensor_arg(),
                term_c.into_tensor_arg(),
                done_c.into_tensor_arg(),
                next_c.into_tensor_arg(),
                out_c.clone().into_tensor_arg(),
                h_u32,
                w_u32,
            );
        }
        (DType::Bool(BoolStore::U8), DType::Bool(BoolStore::U8)) => {
            kernels::td_lambda::launch::<u8>(
                &client,
                grid,
                dim,
                rew_c.into_tensor_arg(),
                term_c.into_tensor_arg(),
                done_c.into_tensor_arg(),
                next_c.into_tensor_arg(),
                out_c.clone().into_tensor_arg(),
                h_u32,
                w_u32,
            );
        }
        _ => return None,
    }
    Some(Tensor::from_primitive::<Wgpu>(out_c))
}

pub(crate) fn supports_f32_metal<const D: usize>(tensor: &Tensor<D>) -> bool {
    let n: usize = tensor.dims().into_iter().product();
    n > 0
        && u32::try_from(n).is_ok()
        && !tensor.is_autodiff()
        && tensor.dtype() == DType::F32
        && is_metal_device(tensor)
}

/// Fused single-pass EMA `old * decay + new_val * (1 - decay)` on Metal.
pub(crate) fn try_ema<const D: usize>(
    old: &Tensor<D>,
    new_val: &Tensor<D>,
    decay: f64,
) -> Option<Tensor<D>> {
    if !supports_f32_metal(old) || !supports_f32_metal(new_val) || old.dims() != new_val.dims() {
        return None;
    }
    let dims = old.dims();
    let n: usize = dims.into_iter().product();
    let old_c = to_cube(old);
    let client = old_c.client.clone();
    let new_c = to_cube(new_val);
    let out_c = empty(&old_c, dims, DType::F32);
    kernels::ema_f32::launch(
        &client,
        grid_1d(n),
        CubeDim::new_1d(LANES),
        old_c.into_tensor_arg(),
        new_c.into_tensor_arg(),
        out_c.clone().into_tensor_arg(),
        n as u32,
        decay as f32,
        (1.0 - decay) as f32,
    );
    Some(Tensor::from_primitive::<Wgpu>(out_c))
}

/// Computes global L2 norm `max(sqrt(sum_k ||g_k||^2), 1.0)` in a 1-element GPU buffer with zero
/// temporary `.square()` tensors and zero `Tensor::cat`.
pub(crate) fn global_grad_norm(grads: &[Tensor<2>]) -> Option<CubeTensor> {
    let first = grads.first()?;
    if !supports_f32_metal(first) {
        return None;
    }
    let mut cubes = Vec::with_capacity(grads.len());
    let mut tiles_per = Vec::with_capacity(grads.len());
    let mut total_partials = 0usize;
    for g in grads {
        if !supports_f32_metal(g) {
            return None;
        }
        let n = g.dims()[0] * g.dims()[1];
        let tiles = n.div_ceil(4096).clamp(1, 64);
        cubes.push((to_cube(g), n, tiles));
        tiles_per.push(total_partials);
        total_partials += tiles;
    }
    let template = &cubes[0].0;
    let partials = empty(template, [total_partials], DType::F32);
    let norm_out = empty(template, [1], DType::F32);
    let client = template.client.clone();
    let dim = CubeDim::new_1d(LANES);
    for ((g_c, n, tiles), offset) in cubes.into_iter().zip(tiles_per) {
        kernels::sum_sq_partials::launch(
            &client,
            CubeCount::Static(tiles as u32, 1, 1),
            dim,
            g_c.into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            n as u32,
            offset as u32,
        );
    }
    kernels::finalize_norm::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        dim,
        partials.into_tensor_arg(),
        norm_out.clone().into_tensor_arg(),
        total_partials as u32,
        0.0f32,
        true,
    );
    Some(norm_out)
}

/// Single-pass fused Adam / Nesterov-Adam step returning `(p_new, m_new, v_new)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adam_step_fused(
    p: &Tensor<2>,
    g: &Tensor<2>,
    m: &Tensor<2>,
    v: &Tensor<2>,
    norm: &CubeTensor,
    b1: f64,
    b2: f64,
    t: f64,
    lr: f64,
    mult: f64,
    actor: bool,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let dims = p.dims();
    let n = dims[0] * dims[1];
    let p_c = to_cube(p);
    let client = p_c.client.clone();
    let g_c = to_cube(g);
    let m_c = to_cube(m);
    let v_c = to_cube(v);
    let p_out = empty(&p_c, dims, DType::F32);
    let m_out = empty(&p_c, dims, DType::F32);
    let v_out = empty(&p_c, dims, DType::F32);
    let (m_coeff, g_coeff) = if actor {
        (
            b1 / (1.0 - b1.powf(t + 1.0)),
            (1.0 - b1) / (1.0 - b1.powf(t)),
        )
    } else {
        (1.0 / (1.0 - b1.powf(t)), 0.0)
    };
    let inv_bc2 = 1.0 / (1.0 - b2.powf(t));
    kernels::adam_step::launch(
        &client,
        grid_1d(n),
        CubeDim::new_1d(LANES),
        p_c.into_tensor_arg(),
        g_c.into_tensor_arg(),
        m_c.into_tensor_arg(),
        v_c.into_tensor_arg(),
        norm.clone().into_tensor_arg(),
        p_out.clone().into_tensor_arg(),
        m_out.clone().into_tensor_arg(),
        v_out.clone().into_tensor_arg(),
        n as u32,
        b1 as f32,
        (1.0 - b1) as f32,
        b2 as f32,
        (1.0 - b2) as f32,
        m_coeff as f32,
        g_coeff as f32,
        inv_bc2 as f32,
        (lr * mult) as f32,
        actor,
    );
    (
        Tensor::from_primitive::<Wgpu>(p_out),
        Tensor::from_primitive::<Wgpu>(m_out),
        Tensor::from_primitive::<Wgpu>(v_out),
    )
}

/// Fused Muon step: fused pre-step (norm/clamp/EMA/Nesterov) + BF16/F32 Newton-Schulz with fused
/// `axpby` + fused scaled update `p - scale * lr * ortho`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn muon_step_fused(
    p: &Tensor<2>,
    g: &Tensor<2>,
    m: &Tensor<2>,
    norm: &CubeTensor,
    t: f64,
    lr: f64,
    precision: DType,
) -> (Tensor<2>, Tensor<2>) {
    let [rows, cols] = p.dims();
    let n = rows * cols;
    let p_c = to_cube(p);
    let g_c = to_cube(g);
    let m_c = to_cube(m);
    let m_out = empty(&p_c, [rows, cols], DType::F32);
    let nes_out = empty(&p_c, [rows, cols], DType::F32);
    let client = p_c.client.clone();
    let grid = grid_1d(n);
    let dim = CubeDim::new_1d(LANES);

    let beta = 0.95f64;
    let m_coeff = beta / (1.0 - beta.powf(t + 1.0));
    let g_coeff = (1.0 - beta) / (1.0 - beta.powf(t));
    kernels::muon_pre::launch(
        &client,
        grid.clone(),
        dim,
        g_c.into_tensor_arg(),
        m_c.into_tensor_arg(),
        norm.clone().into_tensor_arg(),
        m_out.clone().into_tensor_arg(),
        nes_out.clone().into_tensor_arg(),
        n as u32,
        beta as f32,
        (1.0 - beta) as f32,
        m_coeff as f32,
        g_coeff as f32,
    );

    // Compute Frobenius norm of `nes_out` on GPU (`sqrt(sum) + 1e-8`).
    let tiles = n.div_ceil(4096).clamp(1, 64);
    let partials = empty(&p_c, [tiles], DType::F32);
    let nes_norm = empty(&p_c, [1], DType::F32);
    kernels::sum_sq_partials::launch(
        &client,
        CubeCount::Static(tiles as u32, 1, 1),
        dim,
        nes_out.clone().into_tensor_arg(),
        partials.clone().into_tensor_arg(),
        n as u32,
        0u32,
    );
    kernels::finalize_norm::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        dim,
        partials.into_tensor_arg(),
        nes_norm.clone().into_tensor_arg(),
        tiles as u32,
        1e-8f32,
        false,
    );

    let transposed = rows > cols;
    let work_shape = if transposed {
        [cols, rows]
    } else {
        [rows, cols]
    };
    let ns_dtype = if precision == DType::BF16 {
        DType::BF16
    } else {
        DType::F32
    };
    let x0_c = empty(&p_c, work_shape, ns_dtype);
    if ns_dtype == DType::BF16 {
        kernels::muon_norm_cast::launch::<bf16>(
            &client,
            grid.clone(),
            dim,
            nes_out.into_tensor_arg(),
            nes_norm.into_tensor_arg(),
            x0_c.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
            transposed,
        );
    } else {
        kernels::muon_norm_cast::launch::<f32>(
            &client,
            grid.clone(),
            dim,
            nes_out.into_tensor_arg(),
            nes_norm.into_tensor_arg(),
            x0_c.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
            transposed,
        );
    }

    // 5 Newton-Schulz iterations using Burn's tuned GEMM + fused `axpby_float` (eliminating
    // ~45 cast/mul/add kernels per Muon matrix).
    let mut x = Tensor::<2>::from_primitive::<Wgpu>(x0_c);
    let a_n = work_shape[0] * work_shape[0];
    let a_grid = grid_1d(a_n);
    for _ in 0..5 {
        let a = x.clone().matmul(x.clone().transpose());
        let aa = a.clone().matmul(a.clone());
        let a_c = to_cube(&a);
        let aa_c = to_cube(&aa);
        let b_c = empty(&a_c, [work_shape[0], work_shape[0]], ns_dtype);
        if ns_dtype == DType::BF16 {
            kernels::axpby_float::launch::<bf16>(
                &client,
                a_grid.clone(),
                dim,
                a_c.into_tensor_arg(),
                aa_c.into_tensor_arg(),
                b_c.clone().into_tensor_arg(),
                a_n as u32,
                -4.775f32,
                2.0315f32,
            );
        } else {
            kernels::axpby_float::launch::<f32>(
                &client,
                a_grid.clone(),
                dim,
                a_c.into_tensor_arg(),
                aa_c.into_tensor_arg(),
                b_c.clone().into_tensor_arg(),
                a_n as u32,
                -4.775f32,
                2.0315f32,
            );
        }
        let b_t = Tensor::<2>::from_primitive::<Wgpu>(b_c);
        let bx = b_t.matmul(x.clone());
        let x_c = to_cube(&x);
        let bx_c = to_cube(&bx);
        let x_next_c = empty(&x_c, work_shape, ns_dtype);
        if ns_dtype == DType::BF16 {
            kernels::axpby_float::launch::<bf16>(
                &client,
                grid.clone(),
                dim,
                x_c.into_tensor_arg(),
                bx_c.into_tensor_arg(),
                x_next_c.clone().into_tensor_arg(),
                n as u32,
                3.4445f32,
                1.0f32,
            );
        } else {
            kernels::axpby_float::launch::<f32>(
                &client,
                grid.clone(),
                dim,
                x_c.into_tensor_arg(),
                bx_c.into_tensor_arg(),
                x_next_c.clone().into_tensor_arg(),
                n as u32,
                3.4445f32,
                1.0f32,
            );
        }
        x = Tensor::from_primitive::<Wgpu>(x_next_c);
    }

    let scale = 0.1 * (rows.max(cols) as f64).sqrt();
    let step_scale = (scale * lr) as f32;
    let x_final_c = to_cube(&x);
    let p_out = empty(&p_c, [rows, cols], DType::F32);
    if ns_dtype == DType::BF16 {
        kernels::muon_apply_update::launch::<bf16>(
            &client,
            grid,
            dim,
            p_c.into_tensor_arg(),
            x_final_c.into_tensor_arg(),
            p_out.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
            step_scale,
            transposed,
        );
    } else {
        kernels::muon_apply_update::launch::<f32>(
            &client,
            grid,
            dim,
            p_c.into_tensor_arg(),
            x_final_c.into_tensor_arg(),
            p_out.clone().into_tensor_arg(),
            rows as u32,
            cols as u32,
            step_scale,
            transposed,
        );
    }
    (
        Tensor::from_primitive::<Wgpu>(p_out),
        Tensor::from_primitive::<Wgpu>(m_out),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{Parameter, ParameterRole};
    use crate::optim::{LrScheduleCfg, Optimizer};
    use burn::tensor::{Device, TensorData};

    fn metal_device() -> Device {
        Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"))
    }

    #[test]
    fn fused_td_lambda_matches_reference_on_metal() {
        let device = metal_device();
        let (horizon, worlds) = (64usize, 517usize);
        let rew: Vec<f32> = (0..horizon * worlds)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5 + 0.1)
            .collect();
        let next_v: Vec<f32> = (0..horizon * worlds)
            .map(|i| ((i as f32) * 0.07).cos() * 2.0)
            .collect();
        let term: Vec<bool> = (0..horizon * worlds).map(|i| i % 29 == 0).collect();
        let done: Vec<bool> = (0..horizon * worlds)
            .map(|i| i % 29 == 0 || i % 17 == 0)
            .collect();

        let reward = Tensor::<2>::from_data(TensorData::new(rew, [horizon, worlds]), &device);
        let next_value =
            Tensor::<2>::from_data(TensorData::new(next_v, [horizon, worlds]), &device);
        let terminal =
            Tensor::<2, Bool>::from_data(TensorData::new(term, [horizon, worlds]), &device);
        let done_t =
            Tensor::<2, Bool>::from_data(TensorData::new(done, [horizon, worlds]), &device);

        let fused = try_td_lambda(&reward, &terminal, &done_t, &next_value)
            .expect("Metal td_lambda supported");
        let expected = crate::window::td_lambda_reference(&reward, &terminal, &done_t, &next_value);
        let err = (fused - expected).abs().max().into_scalar::<f32>();
        assert!(err < 1e-5, "td_lambda max err {err}");
    }

    #[test]
    fn fused_optimizer_step_matches_reference_on_metal() {
        let device = metal_device();
        let schedule = LrScheduleCfg::from_scratch();
        let make_tensor = |rows: usize, cols: usize, seed: f32| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 + seed) * 0.19).sin() * 0.4)
                .collect();
            Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), &device)
        };
        for actor in [true, false] {
            for precision in [DType::F32, DType::BF16] {
                let mut params_fused = vec![
                    Parameter {
                        name: "w_muon".into(),
                        value: make_tensor(64, 128, 1.0),
                        role: if actor {
                            ParameterRole::Muon
                        } else {
                            ParameterRole::Adam(1.0)
                        },
                        is_matrix: true,
                    },
                    Parameter {
                        name: "w_muon_tall".into(),
                        value: make_tensor(96, 48, 2.0),
                        role: if actor {
                            ParameterRole::Muon
                        } else {
                            ParameterRole::Adam(0.5)
                        },
                        is_matrix: true,
                    },
                    Parameter {
                        name: "bias".into(),
                        value: make_tensor(1, 128, 3.0),
                        role: ParameterRole::Adam(1.0),
                        is_matrix: false,
                    },
                ];
                let mut params_ref = params_fused.clone();
                let mut opt_fused = Optimizer::new(params_fused.iter(), actor);
                let mut opt_ref = Optimizer::new(params_ref.iter(), actor);

                for step_i in 0..3 {
                    let grads: Vec<Tensor<2>> = vec![
                        make_tensor(64, 128, 10.0 + step_i as f32),
                        make_tensor(96, 48, 20.0 + step_i as f32),
                        make_tensor(1, 128, 30.0 + step_i as f32),
                    ];
                    opt_fused
                        .step_with_grads(
                            params_fused.iter_mut(),
                            grads.clone(),
                            &schedule,
                            precision,
                            true,
                        )
                        .expect("fused step");
                    opt_ref
                        .step_with_grads(params_ref.iter_mut(), grads, &schedule, precision, false)
                        .expect("ref step");
                }
                for (pf, pr) in params_fused.iter().zip(params_ref.iter()) {
                    let err = (pf.value.clone() - pr.value.clone())
                        .abs()
                        .max()
                        .into_scalar::<f32>();
                    let tol = if precision == DType::BF16 { 5e-5 } else { 1e-6 };
                    assert!(
                        err < tol,
                        "actor={actor} precision={precision:?} param={} err={err}",
                        pf.name
                    );
                }
            }
        }
    }
}
