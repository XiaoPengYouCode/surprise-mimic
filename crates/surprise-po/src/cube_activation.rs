//! CubeCL Metal implementation of tiled FP32/BF16 LayerNorm + SiLU (with optional fused linear bias and dtype casts).
use burn::backend::Wgpu;
use burn::tensor::{DType, Tensor, bf16};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::{
    Device as CubeDevice,
    prelude::{CubeCount, CubeDim},
};

mod kernels;

const LANES: u32 = 256;

fn is_supported_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16)
}

fn is_metal_device(tensor: &Tensor<2>) -> bool {
    matches!(
        tensor.device().without_autodiff().as_dispatch(),
        DispatchDevice::Cube(CubeDevice::Metal(_))
    )
}

pub(super) fn supported_fused(
    input: &Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    out_dtype: DType,
) -> bool {
    let [rows, width] = input.dims();
    rows > 0
        && (1..=8 * LANES as usize).contains(&width)
        && u32::try_from(rows).is_ok()
        && lin_bias.dims() == [1, width]
        && gain.dims() == [1, width]
        && norm_bias.dims() == [1, width]
        && is_supported_float(input.dtype())
        && is_supported_float(out_dtype)
        && lin_bias.dtype() == DType::F32
        && gain.dtype() == DType::F32
        && norm_bias.dtype() == DType::F32
        && is_metal_device(input)
}

fn empty(input: &CubeTensor, shape: [usize; 2], dtype: DType) -> CubeTensor {
    let count = shape[0] * shape[1];
    let elem_bytes = match dtype {
        DType::BF16 => size_of::<bf16>(),
        _ => size_of::<f32>(),
    };
    CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.client.empty(count.max(1) * elem_bytes),
        dtype,
    )
}

fn forward_tile_rows_for(rows: usize) -> usize {
    if rows >= 512 { 16 } else { 1 }
}

fn tile_rows_for(rows: usize, parameter_grads: bool) -> usize {
    if !parameter_grads {
        if rows >= 512 { 8 } else { 1 }
    } else if rows >= 4096 {
        64
    } else if rows >= 512 {
        16
    } else if rows >= 64 {
        8
    } else {
        1
    }
}

fn launch_forward(
    input: &CubeTensor,
    lin_bias: &CubeTensor,
    gain: &CubeTensor,
    bias: &CubeTensor,
    out_dtype: DType,
    has_lin_bias: bool,
    save_stats: bool,
) -> (CubeTensor, CubeTensor) {
    let shape = input.meta.shape();
    let (rows, width) = (shape[0], shape[1]);
    let tile_rows = forward_tile_rows_for(rows);
    let tiles = rows.div_ceil(tile_rows);
    let output = empty(input, [rows, width], out_dtype);
    let stats = empty(
        input,
        if save_stats { [rows, 2] } else { [1, 1] },
        DType::F32,
    );
    let grid = CubeCount::Static(tiles as u32, 1, 1);
    let dim = CubeDim::new_1d(LANES);
    let total_rows_u32 = rows as u32;
    let tile_rows_u32 = tile_rows as u32;
    match (input.dtype, out_dtype) {
        (DType::F32, DType::F32) => kernels::forward::launch::<f32, f32>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.clone().into_tensor_arg(),
            gain.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            stats.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            save_stats,
        ),
        (DType::BF16, DType::BF16) => kernels::forward::launch::<bf16, bf16>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.clone().into_tensor_arg(),
            gain.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            stats.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            save_stats,
        ),
        (DType::BF16, DType::F32) => kernels::forward::launch::<bf16, f32>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.clone().into_tensor_arg(),
            gain.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            stats.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            save_stats,
        ),
        (DType::F32, DType::BF16) => kernels::forward::launch::<f32, bf16>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.clone().into_tensor_arg(),
            gain.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            stats.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            save_stats,
        ),
        other => unreachable!("unsupported cube_activation dtype pair: {other:?}"),
    }
    (output, stats)
}

#[allow(clippy::too_many_arguments)]
fn run_backward(
    input: CubeTensor,
    lin_bias: CubeTensor,
    gain: CubeTensor,
    bias: CubeTensor,
    output_grad: CubeTensor,
    stats: Option<CubeTensor>,
    has_lin_bias: bool,
    write_dx: bool,
    parameter_grads: bool,
) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
    let shape = input.meta.shape();
    let (rows, width) = (shape[0], shape[1]);
    let in_dtype = input.dtype;
    let out_dtype = output_grad.dtype;
    let tile_rows = tile_rows_for(rows, parameter_grads);
    let tiles = rows.div_ceil(tile_rows);
    let slots = if has_lin_bias { 3 } else { 2 };
    let use_stats = stats.is_some();
    let stats_buf = stats.unwrap_or_else(|| empty(&input, [1, 1], DType::F32));

    let grad_input = empty(
        &input,
        if write_dx { [rows, width] } else { [1, 1] },
        in_dtype,
    );
    let param_partials = empty(
        &input,
        if parameter_grads {
            [tiles, slots * width]
        } else {
            [1, 1]
        },
        DType::F32,
    );

    let grid = CubeCount::Static(tiles as u32, 1, 1);
    let dim = CubeDim::new_1d(LANES);
    let total_rows_u32 = rows as u32;
    let tile_rows_u32 = tile_rows as u32;
    match (in_dtype, out_dtype) {
        (DType::F32, DType::F32) => kernels::backward::launch::<f32, f32>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.into_tensor_arg(),
            gain.into_tensor_arg(),
            bias.into_tensor_arg(),
            output_grad.into_tensor_arg(),
            stats_buf.into_tensor_arg(),
            grad_input.clone().into_tensor_arg(),
            param_partials.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            parameter_grads,
            write_dx,
            use_stats,
        ),
        (DType::BF16, DType::BF16) => kernels::backward::launch::<bf16, bf16>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.into_tensor_arg(),
            gain.into_tensor_arg(),
            bias.into_tensor_arg(),
            output_grad.into_tensor_arg(),
            stats_buf.into_tensor_arg(),
            grad_input.clone().into_tensor_arg(),
            param_partials.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            parameter_grads,
            write_dx,
            use_stats,
        ),
        (DType::BF16, DType::F32) => kernels::backward::launch::<bf16, f32>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.into_tensor_arg(),
            gain.into_tensor_arg(),
            bias.into_tensor_arg(),
            output_grad.into_tensor_arg(),
            stats_buf.into_tensor_arg(),
            grad_input.clone().into_tensor_arg(),
            param_partials.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            parameter_grads,
            write_dx,
            use_stats,
        ),
        (DType::F32, DType::BF16) => kernels::backward::launch::<f32, bf16>(
            &input.client,
            grid,
            dim,
            input.clone().into_tensor_arg(),
            lin_bias.into_tensor_arg(),
            gain.into_tensor_arg(),
            bias.into_tensor_arg(),
            output_grad.into_tensor_arg(),
            stats_buf.into_tensor_arg(),
            grad_input.clone().into_tensor_arg(),
            param_partials.clone().into_tensor_arg(),
            total_rows_u32,
            tile_rows_u32,
            width,
            has_lin_bias,
            parameter_grads,
            write_dx,
            use_stats,
        ),
        other => unreachable!("unsupported cube_activation backward dtype pair: {other:?}"),
    }

    let grad_gain = empty(
        &input,
        [1, if parameter_grads { width } else { 1 }],
        DType::F32,
    );
    let grad_bias = empty(
        &input,
        [1, if parameter_grads { width } else { 1 }],
        DType::F32,
    );
    let grad_lin_bias = empty(
        &input,
        [
            1,
            if parameter_grads && has_lin_bias {
                width
            } else {
                1
            },
        ],
        DType::F32,
    );
    if parameter_grads {
        kernels::param_grads::launch(
            &input.client,
            CubeCount::Static(width.div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(LANES),
            param_partials.into_tensor_arg(),
            grad_gain.clone().into_tensor_arg(),
            grad_bias.clone().into_tensor_arg(),
            grad_lin_bias.clone().into_tensor_arg(),
            width,
            has_lin_bias,
            tiles as u32,
        );
    }
    (grad_input, grad_lin_bias, grad_gain, grad_bias)
}

/// Analytical input VJP for [`apply_fused`] (`parameter_grads = false`), reusing saved `prod`
/// and optional forward-saved `[rows, 2]` `(mean, signed_inv)` `stats`.
pub(super) fn input_vjp_fused(
    input: &Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    output_grad: &Tensor<2>,
    stats: Option<&Tensor<2>>,
) -> Tensor<2> {
    let to_c = |t: &Tensor<2>| {
        into_contiguous(
            t.clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .expect("native Metal tensor"),
        )
    };
    let stats_c = stats
        .filter(|s| s.dims() == [input.dims()[0], 2] && s.dtype() == DType::F32)
        .map(to_c);
    let (dx, _, _, _) = run_backward(
        to_c(input),
        to_c(lin_bias),
        to_c(gain),
        to_c(norm_bias),
        to_c(output_grad),
        stats_c,
        true,
        true,
        false,
    );
    Tensor::from_primitive::<Wgpu>(dx)
}

#[derive(Debug)]
struct LayerNormSiluFused;

impl Backward<Wgpu, 4> for LayerNormSiluFused {
    type State = [CubeTensor; 5];

    fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [input, lin_bias, gain, norm_bias, stats] = ops.state;
        let [input_node, lin_bias_node, gain_node, norm_bias_node] = ops.parents;
        let parameter_grads =
            lin_bias_node.is_some() || gain_node.is_some() || norm_bias_node.is_some();
        let output_grad = into_contiguous(grads.consume::<Wgpu>(&ops.node));
        let (grad_input, grad_lin_bias, grad_gain, grad_norm_bias) = run_backward(
            input,
            lin_bias,
            gain,
            norm_bias,
            output_grad,
            Some(stats),
            true,
            input_node.is_some(),
            parameter_grads,
        );
        if let Some(node) = input_node {
            grads.register::<Wgpu>(node.id, grad_input);
        }
        if let Some(node) = lin_bias_node {
            grads.register::<Wgpu>(node.id, grad_lin_bias);
        }
        if let Some(node) = gain_node {
            grads.register::<Wgpu>(node.id, grad_gain);
        }
        if let Some(node) = norm_bias_node {
            grads.register::<Wgpu>(node.id, grad_norm_bias);
        }
    }
}

/// Non-autodiff fused forward returning `(output, stats)` where `stats` is `[rows, 2]` F32
/// `(mean, signed_inv)` for reuse in [`input_vjp_fused`].
pub(super) fn apply_fused_saving_stats(
    input: Tensor<2>,
    lin_bias: Tensor<2>,
    gain: Tensor<2>,
    norm_bias: Tensor<2>,
    out_dtype: DType,
) -> (Tensor<2>, Tensor<2>) {
    let inputs = [input, lin_bias, gain, norm_bias].map(|t| {
        into_contiguous(
            t.without_autodiff()
                .try_into_primitive::<Wgpu>()
                .expect("native Metal tensor"),
        )
    });
    let (output, stats) = launch_forward(
        &inputs[0], &inputs[1], &inputs[2], &inputs[3], out_dtype, true, true,
    );
    (
        Tensor::from_primitive::<Wgpu>(output),
        Tensor::from_primitive::<Wgpu>(stats),
    )
}

/// Fused `cast(input, F32) + lin_bias -> LayerNorm(gain, norm_bias) -> SiLU -> cast(out_dtype)`.
pub(super) fn apply_fused(
    input: Tensor<2>,
    lin_bias: Tensor<2>,
    gain: Tensor<2>,
    norm_bias: Tensor<2>,
    out_dtype: DType,
) -> Tensor<2> {
    let inputs = [input, lin_bias, gain, norm_bias];
    if inputs.iter().any(Tensor::is_autodiff) {
        let parents = inputs.map(|t| {
            t.autodiff()
                .try_into_primitive::<Autodiff<Wgpu>>()
                .expect("native Metal autodiff tensor")
        });
        let prep = LayerNormSiluFused
            .prepare::<NoCheckpointing>(parents.each_ref().map(|t| t.node()))
            .compute_bound()
            .stateful();
        let save_stats = matches!(prep, OpsKind::Tracked(_));
        let [x, lb, g, b] = parents.map(|t| into_contiguous(t.into_primitive()));
        let (output, stats) = launch_forward(&x, &lb, &g, &b, out_dtype, true, save_stats);
        let result = match prep {
            OpsKind::Tracked(p) => p.finish([x, lb, g, b, stats], output),
            OpsKind::UnTracked(p) => p.finish(output),
        };
        Tensor::from_primitive::<Autodiff<Wgpu>>(result)
    } else {
        let inputs = inputs
            .map(|t| into_contiguous(t.try_into_primitive::<Wgpu>().expect("native Metal tensor")));
        let (output, _) = launch_forward(
            &inputs[0], &inputs[1], &inputs[2], &inputs[3], out_dtype, true, false,
        );
        Tensor::from_primitive::<Wgpu>(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::reference_activation;
    use burn::tensor::{Device, TensorData};

    #[test]
    fn cube_activation_matches_reference_with_partial_gradients() {
        let device =
            Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"));
        for (rows, width) in [(5, 1), (5, 37), (73, 256), (513, 512), (33, 2048)] {
            let x: Vec<_> = (0..rows * width)
                .map(|i| {
                    if i % rows == 0 {
                        0.25
                    } else {
                        ((i as f32) * 0.17).sin() + 0.3 * ((i as f32) * 0.07).cos()
                    }
                })
                .collect();
            let h = Tensor::from_data(TensorData::new(x, [width, rows]), &device).transpose();
            let vector = |s: f32| {
                Tensor::<2>::from_data(
                    TensorData::new(
                        (0..width)
                            .map(|i| ((i as f32) * 0.13).sin() * s + 0.5)
                            .collect(),
                        [1, width],
                    ),
                    &device,
                )
            };
            let lin_bias = vector(0.3);
            let gain = vector(0.7);
            let bias = vector(-0.4);
            let cot = (h.clone() * 1.3 + 0.7).cos();
            assert!(supported_fused(&h, &lin_bias, &gain, &bias, DType::F32));
            let plain = apply_fused(
                h.clone(),
                lin_bias.clone(),
                gain.clone(),
                bias.clone(),
                DType::F32,
            );
            let expected = reference_activation(h.clone() + lin_bias.clone(), &gain, &bias);
            assert!(!plain.is_autodiff());
            assert!((plain - expected).abs().max().into_scalar::<f32>() < 1e-4);
            for mask in 1..16 {
                let track = |t: &Tensor<2>, bit| {
                    if mask & bit != 0 {
                        t.clone().autodiff().require_grad()
                    } else {
                        t.clone()
                    }
                };
                let [x, lb, g, b] = [
                    track(&h, 1),
                    track(&lin_bias, 2),
                    track(&gain, 4),
                    track(&bias, 8),
                ];
                let eval = |y: Tensor<2>| {
                    let grad = (y.clone() * cot.clone()).sum().backward();
                    let mut values = vec![y.inner()];
                    values.extend(
                        [&x, &lb, &g, &b]
                            .into_iter()
                            .filter(|t| t.is_tracked())
                            .map(|t| t.grad(&grad).expect("tracked input gradient")),
                    );
                    values
                };
                let expected = eval(reference_activation(x.clone() + lb.clone(), &g, &b));
                let actual = eval(apply_fused(
                    x.clone(),
                    lb.clone(),
                    g.clone(),
                    b.clone(),
                    DType::F32,
                ));
                for (a, e) in actual.into_iter().zip(expected) {
                    let scale = e.clone().abs().max().into_scalar::<f32>().max(1.);
                    let err = (a - e).abs().max().into_scalar::<f32>();
                    assert!(
                        err < scale * 1e-4,
                        "{rows}x{width} mask {mask}: {err} / {scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn cube_activation_fused_bf16_and_lin_bias_matches_reference() {
        let device =
            Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"));
        for (rows, width) in [(73, 128), (520, 512)] {
            let x_data: Vec<f32> = (0..rows * width)
                .map(|i| ((i as f32) * 0.11).sin() + 0.25 * ((i as f32) * 0.05).cos())
                .collect();
            let h_f32 = Tensor::<2>::from_data(TensorData::new(x_data, [rows, width]), &device);
            let h_bf16 = h_f32.clone().cast(DType::BF16);
            let vector = |s: f32, off: f32| {
                Tensor::<2>::from_data(
                    TensorData::new(
                        (0..width)
                            .map(|i| ((i as f32) * 0.13).sin() * s + off)
                            .collect(),
                        [1, width],
                    ),
                    &device,
                )
            };
            let lin_bias = vector(0.3, -0.1);
            let gain = vector(0.7, 0.5);
            let norm_bias = vector(-0.4, 0.2);
            let cot_bf16 = (h_f32.clone() * 1.1 + 0.3).cos().cast(DType::BF16);

            assert!(supported_fused(
                &h_bf16,
                &lin_bias,
                &gain,
                &norm_bias,
                DType::BF16
            ));
            let plain = apply_fused(
                h_bf16.clone(),
                lin_bias.clone(),
                gain.clone(),
                norm_bias.clone(),
                DType::BF16,
            );
            assert_eq!(plain.dtype(), DType::BF16);
            let expected_plain = reference_activation(
                h_bf16.clone().cast(DType::F32) + lin_bias.clone(),
                &gain,
                &norm_bias,
            )
            .cast(DType::BF16);
            let fwd_err = (plain.cast(DType::F32) - expected_plain.cast(DType::F32))
                .abs()
                .max()
                .into_scalar::<f32>();
            assert!(fwd_err < 2e-2, "{rows}x{width} bf16 fwd err {fwd_err}");

            // Check all 4 tracked gradients simultaneously against Burn's reference graph.
            let run_eval = |fused: bool| {
                let x = h_bf16.clone().autodiff().require_grad();
                let lb = lin_bias.clone().autodiff().require_grad();
                let g = gain.clone().autodiff().require_grad();
                let b = norm_bias.clone().autodiff().require_grad();
                let y = if fused {
                    apply_fused(x.clone(), lb.clone(), g.clone(), b.clone(), DType::BF16)
                } else {
                    reference_activation(x.clone().cast(DType::F32) + lb.clone(), &g, &b)
                        .cast(DType::BF16)
                };
                let grad = (y.clone() * cot_bf16.clone())
                    .cast(DType::F32)
                    .sum()
                    .backward();
                [
                    y.inner().cast(DType::F32),
                    x.grad(&grad).expect("dx").cast(DType::F32),
                    lb.grad(&grad).expect("dlb"),
                    g.grad(&grad).expect("dg"),
                    b.grad(&grad).expect("db"),
                ]
            };
            let expected = run_eval(false);
            let actual = run_eval(true);
            for (idx, (a, e)) in actual.into_iter().zip(expected).enumerate() {
                let scale = e.clone().abs().max().into_scalar::<f32>().max(1.0);
                let err = (a - e).abs().max().into_scalar::<f32>();
                let tol = if idx <= 1 { 1e-2 } else { 1e-3 };
                assert!(
                    err < scale * tol,
                    "{rows}x{width} bf16 grad[{idx}]: {err} / {scale}"
                );
            }
        }
    }
}
