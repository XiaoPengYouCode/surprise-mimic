//! CubeCL Metal implementation of zero-sync GPU cotangent clipping.
use burn::backend::Wgpu;
use burn::tensor::{DType, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::{
    Device as CubeDevice,
    prelude::{CubeCount, CubeDim},
};

mod kernels;

const LANES: u32 = 256;

pub(super) fn supported(rows: &Tensor<2>) -> bool {
    let [batch, cols] = rows.dims();
    batch > 0
        && cols > 0
        && u32::try_from(batch).is_ok()
        && u32::try_from(cols).is_ok()
        && batch.checked_mul(cols).is_some()
        && rows.dtype() == DType::F32
        && matches!(
            rows.device().without_autodiff().as_dispatch(),
            DispatchDevice::Cube(CubeDevice::Metal(_))
        )
}

fn empty<const D: usize>(template: &CubeTensor, shape: [usize; D]) -> CubeTensor {
    let count: usize = shape.into_iter().product();
    CubeTensor::new_contiguous(
        template.client.clone(),
        template.device.clone(),
        shape.into(),
        template.client.empty(count.max(1) * size_of::<f32>()),
        DType::F32,
    )
}

/// Computes the scalar `[1, 1]` GPU cap (`3 * median(positive norms)`, or `-1.0` when inactive).
pub(super) fn median_cap(norms: &Tensor<2>) -> Tensor<2> {
    let batch = norms.dims()[0];
    let n = u32::try_from(batch).expect("checked batch fits in u32");
    let norms_cube = into_contiguous(
        norms
            .clone()
            .without_autodiff()
            .try_into_primitive::<Wgpu>()
            .expect("native Metal tensor"),
    );
    let cap_cube = empty(&norms_cube, [1, 1]);
    let client = norms_cube.client.clone();
    kernels::median_cap::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(LANES),
        norms_cube.into_tensor_arg(),
        cap_cube.clone().into_tensor_arg(),
        n,
    );
    Tensor::from_primitive::<Wgpu>(cap_cube)
}

/// Clips every row norm on Metal with zero host synchronization.
pub(super) fn clip_rows_no_autodiff(rows: &Tensor<2>) -> Tensor<2> {
    let [batch, cols] = rows.dims();
    let n_rows = u32::try_from(batch).expect("checked batch fits in u32");
    let n_cols = u32::try_from(cols).expect("checked cols fits in u32");
    let input = into_contiguous(
        rows.clone()
            .try_into_primitive::<Wgpu>()
            .expect("native Metal tensor"),
    );
    let norms = empty(&input, [batch]);
    let cap = empty(&input, [1]);
    let output = empty(&input, [batch, cols]);
    let client = input.client.clone();
    let grid = CubeCount::Static(n_rows.div_ceil(LANES), 1, 1);

    kernels::row_norms::launch(
        &client,
        grid.clone(),
        CubeDim::new_1d(LANES),
        input.clone().into_tensor_arg(),
        norms.clone().into_tensor_arg(),
        n_rows,
        n_cols,
    );
    kernels::median_cap::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(LANES),
        norms.clone().into_tensor_arg(),
        cap.clone().into_tensor_arg(),
        n_rows,
    );
    kernels::scale_rows::launch(
        &client,
        grid,
        CubeDim::new_1d(LANES),
        input.into_tensor_arg(),
        norms.into_tensor_arg(),
        cap.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        n_rows,
        n_cols,
    );
    Tensor::from_primitive::<Wgpu>(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::{clip_cotangents, clip_cotangents_reference};
    use burn::tensor::{Device, TensorData};

    fn metal_device() -> Device {
        Device::new(CubeDevice::metal(Default::default()).expect("native Metal device"))
    }

    #[test]
    fn gpu_clip_matches_cpu_reference_across_sizes_and_edge_cases() {
        let device = metal_device();

        // 1. Odd and even live counts, zeros, spikes, subnormals, NaNs, infinities, large batches.
        let cases: Vec<(Vec<f32>, [usize; 2])> = vec![
            // Single live row
            (vec![3.0, 4.0], [1, 2]),
            // All zeros -> bypass
            (vec![0.0; 12], [4, 3]),
            // Even live rows with divergence across nibbles (reference example)
            (
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 3.0, 100.0, 0.0],
                [5, 2],
            ),
            // Even live rows with identical median values (no divergence)
            (vec![2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 50.0, 0.0], [4, 2]),
            // Odd live rows
            (
                vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 100.0, 0.0],
                [5, 2],
            ),
            // Contains NaN rows alongside finite rows
            (
                vec![f32::NAN, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 100.0, 0.0],
                [5, 2],
            ),
            // Median is +inf -> bypass (non-finite cap), keep +inf rows intact
            (
                vec![f32::INFINITY, 0.0, f32::INFINITY, 0.0, 1.0, 0.0],
                [3, 2],
            ),
            // Finite median with one +inf row
            (vec![1.0, 0.0, 2.0, 0.0, f32::INFINITY, 0.0], [3, 2]),
            // All NaN -> live empty -> bypass
            (vec![f32::NAN, f32::NAN, f32::NAN, f32::NAN], [2, 2]),
            // Realistic 2048 x 29 batch (BPTT step)
            (
                (0..2048 * 29)
                    .map(|i| {
                        let r = i / 29;
                        if r % 37 == 0 {
                            0.0
                        } else if r % 199 == 0 {
                            500.0 * ((i as f32) * 0.13).sin()
                        } else {
                            ((i as f32) * 0.07).sin() + 0.5 * ((r as f32) * 0.11).cos()
                        }
                    })
                    .collect(),
                [2048, 29],
            ),
            // Large 131072 x 4 batch (action_targets_grouped scale)
            (
                (0..131072 * 4)
                    .map(|i| {
                        let r = i / 4;
                        if r % 97 == 0 {
                            0.0
                        } else {
                            ((i as f32) * 0.031).sin() * (1.0 + (r % 13) as f32)
                        }
                    })
                    .collect(),
                [131072, 4],
            ),
        ];

        for (idx, (data, shape)) in cases.into_iter().enumerate() {
            let input = Tensor::<2>::from_data(TensorData::new(data, shape), &device);
            let actual = clip_cotangents(&input)
                .expect("gpu clip")
                .into_data()
                .try_into_vec::<f32>()
                .expect("f32 vec");
            let expected = clip_cotangents_reference(&input)
                .expect("cpu ref clip")
                .into_data()
                .try_into_vec::<f32>()
                .expect("f32 vec");
            assert_eq!(actual.len(), expected.len(), "case {idx}");
            for (elem, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                if e.is_nan() {
                    assert!(a.is_nan(), "case {idx} elem {elem}: expected NaN, got {a}");
                } else if e.is_infinite() {
                    assert_eq!(a, e, "case {idx} elem {elem}: expected {e}, got {a}");
                } else {
                    let tol = e.abs().max(1.0) * 1e-5;
                    assert!(
                        (a - e).abs() <= tol,
                        "case {idx} elem {elem}: got {a}, expected {e} (diff {})",
                        (a - e).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_clip_preserves_autodiff_gradient() {
        let device = metal_device();
        let data = vec![
            0.0f32, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 3.0, 100.0, 0.0, 0.0, 50.0,
        ];
        let base = Tensor::<2>::from_data(TensorData::new(data, [6, 2]), &device);
        let cot = Tensor::<2>::from_data(
            TensorData::new((0..12).map(|i| ((i as f32) * 0.37).cos()).collect(), [6, 2]),
            &device,
        );

        let x_gpu = base.clone().autodiff().require_grad();
        let y_gpu = clip_cotangents(&x_gpu).expect("gpu autodiff clip");
        let g_gpu = (y_gpu.clone() * cot.clone().autodiff()).sum().backward();
        let gx_gpu = x_gpu
            .grad(&g_gpu)
            .expect("gpu grad")
            .into_data()
            .try_into_vec::<f32>()
            .expect("f32");

        let x_ref = base.autodiff().require_grad();
        let y_ref = clip_cotangents_reference(&x_ref).expect("ref autodiff clip");
        let g_ref = (y_ref.clone() * cot.autodiff()).sum().backward();
        let gx_ref = x_ref
            .grad(&g_ref)
            .expect("ref grad")
            .into_data()
            .try_into_vec::<f32>()
            .expect("f32");

        for (i, (&a, &e)) in gx_gpu.iter().zip(gx_ref.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "elem {i}: expected NaN, got {a}");
            } else {
                assert!(
                    (a - e).abs() <= 1e-5 * e.abs().max(1.0),
                    "elem {i}: {a} vs {e}"
                );
            }
        }
    }
}
