//! CubeCL implementation of the policy's FP32 LayerNorm and SiLU.
use burn::backend::Wgpu;
use burn::tensor::{DType, Tensor};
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

pub(super) fn supported(input: &Tensor<2>) -> bool {
    let [rows, width] = input.dims();
    // Parameter gradients store two FP32 partials per activation.
    rows > 0
        && (1..=8 * LANES as usize).contains(&width)
        && rows <= u32::MAX as usize / 2 / width
        && input.dtype() == DType::F32
        && matches!(
            input.device().without_autodiff().as_dispatch(),
            DispatchDevice::Cube(CubeDevice::Metal(_))
        )
}

fn empty(input: &CubeTensor, shape: [usize; 2]) -> CubeTensor {
    let count = shape[0] * shape[1];
    CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.client.empty(count * size_of::<f32>()),
        DType::F32,
    )
}

fn forward(inputs: &[CubeTensor; 3]) -> CubeTensor {
    let [input, gain, bias] = inputs;
    let shape = input.meta.shape();
    let (rows, width) = (shape[0], shape[1]);
    let output = empty(input, [rows, width]);
    kernels::forward::launch(
        &input.client,
        CubeCount::Static(rows as u32, 1, 1),
        CubeDim::new_1d(LANES),
        input.clone().into_tensor_arg(),
        gain.clone().into_tensor_arg(),
        bias.clone().into_tensor_arg(),
        output.clone().into_tensor_arg(),
        width,
    );
    output
}

#[derive(Debug)]
struct LayerNormSilu;

impl Backward<Wgpu, 3> for LayerNormSilu {
    type State = [CubeTensor; 3];

    fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _: &mut Checkpointer) {
        let [input, gain, bias] = ops.state;
        let [input_node, gain_node, bias_node] = ops.parents;
        let shape = input.meta.shape();
        let (rows, width) = (shape[0], shape[1]);
        let parameter_grads = gain_node.is_some() || bias_node.is_some();
        let output_grad = into_contiguous(grads.consume::<Wgpu>(&ops.node));
        let grad_input = empty(&input, [rows, width]);
        let param_partials = empty(
            &input,
            if parameter_grads {
                [rows, width * 2]
            } else {
                [1, 2]
            },
        );
        kernels::backward::launch(
            &input.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(LANES),
            input.clone().into_tensor_arg(),
            gain.into_tensor_arg(),
            bias.into_tensor_arg(),
            output_grad.into_tensor_arg(),
            grad_input.clone().into_tensor_arg(),
            param_partials.clone().into_tensor_arg(),
            width,
            parameter_grads,
        );
        if let Some(node) = input_node {
            grads.register::<Wgpu>(node.id, grad_input);
        }
        if parameter_grads {
            let grad_gain = empty(&input, [1, width]);
            let grad_bias = empty(&input, [1, width]);
            kernels::param_grads::launch(
                &input.client,
                CubeCount::Static(width.div_ceil(32) as u32, 1, 1),
                CubeDim::new_1d(LANES),
                param_partials.into_tensor_arg(),
                grad_gain.clone().into_tensor_arg(),
                grad_bias.clone().into_tensor_arg(),
                width,
                rows as u32,
            );
            if let Some(node) = gain_node {
                grads.register::<Wgpu>(node.id, grad_gain);
            }
            if let Some(node) = bias_node {
                grads.register::<Wgpu>(node.id, grad_bias);
            }
        }
    }
}

pub(super) fn apply(input: Tensor<2>, gain: Tensor<2>, bias: Tensor<2>) -> Tensor<2> {
    let inputs = [input, gain, bias];
    if inputs.iter().any(Tensor::is_autodiff) {
        let parents = inputs.map(|t| {
            t.autodiff()
                .try_into_primitive::<Autodiff<Wgpu>>()
                .expect("native Metal autodiff tensor")
        });
        let prep = LayerNormSilu
            .prepare::<NoCheckpointing>(parents.each_ref().map(|t| t.node()))
            .compute_bound()
            .stateful();
        let inputs = parents.map(|t| into_contiguous(t.into_primitive()));
        let output = forward(&inputs);
        let result = match prep {
            OpsKind::Tracked(p) => p.finish(inputs, output),
            OpsKind::UnTracked(p) => p.finish(output),
        };
        Tensor::from_primitive::<Autodiff<Wgpu>>(result)
    } else {
        let inputs = inputs
            .map(|t| into_contiguous(t.try_into_primitive::<Wgpu>().expect("native Metal tensor")));
        Tensor::from_primitive::<Wgpu>(forward(&inputs))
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
        for (rows, width) in [(5, 1), (5, 37), (73, 256), (33, 2048)] {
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
            let gain = vector(0.7);
            let bias = vector(-0.4);
            let cot = (h.clone() * 1.3 + 0.7).cos();
            assert!(supported(&h));
            let plain = apply(h.clone(), gain.clone(), bias.clone());
            let expected = reference_activation(h.clone(), &gain, &bias);
            assert!(!plain.is_autodiff());
            assert!((plain - expected).abs().max().into_scalar::<f32>() < 1e-4);
            for mask in 1..8 {
                let track = |t: &Tensor<2>, bit| {
                    if mask & bit != 0 {
                        t.clone().autodiff().require_grad()
                    } else {
                        t.clone()
                    }
                };
                let [x, g, b] = [track(&h, 1), track(&gain, 2), track(&bias, 4)];
                let eval = |y: Tensor<2>| {
                    let grad = (y.clone() * cot.clone()).sum().backward();
                    let mut values = vec![y.inner()];
                    values.extend(
                        [&x, &g, &b]
                            .into_iter()
                            .filter(|t| t.is_tracked())
                            .map(|t| t.grad(&grad).expect("tracked input gradient")),
                    );
                    values
                };
                let expected = eval(reference_activation(x.clone(), &g, &b));
                let actual = eval(apply(x.clone(), g.clone(), b.clone()));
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
}
