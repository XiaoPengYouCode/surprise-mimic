use crate::random::normal::{ERF_TWO_SIGMA, TRUNCATED_MAX, quantile};
use crate::random::{Error, Result};
use burn::backend::Wgpu;
use burn::tensor::{DType, Int, Tensor as BurnTensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::{Device as CubeDevice, prelude::*};

pub(super) fn supported(keys: &BurnTensor<2, Int>) -> bool {
    matches!(
        keys.device().as_dispatch(),
        DispatchDevice::Cube(CubeDevice::Metal(_))
    )
}

#[allow(
    clippy::manual_rotate,
    reason = "CubeCL expresses rotate-left with shifts"
)]
#[cube]
fn mix(a: u32, b: u32, #[comptime] rotation: u32) -> (u32, u32) {
    let sum = a + b;
    (sum, ((b << rotation) | (b >> (32 - rotation))) ^ sum)
}

#[cube(launch)]
fn generate_kernel(
    keys: &Tensor<u32>,
    out: &mut Tensor<u32>,
    count: u32,
    start: u32,
    #[comptime] pairs: bool,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() / (if comptime![pairs] { 2usize } else { 1usize }) {
        terminate!();
    }
    let row = i / count as usize;
    let k0 = keys[row * 2];
    let k1 = keys[row * 2 + 1];
    let k2 = 0x1bd11bdau32 ^ k0 ^ k1;
    let mut a = k0;
    let mut b = k1 + start + (i % count as usize) as u32;
    #[unroll]
    for round in 0..5u32 {
        if round % 2 == 0 {
            (a, b) = mix(a, b, 13u32);
            (a, b) = mix(a, b, 15u32);
            (a, b) = mix(a, b, 26u32);
            (a, b) = mix(a, b, 6u32);
        } else {
            (a, b) = mix(a, b, 17u32);
            (a, b) = mix(a, b, 29u32);
            (a, b) = mix(a, b, 16u32);
            (a, b) = mix(a, b, 24u32);
        }
        if round % 3 == 0 {
            a += k1;
            b += k2;
        } else if round % 3 == 1 {
            a += k2;
            b += k0;
        } else {
            a += k0;
            b += k1;
        }
        b += round + 1;
    }
    if comptime![pairs] {
        out[i * 2] = a;
        out[i * 2 + 1] = b;
    } else {
        out[i] = (a ^ b) >> 9;
    }
}

#[cube(launch)]
fn normal_kernel(mantissa: &Tensor<u32>, out: &mut Tensor<f32>, #[comptime] truncated: bool) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let m = f32::cast_from(mantissa[i]);
        let u = if comptime![truncated] {
            m * (2.0f32 * ERF_TWO_SIGMA / 8388608.0f32) - ERF_TWO_SIGMA
        } else {
            m * (1.0f32 / 4194304.0f32) - 0.99999994f32
        };
        let z = quantile(u, -f32::log1p(-u * u));
        out[i] = if comptime![truncated] {
            f32::clamp(z, -TRUNCATED_MAX, TRUNCATED_MAX)
        } else {
            z
        };
    }
}

pub(super) fn normal(mantissa: BurnTensor<2, Int>, truncated: bool) -> Result<BurnTensor<2>> {
    let shape = mantissa.dims();
    let input = mantissa
        .try_into_primitive::<Wgpu>()
        .map_err(|e| Error::Backend(format!("Threefry bits: {e:?}")))?;
    let count = shape[0] * shape[1];
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.client.empty(count * 4),
        DType::F32,
    );
    normal_kernel::launch(
        &input.client,
        CubeCount::Static(u32::try_from(count)?.div_ceil(256), 1, 1),
        CubeDim::new_1d(256),
        input.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        truncated,
    );
    Ok(BurnTensor::from_primitive::<Wgpu>(out))
}

pub(super) fn generate(
    keys: &BurnTensor<2, Int>,
    count: usize,
    start: u32,
    pairs: bool,
    shape: [usize; 2],
) -> Result<BurnTensor<2, Int>> {
    let input = into_contiguous(
        keys.clone()
            .try_into_primitive::<Wgpu>()
            .map_err(|e| Error::Backend(format!("Threefry keys: {e:?}")))?,
    );
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.client.empty(shape[0] * shape[1] * 4),
        DType::U32,
    );
    generate_kernel::launch(
        &input.client,
        CubeCount::Static(u32::try_from(shape[0] * count)?.div_ceil(256), 1, 1),
        CubeDim::new_1d(256),
        input.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        u32::try_from(count)?,
        start,
        pairs,
    );
    Ok(BurnTensor::from_primitive::<Wgpu>(out))
}
