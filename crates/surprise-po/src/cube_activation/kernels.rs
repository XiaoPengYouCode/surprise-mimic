use cubecl::prelude::*;

// Each cube handles one row. Share one pair of partial sums per plane, then
// let every plane reduce the same partials so all lanes get the result.
#[cube]
fn row_sum(a: f32, b: f32) -> (f32, f32) {
    let a = plane_sum(a);
    let b = plane_sum(b);
    let mut partial = Shared::<[f32]>::new_slice(32usize);
    let group = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    if lane == 0 {
        partial[group] = a;
        partial[16 + group] = b;
    }
    sync_cube();
    let mut x = 0.0;
    let mut y = 0.0;
    if lane < (CUBE_DIM / PLANE_DIM) as usize {
        x = partial[lane];
        y = partial[16 + lane];
    }
    (plane_sum(x), plane_sum(y))
}

#[cube]
fn moments(input: &Tensor<f32>, #[comptime] width: usize) -> (f32, f32) {
    let start = CUBE_POS_X as usize * width;
    let mut sum = 0.0;
    let mut squares = 0.0;
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            let x = input[start + col];
            sum += x;
            squares += x * x;
        }
    }
    let (sum, squares) = row_sum(sum, squares);
    let mean = sum / width as f32;
    (mean, squares / width as f32 - mean * mean)
}

#[cube(launch)]
pub(super) fn forward(
    input: &Tensor<f32>,
    gain: &Tensor<f32>,
    bias: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] width: usize,
) {
    let (mean, variance) = moments(input, width);
    let inv = 1.0 / f32::sqrt(f32::max(variance, 0.0) + 1e-5);
    let start = CUBE_POS_X as usize * width;
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            let z = (input[start + col] - mean) * inv * gain[col] + bias[col];
            out[start + col] = z / (1.0 + f32::exp(-z));
        }
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    input: &Tensor<f32>,
    gain: &Tensor<f32>,
    bias: &Tensor<f32>,
    cot: &Tensor<f32>,
    dx: &mut Tensor<f32>,
    partial: &mut Tensor<f32>,
    #[comptime] width: usize,
    #[comptime] params: bool,
) {
    let (mean, variance) = moments(input, width);
    let inv = 1.0 / f32::sqrt(f32::max(variance, 0.0) + 1e-5);
    let start = CUBE_POS_X as usize * width;
    let mut normalized = Array::<f32>::new(width.div_ceil(256));
    let mut grads = Array::<f32>::new(width.div_ceil(256));
    let mut sum = 0.0;
    let mut weighted = 0.0;
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            let i = start + col;
            let u = (input[i] - mean) * inv;
            let z = u * gain[col] + bias[col];
            let sig = 1.0 / (1.0 + f32::exp(-z));
            let ds = cot[i] * (sig + z * sig * (1.0 - sig));
            let grad = ds * gain[col];
            normalized[j] = u;
            grads[j] = grad;
            sum += grad;
            weighted += grad * u;
            if params {
                partial[2 * i] = ds * u;
                partial[2 * i + 1] = ds;
            }
        }
    }
    sync_cube();
    let (sum, weighted) = row_sum(sum, weighted);
    let avg = sum / width as f32;
    // Burn's clamp_min passes the gradient through at equality.
    let correction = select(variance >= 0.0, weighted / width as f32, 0.0);
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            dx[start + col] = inv * (grads[j] - avg - normalized[j] * correction);
        }
    }
}

#[cube(launch)]
pub(super) fn param_grads(
    partial: &Tensor<f32>,
    dg: &mut Tensor<f32>,
    db: &mut Tensor<f32>,
    #[comptime] width: usize,
    rows: u32,
) {
    let t = UNIT_POS as usize;
    let col = CUBE_POS_X as usize * 32 + t % 32;
    let lane = t / 32;
    let mut g = 0.0;
    let mut b = 0.0;
    if col < width {
        let mut r = lane;
        while r < rows as usize {
            let i = 2 * (r * width + col);
            g += partial[i];
            b += partial[i + 1];
            r += 8;
        }
    }
    let mut sums = Shared::<[f32]>::new_slice(512usize);
    sums[t] = g;
    sums[256 + t] = b;
    sync_cube();
    if lane == 0 && col < width {
        #[unroll]
        for j in 1usize..8 {
            g += sums[t + j * 32];
            b += sums[256 + t + j * 32];
        }
        dg[col] = g;
        db[col] = b;
    }
}
