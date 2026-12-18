// CubeCL requires explicit `a[i] = a[i] + x` writes on indexed arrays/slices.
#![allow(clippy::assign_op_pattern)]

use cubecl::prelude::*;

// Each cube processes a tile of rows. Share one pair of partial sums per plane, then
// let every plane reduce the same partials so all lanes get the result. The trailing
// `sync_cube()` keeps `partial` safe across consecutive `row_sum` calls within a tile.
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
    let mut x = 0.0f32;
    let mut y = 0.0f32;
    if lane < (CUBE_DIM / PLANE_DIM) as usize {
        x = partial[lane];
        y = partial[16 + lane];
    }
    let sa = plane_sum(x);
    let sb = plane_sum(y);
    sync_cube();
    (sa, sb)
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn forward<I: Float, O: Float>(
    input: &Tensor<I>,
    lin_bias: &Tensor<f32>,
    gain: &Tensor<f32>,
    bias: &Tensor<f32>,
    out: &mut Tensor<O>,
    #[comptime] width: usize,
    #[comptime] has_lin_bias: bool,
) {
    let start = CUBE_POS_X as usize * width;
    let mut xs = Array::<f32>::new(width.div_ceil(256));
    let mut sum = 0.0f32;
    let mut squares = 0.0f32;
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            let mut x = f32::cast_from(input[start + col]);
            if has_lin_bias {
                x += lin_bias[col];
            }
            xs[j] = x;
            sum += x;
            squares += x * x;
        }
    }
    let (sum, squares) = row_sum(sum, squares);
    let mean = sum / width as f32;
    let variance = squares / width as f32 - mean * mean;
    let inv = 1.0f32 / f32::sqrt(f32::max(variance, 0.0f32) + 1e-5f32);
    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            let z = (xs[j] - mean) * inv * gain[col] + bias[col];
            out[start + col] = O::cast_from(z / (1.0f32 + f32::exp(-z)));
        }
    }
}

/// Tiled LayerNorm+SiLU backward (with optional fused `BF16` casts and `lin_bias`).
///
/// Each cube loops over up to `tile_rows` consecutive rows, accumulating parameter gradients
/// (`dg`, `db`, and optionally `d_lin_bias`) in thread registers and emitting a single
/// coalesced `[tiles, stride, width]` partial per cube — cutting `param_partials` DRAM
/// traffic by up to `64×` on `16384 × 1024` layers.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn backward<I: Float, O: Float>(
    input: &Tensor<I>,
    lin_bias: &Tensor<f32>,
    gain: &Tensor<f32>,
    bias: &Tensor<f32>,
    cot: &Tensor<O>,
    dx: &mut Tensor<I>,
    partial: &mut Tensor<f32>,
    total_rows: u32,
    tile_rows: u32,
    #[comptime] width: usize,
    #[comptime] has_lin_bias: bool,
    #[comptime] params: bool,
    #[comptime] write_dx: bool,
) {
    let cube_id = CUBE_POS_X as usize;
    let r_start = cube_id * (tile_rows as usize);
    let r_end = min(r_start + (tile_rows as usize), total_rows as usize);

    let mut gain_reg = Array::<f32>::new(width.div_ceil(256));
    let mut bias_reg = Array::<f32>::new(width.div_ceil(256));
    let mut lb_reg = Array::<f32>::new(width.div_ceil(256));
    let mut acc_g = Array::<f32>::new(width.div_ceil(256));
    let mut acc_b = Array::<f32>::new(width.div_ceil(256));
    let mut acc_lb = Array::<f32>::new(width.div_ceil(256));

    #[unroll]
    for j in 0..width.div_ceil(256) {
        let col = UNIT_POS as usize + j * 256;
        if col < width {
            gain_reg[j] = gain[col];
            bias_reg[j] = bias[col];
            if has_lin_bias {
                lb_reg[j] = lin_bias[col];
            }
        }
        if params {
            acc_g[j] = 0.0f32;
            acc_b[j] = 0.0f32;
            if has_lin_bias {
                acc_lb[j] = 0.0f32;
            }
        }
    }

    let mut normalized = Array::<f32>::new(width.div_ceil(256));
    let mut grads = Array::<f32>::new(width.div_ceil(256));

    let mut r = r_start;
    while r < r_end {
        let start = r * width;
        let mut x_sum = 0.0f32;
        let mut x_sq = 0.0f32;
        #[unroll]
        for j in 0..width.div_ceil(256) {
            let col = UNIT_POS as usize + j * 256;
            if col < width {
                let mut x = f32::cast_from(input[start + col]);
                if has_lin_bias {
                    x += lb_reg[j];
                }
                normalized[j] = x;
                x_sum += x;
                x_sq += x * x;
            }
        }
        let (x_sum, x_sq) = row_sum(x_sum, x_sq);
        let mean = x_sum / width as f32;
        let variance = x_sq / width as f32 - mean * mean;
        let inv = 1.0f32 / f32::sqrt(f32::max(variance, 0.0f32) + 1e-5f32);

        let mut g_sum = 0.0f32;
        let mut weighted = 0.0f32;
        #[unroll]
        for j in 0..width.div_ceil(256) {
            let col = UNIT_POS as usize + j * 256;
            if col < width {
                let u = (normalized[j] - mean) * inv;
                let z = u * gain_reg[j] + bias_reg[j];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-z));
                let ds = f32::cast_from(cot[start + col]) * (sig + z * sig * (1.0f32 - sig));
                let grad = ds * gain_reg[j];
                normalized[j] = u;
                grads[j] = grad;
                g_sum += grad;
                weighted += grad * u;
                if params {
                    acc_g[j] = acc_g[j] + ds * u;
                    acc_b[j] = acc_b[j] + ds;
                }
            }
        }
        let (g_sum, weighted) = row_sum(g_sum, weighted);
        let avg = g_sum / width as f32;
        // Burn's clamp_min passes the gradient through at equality.
        let correction = select(variance >= 0.0f32, weighted / width as f32, 0.0f32);
        #[unroll]
        for j in 0..width.div_ceil(256) {
            let col = UNIT_POS as usize + j * 256;
            if col < width {
                let dx_val = inv * (grads[j] - avg - normalized[j] * correction);
                if write_dx {
                    dx[start + col] = I::cast_from(dx_val);
                }
                if params && has_lin_bias {
                    acc_lb[j] = acc_lb[j] + dx_val;
                }
            }
        }
        r += 1;
    }

    if params {
        let slots = if has_lin_bias { 3usize } else { 2usize };
        let tile_base = cube_id * slots * width;
        #[unroll]
        for j in 0..width.div_ceil(256) {
            let col = UNIT_POS as usize + j * 256;
            if col < width {
                partial[tile_base + col] = acc_g[j];
                partial[tile_base + width + col] = acc_b[j];
                if has_lin_bias {
                    partial[tile_base + 2 * width + col] = acc_lb[j];
                }
            }
        }
    }
}

/// Coalesced Stage-2 reduction over `tiles` (`ceil(rows / tile_rows)`) partial rows.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn param_grads(
    partial: &Tensor<f32>,
    dg: &mut Tensor<f32>,
    db: &mut Tensor<f32>,
    dlb: &mut Tensor<f32>,
    #[comptime] width: usize,
    #[comptime] has_lin_bias: bool,
    tiles: u32,
) {
    let t = UNIT_POS as usize;
    let col = CUBE_POS_X as usize * 32 + t % 32;
    let lane = t / 32;
    let slots = if has_lin_bias { 3usize } else { 2usize };
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    let mut lb = 0.0f32;
    if col < width {
        let mut r = lane;
        while r < tiles as usize {
            let tile_base = r * slots * width;
            g += partial[tile_base + col];
            b += partial[tile_base + width + col];
            if has_lin_bias {
                lb += partial[tile_base + 2 * width + col];
            }
            r += 8;
        }
    }
    let mut sums = Shared::<[f32]>::new_slice(768usize);
    sums[t] = g;
    sums[256 + t] = b;
    if has_lin_bias {
        sums[512 + t] = lb;
    }
    sync_cube();
    if lane == 0 && col < width {
        #[unroll]
        for j in 1usize..8 {
            g += sums[t + j * 32];
            b += sums[256 + t + j * 32];
            if has_lin_bias {
                lb += sums[512 + t + j * 32];
            }
        }
        dg[col] = g;
        db[col] = b;
        if has_lin_bias {
            dlb[col] = lb;
        }
    }
}
