use cubecl::prelude::*;

/// Single-kernel reverse-time TD(lambda) recurrence (1 thread per world).
/// Replaces `~10 * horizon` eager Burn tensor ops with 1 coalesced Metal launch.
#[cube(launch)]
pub(super) fn td_lambda<B: Int>(
    reward: &Tensor<f32>,
    terminal: &Tensor<B>,
    done: &Tensor<B>,
    next_value: &Tensor<f32>,
    out: &mut Tensor<f32>,
    horizon: u32,
    worlds: u32,
) {
    let w = ABSOLUTE_POS_X as usize;
    let nw = worlds as usize;
    if w >= nw {
        terminate!();
    }
    let h = horizon as usize;
    let mut next = next_value[(h - 1) * nw + w];
    let mut step = 0usize;
    while step < h {
        let t = h - 1 - step;
        let idx = t * nw + w;
        let val = next_value[idx];
        let is_done = done[idx] != B::new(0);
        let is_term = terminal[idx] != B::new(0);
        let cont = select(is_done, val, next);
        let boot = val * 0.05f32 + cont * 0.95f32;
        let gamma = select(is_term, 0.0f32, 0.99f32);
        next = reward[idx] + boot * gamma;
        out[idx] = next;
        step += 1;
    }
}

#[cube]
fn cube_sum_256(val: f32) -> f32 {
    let s = plane_sum(val);
    let mut partial = Shared::<[f32]>::new_slice(16usize);
    let group = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    if lane == 0 {
        partial[group] = s;
    }
    sync_cube();
    let mut x = 0.0f32;
    if lane < (CUBE_DIM / PLANE_DIM) as usize {
        x = partial[lane];
    }
    plane_sum(x)
}

/// Grid-strided sum-of-squares partial reduction writing `grid_x` scalars at `partials[offset..]`.
#[cube(launch)]
pub(super) fn sum_sq_partials(x: &Tensor<f32>, partials: &mut Tensor<f32>, n: u32, offset: u32) {
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut idx = ABSOLUTE_POS_X as usize;
    let len = n as usize;
    let mut acc = 0.0f32;
    while idx < len {
        let v = x[idx];
        acc += v * v;
        idx += stride;
    }
    let total = cube_sum_256(acc);
    if UNIT_POS == 0 {
        partials[offset as usize + CUBE_POS_X as usize] = total;
    }
}

/// Reduces `total_partials` squared norms into a single scalar `max(sqrt(sum), 1.0)` or `sqrt(sum) + eps`.
#[cube(launch)]
pub(super) fn finalize_norm(
    partials: &Tensor<f32>,
    norm_out: &mut Tensor<f32>,
    total_partials: u32,
    eps: f32,
    #[comptime] clamp_one: bool,
) {
    let mut idx = UNIT_POS as usize;
    let len = total_partials as usize;
    let mut acc = 0.0f32;
    while idx < len {
        acc += partials[idx];
        idx += 256;
    }
    let total = cube_sum_256(acc);
    if UNIT_POS == 0 {
        let root = f32::sqrt(total);
        norm_out[0] = if clamp_one {
            f32::max(root, 1.0f32)
        } else {
            root + eps
        };
    }
}

/// Single-pass fused Adam / Nesterov-Adam parameter & moment update.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn adam_step(
    p: &Tensor<f32>,
    g: &Tensor<f32>,
    m: &Tensor<f32>,
    v: &Tensor<f32>,
    norm: &Tensor<f32>,
    p_out: &mut Tensor<f32>,
    m_out: &mut Tensor<f32>,
    v_out: &mut Tensor<f32>,
    n: u32,
    b1: f32,
    one_m_b1: f32,
    b2: f32,
    one_m_b2: f32,
    m_coeff: f32,
    g_coeff: f32,
    inv_bc2: f32,
    step_scale: f32,
    #[comptime] clamp_grad: bool,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= n as usize {
        terminate!();
    }
    let mut gi = g[i] / norm[0];
    if clamp_grad {
        gi = clamp(gi, -0.1f32, 0.1f32);
    }
    let mi = m[i] * b1 + gi * one_m_b1;
    let vi = v[i] * b2 + (gi * gi) * one_m_b2;
    let m_hat = mi * m_coeff + gi * g_coeff;
    let denom = f32::sqrt(vi * inv_bc2) + 1e-8f32;
    p_out[i] = p[i] - (m_hat / denom) * step_scale;
    m_out[i] = mi;
    v_out[i] = vi;
}

/// Fused Muon pre-orthogonalization step: global-norm division, `[-0.1, 0.1]` clamp,
/// momentum EMA, and Nesterov lookahead in 1 pass.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn muon_pre(
    g: &Tensor<f32>,
    m: &Tensor<f32>,
    norm: &Tensor<f32>,
    m_out: &mut Tensor<f32>,
    nes_out: &mut Tensor<f32>,
    n: u32,
    beta: f32,
    one_m_beta: f32,
    m_coeff: f32,
    g_coeff: f32,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= n as usize {
        terminate!();
    }
    let gi = clamp(g[i] / norm[0], -0.1f32, 0.1f32);
    let mi = m[i] * beta + gi * one_m_beta;
    m_out[i] = mi;
    nes_out[i] = mi * m_coeff + gi * g_coeff;
}

/// Fused normalization + optional transpose + dtype cast for Muon Newton-Schulz entry.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn muon_norm_cast<O: Float>(
    src: &Tensor<f32>,
    norm: &Tensor<f32>,
    out: &mut Tensor<O>,
    rows: u32,
    cols: u32,
    #[comptime] transpose: bool,
) {
    let idx = ABSOLUTE_POS_X as usize;
    let r_len = rows as usize;
    let c_len = cols as usize;
    if idx >= r_len * c_len {
        terminate!();
    }
    let inv_norm = 1.0f32 / norm[0];
    let src_idx = if transpose {
        // Output has shape [cols, rows]; `idx = out_r * rows + out_c` reads `src[out_c * cols + out_r]`.
        let out_r = idx / r_len;
        let out_c = idx % r_len;
        out_c * c_len + out_r
    } else {
        idx
    };
    out[idx] = O::cast_from(src[src_idx] * inv_norm);
}

/// Fused FP32-accumulated linear combination `out = cast(alpha * f32(a) + beta * f32(b))` for Newton-Schulz.
#[cube(launch)]
pub(super) fn axpby_float<T: Float>(
    a: &Tensor<T>,
    b: &Tensor<T>,
    out: &mut Tensor<T>,
    n: u32,
    alpha: f32,
    beta: f32,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= n as usize {
        terminate!();
    }
    let v = f32::cast_from(a[i]) * alpha + f32::cast_from(b[i]) * beta;
    out[i] = T::cast_from(v);
}

/// Fused Muon parameter update: `p_out = p - cast_f32(u_maybe_T) * step_scale`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn muon_apply_update<U: Float>(
    p: &Tensor<f32>,
    u: &Tensor<U>,
    p_out: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    step_scale: f32,
    #[comptime] transpose: bool,
) {
    let idx = ABSOLUTE_POS_X as usize;
    let r_len = rows as usize;
    let c_len = cols as usize;
    if idx >= r_len * c_len {
        terminate!();
    }
    let u_idx = if transpose {
        // `p` is `[rows, cols]`, `u` is `[cols, rows]`; read `u[c * rows + r]`.
        let r = idx / c_len;
        let c = idx % c_len;
        c * r_len + r
    } else {
        idx
    };
    p_out[idx] = p[idx] - f32::cast_from(u[u_idx]) * step_scale;
}

/// Single-pass fused EMA `out = old * decay + new_val * (1 - decay)`.
#[cube(launch)]
pub(super) fn ema_f32(
    old: &Tensor<f32>,
    new_val: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n: u32,
    decay: f32,
    one_m_decay: f32,
) {
    let i = ABSOLUTE_POS_X as usize;
    if i >= n as usize {
        terminate!();
    }
    out[i] = old[i] * decay + new_val[i] * one_m_decay;
}
