use cubecl::prelude::*;

const LANES: u32 = 256;

#[cube(launch)]
pub(super) fn row_norms(input: &Tensor<f32>, norms: &mut Tensor<f32>, rows: u32, cols: u32) {
    let r = ABSOLUTE_POS as u32;
    if r < rows {
        let base = (r * cols) as usize;
        let mut sum = 0.0f32;
        for c in 0..cols {
            let v = input[base + c as usize];
            sum += v * v;
        }
        norms[r as usize] = f32::sqrt(sum);
    }
}

/// Computes `3.0 * median({x in norms | x > 0})` bit-exactly on GPU via 4-bit radix select.
///
/// Writes `-1.0` when no positive norms exist or `3.0 * median` is non-finite.
#[cube(launch)]
pub(super) fn median_cap(norms: &Tensor<f32>, cap_out: &mut Tensor<f32>, n: u32) {
    let mut partial = Shared::<[u32]>::new_slice(256usize);
    let mut hist = Shared::<[u32]>::new_slice(16usize);
    let mut local_hist = Array::<u32>::new(16usize);

    let tid = UNIT_POS;
    let plane = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let num_planes = (CUBE_DIM / PLANE_DIM) as usize;

    let mut live_count = 0u32;
    let mut rem_lo = 0u32;
    let mut rem_hi = 0u32;
    let mut mask = 0u32;
    let mut prefix = 0u32;
    let mut diverged = 0u32;
    let mut prefix_lo = 0u32;
    let mut prefix_hi = 0u32;

    let mut pass = 0u32;
    while pass < 8u32 {
        let shift = 28u32 - 4u32 * pass;
        #[unroll]
        for b in 0..16usize {
            local_hist[b] = 0u32;
        }
        let mut i = tid;
        while i < n {
            let v = norms[i as usize];
            if v > 0.0f32 {
                let bits = u32::reinterpret(v);
                if (bits & mask) == prefix {
                    let nib = ((bits >> shift) & 15u32) as usize;
                    local_hist[nib] += 1u32;
                }
            }
            i += LANES;
        }

        #[unroll]
        for b in 0..16usize {
            let s = plane_sum(local_hist[b]);
            if lane == 0 {
                partial[plane * 16 + b] = s;
            }
        }
        sync_cube();
        if tid < 16u32 {
            let b = tid as usize;
            let mut total = 0u32;
            for pl in 0..num_planes {
                total += partial[pl * 16 + b];
            }
            hist[b] = total;
        }
        sync_cube();

        if pass == 0u32 {
            let mut total = 0u32;
            #[unroll]
            for b in 0..16usize {
                total += hist[b];
            }
            live_count = total;
            if live_count == 0u32 {
                break;
            }
            rem_lo = (live_count - 1u32) / 2u32;
            rem_hi = live_count / 2u32;
        }

        let mut acc = 0u32;
        let mut bin_lo = 16u32;
        let mut bin_hi = 16u32;
        let mut before_lo = 0u32;
        let mut before_hi = 0u32;
        #[unroll]
        for b in 0..16usize {
            let cnt = hist[b];
            let next = acc + cnt;
            if bin_lo == 16u32 && next > rem_lo {
                bin_lo = b as u32;
                before_lo = acc;
            }
            if bin_hi == 16u32 && next > rem_hi {
                bin_hi = b as u32;
                before_hi = acc;
            }
            acc = next;
        }

        mask |= 15u32 << shift;
        if bin_lo == bin_hi {
            prefix |= bin_lo << shift;
            rem_lo -= before_lo;
            rem_hi -= before_hi;
        } else {
            diverged = 1u32;
            prefix_lo = prefix | (bin_lo << shift);
            prefix_hi = prefix | (bin_hi << shift);
            break;
        }

        pass += 1u32;
    }

    if live_count == 0u32 {
        if tid == 0u32 {
            cap_out[0] = -1.0f32;
        }
    } else if diverged == 0u32 {
        if tid == 0u32 {
            let med = f32::reinterpret(prefix);
            let cap = 3.0f32 * med;
            let cap_bits = u32::reinterpret(cap);
            let is_finite = (cap_bits & 0x7F80_0000u32) != 0x7F80_0000u32;
            cap_out[0] = select(is_finite, cap, -1.0f32);
        }
    } else {
        let mut max_lo = 0u32;
        let mut min_hi = 0xFFFF_FFFFu32;
        let mut i = tid;
        while i < n {
            let v = norms[i as usize];
            if v > 0.0f32 {
                let bits = u32::reinterpret(v);
                if (bits & mask) == prefix_lo {
                    max_lo = select(bits > max_lo, bits, max_lo);
                }
                if (bits & mask) == prefix_hi {
                    min_hi = select(bits < min_hi, bits, min_hi);
                }
            }
            i += LANES;
        }

        let p_max = plane_max(max_lo);
        let p_min = plane_min(min_hi);
        if lane == 0 {
            partial[plane] = p_max;
            partial[16 + plane] = p_min;
        }
        sync_cube();
        if tid == 0u32 {
            let mut final_max = 0u32;
            let mut final_min = 0xFFFF_FFFFu32;
            for pl in 0..num_planes {
                let a = partial[pl];
                let b = partial[16 + pl];
                final_max = select(a > final_max, a, final_max);
                final_min = select(b < final_min, b, final_min);
            }
            let med = (f32::reinterpret(final_max) + f32::reinterpret(final_min)) * 0.5f32;
            let cap = 3.0f32 * med;
            let cap_bits = u32::reinterpret(cap);
            let is_finite = (cap_bits & 0x7F80_0000u32) != 0x7F80_0000u32;
            cap_out[0] = select(is_finite, cap, -1.0f32);
        }
    }
}

#[cube(launch)]
pub(super) fn scale_rows(
    input: &Tensor<f32>,
    norms: &Tensor<f32>,
    cap_buf: &Tensor<f32>,
    output: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
) {
    let r = ABSOLUTE_POS as u32;
    if r < rows {
        let cap = cap_buf[0];
        let active = cap >= 0.0f32;
        let norm = norms[r as usize];
        let is_nan = (u32::reinterpret(norm) & 0x7FFF_FFFFu32) > 0x7F80_0000u32;
        let raw_scale = (1.0f32 / (norm + 1e-30f32)) * cap;
        let clamped = select(raw_scale < 1.0f32, raw_scale, 1.0f32);
        let scale = select(is_nan, norm, clamped);
        let base = (r * cols) as usize;
        for c in 0..cols {
            let v = input[base + c as usize];
            output[base + c as usize] = select(active, v * scale, v);
        }
    }
}
