use crate::math::Quat;
use cubecl::prelude::*;

#[cube(launch)]
pub(super) fn angle_forward(q: &[f32], r: &[f32], output: &mut [f32], n: u32) {
    let row = ABSOLUTE_POS;
    if row < n as usize {
        output[row] = Quat::load(q, row * 4).geodesic_angle_sq(Quat::load(r, row * 4));
    }
}

#[cube(launch)]
pub(super) fn angle_backward(
    q: &[f32],
    r: &[f32],
    grad: &[f32],
    dq: &mut [f32],
    dr: &mut [f32],
    n: u32,
) {
    let row = ABSOLUTE_POS;
    if row < n as usize {
        let pair = Quat::load(q, row * 4).geodesic_angle_sq_bwd(Quat::load(r, row * 4), grad[row]);
        pair.dq.store(dq, row * 4);
        pair.dr.store(dr, row * 4);
    }
}

#[cube(launch)]
pub(super) fn gather_goal_i32(
    goal_lib: &[f32],
    clip_end: &[i32],
    frames: &[i32],
    output: &mut [f32],
    channels: u32,
    horizon: u32,
    stride: u32,
) {
    let w = CUBE_POS_X as usize;
    let f0 = frames[w];
    let end = clip_end[f0 as usize];
    let ch = channels as usize;
    let total = (horizon * channels) as usize;
    let out_base = w * total;
    let mut idx = UNIT_POS as usize;
    while idx < total {
        let k = idx / ch;
        let c = idx - k * ch;
        let raw = f0 + (k as u32 * stride) as i32;
        let clamped = select(raw < end, raw, end);
        output[out_base + idx] = goal_lib[clamped as usize * ch + c];
        idx += 256;
    }
}
