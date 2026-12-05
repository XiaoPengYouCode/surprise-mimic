use cubecl::prelude::*;

// Nullable addresses use signed word offsets.
pub(super) const NULL: i32 = -1;

#[cube]
pub(super) fn __ffs(value: i32) -> i32 {
    i32::cast_from(u32::find_first_set(u32::reinterpret(value)))
}

#[cube]
pub(super) fn __popc(value: u32) -> i32 {
    i32::cast_from(u32::count_ones(value))
}

#[cube]
pub(super) fn ballot(predicate: bool) -> u32 {
    // The solver launches one 32-lane plane per world.
    plane_ballot(predicate).extract(0usize)
}

#[cube]
pub(super) fn match_any(value: i32) -> u32 {
    let mut mask = 0u32;
    for lane in 0u32..32 {
        let matches = plane_shuffle(value, lane) == value;
        mask |= u32::cast_from(matches) << lane;
    }
    mask
}

#[cube]
pub(super) fn shuffle_wide(value: u64, lane: u32) -> u64 {
    let low = (value & 0xffff_ffff) as u32;
    let high = (value >> 32u64) as u32;
    let low = plane_shuffle(low, lane) as u64;
    let high = plane_shuffle(high, lane) as u64;
    low | (high << 32u64)
}

#[cube]
pub(super) fn pack_dofs(a: u32, b: u32, c: u32, d: u32) -> u32 {
    (a & 0xff) | ((b & 0xff) << 8u32) | ((c & 0xff) << 16u32) | ((d & 0xff) << 24u32)
}
