#include <metal_stdlib>
using namespace metal;

namespace sensor {
inline ulong splitmix(thread ulong& seed) {
    seed += 0x9e3779b97f4a7c15ul;
    ulong z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

inline ulong next(thread ulong4& s) {
    ulong sum = s.x + s.w;
    ulong output = ((sum << 23) | (sum >> 41)) + s.x;
    ulong t = s.y << 17;
    s.z ^= s.x;
    s.w ^= s.y;
    s.y ^= s.z;
    s.x ^= s.w;
    s.z ^= t;
    s.w = (s.w << 45) | (s.w >> 19);
    return output;
}
}

kernel void tracking_sensor_noise(device const uint* keys, device float* samples, device uint* next_keys,
                                  constant int* args, uint i [[thread_position_in_grid]]) {
    if (i >= uint(args[0])) return;
    ulong seed = ulong(keys[2*i]) | (ulong(keys[2*i+1]) << 32);
    ulong4 state;
    for (uint k = 0; k < 4; ++k) state[k] = sensor::splitmix(seed);
    ulong next = sensor::next(state);
    next_keys[2*i] = uint(next);
    next_keys[2*i+1] = uint(next >> 32);
    for (uint j = 0; j < 64; ++j) {
        float limit = j < 29 ? 0.01f : (j < 61 ? 0.1f : 0.05f);
        uint mantissa = uint(sensor::next(state) >> 41);
        float unit = as_type<float>(0x3f800000u | mantissa) - 1.0f;
        // rand 0.9.5 UniformFloat rounds the product before adding its lower bound.
        volatile float scaled = unit * (2.0f * limit);
        samples[93*i+j] = scaled - limit;
    }
    for (uint j = 64; j < 93; ++j) samples[93*i+j] = 0.0f;
}
