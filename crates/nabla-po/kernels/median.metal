kernel void live_median_scales(device const float *norms [[buffer(0)]],
                               device float *scale [[buffer(1)]],
                               uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint count = 2048;
    constexpr uint threads = 256;
    threadgroup float sorted[count];
    threadgroup uint live[threads];
    uint positives = 0;
    for (uint i = lane; i < count; i += threads) {
        float norm = norms[i];
        positives += uint(norm > 0.0f);
        sorted[i] = norm > 0.0f ? norm : INFINITY;
    }
    live[lane] = positives;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride > 0; stride >>= 1) {
        if (lane < stride) live[lane] += live[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint span = 2; span <= count; span <<= 1) {
        for (uint stride = span / 2; stride > 0; stride >>= 1) {
            for (uint pair = lane; pair < count / 2; pair += threads) {
                uint lo = 2 * (pair - pair % stride) + pair % stride;
                uint hi = lo + stride;
                float a = sorted[lo], b = sorted[hi];
                bool ascend = (lo & span) == 0;
                sorted[lo] = ascend ? min(a, b) : max(a, b);
                sorted[hi] = ascend ? max(a, b) : min(a, b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint n = live[0];
    float mid = sorted[n / 2];
    if (n > 0 && (n & 1) == 0) mid = (mid + sorted[n / 2 - 1]) * 0.5f;
    float cap = 3.0f * mid;
    for (uint i = lane; i < count; i += threads) {
        float factor = 1.0f;
        if (n > 0 && isfinite(cap)) {
            factor = isnan(norms[i]) ? norms[i] : min((1.0f / (norms[i] + 1e-30f)) * cap, 1.0f);
        }
        scale[i] = factor;
    }
}
