#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <bool ta, bool tb>
void product(device bfloat *a, device bfloat *b, device bfloat *dst,
             constant int *p, uint2 group) {
    constexpr int tm = 64, tn = 64;
    const int n = p[1], k = p[2];
    const int y = int(group.y) * tm, x = int(group.x) * tn;
    auto lhs = tensor(a + y * p[3], dextents<int, 2>{ta ? tm : k, ta ? k : tm},
                      array<int, 2>{1, ta ? p[4] : p[3]});
    auto rhs = tensor(b + x * p[6], dextents<int, 2>{tb ? k : tn, tb ? tn : k},
                      array<int, 2>{1, tb ? p[6] : p[5]});
    auto out = tensor(dst + y * n + x, dextents<int, 2>{tn, tm}, array<int, 2>{1, n});
    constexpr auto desc = matmul2d_descriptor(tm, tn, int(dynamic_extent), ta, tb);
    matmul2d<desc, execution_simdgroup> op;
    auto sum = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
    op.run(lhs, rhs, sum);
    auto quant = op.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), bfloat>();
    for (unsigned i = 0; i < quant.get_capacity(); ++i) quant[i] = bfloat(sum[i]);
    quant.store(out);
}

kernel void nabla_bf16_gemm(device bfloat *a [[buffer(0)]],
                            device bfloat *b [[buffer(1)]],
                            device bfloat *dst [[buffer(2)]],
                            constant int *p [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    if (p[3] == 1) {
        if (p[5] == 1) product<true, true>(a, b, dst, p, group);
        else product<true, false>(a, b, dst, p, group);
    } else {
        if (p[5] == 1) product<false, true>(a, b, dst, p, group);
        else product<false, false>(a, b, dst, p, group);
    }
}
