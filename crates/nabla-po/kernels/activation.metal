#include <metal_stdlib>
using namespace metal;

inline float2 row_sum(float2 v, threadgroup float2* scratch, uint group, uint lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[group] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float2 total = simd_sum(lane < 8 ? scratch[lane] : float2(0));
        if (lane == 0) scratch[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

kernel void ln_silu(device const float* h [[buffer(0)]], device const float* gain [[buffer(1)]], device const float* bias [[buffer(2)]],
                    device float* out [[buffer(3)]], constant uint& width [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 scratch[8];
    uint start = row * width;
    float2 moments = 0;
    for (uint i=t; i<width; i+=256) {
        float x = h[start+i];
        moments += float2(x,x*x);
    }
    moments = row_sum(moments,scratch,group,lane) / float(width);
    float inv = 1.0f/sqrt(max(moments.y-moments.x*moments.x,0.0f)+1e-5f);
    for (uint i=t; i<width; i+=256) {
        float z = (h[start+i]-moments.x)*inv*gain[i]+bias[i];
        out[start+i] = z/(1.0f+exp(-z));
    }
}

kernel void ln_silu_vjp(device const float* h [[buffer(0)]], device const float* gain [[buffer(1)]], device const float* bias [[buffer(2)]],
                        device const float* cot [[buffer(3)]], device float* dx [[buffer(4)]], device float2* partial [[buffer(5)]],
                        constant uint2& config [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint group [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 scratch[8];
    uint width=config.x, start=row*width;
    float2 moments=0;
    for(uint i=t;i<width;i+=256){
        float x=h[start+i]; moments+=float2(x,x*x);
    }
    moments=row_sum(moments,scratch,group,lane)/float(width);
    float var=moments.y-moments.x*moments.x;
    float inv=1.0f/sqrt(max(var,0.0f)+1e-5f);
    float dv=var>0.0f?1.0f:(var==0.0f?0.5f:0.0f);
    float2 sums=0.0f;
    float u[8], g[8];
    for(uint j=0,i=t;i<width;i+=256,++j) {
        u[j]=(h[start+i]-moments.x)*inv;
        float z=u[j]*gain[i]+bias[i], sig=1.0f/(1.0f+exp(-z));
        float ds=cot[start+i]*(sig+z*sig*(1.0f-sig));
        g[j]=ds*gain[i];
        sums+=float2(g[j],g[j]*u[j]);
        if(config.y) partial[start+i]=float2(ds*u[j],ds);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sums=row_sum(sums,scratch,group,lane)/float(width);
    for(uint j=0,i=t;i<width;i+=256,++j)
        dx[start+i]=inv*(g[j]-sums.x-u[j]*dv*sums.y);
}

kernel void ln_silu_params(device const float2* partial [[buffer(0)]],device float* dg [[buffer(1)]],device float* db [[buffer(2)]],
                           constant uint2& dims [[buffer(3)]],uint block [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
    threadgroup float2 sums[256];
    uint w=dims.x, col=block*32+(t%32), lane=t/32;
    float2 v=0;
    if(col<w) for(uint r=lane;r<dims.y;r+=8) v+=partial[r*w+col];
    sums[t]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0 && col<w) {
        for(uint j=1;j<8;++j) v+=sums[t+32*j];
        dg[col]=v.x; db[col]=v.y;
    }
}
