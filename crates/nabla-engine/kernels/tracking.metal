#include <metal_stdlib>
using namespace metal;

namespace tracking {
struct Vector {
    float3 value, deriv;
};
struct Quat {
    float4 value, deriv;
};

inline float4 mul(float4 a, float4 b) {
    return float4(a.x*b.x - dot(a.yzw, b.yzw), a.x*b.yzw + b.x*a.yzw + cross(a.yzw, b.yzw));
}

inline Quat mul(Quat a, Quat b) {
    return {mul(a.value, b.value), mul(a.deriv,b.value) + mul(a.value,b.deriv)};
}

inline Quat conjugate(Quat q) {
    return {float4(q.value.x,-q.value.yzw), float4(q.deriv.x,-q.deriv.yzw)};
}

inline Vector rotate(Quat q, Vector v) {
    float3 u = q.value.yzw, du = q.deriv.yzw;
    float3 t = 2.f*cross(u,v.value);
    float3 dt = 2.f*(cross(du,v.value)+cross(u,v.deriv));
    return {v.value + q.value.x*t + cross(u,t),
            v.deriv + q.deriv.x*t + q.value.x*dt + cross(du,t) + cross(u,dt)};
}

inline Quat joint(float radians, uint axis, bool varying) {
    float c = cos(0.5f*radians), s = sin(0.5f*radians);
    Quat q = {float4(c,0,0,0),float4(0)};
    q.value[axis] = s;
    if (varying) {
        q.deriv.x = -0.5f*s;
        q.deriv[axis] = 0.5f*c;
    }
    return q;
}

inline float4 quat(device const float* q) {
    return float4(q[0],q[1],q[2],q[3]);
}

inline void anchor(device const float* q, device const float* ref, float3 offset, uint col,
                   thread Vector& pos, thread Vector& x, thread Vector& y) {
    float4 qr = quat(q+3), dq = float4(0);
    if (col>=3 && col<7) dq[col-3] = 1.f;
    float len = length(qr), denom = max(len,1e-20f);
    float4 value = qr/denom;
    Quat root = {value, (dq - (len>=1e-20f ? value*dot(value,dq) : float4(0)))/denom};
    Quat waist = mul(root,joint(q[19],3,col==19));
    Quat torso = mul(waist,mul(joint(q[20],1,col==20),joint(q[21],2,col==21)));
    Vector loc = rotate(waist,Vector{offset,float3(0)});
    Vector delta = {float3(ref[0],ref[1],ref[2])-(float3(q[0],q[1],q[2])+loc.value),-loc.deriv};
    if (col<3) delta.deriv[col] -= 1.f;
    pos = rotate(conjugate(torso),delta);
    Quat relative = mul(conjugate(torso),Quat{quat(ref+3),float4(0)});
    x = rotate(relative,Vector{float3(1,0,0),float3(0)});
    y = rotate(relative,Vector{float3(0,1,0),float3(0)});
}

inline float4 relative(float4 q, float4 r) {
    return mul(q,float4(r.x,-r.yzw));
}
}

kernel void tracking_anchor(device const float* q, device const float* ref, device float* result,
                            constant int* args, uint index [[thread_position_in_grid]]) {
    const size_t i = index;
    if (i >= uint(args[0])) return;
    tracking::Vector p,x,y;
    tracking::anchor(q+i*36, ref+i*13, as_type<float3>(int3(args[1],args[2],args[3])),36,p,x,y);
    for (uint k=0;k<3;k++) {
        result[i*9+k] = p.value[k];
        result[i*9+3+k] = x.value[k];
        result[i*9+6+k] = y.value[k];
    }
}

kernel void tracking_anchor_vjp(device const float* q, device const float* ref, device const float* grad,
                                device float* output, constant int* args,
                                uint index [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const size_t i = index;
    for (uint col=lane;col<36;col+=32) {
        float g=0;
        if (col<7 || (col>=19 && col<=21)) {
            tracking::Vector p,x,y;
            tracking::anchor(q+i*36,ref+i*13,as_type<float3>(int3(args[1],args[2],args[3])),col,p,x,y);
            for (uint k=0;k<3;k++) {
                g += grad[i*9+k]*p.deriv[k] + grad[i*9+3+k]*x.deriv[k] + grad[i*9+6+k]*y.deriv[k];
            }
        }
        output[i*36+col] = g;
    }
}

kernel void tracking_angle(device const float* q, device const float* r, device float* out,
                           constant int* args, uint index [[thread_position_in_grid]]) {
    const size_t i = index;
    if (i>=uint(args[0])) return;
    float4 e=tracking::relative(tracking::quat(q+4*i),tracking::quat(r+4*i));
    float t=2.f*atan2(sqrt(dot(e.yzw,e.yzw)+1e-12f),abs(e.x));
    out[i] = t*t;
}

kernel void tracking_angle_vjp(device const float* qraw, device const float* rraw, device const float* grad,
                               device float* dq, device float* dr, constant int* args, uint index [[thread_position_in_grid]]) {
    const size_t i = index;
    if (i>=uint(args[0])) return;
    float4 q=tracking::quat(qraw+4*i),r=tracking::quat(rraw+4*i),e=tracking::relative(q,r);
    float b=sqrt(dot(e.yzw,e.yzw)+1e-12f), a=abs(e.x);
    float scale=grad[i]*8.f*atan2(b,a)/(a*a+b*b);
    float w=scale*(-b)*(e.x>=0.f?1.f:-1.f);
    float3 v=(scale*a/b)*e.yzw;
    float4 x=float4(w*r.x-dot(v,r.yzw),w*r.yzw+r.x*v-cross(r.yzw,v));
    float4 y=float4(w*q.x+dot(v,q.yzw),w*q.yzw-q.x*v-cross(v,q.yzw));
    for (uint k=0;k<4;k++) {
        dq[4*i+k]=x[k];
        dr[4*i+k]=y[k];
    }
}
