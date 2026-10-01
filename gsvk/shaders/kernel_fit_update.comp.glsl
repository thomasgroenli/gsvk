/* gsvk fit, Jacobi step: c[i] -= omega * g[i] / D[i] where D[i] > 0, then
 * g[i] = 0 for the next step's scatter. g gathers the step's whole gradient
 * before it touches c, so small updates are not lost to c's rounding (an
 * in-place scatter into c stalls once each atomic's increment is under half
 * an ulp of c). */
#version 460

layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) buffer PrimalBuffer   { float c[]; };
layout(set = 0, binding = 1, std430) buffer GradBuffer     { float g[]; };
layout(set = 0, binding = 2, std430) readonly buffer DBuffer { float D[]; };
layout(set = 0, binding = 3, std140) uniform UpdateMeta {
    uint  n;
    float omega;
} um;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= um.n) return;
    float d = D[i];
    if (d > 0.0) c[i] -= um.omega * g[i] / d;
    g[i] = 0.0;
}
