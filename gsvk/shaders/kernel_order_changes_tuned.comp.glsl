/* gsvk order statistics: the change rate's counts (kernel_order_common.glsl).
 * Pair i = (sample i-1, sample i), both valid (no NaN fraction): result[0]
 * counts the pairs, result[1] those whose interval tuples differ.
 *
 *   binding 0 SSBO : x       (n_samples, ndim) uvec2, ENCODED
 *   binding 2 SSBO : result  uint counters
 *   binding 4 UBO  : meta */
#version 460
#extension GL_GOOGLE_include_directive : require

#include "kernel_order_common.glsl"

layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer X { uvec2 x[]; };
layout(set = 0, binding = 2, std430) buffer Result { uint result[]; };

shared uint s_pairs[256];
shared uint s_changes[256];

void main() {
    uint t = gl_LocalInvocationID.x;
    uint i = gl_GlobalInvocationID.x + 1u;
    uint nd = uint(meta.ndim);
    uint pair = 0u, change = 0u;
    if (i < uint(meta.n_samples)) {
        bool ok = true, diff = false;
        for (uint d = 0u; d < nd; d++) {
            uvec2 a = x[(i - 1u) * nd + d];
            uvec2 b = x[i * nd + d];
            if (isnan(uintBitsToFloat(a.x)) || isnan(uintBitsToFloat(b.x))) ok = false;
            if (a.y != b.y) diff = true;
        }
        if (ok) {
            pair = 1u;
            change = diff ? 1u : 0u;
        }
    }
    s_pairs[t] = pair;
    s_changes[t] = change;
    barrier();
    for (uint h = 128u; h > 0u; h >>= 1) {
        if (t < h) {
            s_pairs[t] += s_pairs[t + h];
            s_changes[t] += s_changes[t + h];
        }
        barrier();
    }
    if (t == 0u) {
        if (s_pairs[0] != 0u) atomicAdd(result[0], s_pairs[0]);
        if (s_changes[0] != 0u) atomicAdd(result[1], s_changes[0]);
    }
}
