/* gsvk order statistics: histogram of a map's levels
 * (kernel_order_common.glsl). SPACE 0 reads meta.key_total keys (the
 * marked map: D), 1 meta.cells primal cells (the stencil image: WS); the
 * counts go to result[2 + SLOT * MAX_LEVELS + level].
 *
 *   binding 0 SSBO : map     uint
 *   binding 2 SSBO : result  uint counters
 *   binding 4 UBO  : meta */
#version 460
#extension GL_GOOGLE_include_directive : require

#include "kernel_order_common.glsl"

layout(local_size_x = 256) in;
layout(constant_id = 0) const int SPACE = 0;
layout(constant_id = 1) const int SLOT  = 0;

layout(set = 0, binding = 0, std430) readonly buffer Map { uint map[]; };
layout(set = 0, binding = 2, std430) buffer Result { uint result[]; };

shared uint s_sum[256];

void main() {
    uint t     = gl_LocalInvocationID.x;
    uint total = SPACE == 0 ? meta.key_total : meta.cells;
    uint step  = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    uint c[MAX_LEVELS];
    [[unroll]] for (int j = 0; j < MAX_LEVELS; j++) c[j] = 0u;
    for (uint i = gl_GlobalInvocationID.x; i < total; i += step) {
        uint v = map[i];
        [[unroll]] for (int j = 0; j < MAX_LEVELS; j++) c[j] += (v == uint(j)) ? 1u : 0u;
    }
    [[unroll]] for (int j = 0; j < MAX_LEVELS; j++) {
        s_sum[t] = c[j];
        barrier();
        for (uint h = 128u; h > 0u; h >>= 1) {
            if (t < h) s_sum[t] += s_sum[t + h];
            barrier();
        }
        if (t == 0u && s_sum[0] != 0u) atomicAdd(result[2 + SLOT * MAX_LEVELS + j], s_sum[0]);
        barrier();
    }
}
