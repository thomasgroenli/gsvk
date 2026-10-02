/* gsvk order statistics: mark a window's cells (kernel_order_common.glsl).
 * Sample start + q, q < bounds[n_levels - 1], valid: its key gets the first
 * level j with q < bounds[j] (min over the samples on that key).
 *
 *   binding 0 SSBO : x       (n_samples, ndim) uvec2, ENCODED
 *   binding 2 SSBO : map     uint per key, filled with NO_LEVEL
 *   binding 4 UBO  : meta */
#version 460
#extension GL_GOOGLE_include_directive : require

#include "kernel_order_common.glsl"

layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer X { uvec2 x[]; };
layout(set = 0, binding = 2, std430) buffer Map { uint map[]; };

void main() {
    uint q = gl_GlobalInvocationID.x;
    uint i = uint(meta.start) + q;
    if (q >= uint(meta.bounds[meta.n_levels - 1]) || i >= uint(meta.n_samples)) return;
    uint level = 0u;
    for (int j = 0; j < meta.n_levels; j++)
        if (q >= uint(meta.bounds[j])) level = uint(j) + 1u;
    uint nd = uint(meta.ndim);
    uint key = 0u;
    for (uint d = 0u; d < nd; d++) {
        uvec2 v = x[i * nd + d];
        if (isnan(uintBitsToFloat(v.x))) return;
        int ix  = int(v.y);
        int pe  = meta.pext[d];
        int row = positive_modulo(ix, meta.tper[d]);
        int b   = positive_modulo(ix * meta.stride[d], pe);   /* int32, as dim_factor */
        key = key * uint(meta.tper[d] * pe) + uint(row * pe + b);
    }
    atomicMin(map[key], level);
}
