/* gsvk order statistics: apply dim AXIS's stencil relation along one axis
 * (kernel_order_common.glsl). The input has primal extents on axes below
 * AXIS and key extents from AXIS on; the output has primal extents through
 * AXIS. Key (row, b) of dim AXIS touches primal indices
 * (b + table[row][o]) mod pext, o < order; each output element takes the
 * min level over its preimage keys.
 *
 *   binding 0 SSBO : src     uint map
 *   binding 1 SSBO : tables  int, every dim's table (meta.toff)
 *   binding 2 SSBO : dst     uint map
 *   binding 4 UBO  : meta */
#version 460
#extension GL_GOOGLE_include_directive : require

#include "kernel_order_common.glsl"

layout(local_size_x = 256) in;
layout(constant_id = 0) const int AXIS = 0;

layout(set = 0, binding = 0, std430) readonly buffer Src { uint src[]; };
layout(set = 0, binding = 1, std430) readonly buffer Tables { int tables[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Dst { uint dst[]; };

void main() {
    uint inner = 1u, outer = 1u;
    for (int d = AXIS + 1; d < meta.ndim; d++) inner *= uint(meta.tper[d] * meta.pext[d]);
    for (int d = 0; d < AXIS; d++) outer *= uint(meta.pext[d]);
    int  pe    = meta.pext[AXIS];
    int  tp    = meta.tper[AXIS];
    int  ord   = meta.order[AXIS];
    int  toff  = meta.toff[AXIS];
    uint ka    = uint(tp * pe);
    uint total = outer * uint(pe) * inner;
    uint step  = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    for (uint o = gl_GlobalInvocationID.x; o < total; o += step) {
        uint in_i  = o % inner;
        uint t     = o / inner;
        int  p     = int(t % uint(pe));
        uint out_i = t / uint(pe);
        uint base  = out_i * ka;
        uint best  = NO_LEVEL;
        for (int row = 0; row < tp; row++) {
            for (int k = 0; k < ord; k++) {
                int b = positive_modulo(p - tables[toff + row * ord + k], pe);
                best = min(best, src[(base + uint(row * pe + b)) * inner + in_i]);
            }
        }
        dst[o] = best;
    }
}
