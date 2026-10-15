/* gsvk generic permute compute shader.
 *
 *   out[i * stride + c] = in[indices[i] * stride + c]
 *
 * Gather-by-indices. Stride-agnostic: same shader serves x_encoded
 * (stride = 2 * ndim: two words per coordinate) and rows of a per-sample
 * tensor (stride = its columns) — host sets meta.stride per call. Rows move as
 * uint words, so no value passes through a float load (an ENCODED
 * interval is an integer). `indices` is always sample_indices (sort
 * permutation produced by the histogram pipeline).
 *
 * Thread layout: one thread per output ELEMENT (flat over n_samples ×
 * stride). For small rows the stride is only 4, so the former
 * one-WG-per-sample layout left 252/256 lanes idle and ran at a fraction
 * of memory bandwidth. Thread g handles element (i = g / stride, c = g %
 * stride): out[i*stride + c] = in[indices[i]*stride + c]. Adjacent threads
 * touch adjacent addresses → fully coalesced, all lanes live.
 *
 * Dispatch shape: ceil(n_samples * stride / LOCAL_SIZE_X) workgroups.
 *
 *   binding 0 SSBO : in_buf      (32-bit words in, n_samples × stride)
 *   binding 1 SSBO : indices     (int   in, n_samples)
 *   binding 2 SSBO : out_buf     (32-bit words out, n_samples × stride)
 *   binding 4 UBO  : encode meta (.n_samples, .stride)
 */
#version 460

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32
layout(local_size_x = 256) in;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;
    int   n_channels;    /* unused here */
    int   stride;        /* row width in words (2 * ndim for x, the columns otherwise) */
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer InBuf   { uint  in_buf [];        };
layout(set = 0, binding = 1, std430) readonly buffer Indices { int   indices[];        };
layout(set = 0, binding = 2, std430)          buffer OutBuf  { uint  out_buf[];        };

void main() {
    uint stride = uint(meta.stride);
    uint g      = gl_GlobalInvocationID.x;
    uint i      = g / stride;                 /* output sample */
    if (int(i) >= meta.n_samples) return;
    uint c      = g - i * stride;             /* channel within row */

    uint src = uint(indices[i]);
    out_buf[i * stride + c] = in_buf[src * stride + c];
}
