/* gsvk generic permute compute shader, and its inverse (INVERSE):
 *
 *   out[i * stride + c] = in[indices[i] * stride + c]      (INVERSE 0)
 *   out[indices[i] * stride + c] = in[i * stride + c]      (INVERSE 1)
 *
 * Gather-by-indices, and the scatter that undoes it (e.g. a gather's output
 * rows computed in sorted order back into the caller's sample order).
 * Stride-agnostic: same shader serves x_encoded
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
 * stride). Adjacent threads touch adjacent addresses on the side
 * indexed by i → coalesced, all lanes live; the inverse scatters its
 * writes by indices[i].
 *
 * Dispatch shape: ceil(n_samples * stride / LOCAL_SIZE_X) workgroups.
 *
 *   binding 0 SSBO : in_buf      (32-bit words in, n_samples × stride)
 *   binding 1 SSBO : indices     (int   in, n_samples)
 *   binding 2 SSBO : out_buf     (32-bit words out, n_samples × stride)
 *   binding 4 UBO  : encode meta (.n_samples, .stride)
 */
#version 460
#extension GL_GOOGLE_include_directive : require
#include "encode_common.glsl"

layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer InBuf   { uint  in_buf [];        };
layout(set = 0, binding = 1, std430) readonly buffer Indices { int   indices[];        };
layout(set = 0, binding = 2, std430)          buffer OutBuf  { uint  out_buf[];        };

layout(constant_id = 0) const int INVERSE = 0;

void main() {
    uint stride = uint(meta.stride);
    uint g      = gl_GlobalInvocationID.x;
    uint i      = g / stride;                 /* sample on the i side */
    if (int(i) >= meta.n_samples) return;
    uint c      = g - i * stride;             /* channel within row */

    uint at = uint(indices[i]);
    if (INVERSE == 0) out_buf[i * stride + c] = in_buf[at * stride + c];
    else              out_buf[at * stride + c] = in_buf[i * stride + c];
}
