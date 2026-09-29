/* gs_kernel_vulkan_tuned — generic unpermute compute shader.
 *
 *   out[indices[i] * stride + c] = in[i * stride + c]
 *
 * Inverse of `kernel_permute_tuned`: scatter-by-indices. Used by
 * `post(fwd)` to write apply's output (in scratch, sample-order
 * matching pre's permutation) back into caller's dual in original
 * sample order.
 *
 * Sorting-agnostic and stride-agnostic, same as permute.
 *
 * Thread layout: one thread per source ELEMENT (flat over n_samples ×
 * stride), all lanes live. Thread g handles element (i = g / stride,
 * c = g % stride): out[indices[i]*stride + c] = in[i*stride + c]. The
 * read side is coalesced; the write side scatters by indices[i] (same
 * scatter pattern the old one-WG-per-sample layout had).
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
    int   n_channels;
    int   stride;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer InBuf   { uint  in_buf [];        };
layout(set = 0, binding = 1, std430) readonly buffer Indices { int   indices[];        };
layout(set = 0, binding = 2, std430)          buffer OutBuf  { uint  out_buf[];        };

void main() {
    uint stride = uint(meta.stride);
    uint g      = gl_GlobalInvocationID.x;
    uint i      = g / stride;                 /* source sample */
    if (int(i) >= meta.n_samples) return;
    uint c      = g - i * stride;             /* channel within row */

    uint dst = uint(indices[i]);
    out_buf[dst * stride + c] = in_buf[i * stride + c];
}
