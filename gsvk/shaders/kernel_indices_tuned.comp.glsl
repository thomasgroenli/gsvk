/* gs_kernel_vulkan_tuned — histogram indices compute shader
 * (pass 3 of the histogram pipeline: count → scan → indices).
 *
 * Per-sample: read this sample's COMPOSITE interval id `b` (the same
 * flattened multi-dim cell index pass 1 counted on — see
 * composite_bucket below; the two MUST agree), claim a slot inside
 * bucket `b`'s region via `atomicAdd(cursors[b], 1)`, and record the
 * inverse permutation:
 *
 *   sample_indices[bucket_offsets[b] + slot] = sn
 *
 * Does NOT reshuffle `x_encoded` — physical reorder of x and dual is
 * the caller's responsibility via the `permute` ABI entry, using
 * these sample_indices.
 *
 * Caller pre-zeroes `cursors` before this dispatch. With USE_RANK (spec
 * constant 1) the slot is the rank the count pass recorded instead, and
 * binding 2 holds those ranks: no atomics.
 *
 * Dispatch shape: ceil(n_samples / LOCAL_SIZE_X) workgroups.
 *
 * Shared descriptor-set layout (5 SSBO + 1 UBO):
 *
 *   binding 0 SSBO : x_encoded     (uvec2 in, n_samples × NDIM: frac bits, interval)
 *   binding 1 SSBO : bucket_offsets (int in, size B+1)
 *   binding 2 SSBO : cursors        (int rw, per-bucket atomic counter)
 *   binding 3 SSBO : sample_indices (int out, size n_samples)
 *   binding 4 UBO  : encode meta (.n_samples, .B)
 */
#version 460

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 16
layout(local_size_x = 256) in;

layout(constant_id = 0) const int NDIM = 1;
layout(constant_id = 1) const int USE_RANK = 0;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;
    int   n_channels;
    int   _pad1;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer XEncoded    { uvec2 x_encoded    []; };
layout(set = 0, binding = 1, std430) readonly buffer Offsets     { int   offsets      []; };
layout(set = 0, binding = 2, std430)          buffer Cursors     { int   cursors      []; };
layout(set = 0, binding = 3, std430)          buffer SampleIndices { int sample_indices[]; };

/* Non-negative remainder for signed `a`, positive `b`. `%` on a negative
 * operand is undefined in SPIR-V; see positive_modulo in
 * kernel_apply_tuned.comp.glsl. */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}

/* Flattened multi-dim interval id — MUST be bit-identical to
 * composite_bucket() in kernel_count_tuned.comp.glsl (pass 1). If the two
 * keys disagree, samples are scattered into bucket regions that pass 1
 * didn't size, corrupting the permutation. See that file for the rationale. */
int composite_bucket(uint sn) {
    int b = 0;
    for (int d = 0; d < NDIM; d++) {
        uvec2 xv = x_encoded[sn * uint(NDIM) + uint(d)];
        if (isnan(uintBitsToFloat(xv.x))) return 0;
        int nint_d = meta.n_knots[d] - 1;
        if (nint_d <= 0) nint_d = 1;          /* degenerate axis guard */
        int i_d = positive_modulo(int(xv.y), nint_d);
        b = b * nint_d + i_d;
    }
    if (!(b >= 0 && b < meta.B)) b = 0;
    return b;
}

void main() {
    uint sn = gl_GlobalInvocationID.x;
    if (int(sn) >= meta.n_samples) return;

    int b          = composite_bucket(sn);
    int slot;
    if (USE_RANK != 0) slot = cursors[sn];
    else               slot = atomicAdd(cursors[b], 1);
    int sorted_pos = offsets[b] + slot;
    sample_indices[sorted_pos] = int(sn);
}
