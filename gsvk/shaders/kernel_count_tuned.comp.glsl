/* gs_kernel_vulkan_tuned — histogram count compute shader
 * (pass 1 of the histogram pipeline: count → scan → indices).
 *
 * Reads pre-encoded x, computes each sample's COMPOSITE interval id
 * (the flattened multi-dim cell index, row-major over all NDIM axes),
 * and atomic-adds 1 into the caller's `bucket_offsets[b]` (used here as
 * a counts buffer; the subsequent scan pass converts it in-place to
 * proper prefix-sum offsets).
 *
 * The composite key is the v10 fix for the prior dim-0-only key, which
 * gave only 1D locality and rarely made `primal_base` warp-uniform in
 * nD (so the apply adjoint's CLUSTER_ADD fast path almost never fired).
 * For NDIM=1 the composite id reduces exactly to the dim-0 interval, so
 * 1D behavior is unchanged. The host sizes B = Π_d (n_knots[d]-1) and
 * the caller's bucket_offsets to B+1. See composite_bucket() below.
 *
 * Caller pre-zeroes `bucket_offsets` before this dispatch.
 *
 * COUNT_MODE (spec constant 1):
 *   0  one global atomic per sample (the original pass);
 *   1  the same, and the atomic's return value, the sample's rank within
 *      its bucket, goes to rank[sn] so the indices pass needs no second
 *      round of atomics (kernel_indices_tuned USE_RANK);
 *   2  a workgroup-shared histogram of SMEM_B (>= B) ints over a
 *      grid-stride loop, flushed with one atomic per nonzero bucket: for
 *      small, dense B, where global atomics serialize on few addresses.
 *
 * Dispatch shape: ceil(n_samples / LOCAL_SIZE_X) workgroups (modes 0, 1),
 * any count (mode 2).
 *
 * Shared descriptor-set layout (4 SSBO + 1 UBO; encode-pipeline DSL):
 *
 *   binding 0 SSBO : rank          (int out, n_samples; COUNT_MODE 1, else dummy)
 *   binding 1 SSBO : x_encoded     (uvec2 in, n_samples × NDIM: frac bits, interval)
 *   binding 2 SSBO : (unused — encode-pipeline DSL)
 *   binding 3 SSBO : bucket_offsets (int rw, size B+1; used as counts)
 *   binding 4 UBO  : encode meta (.n_samples, .B)
 */
#version 460

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 16
layout(local_size_x = 256) in;

layout(constant_id = 0) const int NDIM = 1;
layout(constant_id = 1) const int COUNT_MODE = 0;
layout(constant_id = 2) const int SMEM_B = 1;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;             /* intervals[0] */
    int   n_channels;    /* unused here */
    int   _pad1;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 1, std430) readonly buffer XEncoded { uvec2 x_encoded[]; };
layout(set = 0, binding = 3, std430)          buffer Counts   { int   counts   []; };
layout(set = 0, binding = 0, std430) writeonly buffer Rank     { int   rank     []; };

shared int s_hist[COUNT_MODE == 2 ? SMEM_B : 1];

/* Non-negative remainder for signed `a`, positive `b`. `%` on a negative
 * operand is undefined in SPIR-V; see positive_modulo in
 * kernel_apply_tuned.comp.glsl. */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}

/* Flattened multi-dim interval id, row-major over the NDIM axes:
 *   b = (((i_0)·n_1 + i_1)·n_2 + i_2)… ,  i_d ∈ [0, n_intervals[d])
 * where n_intervals[d] = meta.n_knots[d] - 1 and i_d is the pre-encoded
 * interval, wrapped into range (periodic, matching apply's
 * positive_modulo). NaN fractions (the apply skip sentinel) deterministically
 * map to bucket 0 — such samples are dropped by apply regardless of where the
 * permutation places them, so their bucket only affects ordering, not results.
 *
 * MUST stay identical to composite_bucket() in kernel_indices_tuned: count and
 * indices have to agree on the key or the permutation is corrupt. */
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
    if (COUNT_MODE == 2) {
        const uint lid = gl_LocalInvocationID.x;
        for (int i = int(lid); i < meta.B; i += int(gl_WorkGroupSize.x)) s_hist[i] = 0;
        barrier();
        const uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
        for (uint sn = gl_GlobalInvocationID.x; sn < uint(meta.n_samples); sn += stride)
            atomicAdd(s_hist[composite_bucket(sn)], 1);
        barrier();
        for (int i = int(lid); i < meta.B; i += int(gl_WorkGroupSize.x)) {
            int c = s_hist[i];
            if (c != 0) atomicAdd(counts[i], c);
        }
        return;
    }
    uint sn = gl_GlobalInvocationID.x;
    if (int(sn) >= meta.n_samples) return;

    int r = atomicAdd(counts[composite_bucket(sn)], 1);
    if (COUNT_MODE == 1) rank[sn] = r;
}
