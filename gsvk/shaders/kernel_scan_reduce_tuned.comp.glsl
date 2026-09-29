/* gs_kernel_vulkan_tuned — multi-WG prefix scan, PASS A: per-tile reduce.
 *
 * The scan is now a 3-pass hierarchical (reduce → scan → scan-add) scan
 * so it fans across the whole GPU instead of running one workgroup on one
 * SM. This pass is the bottom reduce: one workgroup per SCAN_TILE-wide
 * tile of `counts`, each reducing its tile to a single int written to
 * `partials[tileid]`. Pass B (kernel_scan_tuned) exclusive-scans the
 * partials; pass C (kernel_scan_add_tuned) scans each tile and adds its
 * partial as the global base offset.
 *
 * SCAN_TILE MUST stay identical to the value in kernel_scan_tuned,
 * kernel_scan_add_tuned, and the host's SCAN_TILE (do_histogram sizes the
 * partials buffer and the pass-A/C dispatch as ceil(B / SCAN_TILE) from
 * it). A mismatch corrupts the offsets.
 *
 * Dispatch shape: ceil(meta.B / SCAN_TILE) workgroups, WG_SIZE threads.
 *
 *   binding 0 SSBO : counts   (int in)
 *   binding 2 SSBO : partials (int out, one per tile)
 *   binding 4 UBO  : meta (only meta.B is read)
 *
 * Bindings 1 and 3 are bound to dummy buffers by the host (DSL parity).
 */
#version 460

#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32
#define WG_SIZE  256
#define SCAN_TILE 4096          /* MUST match scan / scan_add / host */
layout(local_size_x = WG_SIZE) in;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;
    int   n_channels;
    int   _pad1;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer Counts   { int counts  []; };
layout(set = 0, binding = 2, std430)          buffer Partials { int partials[]; };

shared int s[WG_SIZE];

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    int  B    = meta.B;
    int  base = int(tile) * SCAN_TILE;

    /* Serial accumulate this tile in WG_SIZE-wide strides, then tree-reduce
     * the per-thread partials. Out-of-range lanes (final ragged tile)
     * contribute 0. */
    int acc = 0;
    for (int j = 0; j < SCAN_TILE; j += WG_SIZE) {
        int i = base + j + int(tid);
        acc += (i < B) ? counts[i] : 0;
    }
    s[tid] = acc;
    barrier();

    for (uint o = uint(WG_SIZE) >> 1; o > 0u; o >>= 1u) {
        if (tid < o) s[tid] += s[tid + o];
        barrier();
    }

    if (tid == 0u) partials[tile] = s[0];
}
