/* gs_kernel_vulkan_tuned — multi-WG prefix scan, PASS B: scan the tile
 * partial sums (middle pass of reduce → scan → scan-add).
 *
 * Single-WG blocked exclusive scan of `partials[0..G)` IN PLACE, where
 * G = ceil(meta.B / SCAN_TILE) is the number of tiles pass A reduced.
 * After this pass `partials[g]` holds the global base offset of tile g —
 * the exclusive prefix that pass C (kernel_scan_add) adds to every element
 * of tile g to form the final bucket_offsets.
 *
 * Why a 3-pass scan: the old single-WG scan walked all B counts on one
 * SM (ceil(B/WG_SIZE) serial blocks), which dominated the histogram once
 * the composite multi-dim key pushed B = Π_d intervals[d] into the
 * millions (e.g. 48^4 ≈ 5.3M → ~20k serial blocks on one of ~82 SMs).
 * Reduce (pass A) and scan-add (pass C) now fan one workgroup per tile
 * across the whole GPU; only this middle scan of the G tile-sums stays
 * single-WG — and G = ceil(B/SCAN_TILE) is ~1300 at 48^4, a handful of
 * blocks. SCAN_TILE MUST match pass A, pass C, and the host.
 *
 * In-place safe: host binds the partials buffer at bindings 0 and 1. Each
 * block reads its WG_SIZE partials into shared memory and barriers before
 * any thread writes its slot; blocks cover disjoint ranges. No sentinel is
 * written here (the partials buffer is exactly G long — writing index G
 * would be out of bounds); pass C writes the offsets[B] total.
 *
 * Dispatch shape: 1 workgroup, WG_SIZE threads.
 *
 *   binding 0 SSBO : partials (int in)
 *   binding 1 SSBO : partials (int out, in-place)
 *   binding 4 UBO  : meta (reads meta.B; derives G)
 *
 * Bindings 2 and 3 are bound to dummy buffers by the host (DSL parity).
 */
#version 460

#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 16
#define WG_SIZE  256
#define SCAN_TILE 4096          /* MUST match scan_reduce / scan_add / host */
layout(local_size_x = WG_SIZE) in;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;
    int   n_channels;    /* (un)permute_dual only — ignored here */
    int   _pad1;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer Counts  { int counts [];  };
layout(set = 0, binding = 1, std430)          buffer Offsets { int offsets[];  };

shared int s_data[WG_SIZE];   /* per-block scan scratch */
shared int s_running;         /* exclusive offset of the current block's first element */

void main() {
    uint tid = gl_LocalInvocationID.x;
    /* Length to scan is the per-tile partial count, not B. */
    int  G   = (meta.B + (SCAN_TILE - 1)) / SCAN_TILE;

    if (tid == 0u) s_running = 0;
    barrier();

    for (int base = 0; base < G; base += WG_SIZE) {
        int  i = base + int(tid);
        int  v = (i < G) ? counts[i] : 0;     /* read before any write (in-place safe) */
        s_data[tid] = v;
        barrier();

        /* Hillis-Steele inclusive scan within the block. */
        for (uint off = 1u; off < uint(WG_SIZE); off <<= 1u) {
            int add = (tid >= off) ? s_data[tid - off] : 0;
            barrier();
            s_data[tid] += add;
            barrier();
        }

        int inclusive   = s_data[tid];
        int block_total = s_data[WG_SIZE - 1];   /* inclusive sum over the whole block */

        /* exclusive prefix within block = inclusive - own value; add the
         * running offset of all prior blocks for the global exclusive scan. */
        if (i < G) offsets[i] = s_running + (inclusive - v);
        barrier();

        if (tid == 0u) s_running += block_total;
        barrier();
    }
    /* No offsets[G] sentinel: the partials buffer is exactly G long, and
     * pass C writes the offsets[B] total. */
}
