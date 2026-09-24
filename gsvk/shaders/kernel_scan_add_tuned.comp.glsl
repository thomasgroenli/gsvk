/* gs_kernel_vulkan_tuned — multi-WG prefix scan, PASS C: per-tile scan +
 * base offset (top pass of reduce → scan → scan-add).
 *
 * One workgroup per SCAN_TILE-wide tile. The tile's global base offset is
 * `partials[tile]` (the exclusive prefix pass B computed over the tile
 * sums). This pass does a blocked Hillis-Steele exclusive scan of the
 * tile's `counts`, seeds the running offset with that base, and writes the
 * final `bucket_offsets`. The single tile that ends at B also writes the
 * sentinel total offsets[B] (== n_samples).
 *
 * SCAN_TILE MUST match kernel_scan_reduce / kernel_scan_tuned / the host.
 *
 * In-place safe (counts and bucket_offsets alias the same buffer): each
 * block reads its counts into shared memory and barriers before any thread
 * writes its offsets slot, and tiles cover disjoint index ranges across
 * workgroups — so no thread overwrites a count another still needs.
 *
 * Dispatch shape: ceil(meta.B / SCAN_TILE) workgroups, WG_SIZE threads.
 *
 *   binding 0 SSBO : counts   (int in)
 *   binding 1 SSBO : offsets  (int out, size B+1; may alias counts)
 *   binding 2 SSBO : partials (int in, one per tile)
 *   binding 4 UBO  : meta (only meta.B is read)
 *
 * Binding 3 is bound to a dummy buffer by the host (DSL parity).
 */
#version 460

#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 16
#define WG_SIZE  256
#define SCAN_TILE 4096          /* MUST match scan_reduce / scan / host */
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
layout(set = 0, binding = 1, std430)          buffer Offsets  { int offsets []; };
layout(set = 0, binding = 2, std430) readonly buffer Partials { int partials[]; };

shared int s_data[WG_SIZE];   /* per-block scan scratch */
shared int s_running;         /* exclusive offset of the current block's first element */

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    int  B    = meta.B;
    int  base     = int(tile) * SCAN_TILE;
    int  tile_end = min(base + SCAN_TILE, B);

    /* Seed the running offset with this tile's global base (pass B output),
     * not 0 — that is the only difference from a plain per-tile scan. */
    if (tid == 0u) s_running = partials[tile];
    barrier();

    for (int blk = base; blk < tile_end; blk += WG_SIZE) {
        int  i = blk + int(tid);
        int  v = (i < tile_end) ? counts[i] : 0;   /* read before any write (in-place safe) */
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
        int block_total = s_data[WG_SIZE - 1];

        if (i < tile_end) offsets[i] = s_running + (inclusive - v);
        barrier();

        if (tid == 0u) s_running += block_total;
        barrier();
    }

    /* Exactly one workgroup — the tile that ends at B — writes the sentinel
     * total. After its loop s_running == partials[last] + sum(last tile) ==
     * Σ counts == n_samples. */
    if (tid == 0u && tile_end == B) offsets[B] = s_running;
}
