/* gs_kernel_vulkan_tuned — multi-WG prefix scan, PASS C: per-tile scan +
 * base offset (top pass of reduce → scan → scan-add).
 *
 * One workgroup per SCAN_TILE-wide tile. The tile's global base offset is
 * `partials[tile]` (the exclusive prefix pass B computed over the tile
 * sums). The tile is loaded coalesced into shared memory; each invocation
 * then scans its PER_THREAD contiguous counts serially (raking), one
 * WG_SIZE-wide Hillis-Steele scan combines the invocation sums, and the
 * offsets go back out coalesced. The prior blocked scan ran 16 serial
 * Hillis-Steele blocks (~305 barriers; RTX 3090 21 us at B = 4096, now 4).
 * The single tile that ends at B also writes the sentinel total
 * offsets[B] (== n_samples).
 *
 * The shared tile is SCAN_TILE ints (16 KiB, the Vulkan minimum for
 * maxComputeSharedMemorySize), indexed through the XOR swizzle SW(), which
 * is bank-conflict free for both the coalesced (j * WG_SIZE + tid) and the
 * per-invocation contiguous (tid * PER_THREAD + k) patterns on 32 banks.
 *
 * SCAN_TILE MUST match kernel_scan_reduce / kernel_scan_tuned / the host.
 *
 * In-place safe (counts and bucket_offsets alias the same buffer): the
 * whole tile is read into shared memory and barriered before any offset is
 * written, and tiles cover disjoint index ranges across workgroups.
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

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32
#define WG_SIZE  256
#define SCAN_TILE 4096          /* MUST match scan_reduce / scan / host */
#define PER_THREAD (SCAN_TILE / WG_SIZE)
#define SW(i) ((i) ^ (((i) >> 5) & 15))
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

shared int s_tile[SCAN_TILE];

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint tile = gl_WorkGroupID.x;
    int  B    = meta.B;
    int  base     = int(tile) * SCAN_TILE;
    int  tile_end = min(base + SCAN_TILE, B);

    /* Coalesced load of the whole tile before any write (in-place safe). */
    [[unroll]] for (int j = 0; j < PER_THREAD; j++) {
        int li = j * WG_SIZE + int(tid);
        int v = 0;
        if (base + li < tile_end) v = counts[base + li];
        s_tile[SW(li)] = v;
    }
    barrier();

    /* Raking: this invocation's PER_THREAD contiguous counts, serially. */
    int my0 = int(tid) * PER_THREAD;
    int ex[PER_THREAD];
    int sum = 0;
    [[unroll]] for (int k = 0; k < PER_THREAD; k++) {
        int c = s_tile[SW(my0 + k)];
        ex[k] = sum;
        sum += c;
    }
    barrier();                       /* tile free: [0, WG_SIZE) holds the sums */
    s_tile[tid] = sum;
    barrier();
    for (uint off = 1u; off < uint(WG_SIZE); off <<= 1u) {
        int add = (tid >= off) ? s_tile[tid - off] : 0;
        barrier();
        s_tile[tid] += add;
        barrier();
    }
    int tbase = partials[tile];
    int pre   = tbase + s_tile[tid] - sum;
    int total = s_tile[WG_SIZE - 1];
    barrier();
    [[unroll]] for (int k = 0; k < PER_THREAD; k++) s_tile[SW(my0 + k)] = pre + ex[k];
    barrier();

    /* Coalesced store. */
    [[unroll]] for (int j = 0; j < PER_THREAD; j++) {
        int li = j * WG_SIZE + int(tid);
        if (base + li < tile_end) offsets[base + li] = s_tile[SW(li)];
    }

    /* Exactly one workgroup, the tile that ends at B, writes the sentinel
     * total: partials[last] + sum(last tile) == Σ counts == n_samples. */
    if (tid == 0u && tile_end == B) offsets[B] = tbase + total;
}
