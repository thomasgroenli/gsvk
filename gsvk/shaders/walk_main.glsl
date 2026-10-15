/* The walk's main(), the same for the gather and the scatter: a textual
 * fragment each module includes last. Per workgroup: the coefficients
 * staged and the scalars loaded; per chunk of samples (grid-stride loop or
 * chunk queue): the sample state (prog_samples.glsl), the dim-0 cache, the
 * scatter's group classification, then the module's chunk body for each
 * chunk of CHUNK_GROUPS groups (gather_chunk.glsl, scatter_chunk.glsl).
 *
 * From the module: CHUNK_GROUPS, LANES_WG, SPLIT_CS, COMBO_SPLIT0 /
 * COMBO_SPLIT1 (the gather's combo split; 1 in the scatter), SAMPLE_OF(k),
 * and WALK_SCATTER defined in the scatter. */
void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    /* The lane's place among the SPLIT_CS lanes sharing a sample: it walks
     * dim 0 from st0 and dim 1 from st1. */
    const int  split_slot  = int(tid % SPLIT_CS);
    const int  st0         = split_slot % COMBO_SPLIT0;
    const int  st1         = split_slot / COMBO_SPLIT0;
#if defined(WALK_SCATTER) && !defined(NO_SUBGROUP)
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    stage_coefs(tid);
    float Kv[PROG_MAX_K];
    prog_load_k(Kv);
    const uint B = uint(meta.n_channels / PROG_K);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

#include "prog_samples.glsl"

    /* DIM0_CACHE: this lane's dim-0 factors per variant (merged where
     * PROG_MERGE), i0 = st0 + j * COMBO_SPLIT0, and offsets, once per
     * sample. */
    float w0c[TILE_K][PROG_MAX_VAR][DIM0_CACHE_MAX];
    int   p0c[TILE_K][DIM0_CACHE_MAX];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
            p0c[k][j] = 0;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) w0c[k][v][j] = 0.0;
            if (!valid[k]) continue;
            int i0 = st0 + j * COMBO_SPLIT0;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++)
                if (v < prog_nvar(0))
                    w0c[k][v][j] = prog_wm(0, v, i0, ix_frac[k][0], crow[k][0], ix_int[k][0]);
            p0c[k][j] = prog_addr(0, i0, ix_int[k][0]);
        }
    }

#ifdef WALK_SCATTER
#include "scatter_classify.glsl"
#endif

    /* Group chunks go round-robin over gl_WorkGroupID.y; the tail chunk
     * belongs to the y it would come next to. */
    int n_full_chunks = int(B) / CHUNK_GROUPS;
    int tail_start    = n_full_chunks * CHUNK_GROUPS;
    int tail          = int(B) - tail_start;

    [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                 chunk += int(gl_NumWorkGroups.y)) {
        int g_base = chunk * CHUNK_GROUPS;
        int ng = CHUNK_GROUPS;
#define CHUNK_TAIL 0
#ifdef WALK_SCATTER
#include "scatter_chunk.glsl"
#else
#include "gather_chunk.glsl"
#endif
#undef CHUNK_TAIL
    }
    if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
        int g_base = tail_start;
        int ng = tail;
#define CHUNK_TAIL 1
#ifdef WALK_SCATTER
#include "scatter_chunk.glsl"
#else
#include "gather_chunk.glsl"
#endif
#undef CHUNK_TAIL
    }
  } /* end grid-stride for */
}
