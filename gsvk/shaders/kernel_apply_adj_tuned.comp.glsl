/* gsvk apply, adjoint: primal (+)= A(x)^T dual, scattered with atomics.
 * Declarations and helpers shared with the forward are in
 * kernel_apply_common.glsl.
 *
 * Builds (scripts/build_shaders.py): with -DUSE_ATOMIC_FLOAT (_af) the
 * scatter is a single atomicAdd(float); without it, an atomicCompSwap
 * loop on a uint-aliased primal buffer. -DSG_GROUP (_grp) adds the grouped
 * scatter (subgroup shuffle and ballot); -DNO_SUBGROUP (_nosg) declares no
 * GroupNonUniform capability. The host picks the first build the device
 * supports: _grp, plain, _nosg. */
#version 460
#extension GL_GOOGLE_include_directive : require

#ifdef USE_ATOMIC_FLOAT
#extension GL_EXT_shader_atomic_float : require
#endif

/* Subgroup intrinsics for the CLUSTER_ADD aggregator. Universally
 * available on Vulkan 1.1+; basic+arithmetic+ballot+vote are all part
 * of the device-required KHR_shader_subgroup feature set. */
#ifndef NO_SUBGROUP  /* the *_nosg.spv build declares no GroupNonUniform capability */
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_vote : require
#endif
#ifdef SG_GROUP      /* the *_grp.spv build: grouped adjoint scatter, see scatter_group */
#extension GL_KHR_shader_subgroup_shuffle : require
#endif

#include "kernel_apply_common.glsl"

#include "kernel_apply_scatter_head.glsl"
layout(set = 0, binding = 2, std430) readonly buffer DualBuffer   { float dual[];       };
#include "kernel_apply_scatter.glsl"

void main() {
    /* Grid-stride loop: each WG processes its assigned chunk
     *   wg_base = gl_WorkGroupID.x * chunk_size,
     * then advances by grid_stride = gl_NumWorkGroups.x *
     * chunk_size each iteration until the workload is exhausted. */
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
#ifdef SG_GROUP
    /* Full subgroup (every lane present): the transposed trees need it. A
     * workgroup size that is not a multiple of the subgroup size leaves a
     * partial last subgroup. Evaluated here, in uniform control flow. */
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    stage_coefs(tid);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

#include "kernel_apply_samples.glsl"

    /* Adjoint, K-wide. */
    float w0c[TILE_K][DIM0_CACHE_MAX];      /* DIM0_CACHE: dim-0 factors, i0 = j */
    int   p0c[TILE_K][DIM0_CACHE_MAX];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
            w0c[k][j] = 0.0; p0c[k][j] = 0;
            if (valid[k])
                dim_factor(0, j, ix_int[k][0], ix_frac[k][0], p_off_base[k][0],
                           w0c[k][j], p0c[k][j]);
        }
    }

#include "kernel_apply_classify.glsl"

    int n_full_chunks = meta.n_channels / MAX_CACHED_CH;
    int tail_start    = n_full_chunks * MAX_CACHED_CH;
    int tail          = meta.n_channels - tail_start;

    /* --- PROLOGUE: full chunks, layered reg+SMEM. dv now lives
     * in the register tier (`float dv[][]`) for the first
     * MAX_REGISTER_CH channels; the SMEM tier picks up the rest. */
    [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                 chunk += int(gl_NumWorkGroups.y)) {
        int ch_base = chunk * MAX_CACHED_CH;
        float dv[TILE_K][DV_N];

        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            if (!valid[k]) {
                [[unroll]] for (int ci = 0; ci < DV_N; ci++) dv[k][ci] = 0.0;
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                }
                continue;
            }
            uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
            if (MAX_REGISTER_CH > 0) {
                [[unroll]] for (int q = 0; q < MAX_REGISTER_CH / 4; q++) {
                    uint off = uint(q * 4);
                    vec4 v = vec4(dual[dual_base + off],
                                  dual[dual_base + off + 1u],
                                  dual[dual_base + off + 2u],
                                  dual[dual_base + off + 3u]);
                    dv[k][q*4+0] = v.x;
                    dv[k][q*4+1] = v.y;
                    dv[k][q*4+2] = v.z;
                    dv[k][q*4+3] = v.w;
                }
                [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                    dv[k][ci] = dual[dual_base + uint(ci)];
                }
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                }
            }
        }

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, as in
         * the forward: each dim is re-evaluated once per change of its index
         * (stack_dim), on top of the order-1 dims the sample loader folded.
         * Every lane steps the same combos, so the loop control around the
         * scatter's subgroup operations is subgroup-uniform. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          if (top > 1) {                   /* dim 1 wrapped: the dims above it changed too */
              [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                  if (d <= top) stack_dim(d, idx_d[d], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                                     w_tail, p_tail);
          }
          if (NACT > 1)
              stack_dim(1, idx_d[min(1, NACT - 1)], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                        w_tail, p_tail);
          float wrest[TILE_K];
          int   prest[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              wrest[k] = (NACT > 1) ? wpart[min(1, NACT - 1)][k] : w_tail[k];
              prest[k] = (NACT > 1) ? ppart[min(1, NACT - 1)][k] : p_tail[k];
          }
          [[loop]] for (int i0b = 0; i0b < meta.dim[0].order; i0b += I0_UNROLL)   /* see forward */
          [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
            int i0 = i0b + j;
            float weight[TILE_K];
            int   prim  [TILE_K];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                weight[k] = 1.0; prim[k] = 0;
                if (!valid[k]) continue;
                float w; int pd;
                if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                weight[k] = w * wrest[k];
                prim[k]   = pd + prest[k];
            }

            /* No `continue` for invalid lanes: lane_add may run subgroup
             * ops (uniform control flow) and takes `active` to mask
             * inactive lanes. prim[k]/weight[k]/dv[k] are harmless
             * garbage when !valid[k] — the callee neutralizes them via
             * `active`. */
#ifdef SG_GROUP
            if (grp == GRP_ONE || grp == GRP_TWO) {
                scatter_group(uint(ch_base), MAX_CACHED_CH, dv, weight, prim, inA, inB,
                              grp == GRP_TWO, lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                scatter_runs(uint(ch_base), MAX_CACHED_CH, dv, weight, prim, valid[0],
                             run_start, run_tail);
            } else
#endif
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                bool active_k    = valid[k];
                uint primal_base = uint(prim[k]) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        lane_add(primal_base + uint(ci), dv[k][ci] * weight[k], active_k);
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        lane_add(primal_base + uint(MAX_REGISTER_CH + si),
                                 ACC_SM(k, si) * weight[k], active_k);
                    }
                }
            }

          }
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d]++;
              if (idx_d[d] < meta.dim[d].order) break;
              idx_d[d] = 0;
          }
        }
    }

    /* --- EPILOGUE: at most one partial chunk, with break at `tail`. */
    if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
        int ch_base = tail_start;
        float dv[TILE_K][DV_N];

        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
            [[unroll]] for (int ci = 0; ci < DV_N; ci++) {
                dv[k][ci] = 0.0;
                if (valid[k] && ci < MAX_REGISTER_CH && ci < tail)
                    dv[k][ci] = dual[dual_base + uint(ci)];
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    ACC_SM(k, si) = 0.0;
                    if (valid[k] && MAX_REGISTER_CH + si < tail)
                        ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                }
            }
        }

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, as in
         * the forward: each dim is re-evaluated once per change of its index
         * (stack_dim), on top of the order-1 dims the sample loader folded.
         * Every lane steps the same combos, so the loop control around the
         * scatter's subgroup operations is subgroup-uniform. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          if (top > 1) {                   /* dim 1 wrapped: the dims above it changed too */
              [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                  if (d <= top) stack_dim(d, idx_d[d], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                                     w_tail, p_tail);
          }
          if (NACT > 1)
              stack_dim(1, idx_d[min(1, NACT - 1)], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                        w_tail, p_tail);
          float wrest[TILE_K];
          int   prest[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              wrest[k] = (NACT > 1) ? wpart[min(1, NACT - 1)][k] : w_tail[k];
              prest[k] = (NACT > 1) ? ppart[min(1, NACT - 1)][k] : p_tail[k];
          }
          [[loop]] for (int i0b = 0; i0b < meta.dim[0].order; i0b += I0_UNROLL)   /* see forward */
          [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
            int i0 = i0b + j;
            float weight[TILE_K];
            int   prim  [TILE_K];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                weight[k] = 1.0; prim[k] = 0;
                if (!valid[k]) continue;
                float w; int pd;
                if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                weight[k] = w * wrest[k];
                prim[k]   = pd + prest[k];
            }

            /* As above: uniform-control-flow scatter. The `ci >= tail`
             * breaks are subgroup-uniform (tail = n_channels - tail_start
             * is uniform), so they stay convergent across the warp. */
#ifdef SG_GROUP
            if (grp == GRP_ONE || grp == GRP_TWO) {
                scatter_group(uint(ch_base), tail, dv, weight, prim, inA, inB,
                              grp == GRP_TWO, lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                scatter_runs(uint(ch_base), tail, dv, weight, prim, valid[0], run_start, run_tail);
            } else
#endif
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                bool active_k    = valid[k];
                uint primal_base = uint(prim[k]) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        if (ci >= tail) break;
                        lane_add(primal_base + uint(ci), dv[k][ci] * weight[k], active_k);
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        if (MAX_REGISTER_CH + si >= tail) break;
                        lane_add(primal_base + uint(MAX_REGISTER_CH + si),
                                 ACC_SM(k, si) * weight[k], active_k);
                    }
                }
            }

          }
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d]++;
              if (idx_d[d] < meta.dim[d].order) break;
              idx_d[d] = 0;
          }
        }
    }
  } /* end grid-stride for */
}
