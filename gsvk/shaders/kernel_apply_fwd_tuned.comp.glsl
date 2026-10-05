/* gsvk apply, forward: dual (+)= A(x) primal. Declarations and helpers
 * shared with the adjoint are in kernel_apply_common.glsl. */
#version 460
#extension GL_GOOGLE_include_directive : require
#include "kernel_apply_common.glsl"

/* OVERWRITE (forward only): accumulate=False. The accumulators start at
 * zero instead of loading dual, and every in-range row is written back,
 * NaN-skipped ones as zero, so the output needs no separate fill. */
layout(constant_id = 12) const int OVERWRITE = 0;
/* COALESCE_DUAL (forward, register-only channel tiers): write each chunk's
 * results back through a padded shared tile, so a warp stores whole rows
 * instead of one strided row per lane. Loads stay per lane (staging them
 * measured slower in both directions). */
layout(constant_id = 13) const int COALESCE_DUAL = 0;
/* COMBO_SPLIT0 / COMBO_SPLIT1 (forward, register-only tiers): CS =
 * COMBO_SPLIT0 * COMBO_SPLIT1 consecutive invocations share one sample, so
 * small-n calls launch CS times the threads. Slot s = tid % CS walks dim 0
 * from s % COMBO_SPLIT0 in steps of COMBO_SPLIT0 and dim 1 from
 * s / COMBO_SPLIT0 in steps of COMBO_SPLIT1; the partial sums meet in the
 * staging tile, which the cooperative store adds up. The host guarantees
 * COMBO_SPLIT0 | order[0], COMBO_SPLIT1 | order[1], CS | WG_SIZE. */
layout(constant_id = 14) const int COMBO_SPLIT0 = 1;
layout(constant_id = 15) const int COMBO_SPLIT1 = 1;


/* Staging tile for COALESCE_DUAL: row r = sample chunk_base + r, i.e.
 * (k, tid) = (r / WG_SIZE, r % WG_SIZE). Rows are MAX_CACHED_CH + 1 wide:
 * the odd stride spreads a lane's own-row writes over the banks, and the
 * pad word flags a row the store writes back. Built from base spec
 * constants only: glslang emits a spec-constant boolean derived from
 * another derived one out of order. */
const bool COAL_ST = COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1   /* either (no ||) */
                  && MAX_SMEM_CH == 0;
const int STAGE_ROW  = MAX_CACHED_CH + 1;
const int STAGE_SIZE = (COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1
                        && MAX_SMEM_CH == 0)
                     ? TILE_K * int(WG_SIZE) * STAGE_ROW : 1;
/* Invocations per sample (1 unless COMBO_SPLIT) and samples per workgroup row. */
const uint SPLIT_CS = uint(COMBO_SPLIT0 * COMBO_SPLIT1);
const uint LANES_WG = WG_SIZE / uint(COMBO_SPLIT0 * COMBO_SPLIT1);
shared float stage[STAGE_SIZE];
#define STAGE(K, C) stage[(uint(K) * WG_SIZE + gl_LocalInvocationID.x) * uint(STAGE_ROW) + uint(C)]

layout(set = 0, binding = 1, std430) readonly buffer PrimalBuffer { float primal[]; };
layout(set = 0, binding = 2, std430) buffer DualBuffer            { float dual[];   };

float read_primal(uint idx) { return primal[idx]; }

/* Cooperative store of the staging tile's flagged rows, `nch` channels
 * from ch_base: consecutive invocations take consecutive (row, channel)
 * pairs. Called in workgroup-uniform control flow; the barriers order it
 * against every invocation's own-row writes and the tile's next use. */
void stage_store(uint chunk_base, int ch_base, int nch) {
    barrier();
    const uint total = uint(TILE_K) * LANES_WG * uint(MAX_CACHED_CH);
    for (uint e = gl_LocalInvocationID.x; e < total; e += WG_SIZE) {
        uint row = e / uint(MAX_CACHED_CH), c = e - row * uint(MAX_CACHED_CH);
        uint k = row / LANES_WG;
        uint r0 = k * WG_SIZE + (row - k * LANES_WG) * SPLIT_CS;   /* tile row of slot 0 */
        if (int(c) < nch && stage[r0 * uint(STAGE_ROW) + uint(MAX_CACHED_CH)] != 0.0) {
            float v = stage[r0 * uint(STAGE_ROW) + c];
            for (uint sl = 1u; sl < SPLIT_CS; sl++) v += stage[(r0 + sl) * uint(STAGE_ROW) + c];
            dual[(chunk_base + row) * uint(meta.n_channels) + uint(ch_base) + c] = v;
        }
    }
    barrier();
}

void main() {
    /* Grid-stride loop: each WG processes its assigned chunk
     *   wg_base = gl_WorkGroupID.x * chunk_size,
     * then advances by grid_stride = gl_NumWorkGroups.x *
     * chunk_size each iteration until the workload is exhausted. */
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    /* COMBO_SPLIT slot of this invocation within its sample (0 unless split). */
    const int  split_slot  = int(tid % SPLIT_CS);
    const int  st0         = split_slot % COMBO_SPLIT0;
    const int  st1         = split_slot / COMBO_SPLIT0;
    stage_coefs(tid);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

/* A lane's TILE_K samples are a workgroup row apart: the staged write-back
 * and the combo split index the tile that way. */
#define SAMPLE_OF(k) (chunk_base + uint(k) * LANES_WG + tid / SPLIT_CS)
#include "kernel_apply_samples.glsl"

    /* Forward, K-wide. Chunks-outer / combo-inner. */
    float w0c[TILE_K][DIM0_CACHE_MAX];      /* DIM0_CACHE: this lane's dim-0 factors, */
    int   p0c[TILE_K][DIM0_CACHE_MAX];      /* i0 = st0 + j * COMBO_SPLIT0 */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
            w0c[k][j] = 0.0; p0c[k][j] = 0;
            if (valid[k])
                dim_factor(0, st0 + j * COMBO_SPLIT0, ix_int[k][0], ix_frac[k][0],
                           p_off_base[k][0], w0c[k][j], p0c[k][j]);
        }
    }

    /* Channel chunks go round-robin over gl_WorkGroupID.y (the host
     * dispatches y > 1 only when samples alone underfill the GPU); the
     * tail chunk belongs to the y it would come next to. */
    int n_full_chunks = meta.n_channels / MAX_CACHED_CH;
    int tail_start    = n_full_chunks * MAX_CACHED_CH;
    int tail          = meta.n_channels - tail_start;

    /* --- PROLOGUE: full chunks. Register tier holds the first
     * MAX_REGISTER_CH channels per chunk (vec4-chunk I/O for
     * 128-bit LDG/STG); the SMEM tier overflow handles the next
     * MAX_SMEM_CH channels. Spec-const guards fold the empty tier
     * out at pipeline-compile time. */
    [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                 chunk += int(gl_NumWorkGroups.y)) {
        int ch_base = chunk * MAX_CACHED_CH;
        float acc[TILE_K][MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1];

        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            if (OVERWRITE != 0 || split_slot != 0) {  /* start from zero: accumulate=False, or a
                                                        * COMBO_SPLIT slot other than 0 */
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                }
                continue;
            }
            if (!valid[k]) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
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
                    acc[k][q*4+0] = v.x;
                    acc[k][q*4+1] = v.y;
                    acc[k][q*4+2] = v.z;
                    acc[k][q*4+3] = v.w;
                }
                [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                    acc[k][ci] = dual[dual_base + uint(ci)];
                }
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                }
            }
        }

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, which
         * comes from DIM0_CACHE or is evaluated in the inner loop. wpart[d]
         * is the product of the factors of dims d .. NDIM-1, ppart the sum of
         * their offsets (stack_dim). A step changes dims 1 .. top, so only
         * those are re-evaluated, from the highest down: each dim once per
         * change of its index, for any NDIM (4D, order 4: 88 evaluations per
         * sample). Dims from NACT up have order 1: the sample loader folded
         * them into w_tail / p_tail, the stack's root. NACT == 1 folds the
         * outer loop to a single pass; COMBO_SPLIT1 lanes step dim 1 from
         * st1. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        if (COMBO_SPLIT1 > 1)   /* only with dim 1 active (host) */
            n_outer = n_outer / meta.dim[1].order * (meta.dim[1].order / COMBO_SPLIT1);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = (d == 1) ? st1 : 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          /* Dim 1 changes on every step, the dims above it only when it
           * wraps (top > 1). */
          if (top > 1) {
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
          /* With DIM0_CACHE the runtime loop makes one pass and the
           * unrolled one reads the cache at constant j. */
          [[loop]] for (int i0b = st0; i0b < meta.dim[0].order; i0b += COMBO_SPLIT0 * I0_UNROLL)
          [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
            int i0 = i0b + j * COMBO_SPLIT0;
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

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!valid[k]) continue;
                uint primal_base = uint(prim[k]) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        acc[k][ci] += read_primal(primal_base + uint(ci)) * weight[k];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        ACC_SM(k, si) += read_primal(primal_base + uint(MAX_REGISTER_CH + si)) * weight[k];
                    }
                }
            }

          }
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d] += (d == 1) ? COMBO_SPLIT1 : 1;
              if (idx_d[d] < meta.dim[d].order) break;
              idx_d[d] = (d == 1) ? st1 : 0;
          }
        }

        if (COAL_ST) {
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) STAGE(k, ci) = acc[k][ci];
                STAGE(k, MAX_CACHED_CH) = (valid[k] || (OVERWRITE != 0 && in_range[k])) ? 1.0 : 0.0;
            }
            stage_store(chunk_base, ch_base, MAX_CACHED_CH);
        } else
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            if (!(valid[k] || (OVERWRITE != 0 && in_range[k]))) continue;
            uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
            if (MAX_REGISTER_CH > 0) {
                [[unroll]] for (int q = 0; q < MAX_REGISTER_CH / 4; q++) {
                    uint off = uint(q * 4);
                    dual[dual_base + off]      = acc[k][q*4+0];
                    dual[dual_base + off + 1u] = acc[k][q*4+1];
                    dual[dual_base + off + 2u] = acc[k][q*4+2];
                    dual[dual_base + off + 3u] = acc[k][q*4+3];
                }
                [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                    dual[dual_base + uint(ci)] = acc[k][ci];
                }
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    dual[dual_base + uint(MAX_REGISTER_CH + si)] = ACC_SM(k, si);
                }
            }
        }
    }

    /* --- EPILOGUE: at most one partial chunk, with break at `tail`. */
    if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
        int ch_base = tail_start;
        float acc[TILE_K][MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1];

        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            if (OVERWRITE != 0 || split_slot != 0) {  /* start from zero: accumulate=False, or a
                                                        * COMBO_SPLIT slot other than 0 */
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                }
                continue;
            }
            if (!valid[k]) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                }
                continue;
            }
            uint dual_base = sn_k[k] * uint(meta.n_channels);
            if (MAX_REGISTER_CH > 0) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                    acc[k][ci] = 0.0;
                    if (ci < tail) acc[k][ci] = dual[dual_base + uint(ch_base + ci)];
                }
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    if (MAX_REGISTER_CH + si >= tail) break;
                    ACC_SM(k, si) = dual[dual_base + uint(ch_base + MAX_REGISTER_CH + si)];
                }
            }
        }

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, which
         * comes from DIM0_CACHE or is evaluated in the inner loop. wpart[d]
         * is the product of the factors of dims d .. NDIM-1, ppart the sum of
         * their offsets (stack_dim). A step changes dims 1 .. top, so only
         * those are re-evaluated, from the highest down: each dim once per
         * change of its index, for any NDIM (4D, order 4: 88 evaluations per
         * sample). Dims from NACT up have order 1: the sample loader folded
         * them into w_tail / p_tail, the stack's root. NACT == 1 folds the
         * outer loop to a single pass; COMBO_SPLIT1 lanes step dim 1 from
         * st1. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        if (COMBO_SPLIT1 > 1)   /* only with dim 1 active (host) */
            n_outer = n_outer / meta.dim[1].order * (meta.dim[1].order / COMBO_SPLIT1);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = (d == 1) ? st1 : 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          /* Dim 1 changes on every step, the dims above it only when it
           * wraps (top > 1). */
          if (top > 1) {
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
          /* With DIM0_CACHE the runtime loop makes one pass and the
           * unrolled one reads the cache at constant j. */
          [[loop]] for (int i0b = st0; i0b < meta.dim[0].order; i0b += COMBO_SPLIT0 * I0_UNROLL)
          [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
            int i0 = i0b + j * COMBO_SPLIT0;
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

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!valid[k]) continue;
                uint primal_base = uint(prim[k]) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        if (ci >= tail) break;
                        acc[k][ci] += read_primal(primal_base + uint(ci)) * weight[k];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        if (MAX_REGISTER_CH + si >= tail) break;
                        ACC_SM(k, si) += read_primal(primal_base + uint(MAX_REGISTER_CH + si)) * weight[k];
                    }
                }
            }

          }
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d] += (d == 1) ? COMBO_SPLIT1 : 1;
              if (idx_d[d] < meta.dim[d].order) break;
              idx_d[d] = (d == 1) ? st1 : 0;
          }
        }

        if (COAL_ST) {
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) STAGE(k, ci) = acc[k][ci];
                STAGE(k, MAX_CACHED_CH) = (valid[k] || (OVERWRITE != 0 && in_range[k])) ? 1.0 : 0.0;
            }
            stage_store(chunk_base, ch_base, tail);
        } else
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            if (!(valid[k] || (OVERWRITE != 0 && in_range[k]))) continue;
            uint dual_base = sn_k[k] * uint(meta.n_channels);
            if (MAX_REGISTER_CH > 0) {
                [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                    if (ci >= tail) break;
                    dual[dual_base + uint(ch_base + ci)] = acc[k][ci];
                }
            }
            if (MAX_SMEM_CH > 0) {
                [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                    if (MAX_REGISTER_CH + si >= tail) break;
                    dual[dual_base + uint(ch_base + MAX_REGISTER_CH + si)] = ACC_SM(k, si);
                }
            }
        }
    }
  } /* end grid-stride for */
}
