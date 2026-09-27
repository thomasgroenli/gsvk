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
const int DIM1 = NDIM > 1 ? 1 : 0;   /* dims 1 and 2's indices, in range for any NDIM */
const int DIM2 = NDIM > 2 ? 2 : 0;   /* (unused where the dim does not exist) */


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

  for (uint chunk_base = gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base += grid_stride) {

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

        /* Four-level combo loop: dims >= 3 (odometer), dim 2, dim 1, dim 0.
         * Each level's factor is evaluated once per step of its own loop
         * and multiplied into the product of the levels outside it, and
         * dim 0 comes from DIM0_CACHE or is evaluated innermost (4D,
         * order 4: 84 evaluations of dims >= 1 per sample; per combo it
         * would be 192). Levels past NDIM fold to one pass; COMBO_SPLIT1
         * lanes step dim 1 from st1. */
        int o012     = meta.order[0] * meta.order[1] * meta.order[2];
        int n1       = (NDIM <= 1) ? 1 : meta.order[1] / COMBO_SPLIT1;           /* dim-1 steps per lane */
        int n2       = (NDIM <= 2) ? 1 : meta.order[2];
        int n_outer3 = (NDIM <= 3) ? 1 : (o012 > 0 ? meta.num_combos / o012 : 0);  /* combos of dims >= 3 */
        int idx_d[NDIM];
        [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

        [[loop]] for (int o3 = 0; o3 < n_outer3; o3++) {
          float w3[TILE_K];
          int   p3[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              w3[k] = 1.0; p3[k] = 0;
              if (!valid[k]) continue;
              [[unroll]] for (int d = 3; d < NDIM; d++) {
                  float w; int pd;
                  dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                  w3[k] *= w;
                  p3[k] += pd;
              }
          }
          [[loop]] for (int c2 = 0; c2 < n2; c2++) {
            float w2[TILE_K];
            int   p2[TILE_K];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                w2[k] = w3[k]; p2[k] = p3[k];
                if (NDIM <= 2 || !valid[k]) continue;
                float w; int pd;
                dim_factor(DIM2, c2, ix_int[k][DIM2], ix_frac[k][DIM2], p_off_base[k][DIM2], w, pd);
                w2[k] = w * w3[k];
                p2[k] = pd + p3[k];
            }
            [[loop]] for (int c1 = 0; c1 < n1; c1++) {
              int i1 = st1 + c1 * COMBO_SPLIT1;
              float wrest[TILE_K];
              int   prest[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  wrest[k] = w2[k]; prest[k] = p2[k];
                  if (NDIM == 1 || !valid[k]) continue;
                  float w; int pd;
                  dim_factor(DIM1, i1, ix_int[k][DIM1], ix_frac[k][DIM1], p_off_base[k][DIM1], w, pd);
                  wrest[k] = w * w2[k];
                  prest[k] = pd + p2[k];
              }
              /* With DIM0_CACHE the runtime loop makes one pass and the
               * unrolled one reads the cache at constant j. */
              [[loop]] for (int i0b = st0; i0b < meta.order[0]; i0b += COMBO_SPLIT0 * I0_UNROLL)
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
            }
          }
          [[unroll]] for (int d = 3; d < NDIM; d++) {
              idx_d[d]++;
              if (idx_d[d] < meta.order[d]) break;
              idx_d[d] = 0;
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

        /* Four-level combo loop: dims >= 3 (odometer), dim 2, dim 1, dim 0.
         * Each level's factor is evaluated once per step of its own loop
         * and multiplied into the product of the levels outside it, and
         * dim 0 comes from DIM0_CACHE or is evaluated innermost (4D,
         * order 4: 84 evaluations of dims >= 1 per sample; per combo it
         * would be 192). Levels past NDIM fold to one pass; COMBO_SPLIT1
         * lanes step dim 1 from st1. */
        int o012     = meta.order[0] * meta.order[1] * meta.order[2];
        int n1       = (NDIM <= 1) ? 1 : meta.order[1] / COMBO_SPLIT1;           /* dim-1 steps per lane */
        int n2       = (NDIM <= 2) ? 1 : meta.order[2];
        int n_outer3 = (NDIM <= 3) ? 1 : (o012 > 0 ? meta.num_combos / o012 : 0);  /* combos of dims >= 3 */
        int idx_d[NDIM];
        [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

        [[loop]] for (int o3 = 0; o3 < n_outer3; o3++) {
          float w3[TILE_K];
          int   p3[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              w3[k] = 1.0; p3[k] = 0;
              if (!valid[k]) continue;
              [[unroll]] for (int d = 3; d < NDIM; d++) {
                  float w; int pd;
                  dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                  w3[k] *= w;
                  p3[k] += pd;
              }
          }
          [[loop]] for (int c2 = 0; c2 < n2; c2++) {
            float w2[TILE_K];
            int   p2[TILE_K];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                w2[k] = w3[k]; p2[k] = p3[k];
                if (NDIM <= 2 || !valid[k]) continue;
                float w; int pd;
                dim_factor(DIM2, c2, ix_int[k][DIM2], ix_frac[k][DIM2], p_off_base[k][DIM2], w, pd);
                w2[k] = w * w3[k];
                p2[k] = pd + p3[k];
            }
            [[loop]] for (int c1 = 0; c1 < n1; c1++) {
              int i1 = st1 + c1 * COMBO_SPLIT1;
              float wrest[TILE_K];
              int   prest[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  wrest[k] = w2[k]; prest[k] = p2[k];
                  if (NDIM == 1 || !valid[k]) continue;
                  float w; int pd;
                  dim_factor(DIM1, i1, ix_int[k][DIM1], ix_frac[k][DIM1], p_off_base[k][DIM1], w, pd);
                  wrest[k] = w * w2[k];
                  prest[k] = pd + p2[k];
              }
              /* With DIM0_CACHE the runtime loop makes one pass and the
               * unrolled one reads the cache at constant j. */
              [[loop]] for (int i0b = st0; i0b < meta.order[0]; i0b += COMBO_SPLIT0 * I0_UNROLL)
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
            }
          }
          [[unroll]] for (int d = 3; d < NDIM; d++) {
              idx_d[d]++;
              if (idx_d[d] < meta.order[d]) break;
              idx_d[d] = 0;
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
