/* One chunk of the scatter's groups: a textual fragment
 * walk_main.glsl includes twice, for the full chunks
 * (CHUNK_TAIL 0) and the tail chunk (CHUNK_TAIL 1: `ng` groups). From
 * main(): the sample state, the dim-0 cache, the group classification,
 * Kv, B, g_base and ng (walk_main.glsl). Channels: ch_base = g_base *
 * PROG_K, nch = ng * PROG_K. */
{
    int ch_base = g_base * PROG_K;
    int nch = ng * PROG_K;
    /* PROG_TAP_LINEAR: each channel's coefficient of the one op's weight,
     * dv[c] = sum of G over the entries of component c (shared-memory tier
     * from MAX_REGISTER_CH channels on). Otherwise each register group's G. */
    float dv[TILE_K][DV_N];
    float Gr[TILE_K][RGG][PROG_NG];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int ci = 0; ci < DV_N; ci++) dv[k][ci] = 0.0;
        [[unroll]] for (int g = 0; g < RGG; g++)
            [[unroll]] for (int i = 0; i < PROG_NG; i++) Gr[k][g][i] = 0.0;
        if (MAX_SMEM_CH > 0) {
            [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
        }
        if (!valid[k]) continue;
        uvec3 rows = prog_in_rows(sn_k[k], uint(g_base), B);
        if (MAX_REGISTER_CH > 0) {
            [[unroll]] for (int g = 0; g < RGG; g++) {
#if CHUNK_TAIL
                if (g >= ng) break;
#endif
                float G[PROG_NG];
                scatter_g(rows + uint(g) * prog_in_step(), Kv, G);
                if (PROG_TAP_LINEAR != 0) {
                    [[unroll]] for (int i = 0; i < PROG_NG; i++)
                        if (prog_first_of_component(i)) dv[k][g * PROG_K + prog_jch(i)] = G[i];
                        else dv[k][g * PROG_K + prog_jch(i)] += G[i];
                } else {
                    [[unroll]] for (int i = 0; i < PROG_NG; i++) Gr[k][g][i] = G[i];
                }
            }
        }
        if (PROG_TAP_LINEAR != 0 && MAX_SMEM_CH > 0) {
            [[unroll]] for (int sg = 0; sg < MAX_SMEM_CH / PROG_K; sg++) {
#if CHUNK_TAIL
                if (RGG_TIER + sg >= ng) break;
#endif
                float G[PROG_NG];
                scatter_g(rows + uint(RGG_TIER + sg) * prog_in_step(), Kv, G);
                [[unroll]] for (int i = 0; i < PROG_NG; i++)
                    if (prog_first_of_component(i)) ACC_SM(k, sg * PROG_K + prog_jch(i)) = G[i];
                    else ACC_SM(k, sg * PROG_K + prog_jch(i)) += G[i];
            }
        }
    }

#include "combo_open.glsl"
            float wop[TILE_K][PROG_NOPS];
            float weight[TILE_K];
            int   prim[TILE_K];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                prim[k] = 0;
                weight[k] = 1.0;
                [[unroll]] for (int j = 0; j < PROG_NOPS; j++) wop[k][j] = 0.0;
                if (!valid[k]) continue;
                float f0[PROG_MAX_VAR];
                int   p0;
                if (DIM0_CACHE > 0) {
                    [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) f0[v] = w0c[k][v][j0];
                    p0 = p0c[k][j0];
                } else {
                    [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) {
                        f0[v] = 0.0;
                        if (v < prog_nvar(0))
                            f0[v] = prog_wm(0, v, i0, ix_frac[k][0], crow[k][0], ix_int[k][0]);
                    }
                    p0 = prog_addr(0, i0, ix_int[k][0]);
                }
                [[unroll]] for (int j = 0; j < PROG_NOPS; j++)
                    wop[k][j] = f0[prog_opvar(j, 0)] * wrest[j][k];
                prim[k] = p0 + prest[k];
                if (PROG_TAP_LINEAR != 0) weight[k] = wop[k][0];
            }
            /* The tap program per register group: the values scattered per
             * channel, with weight 1. */
            float dvw[TILE_K][DV_N];
            if (PROG_TAP_LINEAR == 0) {
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    [[unroll]] for (int ci = 0; ci < DV_N; ci++) dvw[k][ci] = 0.0;
                    if (!valid[k]) continue;
                    [[unroll]] for (int g = 0; g < RGG; g++) {
#if CHUNK_TAIL
                        if (g >= ng) break;
#endif
                        float D[PROG_K];
                        [[unroll]] for (int c = 0; c < PROG_K; c++) D[c] = 0.0;
                        prog_tap(Gr[k][g], wop[k], Kv, D);
                        [[unroll]] for (int c = 0; c < PROG_K; c++) dvw[k][g * PROG_K + c] = D[c];
                    }
                }
            }
            /* No `continue` for invalid lanes: the scatter may run subgroup
             * ops and masks them itself (their values are zero). */
#ifndef NO_SUBGROUP
            if (grp == GRP_ONE || grp == GRP_TWO) {
                if (PROG_TAP_LINEAR != 0)
                    scatter_group(uint(ch_base), nch, dv, weight, prim, inA, inB, grp == GRP_TWO,
                                  lead_a, lead_b, sg_full);
                else
                    scatter_group(uint(ch_base), nch, dvw, weight, prim, inA, inB, grp == GRP_TWO,
                                  lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                if (PROG_TAP_LINEAR != 0)
                    scatter_runs(uint(ch_base), nch, dv, weight, prim, valid[0], run_start, run_tail);
                else
                    scatter_runs(uint(ch_base), nch, dvw, weight, prim, valid[0], run_start, run_tail);
            } else
#endif
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                bool active_k    = valid[k];
                uint primal_base = uint(prim[k]) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
#if CHUNK_TAIL
                        if (ci >= nch) break;
#endif
                        if (!prog_writes(ci)) continue;
                        float v = (PROG_TAP_LINEAR != 0) ? dv[k][ci] * weight[k] : dvw[k][ci];
                        lane_add(primal_base + uint(ci), v, active_k);
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
#if CHUNK_TAIL
                        if (MAX_REGISTER_CH + si >= nch) break;
#endif
                        if (!prog_writes(MAX_REGISTER_CH + si)) continue;
                        lane_add(primal_base + uint(MAX_REGISTER_CH + si),
                                 ACC_SM(k, si) * weight[k], active_k);
                    }
                }
            }
#include "combo_close.glsl"
}
