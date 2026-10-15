/* One chunk of the gather's groups: a textual fragment walk_main.glsl
 * includes twice, for the full chunks (CHUNK_TAIL 0: `ng` == MAX_CACHED_CH
 * groups, every bound a compile-time constant) and the tail chunk
 * (CHUNK_TAIL 1: `ng` groups, loops break there). From main(): chunk_base,
 * tid, st0, st1, the sample state (prog_samples.glsl), the dim-0
 * cache, Kv, B, g_base and ng (walk_main.glsl). */
{
    /* Each group's jet: the register tier's first MAX_REGISTER_CH groups,
     * the shared-memory tier's next MAX_SMEM_CH (ACC_SMJ). */
    float acc[TILE_K][RGN][PROG_JET];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int g = 0; g < RGN; g++)
            [[unroll]] for (int e = 0; e < PROG_JET; e++) acc[k][g][e] = 0.0;
    if (MAX_SMEM_CH > 0) {
        [[unroll]] for (int k = 0; k < TILE_K; k++)
            [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++)
                [[unroll]] for (int e = 0; e < PROG_JET; e++) ACC_SMJ(k, si, e) = 0.0;
    }

#include "combo_open.glsl"
            /* One guarded block a sample: its weights and address, then its
             * loads and accumulations (no defaults for a masked sample to
             * carry; split in two loops, the compiler hoisted the weights
             * out of the guard and predicated them, 4D 4 ch +5%). */
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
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
                float wop[PROG_NOPS];
                [[unroll]] for (int j = 0; j < PROG_NOPS; j++)
                    wop[j] = f0[prog_opvar(j, 0)] * wrest[j][k];
                /* The chunk's first channel at this combo; groups and
                 * components are constant offsets from it (immediate
                 * offsets in the loads). */
                uint primal_base = uint(p0 + prest[k]) + uint(g_base * PROG_K);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int g = 0; g < RGN; g++) {
#if CHUNK_TAIL
                        if (g >= ng) break;
#endif
                        float pv[PROG_K];
                        [[unroll]] for (int c = 0; c < PROG_K; c++)
                            pv[c] = comp_used(c) ? read_primal(primal_base + uint(g * PROG_K + c)) : 0.0;
                        [[unroll]] for (int e = 0; e < PROG_JET; e++)
                            acc[k][g][e] += pv[prog_jch(e)] * wop[prog_jop(e)];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
#if CHUNK_TAIL
                        if (MAX_REGISTER_CH + si >= ng) break;
#endif
                        uint base = primal_base + uint((MAX_REGISTER_CH + si) * PROG_K);
                        float pv[PROG_K];
                        [[unroll]] for (int c = 0; c < PROG_K; c++)
                            pv[c] = comp_used(c) ? read_primal(base + uint(c)) : 0.0;
                        [[unroll]] for (int e = 0; e < PROG_JET; e++)
                            ACC_SMJ(k, si, e) += pv[prog_jch(e)] * wop[prog_jop(e)];
                    }
                }
            }
#include "combo_close.glsl"

    /* The program per sample and group: jet (and inputs) -> output rows. */
    if (COAL_ST) {
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            [[unroll]] for (int g = 0; g < RGN; g++)
                [[unroll]] for (int e = 0; e < PROG_JET; e++) STAGE(k, g * PROG_JET + e) = acc[k][g][e];
            STAGE(k, STAGE_FLAG) = valid[k] ? 1.0 : in_range[k] ? 2.0 : 0.0;
        }
        gather_coop(chunk_base, g_base, ng, B, Kv);
    } else
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!in_range[k]) continue;
        uint s = sn_k[k];
        if (!valid[k]) {
            if (PROG_MASK_ZERO != 0) {
                for (int g = 0; g < ng; g++) gather_zero(s, uint(g_base + g), B);
            }
            continue;
        }
        /* The chunk's first group's input and output rows; a later group's
         * are constant steps on (immediate offsets). */
        uvec3 rows = prog_in_rows(s, uint(g_base), B);
        uvec2 out_at = gather_out_at(s, uint(g_base), B);
        const uvec2 out_step = uvec2(PROG_NOUT0, PROG_NOUT1);
        if (MAX_REGISTER_CH > 0) {
            /* The register groups' inputs load together, then the programs
             * run (one group at a time past 32 values). */
            float Pg[RGN][PRE_N];
            [[unroll]] for (int g = 0; g < RGN; g++) {
                [[unroll]] for (int i = 0; i < PRE_N; i++) Pg[g][i] = 0.0;
#if CHUNK_TAIL
                if (g >= ng) break;
#endif
                if (RGN * PRE_N <= 32) gather_load_rows(rows + uint(g) * prog_in_step(), Pg[g]);
            }
            [[unroll]] for (int g = 0; g < RGN; g++) {
#if CHUNK_TAIL
                if (g >= ng) break;
#endif
                if (RGN * PRE_N > 32) gather_load_rows(rows + uint(g) * prog_in_step(), Pg[g]);
                gather_run_at(acc[k][g], Pg[g], Kv, out_at + uint(g) * out_step);
            }
        }
        if (MAX_SMEM_CH > 0) {
            [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
#if CHUNK_TAIL
                if (MAX_REGISTER_CH + si >= ng) break;
#endif
                float E[PROG_JET];
                [[unroll]] for (int e = 0; e < PROG_JET; e++) E[e] = ACC_SMJ(k, si, e);
                float P[PRE_N];
                gather_load_rows(rows + uint(MAX_REGISTER_CH + si) * prog_in_step(), P);
                gather_run_at(E, P, Kv, out_at + uint(MAX_REGISTER_CH + si) * out_step);
            }
        }
    }
}
