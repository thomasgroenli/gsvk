/* gsvk fit, adjoint: per sample, the backward tape on the saved state gives
 * a cotangent per jet entry, and each combo scatters, per channel,
 *     sum_{e: ch(e) = c} G[e] * w_op(e)
 * with the apply adjoint's scatter (kernel_apply_scatter*.glsl): the grouped
 * trees for one- and two-cell subgroups, one atomic per run of equal cells
 * (GRP_RUNS), per-lane atomics otherwise.
 *
 * The tape's per-tap phase (kernel_fit_tape.glsl) turns G and the tap's
 * weights into its scatter values: sum_e G[e] w_op(e) per channel for the
 * gradient and hvp, the same with |w| for the scaling, the jacobian groups'
 * (sum J_me w_e)^2 for the diagonal. The kernel knows none of them.
 * FIT_NEEDX: the per-sample phase reads X[e] (the jet entry's absolute row
 * sum, prod_d sum_idx |f_{d,v}(idx)|), as the scaling tape does.
 *
 * Builds as the apply adjoint's: -DUSE_ATOMIC_FLOAT (_af), -DNO_SUBGROUP
 * (_nosg), -DSG_GROUP (_grp). */
#version 460
#extension GL_GOOGLE_include_directive : require

#ifdef USE_ATOMIC_FLOAT
#extension GL_EXT_shader_atomic_float : require
#endif
#ifndef NO_SUBGROUP
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_vote : require
#endif
#ifdef SG_GROUP
#extension GL_KHR_shader_subgroup_shuffle : require
#endif

#include "kernel_apply_common.glsl"
#include "kernel_fit_common.glsl"
#include "kernel_apply_scatter_head.glsl"
layout(set = 0, binding = 2, std430) readonly buffer SavedBuffer { float saved[]; };
#include "kernel_apply_scatter.glsl"

void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
#ifdef SG_GROUP
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    int tw[FIT_MAX_TAPE] = FIT_TAPE_WORDS;
    int lw[FIT_MAX_LIT]  = FIT_LIT_WORDS;
    int pw[FIT_MAX_TAP]  = FIT_TAP_WORDS;
    fit_stage_coefs(tid);

  for (uint chunk_base = gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base += grid_stride) {

#include "kernel_apply_samples.glsl"

    int crow[TILE_K][NACT];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int d = 0; d < NACT; d++)
            crow[k][d] = positive_modulo(ix_int[k][d], meta.dim[d].coef_period) * meta.dim[d].order;

    float w0c[TILE_K][FIT_MAX_VAR][FIT_ORDER0];
    int   p0c[TILE_K][FIT_ORDER0];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int i = 0; i < FIT_ORDER0; i++) {
            p0c[k][i] = 0;
            [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++) w0c[k][v][i] = 0.0;
            if (!valid[k]) continue;
            [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++)
                if (v < fit_nvar(0)) w0c[k][v][i] = fit_wm(0, v, i, ix_frac[k][0], crow[k][0],
                                                           ix_int[k][0]);
            p0c[k][i] = fit_addr(0, i, ix_int[k][0]);
        }

#include "kernel_apply_classify.glsl"

    /* Per-sample cotangents from the backward (or scaling, or hvp) tape; the
     * jacobian tape's nonzero J_me in the diagonal. */
    float G[TILE_K][FIT_NG];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int e = 0; e < FIT_NG; e++) G[k][e] = 0.0;
        if (!valid[k]) continue;
        float X[FIT_JET];
        if (FIT_NEEDX != 0) {
            /* X[e] = prod_d sum_idx |f_{d, opvar(op(e), d)}(idx)|: the absolute
             * row sum of jet entry e's weights, exact for a tensor product. */
            float S[NACT][FIT_MAX_VAR];
            [[unroll]] for (int d = 0; d < NACT; d++)
                [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++) {
                    S[d][v] = 0.0;
                    if (v < fit_nvar(d))
                        for (int i = 0; i < meta.dim[d].order; i++)
                            S[d][v] += abs(fit_w(d, v, i, ix_frac[k][d], crow[k][d]));
                }
            [[unroll]] for (int e = 0; e < FIT_JET; e++) {
                X[e] = 1.0;
                [[unroll]] for (int d = 0; d < NACT; d++) X[e] *= S[d][fit_opvar(fit_jop(e), d)];
            }
        } else {
            [[unroll]] for (int e = 0; e < FIT_JET; e++) X[e] = 0.0;
        }
        uint row  = sn_k[k] * uint(FIT_NSAVE);
        uint prow = sn_k[k] * uint(FIT_NPAY);
        uint arow = sn_k[k] * uint(FIT_NAUX);
        float T[FIT_NREG];
        [[unroll]] for (int t = 0; t < FIT_MAX_TAPE; t++) {
            if (t >= FIT_TAPE_LEN) break;
            int w = tw[t];
            int op = w & 63, dst = (w >> 6) & 255, a = (w >> 14) & 1023, b = (w >> 24) & 255;
            if (op == FIT_OP_STG) { G[k][a] = T[b]; continue; }
            if (op == FIT_OP_STQ) continue;
            float r = 0.0;
            if      (op == FIT_OP_LDS) r = saved[row + uint(a)];
            else if (op == FIT_OP_LDP) r = pay[prow + uint(a)];
            else if (op == FIT_OP_LDK) r = kc[a];
            else if (op == FIT_OP_LDA) r = aux[arow + uint(a)];
            else if (op == FIT_OP_LIT) r = intBitsToFloat(lw[a]);
            else if (op == FIT_OP_LDX) r = X[a];
            else if (op == FIT_OP_ADD) r = T[a] + T[b];
            else if (op == FIT_OP_SUB) r = T[a] - T[b];
            else if (op == FIT_OP_MUL) r = T[a] * T[b];
            else if (op == FIT_OP_NEG) r = -T[a];
            else if (op == FIT_OP_ABS) r = abs(T[a]);
            T[dst] = r;
        }
    }

    /* Combo loop, as the forward's; every lane steps the same combos, so the
     * loop control around the scatter's subgroup operations is uniform. */
    int n_outer = (NACT == 1) ? 1 : meta.num_combos / FIT_ORDER0;
    int idx_d[NACT];
    [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = 0;
    float wp[FIT_NOPS][NACT][TILE_K];
    int   pp[NACT][TILE_K];
    [[unroll]] for (int j = 0; j < FIT_NOPS; j++) [[unroll]] for (int d = 0; d < NACT; d++)
        [[unroll]] for (int k = 0; k < TILE_K; k++) wp[j][d][k] = 1.0;
    [[unroll]] for (int d = 0; d < NACT; d++) [[unroll]] for (int k = 0; k < TILE_K; k++) pp[d][k] = 0;
    int top = NACT - 1;
    [[loop]] for (int o = 0; o < n_outer; o++) {
        if (top > 1) {
            [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                if (d <= top) fit_stack(d, idx_d[d], wp, pp, valid, ix_int, ix_frac, crow);
        }
        if (NACT > 1) fit_stack(1, idx_d[min(1, NACT - 1)], wp, pp, valid, ix_int, ix_frac, crow);
        [[unroll]] for (int i0 = 0; i0 < FIT_ORDER0; i0++) {
            int   prim[TILE_K];
            float weight[TILE_K];
            float dvw[TILE_K][DV_N];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                weight[k] = 1.0;
                prim[k] = p0c[k][i0] + ((NACT > 1) ? pp[min(1, NACT - 1)][k] : 0);
                [[unroll]] for (int c = 0; c < DV_N; c++) dvw[k][c] = 0.0;
                float wop[FIT_NOPS];
                [[unroll]] for (int j = 0; j < FIT_NOPS; j++)
                    wop[j] = w0c[k][fit_opvar(j, 0)][i0] * ((NACT > 1) ? wp[j][min(1, NACT - 1)][k] : 1.0);
                /* The per-tap phase: this tap's scatter values. */
                float U[FIT_TAP_U];
                [[unroll]] for (int t = 0; t < FIT_MAX_TAP; t++) {
                    if (t >= FIT_TAP_LEN) break;
                    int w = pw[t];
                    int op = w & 63, dst = (w >> 6) & 255, a = (w >> 14) & 1023, b = (w >> 24) & 255;
                    float ra = (a < FIT_TAP_U) ? U[min(a, FIT_TAP_U - 1)]
                             : (a < FIT_TAP_G) ? G[k][clamp(a - FIT_TAP_U, 0, FIT_NG - 1)]
                             : wop[clamp(a - FIT_TAP_G, 0, FIT_NOPS - 1)];
                    float rb = (b < FIT_TAP_U) ? U[min(b, FIT_TAP_U - 1)]
                             : (b < FIT_TAP_G) ? G[k][clamp(b - FIT_TAP_U, 0, FIT_NG - 1)]
                             : wop[clamp(b - FIT_TAP_G, 0, FIT_NOPS - 1)];
                    if (op == FIT_OP_ACC) { dvw[k][min(dst, DV_N - 1)] += ra * rb; continue; }
                    float r = 0.0;
                    if      (op == FIT_OP_MAD) r = U[min(dst, FIT_TAP_U - 1)] + ra * rb;
                    else if (op == FIT_OP_LIT) r = intBitsToFloat(lw[a]);
                    else if (op == FIT_OP_ADD) r = ra + rb;
                    else if (op == FIT_OP_SUB) r = ra - rb;
                    else if (op == FIT_OP_MUL) r = ra * rb;
                    else if (op == FIT_OP_NEG) r = -ra;
                    else if (op == FIT_OP_ABS) r = abs(ra);
                    U[min(dst, FIT_TAP_U - 1)] = r;
                }
            }
            /* No `continue` for invalid lanes: the scatter may run subgroup ops
             * and masks them itself (their G is zero). */
#ifdef SG_GROUP
            if (grp == GRP_ONE || grp == GRP_TWO) {
                scatter_group(0u, NCH, dvw, weight, prim, inA, inB, grp == GRP_TWO,
                              lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                scatter_runs(0u, NCH, dvw, weight, prim, valid[0], run_start, run_tail);
            } else
#endif
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                [[unroll]] for (int c = 0; c < DV_N; c++)
                    lane_add(uint(prim[k]) + uint(c), dvw[k][c], valid[k]);
            }
        }
        [[unroll]] for (int d = 1; d < NACT; d++) {
            top = d;
            idx_d[d]++;
            if (idx_d[d] < meta.dim[d].order) break;
            idx_d[d] = 0;
        }
    }
  } /* end grid-stride for */
}
