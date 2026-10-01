/* gsvk fit, forward: per sample, the jet E[e] = (A_op(e) c_ch(e))(x) for the
 * term's FIT_NOPS tpbs, then the program tape, which writes the sample's
 * saved state (its residuals and the jet entries the backward needs). As the
 * tangent forward, binding 1 is v and the tangent tape writes y = J_R v,
 * reading the saved state from the aux binding.
 * Declarations shared with the fit adjoint are in kernel_fit_common.glsl.
 * No subgroup or atomic capability: one build for every device. */
#version 460
#extension GL_GOOGLE_include_directive : require
#include "kernel_apply_common.glsl"
#include "kernel_fit_common.glsl"

layout(set = 0, binding = 1, std430) readonly buffer PrimalBuffer { float primal[]; };
layout(set = 0, binding = 2, std430) writeonly buffer SavedBuffer { float saved[]; };

/* One invocation per sample; a lane's TILE_K samples a workgroup apart. */
const uint SPLIT_CS = 1u;
const uint LANES_WG = WG_SIZE;
#define SAMPLE_OF(k) (chunk_base + uint(k) * LANES_WG + tid)

void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    int tw[FIT_MAX_TAPE] = FIT_TAPE_WORDS;
    int lw[FIT_MAX_LIT]  = FIT_LIT_WORDS;
    fit_stage_coefs(tid);

  for (uint chunk_base = gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base += grid_stride) {

#include "kernel_apply_samples.glsl"

    /* Coefficient rows (in slots) of the active dims. */
    int crow[TILE_K][NACT];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int d = 0; d < NACT; d++)
            crow[k][d] = positive_modulo(ix_int[k][d], meta.dim[d].coef_period) * meta.dim[d].order;

    /* Dim 0's factors per variant and its offsets, once per sample. */
    float w0c[TILE_K][FIT_MAX_VAR][FIT_ORDER0];
    int   p0c[TILE_K][FIT_ORDER0];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int i = 0; i < FIT_ORDER0; i++) {
            p0c[k][i] = 0;
            [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++) w0c[k][v][i] = 0.0;
            if (!valid[k]) continue;
            [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++)
                if (v < fit_nvar(0)) w0c[k][v][i] = fit_w(0, v, i, ix_frac[k][0], crow[k][0]);
            p0c[k][i] = fit_addr(0, i, ix_int[k][0]);
        }

    float acc[TILE_K][FIT_JET];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int e = 0; e < FIT_JET; e++) acc[k][e] = 0.0;

    /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0 (unrolled),
     * restacking each dim once per change of its index, as in apply. */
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
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!valid[k]) continue;
                int prim = p0c[k][i0] + ((NACT > 1) ? pp[min(1, NACT - 1)][k] : 0);
                float wop[FIT_NOPS];
                [[unroll]] for (int j = 0; j < FIT_NOPS; j++)
                    wop[j] = w0c[k][fit_opvar(j, 0)][i0] * ((NACT > 1) ? wp[j][min(1, NACT - 1)][k] : 1.0);
                float pv[NCH];
                [[unroll]] for (int c = 0; c < NCH; c++) pv[c] = primal[uint(prim + c)];
                [[unroll]] for (int e = 0; e < FIT_JET; e++) acc[k][e] += wop[fit_jop(e)] * pv[fit_jch(e)];
            }
        }
        [[unroll]] for (int d = 1; d < NACT; d++) {
            top = d;
            idx_d[d]++;
            if (idx_d[d] < meta.dim[d].order) break;
            idx_d[d] = 0;
        }
    }

    /* The program: jet -> saved state. A NaN-skipped row is written as zeros. */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!in_range[k]) continue;
        uint row = sn_k[k] * uint(FIT_NSAVE);
        if (!valid[k]) {
            [[unroll]] for (int s = 0; s < FIT_NSAVE; s++) saved[row + uint(s)] = 0.0;
            continue;
        }
        uint prow = sn_k[k] * uint(FIT_NPAY);
        uint arow = sn_k[k] * uint(FIT_NAUX);
        float T[FIT_NREG];
        [[unroll]] for (int t = 0; t < FIT_MAX_TAPE; t++) {
            if (t >= FIT_TAPE_LEN) break;
            int w = tw[t];
            int op = w & 15, dst = (w >> 4) & 255, a = (w >> 12) & 1023, b = (w >> 22) & 1023;
            if (op == FIT_OP_STS) { saved[row + uint(a)] = T[b]; continue; }
            float r = 0.0;
            if      (op == FIT_OP_LDE) r = acc[k][a];
            else if (op == FIT_OP_LDP) r = pay[prow + uint(a)];
            else if (op == FIT_OP_LDK) r = kc[a];
            else if (op == FIT_OP_LDA) r = aux[arow + uint(a)];
            else if (op == FIT_OP_LIT) r = intBitsToFloat(lw[a]);
            else if (op == FIT_OP_ADD) r = T[a] + T[b];
            else if (op == FIT_OP_SUB) r = T[a] - T[b];
            else if (op == FIT_OP_MUL) r = T[a] * T[b];
            else if (op == FIT_OP_NEG) r = -T[a];
            else if (op == FIT_OP_ABS) r = abs(T[a]);
            T[dst] = r;
        }
    }
  } /* end grid-stride for */
}
