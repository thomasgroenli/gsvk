/* gsvk fit, forward: per sample, the jet E[e] = (A_op(e) c_ch(e))(x) for the
 * term's FIT_NOPS tpbs, then the program tape, which reads the jet, the
 * sample's input rows and the scalars, and writes its output rows (out0,
 * out1). A masked sample's output rows are written as zeros.
 * Declarations shared with the fit adjoint are in kernel_fit_common.glsl.
 * No subgroup or atomic capability: one build for every device. */
#version 460
#extension GL_GOOGLE_include_directive : require
#include "kernel_apply_common.glsl"
#include "kernel_fit_common.glsl"

layout(constant_id = 66)  const int FIT_NOUT0 = 1;   /* out0's row width */
layout(constant_id = 137) const int FIT_NOUT1 = 0;   /* out1's row width (0: none) */

layout(set = 0, binding = 1,  std430) readonly buffer PrimalBuffer { float primal[]; };
layout(set = 0, binding = 2,  std430) writeonly buffer Out0Buffer { float out0[]; };
layout(set = 0, binding = 10, std430) writeonly buffer Out1Buffer { float out1[]; };
layout(set = 0, binding = 11, std430) readonly buffer In2Buffer { float in2[]; };

/* The program's tape. gsvk/_spirv.py replaces this body at pipeline
 * creation with the tape as straight-line code: E the sample's jet, K the
 * scalars, i0 / i1 / i2 its rows in the inputs, o0 / o1 in the outputs.
 * This body only fixes the interface (and keeps every binding). */
void fit_prog(float E[FIT_JET], float K[FIT_MAX_K], uint i0, uint i1, uint i2, uint o0,
              uint o1) {
    out0[o0] = E[0] + in0[i0] + in1[i1] + in2[i2] + K[0];
    out1[o1] = E[0];
}

/* One invocation per sample; a lane's TILE_K samples a workgroup apart. */
const uint SPLIT_CS = 1u;
const uint LANES_WG = WG_SIZE;
#define SAMPLE_OF(k) (chunk_base + uint(k) * LANES_WG + tid)

void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    fit_stage_coefs(tid);
    float K[FIT_MAX_K];
    fit_load_k(K);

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

    /* The program: jet and inputs -> outputs. A masked row is written as zeros. */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!in_range[k]) continue;
        uint o0 = sn_k[k] * uint(FIT_NOUT0);
        uint o1 = sn_k[k] * uint(FIT_NOUT1);
        if (!valid[k]) {
            [[unroll]] for (int s = 0; s < FIT_NOUT0; s++) out0[o0 + uint(s)] = 0.0;
            [[unroll]] for (int s = 0; s < FIT_NOUT1; s++) out1[o1 + uint(s)] = 0.0;
            continue;
        }
        fit_prog(acc[k], K, sn_k[k] * uint(FIT_NIN0), sn_k[k] * uint(FIT_NIN1),
                 sn_k[k] * uint(FIT_NIN2), o0, o1);
    }
  } /* end grid-stride for */
}
