/* gsvk fit shaders: declarations and helpers shared by the fit forward
 * (kernel_fit_fwd.comp.glsl) and fit adjoint (kernel_fit_adj.comp.glsl),
 * which include this right after kernel_apply_common.glsl.
 *
 * A fit term evaluates N tpbs ("ops") over one primal at each sample. The
 * tpbs share their addressing in every dim (order, stride, table,
 * coef_period); per dim they differ only in their polynomial pieces, the
 * dim's variants (at most FIT_MAX_VAR per dim, each with its own degp1).
 * Each combo is walked once for all ops: one primal load (forward) or one
 * scatter (adjoint) per channel, with a stacked partial product per op.
 *
 * The jet is the (op, channel) pairs the term's program reads: the forward
 * accumulates E[e] = (A_op(e) c_ch(e))(x) for e < FIT_JET, then runs the
 * program, which stores the per-sample saved state. The adjoint runs the
 * backward program on the saved state (G = J_R^T R), then per tap its
 * per-tap phase, which turns G and the tap's weights into the values
 * scattered per channel: sum_e G[e] w_op(e). The programs are the stubs
 * fit_prog / fit_prog_adj / fit_prog_tap in the kernels, whose bodies
 * gsvk/_spirv.py replaces at pipeline creation with the tapes as
 * straight-line code.
 *
 * Per-sample tensors: up to three inputs (in0, in1, in2: rows of
 * FIT_NIN0 / 1 / 2 floats) and, for the forward, two outputs (out0, out1:
 * rows of FIT_NOUT0 / 1). The programs' scalars K[j] are kc[kmap[j]], the
 * call's scalar tensor through the slot map in the fit meta (as gsvk.Map),
 * so one pipeline serves every slot assignment.
 *
 * The Gauss-Newton product J^T J v runs the same two kernels with other
 * tapes: the forward walks v and its tangent tape writes y = J_R v from v's
 * jet and the saved state (an input); the adjoint's hvp tape reads y (an
 * input) in place of the residuals. The Gauss-Newton diagonal runs the
 * adjoint with the jacobian tape, which stores each sample's nonzero
 * dr_m/dE_e grouped by (residual, channel); its per-tap phase adds each
 * group's (sum J w_e)^2, that residual's (dr_m/dc_i)^2.
 *
 * Everything structural is a spec constant (the tables: per dim, which
 * variant each tpb uses; each variant's degp1; the jet's operators and
 * channels). The programs themselves are spliced in as SPIR-V, so the
 * driver compiles straight-line code with no interpreter and no unrolling
 * decision (TUNING §9.2). The host (gsvk/_trace.py, gsvk/_spirv.py,
 * gsvk/_fitkernel.py) packs them; the layouts here and in gsvk/_abi.py
 * must agree. */

/* IEEE-exact floats (SPIR-V SignedZeroInfNanPreserve, capability 4466, mode
 * 4461, width 32): the compiler keeps NaN and inf through comparisons and
 * min / max, so programs behave as on the host (gsvk/_trace.py _EVAL). On a
 * device without shaderSignedZeroInfNanPreserveFloat32 the host strips both
 * instructions at load (gsvk/_pipeline.py strip_nan_preserve), and NaN
 * operands are then implementation-defined. */
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(capabilities = [4466], 4461, 32);

const int FIT_MAX_NDIM = 8;
const int FIT_MAX_OPS  = 16;
const int FIT_MAX_VAR  = 4;
const int FIT_MAX_JET  = 64;
const int FIT_MAX_K    = 16;   /* scalars a program reads */

layout(constant_id = 64) const int FIT_NOPS     = 1;
layout(constant_id = 65) const int FIT_JET      = 1;
layout(constant_id = 67) const int FIT_NIN0     = 1;   /* in0's row width (>= 1) */
layout(constant_id = 71) const int FIT_ORDER0   = 1;   /* order of shader dim 0 */
/* nvar(d) - 1 in 2 bits per dim. */
layout(constant_id = 72) const int FIT_NVAR     = 0;
/* opvar(j, d): the variant of dim d in op j, 2 bits, entry j * 8 + d. */
layout(constant_id = 73) const int FIT_OPVAR_0 = 0;
layout(constant_id = 74) const int FIT_OPVAR_1 = 0;
layout(constant_id = 75) const int FIT_OPVAR_2 = 0;
layout(constant_id = 76) const int FIT_OPVAR_3 = 0;
layout(constant_id = 77) const int FIT_OPVAR_4 = 0;
layout(constant_id = 78) const int FIT_OPVAR_5 = 0;
layout(constant_id = 79) const int FIT_OPVAR_6 = 0;
layout(constant_id = 80) const int FIT_OPVAR_7 = 0;
/* degp1 of variant v of dim d (1..15), 4 bits, entry d * 4 + v. */
layout(constant_id = 81) const int FIT_VDEG_0 = 0;
layout(constant_id = 82) const int FIT_VDEG_1 = 0;
layout(constant_id = 83) const int FIT_VDEG_2 = 0;
layout(constant_id = 84) const int FIT_VDEG_3 = 0;
/* Jet entry e: op in bits 0-3, channel in bits 4-7, 4 entries a word. */
layout(constant_id = 85)  const int FIT_JETW_0  = 0;
layout(constant_id = 86)  const int FIT_JETW_1  = 0;
layout(constant_id = 87)  const int FIT_JETW_2  = 0;
layout(constant_id = 88)  const int FIT_JETW_3  = 0;
layout(constant_id = 89)  const int FIT_JETW_4  = 0;
layout(constant_id = 90)  const int FIT_JETW_5  = 0;
layout(constant_id = 91)  const int FIT_JETW_6  = 0;
layout(constant_id = 92)  const int FIT_JETW_7  = 0;
layout(constant_id = 93)  const int FIT_JETW_8  = 0;
layout(constant_id = 94)  const int FIT_JETW_9  = 0;
layout(constant_id = 95)  const int FIT_JETW_10 = 0;
layout(constant_id = 96)  const int FIT_JETW_11 = 0;
layout(constant_id = 97)  const int FIT_JETW_12 = 0;
layout(constant_id = 98)  const int FIT_JETW_13 = 0;
layout(constant_id = 99)  const int FIT_JETW_14 = 0;
layout(constant_id = 100) const int FIT_JETW_15 = 0;
/* in1's and in2's row widths (>= 1); the scalars the program reads. */
layout(constant_id = 133) const int FIT_NIN1 = 1;
layout(constant_id = 138) const int FIT_NIN2 = 1;
layout(constant_id = 139) const int FIT_NK   = 0;
/* The adjoint's per-sample G width: FIT_JET, or the jacobian's nonzeros. */
layout(constant_id = 134) const int FIT_NG = 1;
/* Per shader dim, bit d: two taps of one sample can address the same
 * coefficient (an extent below the order, or a table row with entries equal
 * mod the extent). A tap phase that is nonlinear in the weights (the
 * diagonal's) needs them merged (fit_wm). */
layout(constant_id = 136) const int FIT_MERGE = 0;

/* Primal channels: one register chunk (MAX_REGISTER_CH, >= 1 from the host). */
const int NCH = MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1;

layout(set = 0, binding = 6, std430) readonly buffer In0Buffer   { float in0[]; };
layout(set = 0, binding = 7, std430) readonly buffer ConstBuffer { float kc[]; };
/* var_off: coefficient offset (floats, into the coefs binding) of variant v
 * of shader dim d, entry d * FIT_MAX_VAR + v. total_coef_floats: every
 * variant's coefficients, the range fit_stage_coefs stages. kmap: kc's
 * element of each scalar the program reads. */
layout(set = 0, binding = 8, std430) uniform FitMeta {
    int var_off[FIT_MAX_NDIM * FIT_MAX_VAR];
    int total_coef_floats;
    int kmap[FIT_MAX_K];
} fmeta;
layout(set = 0, binding = 9, std430) readonly buffer In1Buffer { float in1[]; };

/* The program's scalars, loaded once per invocation. */
void fit_load_k(out float K[FIT_MAX_K]) {
    [[unroll]] for (int j = 0; j < FIT_MAX_K; j++)
        K[j] = (j < FIT_NK) ? kc[fmeta.kmap[j]] : 0.0;
}

/* stage_coefs for every variant (the apply meta describes variant 0 only). */
void fit_stage_coefs(uint tid) {
    if (USE_SMEM) {
        for (uint i = tid; i < uint(fmeta.total_coef_floats); i += WG_SIZE) smem[i] = coefs[i];
        barrier();
        memoryBarrierShared();
    }
}

int fit_nvar(int d) { return ((FIT_NVAR >> (2 * d)) & 3) + 1; }

int fit_opvar(int j, int d) {
    int e = j * 8 + d;
    int w = (e < 16) ? FIT_OPVAR_0 : (e < 32) ? FIT_OPVAR_1 : (e < 48) ? FIT_OPVAR_2
          : (e < 64) ? FIT_OPVAR_3 : (e < 80) ? FIT_OPVAR_4 : (e < 96) ? FIT_OPVAR_5
          : (e < 112) ? FIT_OPVAR_6 : FIT_OPVAR_7;
    return (w >> (2 * (e & 15))) & 3;
}

int fit_vdeg(int d, int v) {
    int e = d * 4 + v;
    int w = (e < 8) ? FIT_VDEG_0 : (e < 16) ? FIT_VDEG_1 : (e < 24) ? FIT_VDEG_2 : FIT_VDEG_3;
    return (w >> (4 * (e & 7))) & 15;
}

int fit_jetw(int e) {
    int i = e >> 2;
    int w = (i < 1) ? FIT_JETW_0 : (i < 2) ? FIT_JETW_1 : (i < 3) ? FIT_JETW_2
          : (i < 4) ? FIT_JETW_3 : (i < 5) ? FIT_JETW_4 : (i < 6) ? FIT_JETW_5
          : (i < 7) ? FIT_JETW_6 : (i < 8) ? FIT_JETW_7 : (i < 9) ? FIT_JETW_8
          : (i < 10) ? FIT_JETW_9 : (i < 11) ? FIT_JETW_10 : (i < 12) ? FIT_JETW_11
          : (i < 13) ? FIT_JETW_12 : (i < 14) ? FIT_JETW_13 : (i < 15) ? FIT_JETW_14
          : FIT_JETW_15;
    return (w >> (8 * (e & 3))) & 255;
}
int fit_jop(int e) { return fit_jetw(e) & 15; }
int fit_jch(int e) { return fit_jetw(e) >> 4; }

/* Weight of variant v of dim d at slot idx; crow = the sample's coefficient
 * row in slots ((ix mod coef_period) * order). Horner unrolled: degp1 is a
 * spec constant per variant. */
float fit_w(int d, int v, int idx, float frac, int crow) {
    int g = fit_vdeg(d, v);
    return horner(fmeta.var_off[d * FIT_MAX_VAR + v] + (crow + idx) * g, g, g - 1, frac);
}

/* Primal offset of dim d at slot idx: dim_factor's addressing. */
int fit_addr(int d, int idx, int ix);

/* fit_w, except with FIT_MERGE bit d: taps that address the
 * same coefficient merge into the first of them, which carries their summed
 * weight (the others 0), so the walk meets each coefficient once with its
 * whole weight before the square. */
float fit_wm(int d, int v, int idx, float frac, int crow, int ix) {
    if (((FIT_MERGE >> d) & 1) == 0) return fit_w(d, v, idx, frac, crow);
    int at = fit_addr(d, idx, ix);
    float s = 0.0;
    for (int j = 0; j < meta.dim[d].order; j++) {
        if (fit_addr(d, j, ix) != at) continue;
        if (j < idx) return 0.0;
        s += fit_w(d, v, j, frac, crow);
    }
    return s;
}

int fit_addr(int d, int idx, int ix) {
    int stride_d = (SPEC_STRIDE != 0x7fffffff) ? SPEC_STRIDE : meta.dim[d].stride;
    int tper_d   = (SPEC_TABLE_PERIOD != 0) ? SPEC_TABLE_PERIOD : meta.dim[d].table_period;
    int pext_d   = meta.dim[d].primal_extent;
    int entry;
    if (((SPEC_IDENTITY_MASK >> d) & 1) != 0) {
        entry = idx;
    } else {
        entry = table_data[meta.dim[d].table_offset + positive_modulo(ix, tper_d) * meta.dim[d].order + idx];
    }
    int s = ix * stride_d + entry;
    int wrap = s - ((s >= pext_d) ? pext_d : 0) + ((s < 0) ? pext_d : 0);
    if (uint(wrap) >= uint(pext_d)) wrap = positive_modulo(s, pext_d);
    return wrap * meta.dim[d].pstride;
}

/* One level of the per-op stacked partial products: wp[j][d] is the product
 * of op j's factors over dims d .. NACT-1, pp[d] the sum of their primal
 * offsets (shared by every op). Each variant of dim d is evaluated once. */
void fit_stack(int d, int idx, inout float wp[FIT_NOPS][NACT][TILE_K], inout int pp[NACT][TILE_K],
               bool valid[TILE_K], int ix_int[TILE_K][NACT], float ix_frac[TILE_K][NACT],
               int crow[TILE_K][NACT]) {
    int up = min(d + 1, NACT - 1);
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        int pu = (d + 1 < NACT) ? pp[up][k] : 0;
        pp[d][k] = pu;
        [[unroll]] for (int j = 0; j < FIT_NOPS; j++) wp[j][d][k] = (d + 1 < NACT) ? wp[j][up][k] : 1.0;
        if (!valid[k]) continue;
        float fv[FIT_MAX_VAR];
        [[unroll]] for (int v = 0; v < FIT_MAX_VAR; v++) {
            fv[v] = 0.0;
            if (v < fit_nvar(d)) fv[v] = fit_wm(d, v, idx, ix_frac[k][d], crow[k][d], ix_int[k][d]);
        }
        [[unroll]] for (int j = 0; j < FIT_NOPS; j++) wp[j][d][k] = fv[fit_opvar(j, d)] * wp[j][d][k];
        pp[d][k] = fit_addr(d, idx, ix_int[k][d]) + pu;
    }
}
