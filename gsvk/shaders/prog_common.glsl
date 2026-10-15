/* gsvk programmable kernels (gsvk.Gather, gsvk.Scatter): declarations and
 * helpers shared by gather.comp.glsl and scatter.comp.glsl,
 * included right after walk_common.glsl.
 *
 * A call evaluates PROG_NOPS tpbs ("ops") over one primal. The tpbs share
 * their addressing in every dim (order, stride, table, coef_period); per dim
 * they differ only in their polynomial pieces, the dim's variants (at most
 * PROG_MAX_VAR per dim, each with its own degp1). Each combo is walked once
 * for all ops, with a stacked partial product per op; each variant of a
 * dim is evaluated once per change of its index. Dims of order 1 (the host
 * sorts them last) fold into a per-op tail factor as a sample loads.
 *
 * Channels are PROG_K components (the program's) by B groups (meta
 * n_channels / PROG_K, run time). The program runs per group; groups go in
 * chunks (walk_common.glsl's MAX_CACHED_CH / MAX_REGISTER_CH, whose unit
 * each module states). The jet is the (op,
 * component) pairs the gather's program reads: E[e] = (A_op(e) c_comp(e))(x)
 * for e < PROG_JET, one jet per group.
 *
 * Per-sample tensors: up to three inputs (in0, in1, in2: rows of
 * PROG_NIN0 / 1 / 2 floats a group, or a sample when shared by the groups:
 * PROG_GROUPED bit n clear) and the gather's two outputs (rows of
 * PROG_NOUT0 / 1 floats a group). The programs' scalars K[j] are
 * kc[kmap[j]], the call's scalar tensor through the slot map in the
 * program meta (as gsvk.Map), so one pipeline serves every slot
 * assignment.
 *
 * Everything structural is a spec constant: the tables (per dim, which
 * variant each op uses; each variant's degp1; the jet's ops and components)
 * fold at compile time. The programs are spliced in as SPIR-V
 * (gsvk/_spirv.py); the layouts here and in gsvk/_abi.py must agree. */

/* IEEE-exact floats (SPIR-V SignedZeroInfNanPreserve, capability 4466, mode
 * 4461, width 32): the compiler keeps NaN and inf through comparisons and
 * min / max, so programs behave as on the host (gsvk/_trace.py evaluate). On
 * a device without shaderSignedZeroInfNanPreserveFloat32 the host strips
 * both instructions at load (gsvk/_pipeline.py strip_nan_preserve). */
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(capabilities = [4466], 4461, 32);

const int PROG_MAX_VAR = 4;    /* distinct pieces a dim */
const int PROG_MAX_K   = 16;   /* scalars a program reads */

/* PROG_K and PROG_JET are declared by the module before the includes (the
 * gather sizes walk_common.glsl's shared tier by its jet). */
layout(constant_id = 201) const int PROG_NOPS  = 1;
layout(constant_id = 203) const int PROG_NG    = 1;   /* scatter: G values a sample and group */
layout(constant_id = 204) const int PROG_NK    = 0;   /* scalars the programs read */
layout(constant_id = 205) const int PROG_NOUT0 = 1;   /* gather: out0's columns a group */
layout(constant_id = 206) const int PROG_NOUT1 = 0;   /* gather: out1's columns a group (0: none) */
layout(constant_id = 207) const int PROG_NIN0  = 1;   /* in0's columns a group (or sample) */
layout(constant_id = 208) const int PROG_NIN1  = 1;
layout(constant_id = 209) const int PROG_NIN2  = 1;
layout(constant_id = 210) const int PROG_GROUPED = 0; /* bit n: input n is per group */
/* Per shader dim, bit d: two taps of one sample can address the same
 * coefficient (an extent below the order, or a table row with entries equal
 * mod the extent). A tap program that is not linear in the weights needs
 * them merged (prog_wm). */
layout(constant_id = 211) const int PROG_MERGE = 0;
layout(constant_id = 213) const int PROG_MASK_ZERO = 1; /* gather: a masked sample's rows are zeros */
/* nvar(d) - 1 in 2 bits per dim, 16 dims a word. */
layout(constant_id = 215) const int PROG_NVAR_0 = 0;
layout(constant_id = 216) const int PROG_NVAR_1 = 0;
/* opvar(j, d): the variant of dim d in op j, 2 bits, entry j * 32 + d, 16 a word. */
layout(constant_id = 217) const int PROG_OPVAR_0  = 0;
layout(constant_id = 218) const int PROG_OPVAR_1  = 0;
layout(constant_id = 219) const int PROG_OPVAR_2  = 0;
layout(constant_id = 220) const int PROG_OPVAR_3  = 0;
layout(constant_id = 221) const int PROG_OPVAR_4  = 0;
layout(constant_id = 222) const int PROG_OPVAR_5  = 0;
layout(constant_id = 223) const int PROG_OPVAR_6  = 0;
layout(constant_id = 224) const int PROG_OPVAR_7  = 0;
layout(constant_id = 225) const int PROG_OPVAR_8  = 0;
layout(constant_id = 226) const int PROG_OPVAR_9  = 0;
layout(constant_id = 227) const int PROG_OPVAR_10 = 0;
layout(constant_id = 228) const int PROG_OPVAR_11 = 0;
layout(constant_id = 229) const int PROG_OPVAR_12 = 0;
layout(constant_id = 230) const int PROG_OPVAR_13 = 0;
layout(constant_id = 231) const int PROG_OPVAR_14 = 0;
layout(constant_id = 232) const int PROG_OPVAR_15 = 0;
layout(constant_id = 233) const int PROG_OPVAR_16 = 0;
layout(constant_id = 234) const int PROG_OPVAR_17 = 0;
layout(constant_id = 235) const int PROG_OPVAR_18 = 0;
layout(constant_id = 236) const int PROG_OPVAR_19 = 0;
layout(constant_id = 237) const int PROG_OPVAR_20 = 0;
layout(constant_id = 238) const int PROG_OPVAR_21 = 0;
layout(constant_id = 239) const int PROG_OPVAR_22 = 0;
layout(constant_id = 240) const int PROG_OPVAR_23 = 0;
layout(constant_id = 241) const int PROG_OPVAR_24 = 0;
layout(constant_id = 242) const int PROG_OPVAR_25 = 0;
layout(constant_id = 243) const int PROG_OPVAR_26 = 0;
layout(constant_id = 244) const int PROG_OPVAR_27 = 0;
layout(constant_id = 245) const int PROG_OPVAR_28 = 0;
layout(constant_id = 246) const int PROG_OPVAR_29 = 0;
layout(constant_id = 247) const int PROG_OPVAR_30 = 0;
layout(constant_id = 248) const int PROG_OPVAR_31 = 0;
/* degp1 of variant v of dim d (1..15), 4 bits, entry d * 4 + v, 8 a word. */
layout(constant_id = 249) const int PROG_VDEG_0  = 0;
layout(constant_id = 250) const int PROG_VDEG_1  = 0;
layout(constant_id = 251) const int PROG_VDEG_2  = 0;
layout(constant_id = 252) const int PROG_VDEG_3  = 0;
layout(constant_id = 253) const int PROG_VDEG_4  = 0;
layout(constant_id = 254) const int PROG_VDEG_5  = 0;
layout(constant_id = 255) const int PROG_VDEG_6  = 0;
layout(constant_id = 256) const int PROG_VDEG_7  = 0;
layout(constant_id = 257) const int PROG_VDEG_8  = 0;
layout(constant_id = 258) const int PROG_VDEG_9  = 0;
layout(constant_id = 259) const int PROG_VDEG_10 = 0;
layout(constant_id = 260) const int PROG_VDEG_11 = 0;
layout(constant_id = 261) const int PROG_VDEG_12 = 0;
layout(constant_id = 262) const int PROG_VDEG_13 = 0;
layout(constant_id = 263) const int PROG_VDEG_14 = 0;
layout(constant_id = 264) const int PROG_VDEG_15 = 0;
/* Jet entry e (the gather's jet; the scatter's G keys with the default
 * tap): op in bits 0-3, component in bits 4-7, 4 entries a word. */
layout(constant_id = 265) const int PROG_JETW_0  = 0;
layout(constant_id = 266) const int PROG_JETW_1  = 0;
layout(constant_id = 267) const int PROG_JETW_2  = 0;
layout(constant_id = 268) const int PROG_JETW_3  = 0;
layout(constant_id = 269) const int PROG_JETW_4  = 0;
layout(constant_id = 270) const int PROG_JETW_5  = 0;
layout(constant_id = 271) const int PROG_JETW_6  = 0;
layout(constant_id = 272) const int PROG_JETW_7  = 0;
layout(constant_id = 273) const int PROG_JETW_8  = 0;
layout(constant_id = 274) const int PROG_JETW_9  = 0;
layout(constant_id = 275) const int PROG_JETW_10 = 0;
layout(constant_id = 276) const int PROG_JETW_11 = 0;
layout(constant_id = 277) const int PROG_JETW_12 = 0;
layout(constant_id = 278) const int PROG_JETW_13 = 0;
layout(constant_id = 279) const int PROG_JETW_14 = 0;
layout(constant_id = 280) const int PROG_JETW_15 = 0;

layout(set = 0, binding = 6, std430) readonly buffer In0Buffer   { float in0[]; };
layout(set = 0, binding = 7, std430) readonly buffer ConstBuffer { float kc[]; };
/* var_off: coefficient offset (floats, into the coefs binding) of variant v
 * of shader dim d, entry d * PROG_MAX_VAR + v; var_degp1 its degp1, read
 * where the spec table cannot hold it (> 15). total_coef_floats: every
 * variant's coefficients, the range prog_stage_coefs stages. kmap: kc's
 * element of each scalar the programs read. */
layout(set = 0, binding = 8, std430) uniform ProgMeta {
    int var_off[MAX_NDIM * PROG_MAX_VAR];
    int var_degp1[MAX_NDIM * PROG_MAX_VAR];
    int total_coef_floats;
    int kmap[PROG_MAX_K];
} pmeta;
layout(set = 0, binding = 9, std430) readonly buffer In1Buffer { float in1[]; };

/* The programs' scalars, loaded once per invocation. */
void prog_load_k(out float Kv[PROG_MAX_K]) {
    [[unroll]] for (int j = 0; j < PROG_MAX_K; j++)
        Kv[j] = (j < PROG_NK) ? kc[pmeta.kmap[j]] : 0.0;
}

/* Whether every dim has one variant: the walk meta then describes every
 * piece (coef_offset, degp1), and the program meta's var_off and total are
 * not read. */
const bool PROG_ONE_VAR = (PROG_NVAR_0 | PROG_NVAR_1) == 0;

/* stage_coefs for every variant (the walk meta describes variant 0 only). */
void prog_stage_coefs(uint tid) {
    if (PROG_ONE_VAR) {
        stage_coefs(tid);
    } else if (USE_SMEM) {
        for (uint i = tid; i < uint(pmeta.total_coef_floats); i += WG_SIZE) smem[i] = coefs[i];
        barrier();
        memoryBarrierShared();
    }
}

int prog_nvar(int d) {
    int w = (d < 16) ? PROG_NVAR_0 : PROG_NVAR_1;
    return ((w >> (2 * (d & 15))) & 3) + 1;
}

int prog_opvar(int j, int d) {
    int e = j * 32 + d, i = e >> 4;
    int w = (i < 1) ? PROG_OPVAR_0 : (i < 2) ? PROG_OPVAR_1 : (i < 3) ? PROG_OPVAR_2
          : (i < 4) ? PROG_OPVAR_3 : (i < 5) ? PROG_OPVAR_4 : (i < 6) ? PROG_OPVAR_5
          : (i < 7) ? PROG_OPVAR_6 : (i < 8) ? PROG_OPVAR_7 : (i < 9) ? PROG_OPVAR_8
          : (i < 10) ? PROG_OPVAR_9 : (i < 11) ? PROG_OPVAR_10 : (i < 12) ? PROG_OPVAR_11
          : (i < 13) ? PROG_OPVAR_12 : (i < 14) ? PROG_OPVAR_13 : (i < 15) ? PROG_OPVAR_14
          : (i < 16) ? PROG_OPVAR_15 : (i < 17) ? PROG_OPVAR_16 : (i < 18) ? PROG_OPVAR_17
          : (i < 19) ? PROG_OPVAR_18 : (i < 20) ? PROG_OPVAR_19 : (i < 21) ? PROG_OPVAR_20
          : (i < 22) ? PROG_OPVAR_21 : (i < 23) ? PROG_OPVAR_22 : (i < 24) ? PROG_OPVAR_23
          : (i < 25) ? PROG_OPVAR_24 : (i < 26) ? PROG_OPVAR_25 : (i < 27) ? PROG_OPVAR_26
          : (i < 28) ? PROG_OPVAR_27 : (i < 29) ? PROG_OPVAR_28 : (i < 30) ? PROG_OPVAR_29
          : (i < 31) ? PROG_OPVAR_30 : PROG_OPVAR_31;
    return (w >> (2 * (e & 15))) & 3;
}

int prog_vdeg(int d, int v) {
    int e = d * 4 + v, i = e >> 3;
    int w = (i < 1) ? PROG_VDEG_0 : (i < 2) ? PROG_VDEG_1 : (i < 3) ? PROG_VDEG_2
          : (i < 4) ? PROG_VDEG_3 : (i < 5) ? PROG_VDEG_4 : (i < 6) ? PROG_VDEG_5
          : (i < 7) ? PROG_VDEG_6 : (i < 8) ? PROG_VDEG_7 : (i < 9) ? PROG_VDEG_8
          : (i < 10) ? PROG_VDEG_9 : (i < 11) ? PROG_VDEG_10 : (i < 12) ? PROG_VDEG_11
          : (i < 13) ? PROG_VDEG_12 : (i < 14) ? PROG_VDEG_13 : (i < 15) ? PROG_VDEG_14
          : PROG_VDEG_15;
    return (w >> (4 * (e & 7))) & 15;
}

/* degp1 of variant v of dim d: the spec table's, or past 15 (where the
 * table holds 0) the meta's, variant 0's in the walk meta. */
int prog_degp1(int d, int v) {
    int g = prog_vdeg(d, v);
    if (g != 0) return g;
    return (v == 0) ? meta.dim[d].degp1 : pmeta.var_degp1[d * PROG_MAX_VAR + v];
}

int prog_jetw(int e) {
    int i = e >> 2;
    int w = (i < 1) ? PROG_JETW_0 : (i < 2) ? PROG_JETW_1 : (i < 3) ? PROG_JETW_2
          : (i < 4) ? PROG_JETW_3 : (i < 5) ? PROG_JETW_4 : (i < 6) ? PROG_JETW_5
          : (i < 7) ? PROG_JETW_6 : (i < 8) ? PROG_JETW_7 : (i < 9) ? PROG_JETW_8
          : (i < 10) ? PROG_JETW_9 : (i < 11) ? PROG_JETW_10 : (i < 12) ? PROG_JETW_11
          : (i < 13) ? PROG_JETW_12 : (i < 14) ? PROG_JETW_13 : (i < 15) ? PROG_JETW_14
          : PROG_JETW_15;
    return (w >> (8 * (e & 3))) & 255;
}
int prog_jop(int e) { return prog_jetw(e) & 15; }
int prog_jch(int e) { return prog_jetw(e) >> 4; }

/* Whether entry e is the first of its component in the table (the
 * scatter's linear tap assigns it, adding the rest: 0 + x does not fold
 * under the IEEE-exact mode). Folds to a constant once e is. */
bool prog_first_of_component(int e) {
    bool first = true;
    [[unroll]] for (int i = 0; i < PROG_NG; i++)
        if (i < e && prog_jch(i) == prog_jch(e)) first = false;
    return first;
}

/* Weight of variant v of dim d at slot idx; cr = the sample's coefficient
 * row: x in slots ((ix mod coef_period) * order), y variant 0's offset of
 * it, so the common variant costs one add. Horner unrolled where degp1 is
 * in the spec table (<= 15), a loop past it. */
float prog_w(int d, int v, int idx, float frac, ivec2 cr) {
    int g = prog_degp1(d, v);
    int p = (v == 0) ? cr.y + idx * g : pmeta.var_off[d * PROG_MAX_VAR + v] + (cr.x + idx) * g;
    return horner(p, prog_vdeg(d, v), g - 1, frac);
}

/* The coefficient row of a sample in dim d at interval ix (prog_w's cr). */
ivec2 prog_row(int d, int ix) {
    int r = positive_modulo(ix, meta.dim[d].coef_period) * meta.dim[d].order;
    return ivec2(r, meta.dim[d].coef_offset + r * prog_degp1(d, 0));
}

/* Primal offset (in channel rows times pstride) of dim d at slot idx: table
 * row = ix mod table_period, cell = ix * stride + table entry, wrapped mod
 * primal_extent. The wrap resolves without a division unless the cell is
 * more than one period out of range. */
int prog_addr(int d, int idx, int ix) {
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

/* prog_w, except with PROG_MERGE bit d: taps that address the same
 * coefficient merge into the first of them, which carries their summed
 * weight (the others 0), so the walk meets each coefficient once with its
 * whole weight before a nonlinear tap. */
float prog_wm(int d, int v, int idx, float frac, ivec2 crow, int ix) {
    if (((PROG_MERGE >> d) & 1) == 0) return prog_w(d, v, idx, frac, crow);
    int at = prog_addr(d, idx, ix);
    float s = 0.0;
    for (int j = 0; j < meta.dim[d].order; j++) {
        if (prog_addr(d, j, ix) != at) continue;
        if (j < idx) return 0.0;
        s += prog_w(d, v, j, frac, crow);
    }
    return s;
}

/* One level of the per-op stacked partial products: wp[j][d] is the product
 * of op j's factors over dims d .. NDIM-1, pp[d] the sum of their primal
 * offsets (shared by every op). Re-evaluates active dim d (< NACT) at idx
 * on top of dim d + 1's partial products; the top active dim's parent is the
 * order-1 dims' per-op tail (w_tail, p_tail), folded by the sample loader.
 * Each variant of dim d is evaluated once. Inlined; `d` is a compile-time
 * constant at every call site. */
void prog_stack(int d, int idx, inout float wp[PROG_NOPS][NACT][TILE_K],
                inout int pp[NACT][TILE_K], bool valid[TILE_K], int ix_int[TILE_K][NACT],
                float ix_frac[TILE_K][NACT], ivec2 crow[TILE_K][NACT],
                float w_tail[PROG_NOPS][TILE_K], int p_tail[TILE_K]) {
    int up = min(d + 1, NACT - 1);
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        int pu = (d + 1 < NACT) ? pp[up][k] : p_tail[k];
        pp[d][k] = pu;
        [[unroll]] for (int j = 0; j < PROG_NOPS; j++)
            wp[j][d][k] = (d + 1 < NACT) ? wp[j][up][k] : w_tail[j][k];
        if (!valid[k]) continue;
        float fv[PROG_MAX_VAR];
        [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) {
            fv[v] = 0.0;
            if (v < prog_nvar(d)) fv[v] = prog_wm(d, v, idx, ix_frac[k][d], crow[k][d], ix_int[k][d]);
        }
        [[unroll]] for (int j = 0; j < PROG_NOPS; j++) wp[j][d][k] = fv[prog_opvar(j, d)] * wp[j][d][k];
        pp[d][k] = prog_addr(d, idx, ix_int[k][d]) + pu;
    }
}

/* Input n's row offset for sample s and group g: per group (PROG_GROUPED
 * bit n) or shared by the groups. */
uint prog_in_row(int n, uint s, uint g, uint B) {
    int w = (n == 0) ? PROG_NIN0 : (n == 1) ? PROG_NIN1 : PROG_NIN2;
    return (((PROG_GROUPED >> n) & 1) != 0) ? (s * B + g) * uint(w) : s * uint(w);
}

/* The inputs' rows of a chunk's groups: prog_in_rows(s, g_base, B) is
 * group g_base's, and group g_base + gl's is gl * prog_in_step() further,
 * a constant once gl is (one base a sample and chunk, then immediate
 * offsets in the loads). */
uvec3 prog_in_rows(uint s, uint g_base, uint B) {
    return uvec3(prog_in_row(0, s, g_base, B), prog_in_row(1, s, g_base, B),
                 prog_in_row(2, s, g_base, B));
}

uvec3 prog_in_step() {
    return uvec3(((PROG_GROUPED >> 0) & 1) != 0 ? uint(PROG_NIN0) : 0u,
                 ((PROG_GROUPED >> 1) & 1) != 0 ? uint(PROG_NIN1) : 0u,
                 ((PROG_GROUPED >> 2) & 1) != 0 ? uint(PROG_NIN2) : 0u);
}
