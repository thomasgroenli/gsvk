/* gsvk gather (gsvk.Gather): per sample and group, the jet
 * E[e] = (A_op(e) c_comp(e))(x) of PROG_NOPS tpbs, then the program, which
 * reads the jet, the sample's input rows and the scalars and writes the
 * group's output rows (out0, out1). A masked sample's rows are written as
 * zeros (PROG_MASK_ZERO) or left as they are. The input columns the program
 * reads (PROG_NPRE of them, P) load in batches ahead of the programs that
 * read them, so a lane's loads overlap instead of each waiting on the last.
 *
 * The walk: sample loop, grid, chunk queue, combo odometer, dim-0 cache,
 * combo split, staged store and channel tiers, with groups for channels.
 * MAX_CACHED_CH / MAX_REGISTER_CH count groups; a group's jet is PROG_JET
 * accumulators. With one tpb, one component and the identity program it is
 * interpolation (what gsvk.apply's forward was).
 * Declarations shared with the scatter are in prog_common.glsl.
 * No subgroup or atomic capability: one build for every device. */
#version 460
#extension GL_GOOGLE_include_directive : require

layout(constant_id = 200) const int PROG_K   = 1;   /* components a group */
layout(constant_id = 202) const int PROG_JET = 1;   /* jet entries a group */
#define ACC_SM_WIDTH PROG_JET
#define QUEUE_BINDING 12   /* binding 6 is in0 */
#include "walk_common.glsl"
#include "prog_common.glsl"

/* COALESCE_DUAL: stage each chunk's jets in a padded shared tile and run
 * the programs over it cooperatively, consecutive invocations taking
 * consecutive (row, group) pairs, so a warp stores whole rows.
 * COMBO_SPLIT0 / COMBO_SPLIT1: CS = COMBO_SPLIT0 * COMBO_SPLIT1 consecutive
 * invocations share one sample, splitting dims 0 and 1 of the combo walk;
 * the partial jets meet in the staging tile, summed before the program
 * runs. Both register-only tiers, as apply's forward. */
layout(constant_id = 13) const int COALESCE_DUAL = 0;
layout(constant_id = 14) const int COMBO_SPLIT0 = 1;
layout(constant_id = 15) const int COMBO_SPLIT1 = 1;
/* The input columns the program reads (prog_inputs fills P). */
layout(constant_id = 281) const int PROG_NPRE = 0;
const int PRE_N = PROG_NPRE > 0 ? PROG_NPRE : 1;

const bool COAL_ST = COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1
                  && MAX_SMEM_CH == 0;
/* A staging row: every group's jet, then a flag (1 valid, 2 masked). */
const int STAGE_FLAG = MAX_CACHED_CH * PROG_JET;
const int STAGE_ROW  = STAGE_FLAG + 1;
const int STAGE_SIZE = (COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1
                        && MAX_SMEM_CH == 0)
                     ? TILE_K * int(WG_SIZE) * STAGE_ROW : 1;
const uint SPLIT_CS = uint(COMBO_SPLIT0 * COMBO_SPLIT1);
const uint LANES_WG = WG_SIZE / uint(COMBO_SPLIT0 * COMBO_SPLIT1);
shared float stage[STAGE_SIZE];
#define STAGE(K, C) stage[(uint(K) * WG_SIZE + gl_LocalInvocationID.x) * uint(STAGE_ROW) + uint(C)]

/* The shared-memory tier: group SI's jet entry E of sample slot K. */
#define ACC_SMJ(K, SI, E) acc_smem[(((K) * MAX_SMEM_CH + (SI)) * PROG_JET + (E)) * int(WG_SIZE) + int(tid)]
const int RGN = MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1;
const int OUT0_N = PROG_NOUT0 > 0 ? PROG_NOUT0 : 1;
const int OUT1_N = PROG_NOUT1 > 0 ? PROG_NOUT1 : 1;

layout(set = 0, binding = 1,  std430) readonly buffer PrimalBuffer { float primal[]; };
layout(set = 0, binding = 2,  std430) writeonly buffer Out0Buffer { float out0[]; };
layout(set = 0, binding = 10, std430) writeonly buffer Out1Buffer { float out1[]; };
layout(set = 0, binding = 11, std430) readonly buffer In2Buffer { float in2[]; };

float read_primal(uint idx) { return primal[idx]; }

/* Whether the jet reads component c. */
bool comp_used(int c) {
    bool u = false;
    [[unroll]] for (int e = 0; e < PROG_JET; e++) u = u || prog_jch(e) == c;
    return u;
}

/* The program and its input loads. gsvk/_spirv.py replaces both bodies at
 * pipeline creation with straight-line code: prog_inputs loads the columns
 * the program reads from the group's rows i0 / i1 / i2 of the inputs into
 * P; prog_gather turns E (the group's jet), P and Kv (the scalars) into
 * the output values O0 / O1. These bodies only fix the interfaces (and
 * keep every binding). */
void prog_inputs(uint i0, uint i1, uint i2, inout float P[PRE_N]) {
    P[0] = in0[i0] + in1[i1] + in2[i2];
}

void prog_gather(float E[PROG_JET], float P[PRE_N], float Kv[PROG_MAX_K],
                 inout float O0[OUT0_N], inout float O1[OUT1_N]) {
    O0[0] = E[0] + P[0] + Kv[0];
    O1[0] = E[0];
}

/* The input columns the program reads, from the group's input rows. */
void gather_load_rows(uvec3 rows, out float P[PRE_N]) {
    [[unroll]] for (int i = 0; i < PRE_N; i++) P[i] = 0.0;
    if (PROG_NPRE > 0) prog_inputs(rows.x, rows.y, rows.z, P);
}

/* Sample s, group g: the input columns the program reads. */
void gather_load(uint s, uint g, uint B, out float P[PRE_N]) {
    gather_load_rows(prog_in_rows(s, g, B), P);
}

/* The output values of a group whose rows start at out0[b.x], out1[b.y]. */
void gather_store_at(uvec2 b, float O0[OUT0_N], float O1[OUT1_N]) {
    [[unroll]] for (int i = 0; i < PROG_NOUT0; i++) out0[b.x + uint(i)] = O0[i];
    if (PROG_NOUT1 > 0) {
        [[unroll]] for (int i = 0; i < PROG_NOUT1; i++) out1[b.y + uint(i)] = O1[i];
    }
}

/* Where group g of sample s writes (gather_store_at); a chunk's later group
 * gl is gl * uvec2(PROG_NOUT0, PROG_NOUT1) further. */
uvec2 gather_out_at(uint s, uint g, uint B) {
    return (s * B + g) * uvec2(PROG_NOUT0, PROG_NOUT1);
}

void gather_store(uint s, uint g, uint B, float O0[OUT0_N], float O1[OUT1_N]) {
    gather_store_at(gather_out_at(s, g, B), O0, O1);
}

void gather_zero(uint s, uint g, uint B) {
    uint b0 = (s * B + g) * uint(PROG_NOUT0);
    [[unroll]] for (int i = 0; i < PROG_NOUT0; i++) out0[b0 + uint(i)] = 0.0;
    if (PROG_NOUT1 > 0) {
        uint b1 = (s * B + g) * uint(PROG_NOUT1);
        [[unroll]] for (int i = 0; i < PROG_NOUT1; i++) out1[b1 + uint(i)] = 0.0;
    }
}

/* Sample s, group g: the program on the jet E and inputs P, its rows stored. */
void gather_run_at(float E[PROG_JET], float P[PRE_N], float Kv[PROG_MAX_K], uvec2 out_at) {
    float O0[OUT0_N], O1[OUT1_N];
    [[unroll]] for (int i = 0; i < OUT0_N; i++) O0[i] = 0.0;
    [[unroll]] for (int i = 0; i < OUT1_N; i++) O1[i] = 0.0;
    prog_gather(E, P, Kv, O0, O1);
    gather_store_at(out_at, O0, O1);
}

void gather_run(float E[PROG_JET], float P[PRE_N], float Kv[PROG_MAX_K], uint s, uint g,
                uint B) {
    gather_run_at(E, P, Kv, gather_out_at(s, g, B));
}

/* The staged path's entries: (row, group) pairs of the chunk, consecutive
 * invocations on consecutive pairs, COOP_PER a invocation, taken in
 * batches of COOP_BATCH whose inputs load before their programs run (at
 * most 32 values held). Loading them per lane before the walk measured
 * faster in 1D (RTX 3090, 32 ch: 0.90x apply's accumulate against 1.12x)
 * and slower in 2D (the tile's growth cuts occupancy: 1.12x against
 * 0.91x); before the barrier, 1.17x and 1.00x. */
const uint COOP_TOTAL = uint(TILE_K) * LANES_WG * uint(MAX_CACHED_CH);
const uint COOP_PER   = (COOP_TOTAL + WG_SIZE - 1u) / WG_SIZE;
const int  COOP_FIT   = 32 / PRE_N > 0 ? 32 / PRE_N : 1;
const int  COOP_BATCH = int(COOP_PER) < COOP_FIT ? int(COOP_PER) : COOP_FIT;

/* Entry e of the tile: its sample row, group and slot-0 tile row, and its
 * flag (0 none, 1 valid, 2 masked). */
float coop_entry(uint e, int ng, out uint row, out uint g, out uint r0) {
    row = e / uint(MAX_CACHED_CH);
    g = e - row * uint(MAX_CACHED_CH);
    uint k = row / LANES_WG;
    r0 = k * WG_SIZE + (row - k * LANES_WG) * SPLIT_CS;
    if (e >= COOP_TOTAL || int(g) >= ng) return 0.0;
    return stage[r0 * uint(STAGE_ROW) + uint(STAGE_FLAG)];
}

/* The staged path (COAL_ST): every invocation has written its slots' jets
 * and flags to the tile; consecutive invocations take consecutive (row,
 * group) pairs, sum the row's COMBO_SPLIT partial jets and run the program,
 * a batch's input loads first (an output that is also an input: every row
 * is read before any of the batch is written). Workgroup-uniform control
 * flow (barriers). */
void gather_coop(uint chunk_base, int g_base, int ng, uint B, float Kv[PROG_MAX_K]) {
    barrier();
    const uint tid = gl_LocalInvocationID.x;
    for (uint b0 = 0u; b0 < COOP_PER; b0 += uint(COOP_BATCH)) {
        float Pb[COOP_BATCH][PRE_N];
        [[unroll]] for (int q = 0; q < COOP_BATCH; q++) {
            uint row, g, r0;
            float flag = coop_entry(tid + (b0 + uint(q)) * WG_SIZE, ng, row, g, r0);
            [[unroll]] for (int i = 0; i < PRE_N; i++) Pb[q][i] = 0.0;
            if (flag == 1.0 && b0 + uint(q) < COOP_PER)
                gather_load(chunk_base + row, uint(g_base) + g, B, Pb[q]);
        }
        [[unroll]] for (int q = 0; q < COOP_BATCH; q++) {
            uint row, g, r0;
            float flag = coop_entry(tid + (b0 + uint(q)) * WG_SIZE, ng, row, g, r0);
            if (flag == 0.0 || b0 + uint(q) >= COOP_PER) continue;
            uint s = chunk_base + row;
            if (flag == 2.0) {
                if (PROG_MASK_ZERO != 0) gather_zero(s, uint(g_base) + g, B);
                continue;
            }
            float E[PROG_JET];
            [[unroll]] for (int j = 0; j < PROG_JET; j++) {
                uint c = g * uint(PROG_JET) + uint(j);
                float v = stage[r0 * uint(STAGE_ROW) + c];
                for (uint sl = 1u; sl < SPLIT_CS; sl++) v += stage[(r0 + sl) * uint(STAGE_ROW) + c];
                E[j] = v;
            }
            gather_run(E, Pb[q], Kv, s, uint(g_base) + g, B);
        }
    }
    barrier();
}

void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    const int  split_slot  = int(tid % SPLIT_CS);
    const int  st0         = split_slot % COMBO_SPLIT0;
    const int  st1         = split_slot / COMBO_SPLIT0;
    prog_stage_coefs(tid);
    float Kv[PROG_MAX_K];
    prog_load_k(Kv);
    const uint B = uint(meta.n_channels / PROG_K);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

#define SAMPLE_OF(k) (chunk_base + uint(k) * LANES_WG + tid / SPLIT_CS)
#include "prog_samples.glsl"

    /* DIM0_CACHE: this lane's dim-0 factors per variant, i0 = st0 + j *
     * COMBO_SPLIT0, and offsets, once per sample. */
    float w0c[TILE_K][PROG_MAX_VAR][DIM0_CACHE_MAX];
    int   p0c[TILE_K][DIM0_CACHE_MAX];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
            p0c[k][j] = 0;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) w0c[k][v][j] = 0.0;
            if (!valid[k]) continue;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++)
                if (v < prog_nvar(0))
                    w0c[k][v][j] = prog_w(0, v, st0 + j * COMBO_SPLIT0, ix_frac[k][0], crow[k][0]);
            p0c[k][j] = prog_addr(0, st0 + j * COMBO_SPLIT0, ix_int[k][0]);
        }
    }

    /* Group chunks go round-robin over gl_WorkGroupID.y; the tail chunk
     * belongs to the y it would come next to. */
    int n_full_chunks = int(B) / MAX_CACHED_CH;
    int tail_start    = n_full_chunks * MAX_CACHED_CH;
    int tail          = int(B) - tail_start;

    [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                 chunk += int(gl_NumWorkGroups.y)) {
        int g_base = chunk * MAX_CACHED_CH;
        int ng = MAX_CACHED_CH;
#define CHUNK_TAIL 0
#include "gather_chunk.glsl"
#undef CHUNK_TAIL
    }
    if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
        int g_base = tail_start;
        int ng = tail;
#define CHUNK_TAIL 1
#include "gather_chunk.glsl"
#undef CHUNK_TAIL
    }
  } /* end grid-stride for */
}
