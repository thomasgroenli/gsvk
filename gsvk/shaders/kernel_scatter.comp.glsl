/* gsvk scatter (gsvk.Scatter): per sample and group, the program turns the
 * sample's input rows and the scalars into G; at each tap the values
 * scattered per channel come from G and the tap's weight per op:
 *   PROG_TAP_LINEAR (the default tap, one op): sum_e G[e] w per component,
 *     as apply's adjoint: dv[c] = sum of G over the component's entries,
 *     scattered as dv * w through the same tiers (shared-memory included);
 *   otherwise the tap program, per combo and group (register tier only).
 * Taps that share a coefficient merge first where PROG_MERGE says (a tap
 * program not linear in the weights).
 *
 * apply's adjoint with programs: the same sample loop, grid, chunk queue,
 * combo odometer, dim-0 cache, group classification and scatters (the
 * grouped trees, runs, per-lane atomics). MAX_CACHED_CH / MAX_REGISTER_CH
 * count channels (groups x PROG_K). With one tpb, one component and the
 * identity program it is apply's adjoint.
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

layout(constant_id = 200) const int PROG_K   = 1;   /* components a group */
layout(constant_id = 202) const int PROG_JET = 1;   /* with PROG_TAP_LINEAR: G's (op, component) keys */
#define QUEUE_BINDING 12   /* binding 6 is in0 */
#include "kernel_apply_common.glsl"
#include "kernel_prog_common.glsl"
#include "kernel_apply_scatter_head.glsl"
layout(set = 0, binding = 2, std430) readonly buffer In2Buffer { float in2[]; };

layout(constant_id = 212) const int PROG_TAP_LINEAR = 0;
/* Register-tier groups, and groups before the shared-memory tier. */
const int RGG_TIER = MAX_REGISTER_CH / PROG_K;
const int RGG = RGG_TIER > 0 ? RGG_TIER : 1;

/* The program's per-sample tape and its per-tap phase. gsvk/_spirv.py
 * replaces both bodies at pipeline creation with straight-line code:
 * prog_scatter turns the sample's input rows (i0, i1, i2) and the scalars
 * Kv into G; prog_tap turns G, the tap's weight per op (W) and Kv into the
 * values added per component (D). These bodies only fix the interfaces. */
void prog_scatter(float Kv[PROG_MAX_K], uint i0, uint i1, uint i2, inout float G[PROG_NG]) {
    G[0] = in0[i0] + in1[i1] + in2[i2] + Kv[0];
}

void prog_tap(float G[PROG_NG], float W[PROG_NOPS], float Kv[PROG_MAX_K], inout float D[PROG_K]) {
    D[0] += G[0] * W[0] + Kv[0];
}

/* Group g of sample s: its G. */
void scatter_g(uint s, uint g, uint B, float Kv[PROG_MAX_K], out float G[PROG_NG]) {
    [[unroll]] for (int i = 0; i < PROG_NG; i++) G[i] = 0.0;
    prog_scatter(Kv, prog_in_row(0, s, g, B), prog_in_row(1, s, g, B), prog_in_row(2, s, g, B), G);
}

#include "kernel_apply_scatter.glsl"

void main() {
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
#ifdef SG_GROUP
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    prog_stage_coefs(tid);
    float Kv[PROG_MAX_K];
    prog_load_k(Kv);
    const uint B = uint(meta.n_channels / PROG_K);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

#include "kernel_prog_samples.glsl"

    /* DIM0_CACHE: dim-0 factors per variant (merged where PROG_MERGE), i0 = j. */
    float w0c[TILE_K][PROG_MAX_VAR][DIM0_CACHE_MAX];
    int   p0c[TILE_K][DIM0_CACHE_MAX];
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
            p0c[k][j] = 0;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) w0c[k][v][j] = 0.0;
            if (!valid[k]) continue;
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++)
                if (v < prog_nvar(0))
                    w0c[k][v][j] = prog_wm(0, v, j, ix_frac[k][0], crow[k][0], ix_int[k][0]);
            p0c[k][j] = prog_addr(0, j, ix_int[k][0]);
        }
    }

#include "kernel_apply_classify.glsl"

    /* Group chunks of MAX_CACHED_CH / PROG_K groups, round-robin over
     * gl_WorkGroupID.y; the tail chunk to the y it would come next to. */
    const int CG = MAX_CACHED_CH / PROG_K;
    int n_full_chunks = int(B) / CG;
    int tail_start    = n_full_chunks * CG;
    int tail          = int(B) - tail_start;

    [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                 chunk += int(gl_NumWorkGroups.y)) {
        int g_base = chunk * CG;
        int ng = CG;
#define CHUNK_TAIL 0
#include "kernel_scatter_chunk.glsl"
#undef CHUNK_TAIL
    }
    if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
        int g_base = tail_start;
        int ng = tail;
#define CHUNK_TAIL 1
#include "kernel_scatter_chunk.glsl"
#undef CHUNK_TAIL
    }
  } /* end grid-stride for */
}
