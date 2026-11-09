/* gsvk scatter (gsvk.Scatter): per sample and group, the program turns the
 * sample's input rows and the scalars into G; at each tap the values
 * scattered per channel come from G and the tap's weight per op:
 *   PROG_TAP_LINEAR (the default tap, one op): sum_e G[e] w per component:
 *     dv[c] = sum of G over the component's entries, scattered as dv * w
 *     through both channel tiers (shared memory included);
 *   otherwise the tap program, per combo and group (register tier only).
 * Taps that share a coefficient merge first where PROG_MERGE says (a tap
 * program not linear in the weights).
 *
 * The walk: sample loop, grid, chunk queue, combo odometer, dim-0 cache,
 * group classification and scatters (the grouped trees, runs, per-lane
 * atomics; scatter_head.glsl, scatter_ops.glsl, scatter_classify.glsl).
 * MAX_CACHED_CH / MAX_REGISTER_CH count channels (groups x PROG_K). With one
 * tpb, one component and the identity program it is gsvk.spread, the
 * transpose A(x)ᵀ.
 *
 * Builds: the grouped scatter (_grp: subgroup basic, vote, arithmetic, ballot
 * and shuffle) and -DNO_SUBGROUP (_nosg: no subgroup operations, per-lane
 * atomics, no CLUSTER_ADD); each again with -DUSE_ATOMIC_FLOAT (_af). */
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
#extension GL_KHR_shader_subgroup_shuffle : require
#endif

layout(constant_id = 200) const int PROG_K   = 1;   /* components a group */
layout(constant_id = 202) const int PROG_JET = 1;   /* with PROG_TAP_LINEAR: G's (op, component) keys */
#include "walk_common.glsl"
#include "prog_common.glsl"
#include "scatter_head.glsl"
layout(set = 0, binding = 4, std430) readonly buffer In2Buffer { float in2[]; };

layout(constant_id = 212) const int PROG_TAP_LINEAR = 0;
/* PROG_WRITES: bit c is set where the program writes component c (its tap
 * values that are not the literal 0). A component it never writes takes no
 * atomics, rather than atomics of zeros. A chunk starts at a group, so its
 * channel ch is component ch % PROG_K. */
layout(constant_id = 282) const int PROG_WRITES = -1;
bool prog_writes(int ch) { return ((PROG_WRITES >> (ch % PROG_K)) & 1) != 0; }
bool prog_writes_quad(int q) {
    return prog_writes(4 * q) || prog_writes(4 * q + 1) || prog_writes(4 * q + 2)
        || prog_writes(4 * q + 3);
}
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

/* The G of the group at input rows `rows` (prog_in_rows plus the group's
 * steps). */
void scatter_g(uvec3 rows, float Kv[PROG_MAX_K], out float G[PROG_NG]) {
    [[unroll]] for (int i = 0; i < PROG_NG; i++) G[i] = 0.0;
    prog_scatter(Kv, rows.x, rows.y, rows.z, G);
}

#include "scatter_ops.glsl"

#define WALK_SCATTER
#define CHUNK_GROUPS (MAX_CACHED_CH / PROG_K)      /* MAX_CACHED_CH counts channels */
#include "walk_main.glsl"
