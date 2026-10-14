/* gsvk map: a traced program over aligned float32 tensors (gsvk.Map),
 * element by element, with an optional reduction of one value per element.
 *
 * Element i reads its inputs t_s[i], the program's scalars K[j] and writes
 * its outputs t_s[i]: map_prog, whose body gsvk/_spirv.py replaces at
 * pipeline creation with the program's tape as straight-line SPIR-V. Each
 * distinct tensor of a call has one binding (T0..T15), so an output that is
 * also an input is one variable, read before it is written. K[j] is
 * S[kmap[j]], loaded once per invocation: S is the call's scalar tensor and
 * kmap its slot per scalar name (the call's at=), so one pipeline serves
 * every slot assignment.
 *
 * MAP_RED: the reduction of map_prog's value over every element, written to
 * S[red_slot] as float32:
 *   1 sum, double-float: a (hi, lo) pair of floats added with TwoSum, about
 *     float64's accuracy over the float32 values, without a float64
 *     capability (`precise` keeps the compiler from contracting or
 *     reassociating the steps). Written as hi + lo rounded to float32.
 *   4 the same sum, written as the pair: hi to S[red_slot] (it is hi + lo
 *     rounded to float32), lo to S[red_lo].
 *   2 max, 3 min: NaN propagates (any NaN element gives NaN, as
 *     gsvk.ops.max / min); +-inf for no elements.
 * The order of every addition is fixed by n and the grid alone (the host
 * caps the grid at MAP_RED_GROUPS whatever the device): each invocation
 * folds its elements in order, each workgroup its lanes in a fixed tree, and
 * the last workgroup to finish folds the workgroups' partials in order. No
 * float atomics: the same values give the same bits on every run.
 *
 * Bindings (gsvk/_abi.py _MAP_BINDINGS): 0..15 the tensors, 16 S, 17 the
 * partials and their counter (gsvk-owned, zero between calls: the last
 * workgroup resets the counter), 18 the meta UBO. No subgroup or atomic float
 * capability: one build for every device. */
#version 460
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_control_flow_attributes : enable
/* std430 on the meta UBO: the GLSL extension only (no scalar-layout
 * capability is emitted; kernel_apply_common.glsl). */
#extension GL_EXT_scalar_block_layout : enable

/* IEEE-exact floats, as the gather and scatter (kernel_prog_common.glsl); stripped
 * at load where the device lacks shaderSignedZeroInfNanPreserveFloat32. */
spirv_execution_mode(capabilities = [4466], 4461, 32);

layout(constant_id = 0) const int MAP_RED = 0;     /* 0 none, 1 sum, 2 max, 3 min, 4 sum pair */
const bool MAP_SUM = MAP_RED == 1 || MAP_RED == 4;

const uint MAP_WG = 256u;
const int MAP_MAX_K = 16;
layout(local_size_x = 256) in;

layout(set = 0, binding = 0,  std430) buffer T0Buffer  { float t0[];  };
layout(set = 0, binding = 1,  std430) buffer T1Buffer  { float t1[];  };
layout(set = 0, binding = 2,  std430) buffer T2Buffer  { float t2[];  };
layout(set = 0, binding = 3,  std430) buffer T3Buffer  { float t3[];  };
layout(set = 0, binding = 4,  std430) buffer T4Buffer  { float t4[];  };
layout(set = 0, binding = 5,  std430) buffer T5Buffer  { float t5[];  };
layout(set = 0, binding = 6,  std430) buffer T6Buffer  { float t6[];  };
layout(set = 0, binding = 7,  std430) buffer T7Buffer  { float t7[];  };
layout(set = 0, binding = 8,  std430) buffer T8Buffer  { float t8[];  };
layout(set = 0, binding = 9,  std430) buffer T9Buffer  { float t9[];  };
layout(set = 0, binding = 10, std430) buffer T10Buffer { float t10[]; };
layout(set = 0, binding = 11, std430) buffer T11Buffer { float t11[]; };
layout(set = 0, binding = 12, std430) buffer T12Buffer { float t12[]; };
layout(set = 0, binding = 13, std430) buffer T13Buffer { float t13[]; };
layout(set = 0, binding = 14, std430) buffer T14Buffer { float t14[]; };
layout(set = 0, binding = 15, std430) buffer T15Buffer { float t15[]; };
layout(set = 0, binding = 16, std430) buffer ScalarBuffer { float S[]; };
layout(set = 0, binding = 17, std430) coherent buffer PartBuffer {
    uint part_count;
    uint part_pad;
    vec2 part[];
};
layout(set = 0, binding = 18, std430) uniform MapMeta {
    uint n;                     /* elements */
    uint nk;                    /* scalars the program reads */
    uint red_slot;              /* S's element the reduction writes */
    uint red_lo;                /* MAP_RED 4: S's element of the sum's low part */
    uint kmap[MAP_MAX_K];       /* S's element of each scalar */
} meta;

/* The program at element i. gsvk/_spirv.py replaces this body; it only
 * fixes the interface (and keeps every binding in the module). */
void map_prog(uint i, float K[MAP_MAX_K], inout float red) {
    t0[i] = t1[i] + t2[i] + t3[i] + t4[i] + t5[i] + t6[i] + t7[i] + t8[i]
          + t9[i] + t10[i] + t11[i] + t12[i] + t13[i] + t14[i] + t15[i] + K[0];
    red = t0[i];
}

shared vec2 red_s[MAP_WG];
shared bool red_last;

/* (hi, lo) + b, renormalised: TwoSum of the high parts, the low parts and
 * the rounding error added after. */
vec2 df_add(vec2 a, vec2 b) {
    precise float s  = a.x + b.x;
    precise float bb = s - a.x;
    precise float e  = (a.x - (s - bb)) + (b.x - bb);
    precise float t  = e + (a.y + b.y);
    precise float hi = s + t;
    precise float lo = t - (hi - s);
    return vec2(hi, lo);
}

vec2 red_identity() {
    if (MAP_RED == 2) return vec2(uintBitsToFloat(0xff800000u), 0.0);   /* -inf */
    if (MAP_RED == 3) return vec2(uintBitsToFloat(0x7f800000u), 0.0);   /* +inf */
    return vec2(0.0);
}

vec2 red_combine(vec2 a, vec2 b) {
    if (MAP_SUM) return df_add(a, b);
    if (isnan(a.x) || isnan(b.x)) return vec2(a.x + b.x, 0.0);
    return vec2(MAP_RED == 2 ? max(a.x, b.x) : min(a.x, b.x), 0.0);
}

/* The workgroup's fold of its lanes' acc, on lane 0: a fixed tree. */
vec2 wg_fold(vec2 acc, uint tid) {
    red_s[tid] = acc;
    barrier();
    for (uint h = MAP_WG / 2u; h > 0u; h >>= 1) {
        if (tid < h) red_s[tid] = red_combine(red_s[tid], red_s[tid + h]);
        barrier();
    }
    return red_s[0];
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    float K[MAP_MAX_K];
    [[unroll]] for (int j = 0; j < MAP_MAX_K; j++)
        K[j] = uint(j) < meta.nk ? S[meta.kmap[j]] : 0.0;

    vec2 acc = red_identity();
    uint stride = gl_NumWorkGroups.x * MAP_WG;
    for (uint i = gl_WorkGroupID.x * MAP_WG + tid; i < meta.n; i += stride) {
        float r = 0.0;
        map_prog(i, K, r);
        if (MAP_RED != 0) acc = red_combine(acc, vec2(r, 0.0));
    }
    if (MAP_RED == 0) return;

    vec2 t = wg_fold(acc, tid);
    if (tid == 0u) {
        part[gl_WorkGroupID.x] = t;
        memoryBarrierBuffer();
        red_last = atomicAdd(part_count, 1u) == gl_NumWorkGroups.x - 1u;
    }
    barrier();
    if (!red_last) return;

    /* The last workgroup: every other has written its partial. */
    memoryBarrierBuffer();
    acc = red_identity();
    for (uint g = tid; g < gl_NumWorkGroups.x; g += MAP_WG) acc = red_combine(acc, part[g]);
    t = wg_fold(acc, tid);
    if (tid == 0u) {
        S[meta.red_slot] = MAP_RED == 1 ? t.x + t.y : t.x;
        if (MAP_RED == 4) S[meta.red_lo] = t.y;
        part_count = 0u;
    }
}
