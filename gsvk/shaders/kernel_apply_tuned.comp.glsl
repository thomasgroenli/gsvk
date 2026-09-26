/* gs_kernel_vulkan_tuned — apply compute shader.
 *
 * Same numerical contract as kernel_apply.comp.glsl (the naive
 * shader; cpu_naive is the behavioral oracle). Differences from
 * naive — all paired with host-side support:
 *
 *   1. As of ABI v5 apply consumes pre-encoded x — `floor(x[s,d])` is
 *      the interval index, fractional part is the offset. The host
 *      runs a separate encode kernel (`do_encode` / `gs_encode_host`)
 *      ahead of time. No `decode` flag, no kv binding, no in-shader
 *      `encode_one` — saves ~30 lines of GLSL and one SSBO + LDS cache.
 *   2. Sample iteration is always sequential. Whichever layout the
 *      caller has populated x_enc / dual with is what gets walked.
 *      For the sort-order fast path the caller runs histogram and
 *      `permute(... inverse=false)` over x_enc (and dual, for
 *      adjoint) before calling apply, and `permute(... inverse=true)`
 *      over dual after (forward).
 *   3. Adjoint scatter has two `-DUSE_ATOMIC_FLOAT` variants. With
 *      the macro defined, scatter uses a single `atomicAdd(float)`;
 *      without it, the fallback atomicCompSwap loop on a uint-
 *      aliased primal buffer. Host picks the variant per device.
 *   4. NDIM, MAX_CACHED_CH, TILE_K, WG_SIZE, SMEM_FLOATS,
 *      MAX_REGISTER_CH are GLSL specialization constants. Host caches
 *      a VkPipeline per distinct tuple via VkSpecializationInfo;
 *      spec-const folding fully unrolls the per-dim and per-channel
 *      loops and sizes per-thread register arrays exactly.
 *   5. TILE_K samples per thread inside a grid-stride outer loop.
 *      Each WG processes `chunk_size = WG_SIZE * TILE_K` samples per
 *      outer iteration then advances by `gl_NumWorkGroups.x *
 *      chunk_size`. K-way ILP in the combo loop + grid-stride launch
 *      amortization.
 *
 * Tuning rationale (TILE_K / WG_SIZE / SMEM defaults, env-var
 * overrides, driver quirks, lessons learned) lives in
 * `gs/src/kernel_vulkan_tuned.md` (sibling to this shader and the
 * host .c file). The code comments below point to specific section
 * numbers; check there before changing a default. */
#version 460

#extension GL_EXT_control_flow_attributes : enable

/* std430 layout on a uniform block needs this GLSL extension at
 * compile time (so glslang accepts the qualifier) PLUS the Vulkan
 * `uniformBufferStandardLayout` feature at device-create time (so
 * the driver actually honors the layout at runtime). The platform
 * enables the latter unconditionally; see ntm/src/platform_vulkan.c. */
#extension GL_EXT_scalar_block_layout : enable

#ifdef USE_ATOMIC_FLOAT
#extension GL_EXT_shader_atomic_float : require
#endif

/* Subgroup intrinsics for the CLUSTER_ADD aggregator. Universally
 * available on Vulkan 1.1+; basic+arithmetic+ballot+vote are all part
 * of the device-required KHR_shader_subgroup feature set. */
#ifndef NO_SUBGROUP  /* the *_nosg.spv build declares no GroupNonUniform capability */
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_vote : require
#endif
#ifdef SG_GROUP      /* the *_grp.spv build: grouped adjoint scatter, see scatter_group */
#extension GL_KHR_shader_subgroup_shuffle : require
#endif

#define MAX_NDIM 16   /* per-call ndim cap; sizes the per-dim arrays in the meta UBO below */

/* Spec consts. Default values are placeholders — host always sets
 * them via VkSpecializationInfo. Defaults of 1 keep the shader
 * compilable on its own for tooling (spirv-val etc) and reduce to
 * the pre-tiling, pre-spec-const behavior. */
layout(constant_id = 0) const int  NDIM           = 1;
layout(constant_id = 1) const int  MAX_CACHED_CH  = 16;
layout(constant_id = 2) const int  TILE_K         = 1;
layout(constant_id = 3) const uint WG_SIZE        = 256;
layout(constant_id = 4) const int  SMEM_FLOATS    = 1;
/* MAX_REGISTER_CH: per-chunk channel split between a per-thread register
 * tier and the workgroup-shared `acc_smem` SMEM tier. The first
 * MAX_REGISTER_CH channels of each MAX_CACHED_CH-wide chunk are held
 * in registers; the remaining MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH
 * channels are held in `acc_smem`.
 *
 *   MAX_REGISTER_CH = MAX_CACHED_CH  → SMEM tier empty (register-only,
 *                                       BASE-equivalent shape)
 *   MAX_REGISTER_CH = 0              → register tier empty (SMEM-only)
 *   0 < MAX_REGISTER_CH < MAX_CACHED_CH → layered
 *
 * Default 0 preserves the SMEM-only path; the host's picker raises this
 * (typically to MAX_CACHED_CH at small n_channels) for the register-only
 * fast path. */
layout(constant_id = 5) const int  MAX_REGISTER_CH = 0;

/* Adjoint atomic-add aggregator. Picker-chosen by the host based on
 * n_channels (and disabled entirely when the device doesn't expose
 * the required subgroup features — see host's subgroup_caps_ok).
 *
 *   0: plain per-lane atomic_add. The L2 atomic unit aggregates same-
 *      address lane writes in hardware. Lowest per-call overhead;
 *      preferred when cells span enough cache lines that the unit can
 *      dispatch its per-warp writes across ports in parallel.
 *
 *   1: software fast-path detects warp-uniform `primal_base` via
 *      subgroupBroadcastFirst + subgroupAll; on the uniform-warp case,
 *      folds 32 lane atomics into 1 atomic of the warp sum via
 *      subgroupAdd + leader-only write. Boundary warps (lanes spanning
 *      two buckets at a sort-permutation boundary) fall through to
 *      per-lane atomic. Always math-correct because aggregation is
 *      keyed on the address, not the warp position.
 *
 * The mechanism that lets mode 1 beat mode 0 isn't reducing the
 * number of writes — both produce the same set of cell updates. It's
 * that HW aggregation has a non-trivial identify-and-reduce stage in
 * the L2 atomic unit's pipeline; mode 1 moves that reduction onto
 * the SM's dedicated subgroup-reduction tree, so the L2 unit sees
 * 1-wide atomic requests instead of 32-wide aggregation requests and
 * skips the identify-and-reduce stage entirely. See
 * permutation_design.md §3.2-3.5 for the cost model, threshold
 * derivation, and per-device tuning data. */
layout(constant_id = 6) const int CLUSTER_ADD = 0;

/* v5-addressing param fold. The host promotes the per-dim addressing
 * params to spec consts when they're uniform across dims, so the
 * combo-loop addressing folds at pipeline-compile time instead of
 * being read per-combo from the meta UBO — removing the per-combo
 * `positive_modulo(ix_int, table_period)` and the `* stride` for the
 * common (LOOKBACK / DG / textbook) cases, with NO per-(k,d) register
 * state (so no occupancy cliff, unlike a runtime hoist).
 *
 *   SPEC_TABLE_PERIOD: 0 = general (read meta.table_period[d]); >=1 =
 *       uniform value. table_period is a tensor shape[0] (always >=1),
 *       so 0 is an unambiguous "general" sentinel. =1 folds the
 *       table_row modulo to 0 (and the table_row*order to nothing).
 *   SPEC_STRIDE: 0x7fffffff = general (read meta.stride[d]); else the
 *       uniform stride. =1 folds `ix_int * stride` to `ix_int`. The
 *       sentinel is INT_MAX because 0 / negative strides are valid v5
 *       values, so no small int is safe.
 *
 * The table_data[] load is left runtime (idx-dependent); removing it
 * for identity tables is a separate spec-const flag. */
layout(constant_id = 7) const int SPEC_TABLE_PERIOD = 0;
layout(constant_id = 8) const int SPEC_STRIDE       = 0x7fffffff;
/* SPEC_DEGP1_LO / SPEC_DEGP1_HI: degp1 of each dim, 4 bits per dim (dims
 * 0-7 in LO, 8-15 in HI; dim d at bit 4*(d%8)). A nonzero nibble unrolls
 * that dim's horner(), so its coefficient loads issue back to back instead
 * of one per loop iteration; 0 (degp1 > 15) reads meta.degp1[d] and loops.
 * Dims may differ. */
layout(constant_id = 9) const int SPEC_DEGP1_LO = 0;
/* SPEC_IDENTITY_MASK: bit d set = dim d uses the identity (LOOKBACK) table
 * [[0 .. order-1]], so its table entry is the combo slot itself and the
 * dependent table_data load (and the table-row modulo) disappear. */
layout(constant_id = 10) const int SPEC_IDENTITY_MASK = 0;
/* IS_ADJOINT: direction baked in per pipeline (meta.adjoint is kept for the
 * ABI but not read). One pipeline per direction lets each be compiled for
 * its own register demand; the combined one was sized for the adjoint. */
layout(constant_id = 11) const int IS_ADJOINT = 0;
/* OVERWRITE (forward only): accumulate=False. The accumulators start at
 * zero instead of loading dual, and every in-range row is written back,
 * NaN-skipped ones as zero, so the output needs no separate fill. */
layout(constant_id = 12) const int OVERWRITE = 0;
/* COALESCE_DUAL (forward, register-only channel tiers): write each chunk's
 * results back through a padded shared tile, so a warp stores whole rows
 * instead of one strided row per lane. Loads stay per lane (staging them
 * measured slower in both directions). */
layout(constant_id = 13) const int COALESCE_DUAL = 0;
/* COMBO_SPLIT0 / COMBO_SPLIT1 (forward, register-only tiers): CS =
 * COMBO_SPLIT0 * COMBO_SPLIT1 consecutive invocations share one sample, so
 * small-n calls launch CS times the threads. Slot s = tid % CS walks dim 0
 * from s % COMBO_SPLIT0 in steps of COMBO_SPLIT0 and dim 1 from
 * s / COMBO_SPLIT0 in steps of COMBO_SPLIT1; the partial sums meet in the
 * staging tile, which the cooperative store adds up. The host guarantees
 * COMBO_SPLIT0 | order[0], COMBO_SPLIT1 | order[1], CS | WG_SIZE. */
layout(constant_id = 14) const int COMBO_SPLIT0 = 1;
layout(constant_id = 15) const int COMBO_SPLIT1 = 1;
layout(constant_id = 16) const int SPEC_DEGP1_HI = 0;   /* see SPEC_DEGP1_LO */
/* DIM0_CACHE (NDIM >= 2): dim 0's factors depend only on the sample and
 * i0, not on the outer combo, so each lane evaluates its DIM0_CACHE =
 * order[0] / COMBO_SPLIT0 of them (weight and primal offset) once per
 * sample into registers, and the inner combo loop, unrolled, reads them
 * instead of re-evaluating dim 0 on every outer iteration (4D, order 4:
 * 4 dim-0 evaluations per sample instead of 64 x 4). 0 = evaluate dim 0
 * in the loop. At most DIM0_CACHE_MAX. */
layout(constant_id = 17) const int DIM0_CACHE = 0;
const int DIM0_CACHE_MAX = 16;
const int I0_UNROLL = DIM0_CACHE > 0 ? DIM0_CACHE : 1;   /* inner-loop unroll */
const int DIM1 = NDIM > 1 ? 1 : 0;   /* dims 1 and 2's indices, in range for any NDIM */
const int DIM2 = NDIM > 2 ? 2 : 0;   /* (unused where the dim does not exist) */

/* Workgroup size pulled from spec const id 3 — Vulkan-GLSL feature
 * (--target-env vulkan1.1+) that lets the host pick the WG size at
 * pipeline creation. Pairs with TILE_K so per-device sweeps can
 * trade WG count against per-thread work. */
layout(local_size_x_id = 3) in;

/* All-or-nothing LDS cache for coefs. Layout:
 *   smem[0 .. total_coefs_floats) = coefs
 * (kv is no longer cached here — apply doesn't read kv as of ABI v5).
 *
 * SMEM_FLOATS is a spec const sized at pipeline creation by the host
 * to whichever of {1024, 2048, 4096, 8192} fits the workload (rounded
 * up from total_coefs_floats, capped at half of
 * VkPhysicalDeviceLimits.maxComputeSharedMemorySize so multiple WGs
 * can be resident per SM). When the workload doesn't fit, host
 * compiles SMEM_FLOATS=1 (placeholder allocation) and USE_SMEM folds
 * to false — every read_coef goes to global, identical to the pre-
 * SMEM shader. */
shared float smem[SMEM_FLOATS];
const bool USE_SMEM = (SMEM_FLOATS > 1);

/* SMEM tier of the layered acc/dv cache. The register tier (per-chunk
 * `float acc[TILE_K][MAX_REGISTER_CH]`, declared in each chunk body)
 * holds the first MAX_REGISTER_CH channels; this `acc_smem` array holds
 * the next MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH channels.
 *
 * Layout is `[k * SMEM_CH * WG_SIZE + si * WG_SIZE + tid]` — consecutive
 * threads land on consecutive banks regardless of MAX_SMEM_CH, no
 * cross-thread access, no barriers needed. The macro is only expanded
 * inside `if (MAX_SMEM_CH > 0)` guards so when the tier is empty (e.g.
 * the register-only path at small n_ch) the spec const folds out the
 * whole block and the size-1 dummy `acc_smem` slot is never touched. */
const int MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH;
const int ACC_SMEM_SIZE = (MAX_SMEM_CH > 0)
    ? TILE_K * MAX_SMEM_CH * int(WG_SIZE)
    : 1;
shared float acc_smem[ACC_SMEM_SIZE];
#define ACC_SM(K, SI) acc_smem[(K) * MAX_SMEM_CH * int(WG_SIZE) + (SI) * int(WG_SIZE) + int(tid)]
/* Register-tier width of the per-thread dv cache (1 when the tier is empty). */
const int DV_N = MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1;
/* Bit K of mask M. Group membership (inA / inB) is a bitmask rather than
 * bool[TILE_K]: NVIDIA 595.91 has read a stale inB[0] in the two-cell test
 * (three samples in one subgroup, the leader's first sample in slot 1) and
 * scattered a sample to another cell; as bitmasks the same code is exact. */
#define MBIT(M, K) ((((M) >> uint(K)) & 1u) != 0u)

/* Staging tile for COALESCE_DUAL: row r = sample chunk_base + r, i.e.
 * (k, tid) = (r / WG_SIZE, r % WG_SIZE). Rows are MAX_CACHED_CH + 1 wide:
 * the odd stride spreads a lane's own-row writes over the banks, and the
 * pad word flags a row the store writes back. Built from base spec
 * constants only: glslang emits a spec-constant boolean derived from
 * another derived one out of order. */
const bool COAL_ST = COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1   /* either (no ||) */
                  && MAX_SMEM_CH == 0 && IS_ADJOINT == 0;
const int STAGE_ROW  = MAX_CACHED_CH + 1;
const int STAGE_SIZE = (COALESCE_DUAL + COMBO_SPLIT0 * COMBO_SPLIT1 > 1
                        && MAX_SMEM_CH == 0 && IS_ADJOINT == 0)
                     ? TILE_K * int(WG_SIZE) * STAGE_ROW : 1;
/* Invocations per sample (1 unless COMBO_SPLIT) and samples per workgroup row. */
const uint SPLIT_CS = uint(COMBO_SPLIT0 * COMBO_SPLIT1);
const uint LANES_WG = WG_SIZE / uint(COMBO_SPLIT0 * COMBO_SPLIT1);
shared float stage[STAGE_SIZE];
#define STAGE(K, C) stage[(uint(K) * WG_SIZE + gl_LocalInvocationID.x) * uint(STAGE_ROW) + uint(C)]

/* Meta block ships as a std430 uniform buffer at set=0, binding=5.
 * v9 Phase 4: dropped `_unused_ndim` (NDIM was always a spec const)
 * and `intervals`; added v5 addressing arrays (`coef_period`, `stride`,
 * `table_period`, `primal_extent`, `table_offset`). Total size:
 * 4 scalars + 9 arrays of MAX_NDIM int32 = 16 + 576 = 592 bytes at
 * MAX_NDIM=16. Comfortably under any device's maxUniformBufferRange
 * (16 KiB Vulkan-spec floor). `n_channels` rides the UBO instead of a
 * spec const (user-controlled, high-cardinality; pipeline-cache hit-
 * rate dictates this — see md §1.9).
 *
 * Why UBO and not push constants: the meta block is ~592 bytes,
 * which exceeds the Vulkan-spec floor of 128 bytes for
 * `maxPushConstantsSize`. Sizing the kernel against the spec floor
 * keeps it portable to implementations that don't raise the limit.
 * std430 on UBO requires the Vulkan 1.2 core
 * `uniformBufferStandardLayout` feature, enabled by the platform at
 * vkCreateDevice. See md §1.7. */
layout(set = 0, binding = 5, std430) uniform Meta {
    int   n_samples;
    int   n_channels;
    int   num_combos;
    int   adjoint;
    int   coef_period  [MAX_NDIM];
    int   order        [MAX_NDIM];
    int   degp1        [MAX_NDIM];
    int   stride       [MAX_NDIM];
    int   table_period [MAX_NDIM];
    int   primal_extent[MAX_NDIM];
    int   pstride      [MAX_NDIM];
    int   coef_offset  [MAX_NDIM];
    int   table_offset [MAX_NDIM];
} meta;

/* SSBO bindings.
 *   0: x      — pre-encoded (n_samples, NDIM) float; consumed sequentially
 *   1: primal — coefficient grid; written atomically on adjoint
 *   2: dual   — per-sample values
 *   3: coefs  — concatenated polynomial pieces (one buffer for all dims;
 *              meta.coef_offset[d] picks per-dim slice)
 *   4: table  — concatenated int32 per-dim v5 tables (one buffer for all
 *              dims; meta.table_offset[d] picks per-dim slice). v9 Phase 4
 *              repurposes this binding from the prior legacy dummy slot. */
layout(set = 0, binding = 0, std430) readonly buffer XBuffer { float x[]; };

#ifdef USE_ATOMIC_FLOAT
layout(set = 0, binding = 1, std430) buffer PrimalBuffer { float primal[]; };
#else
layout(set = 0, binding = 1, std430) buffer PrimalBuffer { uint  primalU[]; };
#endif

layout(set = 0, binding = 2, std430) buffer DualBuffer            { float dual[];       };
layout(set = 0, binding = 3, std430) readonly buffer CoefsBuffer  { float coefs[];      };
layout(set = 0, binding = 4, std430) readonly buffer TableBuffer  { int   table_data[]; };

/* coefs at smem[0..total_coefs). coef_base is 0 now (kv gone). */
float read_coef(int idx) {
    if (USE_SMEM) return smem[uint(idx)];
    return coefs[idx];
}

/* degp1 of dim d baked into the pipeline, or 0. `d` is a compile-time
 * constant at every call site once the dim loops unroll, so this folds
 * like SPEC_IDENTITY_MASK. */
int spec_degp1(int d) {
    return (((d < 8) ? SPEC_DEGP1_LO : SPEC_DEGP1_HI) >> (4 * (d & 7))) & 15;
}

/* Polynomial at xv, coefficients low to high at p_off. sdeg = spec_degp1
 * of the dim (unrolled), or 0 for the loop over degree + 1 terms. */
float horner(int p_off, int sdeg, int degree, float xv) {
    if (sdeg != 0) {
        float r = read_coef(p_off + (sdeg - 1));
        [[unroll]] for (int k = sdeg - 2; k >= 0; k--) {
            r = r * xv + read_coef(p_off + k);
        }
        return r;
    }
    float r = read_coef(p_off + degree);
    for (int k = degree - 1; k >= 0; k--) {
        r = r * xv + read_coef(p_off + k);
    }
    return r;
}

/* Non-negative remainder for signed `a`, positive `b`. Matches
 * gs_positive_modulo in kernel_math.h. GLSL `%` on a negative operand is
 * undefined in SPIR-V (OpSMod/OpSRem), and NVIDIA returns uint(a) % b, so
 * negative `a` (textbook table = [-(order-1)..0], negative strides,
 * x < 0) landed in wrong cells whenever b was not a power of two. Fold
 * a < 0 to ~a = -a-1 >= 0, take an unsigned remainder, mirror back. */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}

/* One dimension's contribution to combo slot `idx` of a sample: the
 * polynomial weight at `frac` and the primal offset of the cell. v5
 * addressing: table row = ix mod table_period, cell = ix * stride + table
 * entry, wrapped mod primal_extent; matches kernel_math.h
 * gs_apply_compute_combo. The coefficient loads (Horner) are issued before
 * the dependent table load. The wrap resolves without a division unless
 * the cell is more than one period out of range. Inlined; `d` is a
 * compile-time constant at every call site. */
void dim_factor(int d, int idx, int ix, float frac, int p_off_row, out float w, out int p) {
    int sdeg    = spec_degp1(d);
    int degp1_d = (sdeg != 0) ? sdeg : meta.degp1[d];
    w = horner(p_off_row + idx * degp1_d, sdeg, degp1_d - 1, frac);
    int stride_d = (SPEC_STRIDE != 0x7fffffff) ? SPEC_STRIDE : meta.stride[d];
    int tper_d   = (SPEC_TABLE_PERIOD != 0) ? SPEC_TABLE_PERIOD : meta.table_period[d];
    int pext_d   = meta.primal_extent[d];
    int entry;
    if (((SPEC_IDENTITY_MASK >> d) & 1) != 0) {
        entry = idx;
    } else {
        entry = table_data[meta.table_offset[d] + positive_modulo(ix, tper_d) * meta.order[d] + idx];
    }
    int s = ix * stride_d + entry;
    int wrap = s - ((s >= pext_d) ? pext_d : 0) + ((s < 0) ? pext_d : 0);
    if (uint(wrap) >= uint(pext_d)) wrap = positive_modulo(s, pext_d);
    p = wrap * meta.pstride[d];
}

#ifndef USE_ATOMIC_FLOAT
void atomic_add_primal(uint idx, float val) {
    uint expected = primalU[idx];
    while (true) {
        float current = uintBitsToFloat(expected);
        uint  desired = floatBitsToUint(current + val);
        uint  actual  = atomicCompSwap(primalU[idx], expected, desired);
        if (actual == expected) break;
        expected = actual;
    }
}
float read_primal(uint idx) { return uintBitsToFloat(primalU[idx]); }
#else
void atomic_add_primal(uint idx, float val) {
    atomicAdd(primal[idx], val);
}
float read_primal(uint idx) { return primal[idx]; }
#endif

/* Adjoint atomic-add wrapper. When CLUSTER_ADD != 0, the warp probes
 * for a warp-uniform `idx`; on the common uniform case (sort layout's
 * non-boundary warps) the 32 lane atomics fold into one via subgroupAdd
 * + leader-only write. On the non-uniform case (sort-boundary warps and
 * scattered input distributions), each lane issues its own atomic —
 * math-correct regardless of layout.
 *
 * Reconvergence-safe: every subgroup op below runs in UNIFORM control
 * flow — all lanes in the subgroup reach each one regardless of `active`.
 * The caller must NOT skip the call for invalid lanes (no `continue`
 * before this); it passes `active = valid[k]` instead. This removes the
 * dependency on driver maximal-reconvergence guarantees that the prior
 * version had by calling the subgroup ops from inside `if (!valid[k])
 * continue;` — under a data-dependent active mask (NaN-skipped samples,
 * buffer tail), Vulkan does not guarantee the active set without
 * VK_KHR_shader_maximal_reconvergence. See bench_apply_adj_nan_warp.
 *
 * Inactive lanes are neutralized by identity sentinels: +UINT_MAX into
 * the address min, 0 into the address max, 0.0 into the value sum — so
 * they never widen the uniform-address test nor perturb the warp total,
 * and they never emit an atomic. Uniform-address detection uses
 * subgroupMin == subgroupMax over the active lanes (equivalent to the
 * old subgroupBroadcastFirst + subgroupAll, but composes with masking);
 * Min/Max/Add are all GL_KHR_shader_subgroup_arithmetic — no new device
 * requirement over the prior version.
 *
 * Spec-const folds the CLUSTER_ADD branch at pipeline compile time; the
 * `if (any_active && amin == amax)` branch is subgroup-uniform (its
 * inputs are subgroup reductions), so the whole warp takes one side
 * together and the inner subgroupAdd / subgroupElect stay convergent. */
void atomic_add_primal_warp(uint idx, float val, bool lane_active) {
#ifndef NO_SUBGROUP
    if (CLUSTER_ADD != 0) {
        uint  amin       = subgroupMin(lane_active ? idx : 0xffffffffu);
        uint  amax       = subgroupMax(lane_active ? idx : 0u);
        bool  any_active = subgroupAny(lane_active);
        if (any_active && amin == amax) {
            /* All active lanes target the same cell — one atomic/warp. */
            float warp_total = subgroupAdd(lane_active ? val : 0.0);
            if (subgroupElect()) {
                atomic_add_primal(amin, warp_total);
            }
        } else {
            /* Mixed addresses (or partial warp) — per-active-lane atomic. */
            if (lane_active) atomic_add_primal(idx, val);
        }
    } else
#endif
    {
        if (lane_active) atomic_add_primal(idx, val);
    }
}

#ifdef SG_GROUP
/* Grouped adjoint scatter (the *_grp builds, which need subgroup shuffle).
 * Whether a subgroup's samples share addresses is a property of the whole
 * sample group, not of each (combo, channel), so with CLUSTER_ADD the group
 * is classified once per grid-stride step instead of probing min/max/any
 * around every atomic:
 *
 *   GRP_ONE    every valid sample is in one cell: each combo has one
 *              subgroup-uniform address;
 *   GRP_TWO    two cells (a subgroup across one sort boundary): A = the
 *              leader's cell, B = every other valid sample;
 *   GRP_MIXED  anything else: per-lane atomics (an address probe would
 *              fail for every combo).
 *
 * One- and two-cell groups reduce four channels at once in a transposed
 * tree: exchanges over the top lane bits leave each (address, channel)
 * partial sum on one aligned cluster of lanes and a cluster sum finishes
 * it, so four channels cost about log2(S) shuffles instead of 4 x log2(S).
 * The trees read every lane, so they run only in full subgroups; other
 * channels (and partial subgroups) take one subgroupAdd per channel and
 * address. Tree shapes follow gl_SubgroupSize. */
const int GRP_MIXED = 0, GRP_ONE = 1, GRP_TWO = 2;
const int QUADS = MAX_REGISTER_CH / 4;

/* Butterfly sum over aligned clusters of `cs` lanes (a power of two). */
float cluster_sum(float v, uint cs) {
    for (uint m = 1u; m < cs; m <<= 1) v += subgroupShuffleXor(v, m);
    return v;
}

/* One address, four channels. Returns the sum of channel `ch` =
 * 2*h1 + h2 on every lane, h1/h2 = lane bits S/2 and S/4. Needs S >= 4. */
float tree4(float v[4], out uint ch) {
    uint S = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
    bool h1 = (lane & (S >> 1)) != 0u, h2 = (lane & (S >> 2)) != 0u;
    float a0 = (h1 ? v[2] : v[0]) + subgroupShuffleXor(h1 ? v[0] : v[2], S >> 1);
    float a1 = (h1 ? v[3] : v[1]) + subgroupShuffleXor(h1 ? v[1] : v[3], S >> 1);
    float b  = (h2 ? a1 : a0) + subgroupShuffleXor(h2 ? a0 : a1, S >> 2);
    ch = (h1 ? 2u : 0u) + (h2 ? 1u : 0u);
    return cluster_sum(b, S >> 2);
}

/* Two addresses, four channels each. Returns the sum for `slot` =
 * 4*h1 + 2*h2 + h3 (h1 = address B, then the channel). Needs S >= 8. */
float tree8(float a[4], float b[4], out uint slot) {
    uint S = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
    bool h1 = (lane & (S >> 1)) != 0u, h2 = (lane & (S >> 2)) != 0u, h3 = (lane & (S >> 3)) != 0u;
    float k1[4];
    [[unroll]] for (int c = 0; c < 4; c++)
        k1[c] = (h1 ? b[c] : a[c]) + subgroupShuffleXor(h1 ? a[c] : b[c], S >> 1);
    float k2[2];
    [[unroll]] for (int j = 0; j < 2; j++)
        k2[j] = (h2 ? k1[2 + j] : k1[j]) + subgroupShuffleXor(h2 ? k1[j] : k1[2 + j], S >> 2);
    float k3 = (h3 ? k2[1] : k2[0]) + subgroupShuffleXor(h3 ? k2[0] : k2[1], S >> 3);
    slot = (h1 ? 4u : 0u) + (h2 ? 2u : 0u) + (h3 ? 1u : 0u);
    return cluster_sum(k3, S >> 3);
}

/* One channel: the group sums for address A (and B), issued by the leaders. */
void group_add(uint ia, float va, uint ib, float vb, bool two, uint lead_a, uint lead_b) {
    float ta = subgroupAdd(va);
    if (gl_SubgroupInvocationID == lead_a) atomic_add_primal(ia, ta);
    if (two) {
        float tb = subgroupAdd(vb);
        if (gl_SubgroupInvocationID == lead_b) atomic_add_primal(ib, tb);
    }
}

/* One combo's scatter for a GRP_ONE / GRP_TWO group: `nch` channels from
 * ch_base (MAX_CACHED_CH in a full chunk, the tail otherwise). Every
 * argument that steers control flow is subgroup-uniform. */
void scatter_group(uint ch_base, int nch, float dv[TILE_K][DV_N], float weight[TILE_K],
                   int prim[TILE_K], uint inA, uint inB, bool two,
                   uint lead_a, uint lead_b, bool sg_full) {
    const uint tid = gl_LocalInvocationID.x;  /* ACC_SM */
    uint S = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
    uint pa = 0u, pb = 0u;
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (MBIT(inA, k)) pa = uint(prim[k]);
        if (MBIT(inB, k)) pb = uint(prim[k]);
    }
    pa = subgroupShuffle(pa, lead_a) + ch_base;
    if (two) pb = subgroupShuffle(pb, lead_b) + ch_base;

    int nq = (sg_full && S >= (two ? 8u : 4u)) ? min(QUADS, nch / 4) : 0;
    [[unroll]] for (int q = 0; q < QUADS; q++) {
        if (q >= nq) break;
        float a[4];
        [[unroll]] for (int c = 0; c < 4; c++) {
            a[c] = 0.0;
            [[unroll]] for (int k = 0; k < TILE_K; k++)
                if (MBIT(inA, k)) a[c] += dv[k][4 * q + c] * weight[k];
        }
        uint slot;
        if (two) {
            float b[4];
            [[unroll]] for (int c = 0; c < 4; c++) {
                b[c] = 0.0;
                [[unroll]] for (int k = 0; k < TILE_K; k++)
                    if (MBIT(inB, k)) b[c] += dv[k][4 * q + c] * weight[k];
            }
            float t = tree8(a, b, slot);
            if ((lane & ((S >> 3) - 1u)) == 0u)
                atomic_add_primal(((slot & 4u) != 0u ? pb : pa) + uint(4 * q) + (slot & 3u), t);
        } else {
            float t = tree4(a, slot);
            if ((lane & ((S >> 2) - 1u)) == 0u) atomic_add_primal(pa + uint(4 * q) + slot, t);
        }
    }
    if (MAX_REGISTER_CH > 0) {
        [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
            if (ci >= nch) break;
            if (ci < 4 * nq) continue;
            float va = 0.0, vb = 0.0;
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                float v = dv[k][ci] * weight[k];
                if (MBIT(inA, k)) va += v;
                if (MBIT(inB, k)) vb += v;
            }
            group_add(pa + uint(ci), va, pb + uint(ci), vb, two, lead_a, lead_b);
        }
    }
    if (MAX_SMEM_CH > 0) {
        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
            if (MAX_REGISTER_CH + si >= nch) break;
            float va = 0.0, vb = 0.0;
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                float v = ACC_SM(k, si) * weight[k];
                if (MBIT(inA, k)) va += v;
                if (MBIT(inB, k)) vb += v;
            }
            uint c = uint(MAX_REGISTER_CH + si);
            group_add(pa + c, va, pb + c, vb, two, lead_a, lead_b);
        }
    }
}
#endif

/* Per-lane adjoint scatter outside a classified group: the grouped builds
 * already know the addresses differ, the others probe per atomic. */
void lane_add(uint idx, float val, bool lane_active) {
#ifdef SG_GROUP
    if (lane_active) atomic_add_primal(idx, val);
#else
    atomic_add_primal_warp(idx, val, lane_active);
#endif
}

/* Cooperative store of the staging tile's flagged rows, `nch` channels
 * from ch_base: consecutive invocations take consecutive (row, channel)
 * pairs. Called in workgroup-uniform control flow; the barriers order it
 * against every invocation's own-row writes and the tile's next use. */
void stage_store(uint chunk_base, int ch_base, int nch) {
    barrier();
    const uint total = uint(TILE_K) * LANES_WG * uint(MAX_CACHED_CH);
    for (uint e = gl_LocalInvocationID.x; e < total; e += WG_SIZE) {
        uint row = e / uint(MAX_CACHED_CH), c = e - row * uint(MAX_CACHED_CH);
        uint k = row / LANES_WG;
        uint r0 = k * WG_SIZE + (row - k * LANES_WG) * SPLIT_CS;   /* tile row of slot 0 */
        if (int(c) < nch && stage[r0 * uint(STAGE_ROW) + uint(MAX_CACHED_CH)] != 0.0) {
            float v = stage[r0 * uint(STAGE_ROW) + c];
            for (uint sl = 1u; sl < SPLIT_CS; sl++) v += stage[(r0 + sl) * uint(STAGE_ROW) + c];
            dual[(chunk_base + row) * uint(meta.n_channels) + uint(ch_base) + c] = v;
        }
    }
    barrier();
}

/* Channel-row register cache. Sized `acc[TILE_K][MAX_CACHED_CH]` for
 * forward, `dv[TILE_K][MAX_CACHED_CH]` for adjoint — MAX_CACHED_CH is
 * a spec const that bounds per-thread register pressure to a known
 * budget; n_channels itself is dynamic in the meta UBO. Host picks
 * the default; env-overridable. See md §1.9 for per-arch tuning data.
 *
 * Structure is chunks-outer / combo-inner with a prologue-epilogue
 * split. The pipeline cache is keyed on MAX_CACHED_CH (small tier set),
 * not n_channels (unbounded, user-controlled) — resampling workloads
 * with variable channel counts pay no per-call pipeline compile cost. */

void main() {
    /* Grid-stride loop: each WG processes its assigned chunk
     *   wg_base = gl_WorkGroupID.x * chunk_size,
     * then advances by grid_stride = gl_NumWorkGroups.x *
     * chunk_size each iteration until the workload is exhausted. */
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
    /* COMBO_SPLIT slot of this invocation within its sample (0 unless split). */
    const int  split_slot  = int(tid % SPLIT_CS);
    const int  st0         = split_slot % COMBO_SPLIT0;
    const int  st1         = split_slot / COMBO_SPLIT0;
#ifdef SG_GROUP
    /* Full subgroup (every lane present): the transposed trees need it. A
     * workgroup size that is not a multiple of the subgroup size leaves a
     * partial last subgroup. Evaluated here, in uniform control flow. */
    bool sg_full = (IS_ADJOINT != 0 && CLUSTER_ADD != 0)
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    /* Compute total coefs size for the LDS layout. NDIM is a spec
     * const so the loop is fully unrolled; coef_period/order/degp1
     * come from the meta UBO but the multiplications are cheap and
     * happen once per WG (hoisted outside the grid-stride loop).
     * v9: storage is sized by coef_period (= coefficients.shape[0]),
     * not the axis-side intervals — the two are independent integers. */
    int total_coefs_floats = 0;
    [[unroll]] for (int d = 0; d < NDIM; d++) {
        total_coefs_floats += meta.coef_period[d] * meta.order[d] * meta.degp1[d];
    }

    /* Cooperative load: every thread strides through coefs, staging
     * into smem. Once. The grid-stride outer loop reuses the cache
     * across all subsequent chunks for this WG. */
    if (USE_SMEM) {
        for (uint i = tid; i < uint(total_coefs_floats); i += WG_SIZE) {
            smem[i] = coefs[i];
        }
        barrier();
        memoryBarrierShared();
    }

  for (uint chunk_base = gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base += grid_stride) {

    /* Pure sequential iteration. Sample layout in `x` is the
     * caller's choice (typically histogram → `permute` into sort
     * order before invoking apply); the shader just walks `x` in
     * order. `sn_k` is kept around (rather than collapsed to a
     * per-lane `sn`) because the downstream chunk loops read it
     * across all k slots after the encode/validate block. */
    uint  sn_k   [TILE_K];
    bool  valid  [TILE_K];
    bool  in_range[TILE_K];
    int   ix_int [TILE_K][NDIM];
    float ix_frac[TILE_K][NDIM];

    /* Every per-sample value below is defined for every k, valid or not:
     * NVIDIA's compiler has produced wrong adjoints from undefined values in
     * masked-off samples (reachable with TILE_K 3-5, or 2 at WG 256). */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        sn_k[k]  = chunk_base + uint(k) * LANES_WG + tid / SPLIT_CS;
        valid[k] = in_range[k] = (int(sn_k[k]) < meta.n_samples);
        [[unroll]] for (int d = 0; d < NDIM; d++) { ix_int[k][d] = 0; ix_frac[k][d] = 0.0; }
    }

    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!valid[k]) continue;
        uint sn = sn_k[k];
        [[unroll]] for (int d = 0; d < NDIM; d++) {
            float xv = x[sn * uint(NDIM) + uint(d)];
            if (isnan(xv)) { valid[k] = false; break; }
            float ipart = floor(xv);
            ix_int [k][d] = int(ipart);
            ix_frac[k][d] = xv - ipart;
            /* v9 Phase 3 / 4: no integer bounds check. ix_int can be any
             * non-negative int — the v5 inner-loop wraps independently
             * mod coef_period, mod table_period, and mod primal_extent.
             * NaN remains the canonical skip sentinel. */
        }
    }

    if (IS_ADJOINT == 0) {
        /* Forward, K-wide. Chunks-outer / combo-inner. */
        /* v9 Phase 4: p_off_base now uses coef_row (= positive_modulo
         * of ix_int over coef_period) instead of ix_int directly —
         * coef_period and primal_extent are independent integers and
         * the coefficient row is indexed mod coef_period (= shape[0]
         * of the coefficients tensor). Under default LOOKBACK
         * (coef_period = primal_extent and ix_int already in
         * [0, primal_extent)), the wrap is a no-op. */
        int p_off_base[TILE_K][NDIM];
        [[unroll]] for (int d = 0; d < NDIM; d++) {
            int order_d  = meta.order      [d];
            int degp1_d  = meta.degp1      [d];
            int co_d     = meta.coef_offset[d];
            int cper_d   = meta.coef_period[d];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                int coef_row = positive_modulo(ix_int[k][d], cper_d);
                p_off_base[k][d] = co_d + coef_row * order_d * degp1_d;
            }
        }
        float w0c[TILE_K][DIM0_CACHE_MAX];      /* DIM0_CACHE: this lane's dim-0 factors, */
        int   p0c[TILE_K][DIM0_CACHE_MAX];      /* i0 = st0 + j * COMBO_SPLIT0 */
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
                w0c[k][j] = 0.0; p0c[k][j] = 0;
                if (valid[k])
                    dim_factor(0, st0 + j * COMBO_SPLIT0, ix_int[k][0], ix_frac[k][0],
                               p_off_base[k][0], w0c[k][j], p0c[k][j]);
            }
        }

        /* Channel chunks go round-robin over gl_WorkGroupID.y (the host
         * dispatches y > 1 only when samples alone underfill the GPU); the
         * tail chunk belongs to the y it would come next to. */
        int n_full_chunks = meta.n_channels / MAX_CACHED_CH;
        int tail_start    = n_full_chunks * MAX_CACHED_CH;
        int tail          = meta.n_channels - tail_start;

        /* --- PROLOGUE: full chunks. Register tier holds the first
         * MAX_REGISTER_CH channels per chunk (vec4-chunk I/O for
         * 128-bit LDG/STG); the SMEM tier overflow handles the next
         * MAX_SMEM_CH channels. Spec-const guards fold the empty tier
         * out at pipeline-compile time. */
        [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                     chunk += int(gl_NumWorkGroups.y)) {
            int ch_base = chunk * MAX_CACHED_CH;
            float acc[TILE_K][MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1];

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (OVERWRITE != 0 || split_slot != 0) {  /* start from zero: accumulate=False, or a
                                                            * COMBO_SPLIT slot other than 0 */
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                    }
                    continue;
                }
                if (!valid[k]) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                    }
                    continue;
                }
                uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int q = 0; q < MAX_REGISTER_CH / 4; q++) {
                        uint off = uint(q * 4);
                        vec4 v = vec4(dual[dual_base + off],
                                      dual[dual_base + off + 1u],
                                      dual[dual_base + off + 2u],
                                      dual[dual_base + off + 3u]);
                        acc[k][q*4+0] = v.x;
                        acc[k][q*4+1] = v.y;
                        acc[k][q*4+2] = v.z;
                        acc[k][q*4+3] = v.w;
                    }
                    [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                        acc[k][ci] = dual[dual_base + uint(ci)];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                    }
                }
            }

            /* Four-level combo loop: dims >= 3 (odometer), dim 2, dim 1, dim 0.
             * Each level's factor is evaluated once per step of its own loop
             * and multiplied into the product of the levels outside it, and
             * dim 0 comes from DIM0_CACHE or is evaluated innermost (4D,
             * order 4: 84 evaluations of dims >= 1 per sample; per combo it
             * would be 192). Levels past NDIM fold to one pass; COMBO_SPLIT1
             * lanes step dim 1 from st1. */
            int o012     = meta.order[0] * meta.order[1] * meta.order[2];
            int n1       = (NDIM <= 1) ? 1 : meta.order[1] / COMBO_SPLIT1;           /* dim-1 steps per lane */
            int n2       = (NDIM <= 2) ? 1 : meta.order[2];
            int n_outer3 = (NDIM <= 3) ? 1 : (o012 > 0 ? meta.num_combos / o012 : 0);  /* combos of dims >= 3 */
            int idx_d[NDIM];
            [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

            [[loop]] for (int o3 = 0; o3 < n_outer3; o3++) {
              float w3[TILE_K];
              int   p3[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  w3[k] = 1.0; p3[k] = 0;
                  if (!valid[k]) continue;
                  [[unroll]] for (int d = 3; d < NDIM; d++) {
                      float w; int pd;
                      dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                      w3[k] *= w;
                      p3[k] += pd;
                  }
              }
              [[loop]] for (int c2 = 0; c2 < n2; c2++) {
                float w2[TILE_K];
                int   p2[TILE_K];
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    w2[k] = w3[k]; p2[k] = p3[k];
                    if (NDIM <= 2 || !valid[k]) continue;
                    float w; int pd;
                    dim_factor(DIM2, c2, ix_int[k][DIM2], ix_frac[k][DIM2], p_off_base[k][DIM2], w, pd);
                    w2[k] = w * w3[k];
                    p2[k] = pd + p3[k];
                }
                [[loop]] for (int c1 = 0; c1 < n1; c1++) {
                  int i1 = st1 + c1 * COMBO_SPLIT1;
                  float wrest[TILE_K];
                  int   prest[TILE_K];
                  [[unroll]] for (int k = 0; k < TILE_K; k++) {
                      wrest[k] = w2[k]; prest[k] = p2[k];
                      if (NDIM == 1 || !valid[k]) continue;
                      float w; int pd;
                      dim_factor(DIM1, i1, ix_int[k][DIM1], ix_frac[k][DIM1], p_off_base[k][DIM1], w, pd);
                      wrest[k] = w * w2[k];
                      prest[k] = pd + p2[k];
                  }
                  /* With DIM0_CACHE the runtime loop makes one pass and the
                   * unrolled one reads the cache at constant j. */
                  [[loop]] for (int i0b = st0; i0b < meta.order[0]; i0b += COMBO_SPLIT0 * I0_UNROLL)
                  [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
                    int i0 = i0b + j * COMBO_SPLIT0;
                    float weight[TILE_K];
                    int   prim  [TILE_K];
                    [[unroll]] for (int k = 0; k < TILE_K; k++) {
                        weight[k] = 1.0; prim[k] = 0;
                        if (!valid[k]) continue;
                        float w; int pd;
                        if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                        else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                        weight[k] = w * wrest[k];
                        prim[k]   = pd + prest[k];
                    }

                    [[unroll]] for (int k = 0; k < TILE_K; k++) {
                        if (!valid[k]) continue;
                        uint primal_base = uint(prim[k]) + uint(ch_base);
                        if (MAX_REGISTER_CH > 0) {
                            [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                                acc[k][ci] += read_primal(primal_base + uint(ci)) * weight[k];
                            }
                        }
                        if (MAX_SMEM_CH > 0) {
                            [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                                ACC_SM(k, si) += read_primal(primal_base + uint(MAX_REGISTER_CH + si)) * weight[k];
                            }
                        }
                    }

                  }
                }
              }
              [[unroll]] for (int d = 3; d < NDIM; d++) {
                  idx_d[d]++;
                  if (idx_d[d] < meta.order[d]) break;
                  idx_d[d] = 0;
              }
            }

            if (COAL_ST) {
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) STAGE(k, ci) = acc[k][ci];
                    STAGE(k, MAX_CACHED_CH) = (valid[k] || (OVERWRITE != 0 && in_range[k])) ? 1.0 : 0.0;
                }
                stage_store(chunk_base, ch_base, MAX_CACHED_CH);
            } else
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!(valid[k] || (OVERWRITE != 0 && in_range[k]))) continue;
                uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int q = 0; q < MAX_REGISTER_CH / 4; q++) {
                        uint off = uint(q * 4);
                        dual[dual_base + off]      = acc[k][q*4+0];
                        dual[dual_base + off + 1u] = acc[k][q*4+1];
                        dual[dual_base + off + 2u] = acc[k][q*4+2];
                        dual[dual_base + off + 3u] = acc[k][q*4+3];
                    }
                    [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                        dual[dual_base + uint(ci)] = acc[k][ci];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        dual[dual_base + uint(MAX_REGISTER_CH + si)] = ACC_SM(k, si);
                    }
                }
            }
        }

        /* --- EPILOGUE: at most one partial chunk, with break at `tail`. */
        if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
            int ch_base = tail_start;
            float acc[TILE_K][MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1];

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (OVERWRITE != 0 || split_slot != 0) {  /* start from zero: accumulate=False, or a
                                                            * COMBO_SPLIT slot other than 0 */
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                    }
                    continue;
                }
                if (!valid[k]) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) acc[k][ci] = 0.0;
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                    }
                    continue;
                }
                uint dual_base = sn_k[k] * uint(meta.n_channels);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        acc[k][ci] = 0.0;
                        if (ci < tail) acc[k][ci] = dual[dual_base + uint(ch_base + ci)];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        if (MAX_REGISTER_CH + si >= tail) break;
                        ACC_SM(k, si) = dual[dual_base + uint(ch_base + MAX_REGISTER_CH + si)];
                    }
                }
            }

            /* Four-level combo loop: dims >= 3 (odometer), dim 2, dim 1, dim 0.
             * Each level's factor is evaluated once per step of its own loop
             * and multiplied into the product of the levels outside it, and
             * dim 0 comes from DIM0_CACHE or is evaluated innermost (4D,
             * order 4: 84 evaluations of dims >= 1 per sample; per combo it
             * would be 192). Levels past NDIM fold to one pass; COMBO_SPLIT1
             * lanes step dim 1 from st1. */
            int o012     = meta.order[0] * meta.order[1] * meta.order[2];
            int n1       = (NDIM <= 1) ? 1 : meta.order[1] / COMBO_SPLIT1;           /* dim-1 steps per lane */
            int n2       = (NDIM <= 2) ? 1 : meta.order[2];
            int n_outer3 = (NDIM <= 3) ? 1 : (o012 > 0 ? meta.num_combos / o012 : 0);  /* combos of dims >= 3 */
            int idx_d[NDIM];
            [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

            [[loop]] for (int o3 = 0; o3 < n_outer3; o3++) {
              float w3[TILE_K];
              int   p3[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  w3[k] = 1.0; p3[k] = 0;
                  if (!valid[k]) continue;
                  [[unroll]] for (int d = 3; d < NDIM; d++) {
                      float w; int pd;
                      dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                      w3[k] *= w;
                      p3[k] += pd;
                  }
              }
              [[loop]] for (int c2 = 0; c2 < n2; c2++) {
                float w2[TILE_K];
                int   p2[TILE_K];
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    w2[k] = w3[k]; p2[k] = p3[k];
                    if (NDIM <= 2 || !valid[k]) continue;
                    float w; int pd;
                    dim_factor(DIM2, c2, ix_int[k][DIM2], ix_frac[k][DIM2], p_off_base[k][DIM2], w, pd);
                    w2[k] = w * w3[k];
                    p2[k] = pd + p3[k];
                }
                [[loop]] for (int c1 = 0; c1 < n1; c1++) {
                  int i1 = st1 + c1 * COMBO_SPLIT1;
                  float wrest[TILE_K];
                  int   prest[TILE_K];
                  [[unroll]] for (int k = 0; k < TILE_K; k++) {
                      wrest[k] = w2[k]; prest[k] = p2[k];
                      if (NDIM == 1 || !valid[k]) continue;
                      float w; int pd;
                      dim_factor(DIM1, i1, ix_int[k][DIM1], ix_frac[k][DIM1], p_off_base[k][DIM1], w, pd);
                      wrest[k] = w * w2[k];
                      prest[k] = pd + p2[k];
                  }
                  /* With DIM0_CACHE the runtime loop makes one pass and the
                   * unrolled one reads the cache at constant j. */
                  [[loop]] for (int i0b = st0; i0b < meta.order[0]; i0b += COMBO_SPLIT0 * I0_UNROLL)
                  [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
                    int i0 = i0b + j * COMBO_SPLIT0;
                    float weight[TILE_K];
                    int   prim  [TILE_K];
                    [[unroll]] for (int k = 0; k < TILE_K; k++) {
                        weight[k] = 1.0; prim[k] = 0;
                        if (!valid[k]) continue;
                        float w; int pd;
                        if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                        else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                        weight[k] = w * wrest[k];
                        prim[k]   = pd + prest[k];
                    }

                    [[unroll]] for (int k = 0; k < TILE_K; k++) {
                        if (!valid[k]) continue;
                        uint primal_base = uint(prim[k]) + uint(ch_base);
                        if (MAX_REGISTER_CH > 0) {
                            [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                                if (ci >= tail) break;
                                acc[k][ci] += read_primal(primal_base + uint(ci)) * weight[k];
                            }
                        }
                        if (MAX_SMEM_CH > 0) {
                            [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                                if (MAX_REGISTER_CH + si >= tail) break;
                                ACC_SM(k, si) += read_primal(primal_base + uint(MAX_REGISTER_CH + si)) * weight[k];
                            }
                        }
                    }

                  }
                }
              }
              [[unroll]] for (int d = 3; d < NDIM; d++) {
                  idx_d[d]++;
                  if (idx_d[d] < meta.order[d]) break;
                  idx_d[d] = 0;
              }
            }

            if (COAL_ST) {
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) STAGE(k, ci) = acc[k][ci];
                    STAGE(k, MAX_CACHED_CH) = (valid[k] || (OVERWRITE != 0 && in_range[k])) ? 1.0 : 0.0;
                }
                stage_store(chunk_base, ch_base, tail);
            } else
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!(valid[k] || (OVERWRITE != 0 && in_range[k]))) continue;
                uint dual_base = sn_k[k] * uint(meta.n_channels);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                        if (ci >= tail) break;
                        dual[dual_base + uint(ch_base + ci)] = acc[k][ci];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        if (MAX_REGISTER_CH + si >= tail) break;
                        dual[dual_base + uint(ch_base + MAX_REGISTER_CH + si)] = ACC_SM(k, si);
                    }
                }
            }
        }
    } else {
        /* Adjoint, K-wide. */
        /* v9 Phase 4: p_off_base now uses coef_row (= positive_modulo
         * of ix_int over coef_period) instead of ix_int directly —
         * coef_period and primal_extent are independent integers and
         * the coefficient row is indexed mod coef_period (= shape[0]
         * of the coefficients tensor). Under default LOOKBACK
         * (coef_period = primal_extent and ix_int already in
         * [0, primal_extent)), the wrap is a no-op. */
        int p_off_base[TILE_K][NDIM];
        [[unroll]] for (int d = 0; d < NDIM; d++) {
            int order_d  = meta.order      [d];
            int degp1_d  = meta.degp1      [d];
            int co_d     = meta.coef_offset[d];
            int cper_d   = meta.coef_period[d];
            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                int coef_row = positive_modulo(ix_int[k][d], cper_d);
                p_off_base[k][d] = co_d + coef_row * order_d * degp1_d;
            }
        }
        float w0c[TILE_K][DIM0_CACHE_MAX];      /* DIM0_CACHE: dim-0 factors, i0 = j */
        int   p0c[TILE_K][DIM0_CACHE_MAX];
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            [[unroll]] for (int j = 0; j < DIM0_CACHE; j++) {
                w0c[k][j] = 0.0; p0c[k][j] = 0;
                if (valid[k])
                    dim_factor(0, j, ix_int[k][0], ix_frac[k][0], p_off_base[k][0],
                               w0c[k][j], p0c[k][j]);
            }
        }

#ifdef SG_GROUP
        /* Classify the group (see scatter_group). Every input is a subgroup
         * reduction, so `grp` is subgroup-uniform. Addresses depend on a
         * sample only through its cell, so equal cells mean equal addresses
         * for every combo. */
        int  grp    = GRP_MIXED;
        uint lead_a = 0u, lead_b = 0u;
        uint inA = 0u, inB = 0u;
        [[unroll]] for (int k = 0; k < TILE_K; k++) if (valid[k]) inA |= 1u << uint(k);
        if (CLUSTER_ADD != 0) {
            bool any_valid = false;
            [[unroll]] for (int k = 0; k < TILE_K; k++) any_valid = any_valid || valid[k];
            bool one = subgroupAny(any_valid);
            if (one) {
                [[unroll]] for (int d = 0; d < NDIM; d++) {
                    int mn = 0x7fffffff, mx = -0x7fffffff - 1;
                    [[unroll]] for (int k = 0; k < TILE_K; k++)
                        if (valid[k]) { mn = min(mn, ix_int[k][d]); mx = max(mx, ix_int[k][d]); }
                    bool eq = subgroupMin(mn) == subgroupMax(mx);
                    one = one && eq;
                }
                /* Leader: the lowest lane holding a valid sample. A is its
                 * first valid sample's cell. */
                lead_a = subgroupBallotFindLSB(subgroupBallot(any_valid));
                if (one) {
                    grp = GRP_ONE;
                } else {
                    int kf = -1;
                    [[unroll]] for (int k = TILE_K - 1; k >= 0; k--) if (valid[k]) kf = k;
                    [[unroll]] for (int d = 0; d < NDIM; d++) {
                        int ixl = 0;
                        [[unroll]] for (int k = 0; k < TILE_K; k++) if (k == kf) ixl = ix_int[k][d];
                        int ixa = subgroupShuffle(ixl, lead_a);
                        [[unroll]] for (int k = 0; k < TILE_K; k++) if (ix_int[k][d] != ixa) inA &= ~(1u << uint(k));
                    }
                    bool any_b = false;
                    [[unroll]] for (int k = 0; k < TILE_K; k++) {
                        if (valid[k] && !MBIT(inA, k)) inB |= 1u << uint(k);
                        any_b = any_b || MBIT(inB, k);
                    }
                    bool two = true;
                    [[unroll]] for (int d = 0; d < NDIM; d++) {
                        int mn = 0x7fffffff, mx = -0x7fffffff - 1;
                        [[unroll]] for (int k = 0; k < TILE_K; k++)
                            if (MBIT(inB, k)) { mn = min(mn, ix_int[k][d]); mx = max(mx, ix_int[k][d]); }
                        bool eq = subgroupMin(mn) == subgroupMax(mx);
                        two = two && eq;
                    }
                    lead_b = subgroupBallotFindLSB(subgroupBallot(any_b));
                    if (two) grp = GRP_TWO;
                }
            }
        }
#endif

        int n_full_chunks = meta.n_channels / MAX_CACHED_CH;
        int tail_start    = n_full_chunks * MAX_CACHED_CH;
        int tail          = meta.n_channels - tail_start;

        /* --- PROLOGUE: full chunks, layered reg+SMEM. dv now lives
         * in the register tier (`float dv[][]`) for the first
         * MAX_REGISTER_CH channels; the SMEM tier picks up the rest. */
        [[loop]] for (int chunk = int(gl_WorkGroupID.y); chunk < n_full_chunks;
                     chunk += int(gl_NumWorkGroups.y)) {
            int ch_base = chunk * MAX_CACHED_CH;
            float dv[TILE_K][DV_N];

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                if (!valid[k]) {
                    [[unroll]] for (int ci = 0; ci < DV_N; ci++) dv[k][ci] = 0.0;
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) ACC_SM(k, si) = 0.0;
                    }
                    continue;
                }
                uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
                if (MAX_REGISTER_CH > 0) {
                    [[unroll]] for (int q = 0; q < MAX_REGISTER_CH / 4; q++) {
                        uint off = uint(q * 4);
                        vec4 v = vec4(dual[dual_base + off],
                                      dual[dual_base + off + 1u],
                                      dual[dual_base + off + 2u],
                                      dual[dual_base + off + 3u]);
                        dv[k][q*4+0] = v.x;
                        dv[k][q*4+1] = v.y;
                        dv[k][q*4+2] = v.z;
                        dv[k][q*4+3] = v.w;
                    }
                    [[unroll]] for (int ci = (MAX_REGISTER_CH / 4) * 4; ci < MAX_REGISTER_CH; ci++) {
                        dv[k][ci] = dual[dual_base + uint(ci)];
                    }
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                    }
                }
            }

            /* Two-level combo loop: dims >= 1 change only once per
             * order[0] combos, so their factors are evaluated in the outer
             * loop and only dim 0 per inner iteration (4D, order 4: 448
             * factor evaluations per sample instead of 1024). NDIM == 1
             * folds the outer loop to a single pass. The forward's four
             * levels are not used here: extra loop levels cost the 1D
             * adjoint, and other shapes tripped the NVIDIA grouped-scatter
             * fault (TUNING §1.11, §2.5). */
            int n_outer = (NDIM == 1) ? 1
                        : (meta.order[0] > 0 ? meta.num_combos / meta.order[0] : 0);
            int idx_d[NDIM];
            [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

            [[loop]] for (int o = 0; o < n_outer; o++) {
              float wrest[TILE_K];
              int   prest[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  wrest[k] = 1.0; prest[k] = 0;
                  if (!valid[k]) continue;
                  [[unroll]] for (int d = 1; d < NDIM; d++) {
                      float w; int pd;
                      dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                      wrest[k] *= w;
                      prest[k] += pd;
                  }
              }
              [[loop]] for (int i0b = 0; i0b < meta.order[0]; i0b += I0_UNROLL)   /* see forward */
              [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
                int i0 = i0b + j;
                float weight[TILE_K];
                int   prim  [TILE_K];
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    weight[k] = 1.0; prim[k] = 0;
                    if (!valid[k]) continue;
                    float w; int pd;
                    if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                    else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                    weight[k] = w * wrest[k];
                    prim[k]   = pd + prest[k];
                }

                /* No `continue` for invalid lanes: lane_add may run subgroup
                 * ops (uniform control flow) and takes `active` to mask
                 * inactive lanes. prim[k]/weight[k]/dv[k] are harmless
                 * garbage when !valid[k] — the callee neutralizes them via
                 * `active`. */
#ifdef SG_GROUP
                if (grp != GRP_MIXED) {
                    scatter_group(uint(ch_base), MAX_CACHED_CH, dv, weight, prim, inA, inB,
                                  grp == GRP_TWO, lead_a, lead_b, sg_full);
                } else
#endif
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    bool active_k    = valid[k];
                    uint primal_base = uint(prim[k]) + uint(ch_base);
                    if (MAX_REGISTER_CH > 0) {
                        [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                            lane_add(primal_base + uint(ci), dv[k][ci] * weight[k], active_k);
                        }
                    }
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                            lane_add(primal_base + uint(MAX_REGISTER_CH + si),
                                     ACC_SM(k, si) * weight[k], active_k);
                        }
                    }
                }

              }
              [[unroll]] for (int d = 1; d < NDIM; d++) {
                  idx_d[d]++;
                  if (idx_d[d] < meta.order[d]) break;
                  idx_d[d] = 0;
              }
            }
        }

        /* --- EPILOGUE: at most one partial chunk, with break at `tail`. */
        if (tail > 0 && int(gl_WorkGroupID.y) == n_full_chunks % int(gl_NumWorkGroups.y)) {
            int ch_base = tail_start;
            float dv[TILE_K][DV_N];

            [[unroll]] for (int k = 0; k < TILE_K; k++) {
                uint dual_base = sn_k[k] * uint(meta.n_channels) + uint(ch_base);
                [[unroll]] for (int ci = 0; ci < DV_N; ci++) {
                    dv[k][ci] = 0.0;
                    if (valid[k] && ci < MAX_REGISTER_CH && ci < tail)
                        dv[k][ci] = dual[dual_base + uint(ci)];
                }
                if (MAX_SMEM_CH > 0) {
                    [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                        ACC_SM(k, si) = 0.0;
                        if (valid[k] && MAX_REGISTER_CH + si < tail)
                            ACC_SM(k, si) = dual[dual_base + uint(MAX_REGISTER_CH + si)];
                    }
                }
            }

            /* Two-level combo loop: dims >= 1 change only once per
             * order[0] combos, so their factors are evaluated in the outer
             * loop and only dim 0 per inner iteration (4D, order 4: 448
             * factor evaluations per sample instead of 1024). NDIM == 1
             * folds the outer loop to a single pass. The forward's four
             * levels are not used here: extra loop levels cost the 1D
             * adjoint, and other shapes tripped the NVIDIA grouped-scatter
             * fault (TUNING §1.11, §2.5). */
            int n_outer = (NDIM == 1) ? 1
                        : (meta.order[0] > 0 ? meta.num_combos / meta.order[0] : 0);
            int idx_d[NDIM];
            [[unroll]] for (int d = 0; d < NDIM; d++) idx_d[d] = 0;

            [[loop]] for (int o = 0; o < n_outer; o++) {
              float wrest[TILE_K];
              int   prest[TILE_K];
              [[unroll]] for (int k = 0; k < TILE_K; k++) {
                  wrest[k] = 1.0; prest[k] = 0;
                  if (!valid[k]) continue;
                  [[unroll]] for (int d = 1; d < NDIM; d++) {
                      float w; int pd;
                      dim_factor(d, idx_d[d], ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
                      wrest[k] *= w;
                      prest[k] += pd;
                  }
              }
              [[loop]] for (int i0b = 0; i0b < meta.order[0]; i0b += I0_UNROLL)   /* see forward */
              [[unroll]] for (int j = 0; j < I0_UNROLL; j++) {
                int i0 = i0b + j;
                float weight[TILE_K];
                int   prim  [TILE_K];
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    weight[k] = 1.0; prim[k] = 0;
                    if (!valid[k]) continue;
                    float w; int pd;
                    if (DIM0_CACHE > 0) { w = w0c[k][j]; pd = p0c[k][j]; }
                    else dim_factor(0, i0, ix_int[k][0], ix_frac[k][0], p_off_base[k][0], w, pd);
                    weight[k] = w * wrest[k];
                    prim[k]   = pd + prest[k];
                }

                /* As above: uniform-control-flow scatter. The `ci >= tail`
                 * breaks are subgroup-uniform (tail = n_channels - tail_start
                 * is uniform), so they stay convergent across the warp. */
#ifdef SG_GROUP
                if (grp != GRP_MIXED) {
                    scatter_group(uint(ch_base), tail, dv, weight, prim, inA, inB,
                                  grp == GRP_TWO, lead_a, lead_b, sg_full);
                } else
#endif
                [[unroll]] for (int k = 0; k < TILE_K; k++) {
                    bool active_k    = valid[k];
                    uint primal_base = uint(prim[k]) + uint(ch_base);
                    if (MAX_REGISTER_CH > 0) {
                        [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
                            if (ci >= tail) break;
                            lane_add(primal_base + uint(ci), dv[k][ci] * weight[k], active_k);
                        }
                    }
                    if (MAX_SMEM_CH > 0) {
                        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
                            if (MAX_REGISTER_CH + si >= tail) break;
                            lane_add(primal_base + uint(MAX_REGISTER_CH + si),
                                     ACC_SM(k, si) * weight[k], active_k);
                        }
                    }
                }

              }
              [[unroll]] for (int d = 1; d < NDIM; d++) {
                  idx_d[d]++;
                  if (idx_d[d] < meta.order[d]) break;
                  idx_d[d] = 0;
              }
            }
        }
    }
  } /* end grid-stride for */
}
