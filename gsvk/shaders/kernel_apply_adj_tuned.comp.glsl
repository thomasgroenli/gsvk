/* gsvk apply, adjoint: primal (+)= A(x)^T dual, scattered with atomics.
 * Declarations and helpers shared with the forward are in
 * kernel_apply_common.glsl.
 *
 * Builds (scripts/build_shaders.py): with -DUSE_ATOMIC_FLOAT (_af) the
 * scatter is a single atomicAdd(float); without it, an atomicCompSwap
 * loop on a uint-aliased primal buffer. -DSG_GROUP (_grp) adds the grouped
 * scatter (subgroup shuffle and ballot); -DNO_SUBGROUP (_nosg) declares no
 * GroupNonUniform capability. The host picks the first build the device
 * supports: _grp, plain, _nosg. */
#version 460
#extension GL_GOOGLE_include_directive : require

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

#include "kernel_apply_common.glsl"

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

/* SG_FULL (grouped builds, with CLUSTER_ADD): the host dispatches whole
 * subgroups of at least 8 lanes (WG_SIZE a multiple of the subgroup size).
 * One- and two-cell groups then always take the four-channel trees, so in
 * a full chunk the per-channel fallback of scatter_group is empty at
 * compile time and folds away, with the convergence masks the driver
 * builds around its subgroupAdd (MATCH.ANY and VOTE per channel on NVIDIA,
 * run even when the fallback is skipped: TUNING §1.11). A subgroup that is
 * partial or narrower anyway is scattered per lane (GRP_MIXED), so results
 * never rest on the host's assumption. */
layout(constant_id = 21) const int SG_FULL = 0;

/* RUNS (grouped builds, with CLUSTER_ADD at TILE_K 1): compile the runs
 * class (GRP_RUNS). The host sets it up to a subgroup's worth of samples
 * per cell, where groups of three or more cells occur; above that it would
 * only cost registers (TUNING §1.11). */
layout(constant_id = 28) const int RUNS = 0;

/* One invocation per sample (COMBO_SPLIT is forward only). */
const uint SPLIT_CS = 1u;
const uint LANES_WG = WG_SIZE;
/* Register-tier width of the per-thread dv cache (1 when the tier is empty). */
const int DV_N = MAX_REGISTER_CH > 0 ? MAX_REGISTER_CH : 1;
/* Bit K of mask M. Group membership (inA / inB) is a bitmask rather than
 * bool[TILE_K]: NVIDIA 595.91 has read a stale inB[0] in the two-cell test
 * (three samples in one subgroup, the leader's first sample in slot 1) and
 * scattered a sample to another cell; as bitmasks the same code is exact. */
#define MBIT(M, K) ((((M) >> uint(K)) & 1u) != 0u)

#ifdef USE_ATOMIC_FLOAT
layout(set = 0, binding = 1, std430) buffer PrimalBuffer { float primal[]; };
#else
layout(set = 0, binding = 1, std430) buffer PrimalBuffer { uint  primalU[]; };
#endif
layout(set = 0, binding = 2, std430) readonly buffer DualBuffer   { float dual[];       };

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
#else
void atomic_add_primal(uint idx, float val) {
    atomicAdd(primal[idx], val);
}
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
 * together and the inner subgroupAdd / subgroupElect stay convergent.
 *
 * NVIDIA 595.91 can return the vote mask from both subgroupMin and
 * subgroupMax (see the classification in main), which makes amin == amax
 * for any addresses. Without shuffle this module has no masked way to
 * fetch the leader's address instead, so the host keeps CLUSTER_ADD off
 * for it on NVIDIA (knobs.cluster_add_allowed, TUNING §1.11). */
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
const int GRP_MIXED = 0, GRP_ONE = 1, GRP_TWO = 2, GRP_RUNS = 3;
/* Most runs for which GRP_RUNS beats per-lane atomics, for S lanes. */
#ifndef RUNS_MAX
#define RUNS_MAX(S) ((S) * 3u / 4u)
#endif
const int QUADS = MAX_REGISTER_CH / 4;
/* A sample's cell key for the classification: the active dims' intervals,
 * then the order-1 dims' combined offset when there are any. `d` is a
 * compile-time constant at every use. */
const int N_CELL_KEY = NACT < NDIM ? NACT + 1 : NACT;
#define CELL_KEY(K, D) ((D) < NACT ? ix_int[K][min(D, NACT - 1)] : p_tail[K])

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

    /* Under SG_FULL every classified group is full and >= 8 lanes wide. */
    int nq = (SG_FULL != 0 || (sg_full && S >= (two ? 8u : 4u))) ? min(QUADS, nch / 4) : 0;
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

#ifdef SG_GROUP
/* GRP_RUNS (TILE_K 1): a sorted mixed group's samples form runs of equal
 * cell keys, one run per cell, and every combo gives a run one address. A
 * segmented scan sums each run into its last lane, which issues the run's
 * atomic: one atomic per run instead of one per lane. run_start is the
 * lane's run's first lane. Needs a full subgroup of at most 32 lanes. */
float run_sum(float v, uint run_start) {
    uint lane = gl_SubgroupInvocationID;
    for (uint off = 1u; off < gl_SubgroupSize; off <<= 1) {
        float u = subgroupShuffle(v, lane >= off ? lane - off : lane);
        if (lane >= run_start + off) v += u;
    }
    return v;
}

/* One combo's scatter for a GRP_RUNS group: `nch` channels from ch_base.
 * `lane_valid` is the lane's sample being valid; an invalid lane is a run of
 * its own and adds nothing. */
void scatter_runs(uint ch_base, int nch, float dv[TILE_K][DV_N], float weight[TILE_K],
                  int prim[TILE_K], bool lane_valid, uint run_start, bool run_tail) {
    const uint tid = gl_LocalInvocationID.x;  /* ACC_SM */
    uint p = uint(prim[0]) + ch_base;
    bool issue = run_tail && lane_valid;
    if (MAX_REGISTER_CH > 0) {
        [[unroll]] for (int ci = 0; ci < MAX_REGISTER_CH; ci++) {
            if (ci >= nch) break;
            float t = run_sum(lane_valid ? dv[0][ci] * weight[0] : 0.0, run_start);
            if (issue) atomic_add_primal(p + uint(ci), t);
        }
    }
    if (MAX_SMEM_CH > 0) {
        [[unroll]] for (int si = 0; si < MAX_SMEM_CH; si++) {
            if (MAX_REGISTER_CH + si >= nch) break;
            float t = run_sum(lane_valid ? ACC_SM(0, si) * weight[0] : 0.0, run_start);
            if (issue) atomic_add_primal(p + uint(MAX_REGISTER_CH + si), t);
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

void main() {
    /* Grid-stride loop: each WG processes its assigned chunk
     *   wg_base = gl_WorkGroupID.x * chunk_size,
     * then advances by grid_stride = gl_NumWorkGroups.x *
     * chunk_size each iteration until the workload is exhausted. */
    const uint chunk_size  = LANES_WG * uint(TILE_K);
    const uint grid_stride = gl_NumWorkGroups.x * chunk_size;
    const uint tid         = gl_LocalInvocationID.x;
#ifdef SG_GROUP
    /* Full subgroup (every lane present): the transposed trees need it. A
     * workgroup size that is not a multiple of the subgroup size leaves a
     * partial last subgroup. Evaluated here, in uniform control flow. */
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
#endif
    stage_coefs(tid);

  for (uint chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : gl_WorkGroupID.x * chunk_size;
       chunk_base < uint(meta.n_samples);
       chunk_base = (QUEUE != 0) ? queue_next(chunk_size) : chunk_base + grid_stride) {

#ifdef SG_GROUP
/* With CLUSTER_ADD a lane's TILE_K samples are adjacent, so a subgroup holds
 * TILE_K x its size consecutive samples: a K=2 subgroup spans 64 samples
 * rather than two runs a workgroup apart, and classifies as one or two
 * cells from about 64 samples per cell (TUNING §1.1). */
#define SAMPLE_OF(k) (CLUSTER_ADD != 0 ? chunk_base + tid * uint(TILE_K) + uint(k) \
                                       : chunk_base + uint(k) * LANES_WG + tid)
#else
#define SAMPLE_OF(k) (chunk_base + uint(k) * LANES_WG + tid)
#endif
#include "kernel_apply_samples.glsl"

    /* Adjoint, K-wide. */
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
    /* Classify the group (see scatter_group). Every branch condition is a
     * vote, so `grp` is subgroup-uniform. Addresses depend on a sample only
     * through its active dims' intervals and its order-1 dims' combined
     * offset p_tail (cell_key), so equal keys mean equal addresses for every
     * combo. Samples in different cells whose order-1 dims wrap to the same
     * offset share a group too.
     *
     * Cells are compared with the leader's (shuffle) and the per-lane
     * results combined with subgroupAll; no subgroupMin / subgroupMax.
     * NVIDIA 595.91 lowers those to a helper whose REDUX fast path it can
     * guard with a caller predicate (UP3 encoded as P3): the helper then
     * returns the vote mask as both min and max, every cell test passes and
     * a two-cell group is scattered as one (TUNING §1.11). */
    int  grp    = GRP_MIXED;
    uint lead_a = 0u, lead_b = 0u;
    uint inA = 0u, inB = 0u;
    [[unroll]] for (int k = 0; k < TILE_K; k++) if (valid[k]) inA |= 1u << uint(k);
    /* Under SG_FULL a partial or narrow subgroup stays GRP_MIXED. */
    if (CLUSTER_ADD != 0 && (SG_FULL == 0 || (sg_full && gl_SubgroupSize >= 8u))) {
        bool any_valid = false;
        [[unroll]] for (int k = 0; k < TILE_K; k++) any_valid = any_valid || valid[k];
        if (subgroupAny(any_valid)) {
            /* Leader: the lowest lane holding a valid sample. A is its
             * first valid sample's cell; inA keeps the valid samples in it. */
            lead_a = subgroupBallotFindLSB(subgroupBallot(any_valid));
            int kf = -1;
            [[unroll]] for (int k = TILE_K - 1; k >= 0; k--) if (valid[k]) kf = k;
            [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
                int ixl = 0;
                [[unroll]] for (int k = 0; k < TILE_K; k++) if (k == kf) ixl = CELL_KEY(k, d);
                int ixa = subgroupShuffle(ixl, lead_a);
                [[unroll]] for (int k = 0; k < TILE_K; k++) if (CELL_KEY(k, d) != ixa) inA &= ~(1u << uint(k));
            }
            [[unroll]] for (int k = 0; k < TILE_K; k++)
                if (valid[k] && !MBIT(inA, k)) inB |= 1u << uint(k);
            if (subgroupAll(inB == 0u)) {
                grp = GRP_ONE;
            } else {
                /* B: every other valid sample; one cell if they all share
                 * the cell of the B leader's first B sample. */
                lead_b = subgroupBallotFindLSB(subgroupBallot(inB != 0u));
                int kb = -1;
                [[unroll]] for (int k = TILE_K - 1; k >= 0; k--) if (MBIT(inB, k)) kb = k;
                bool same = true;
                [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
                    int ixl = 0;
                    [[unroll]] for (int k = 0; k < TILE_K; k++) if (k == kb) ixl = CELL_KEY(k, d);
                    int ixb = subgroupShuffle(ixl, lead_b);
                    [[unroll]] for (int k = 0; k < TILE_K; k++)
                        if (MBIT(inB, k) && CELL_KEY(k, d) != ixb) same = false;
                }
                if (subgroupAll(same)) grp = GRP_TWO;
            }
        }
    }
    /* A mixed group (TILE_K 1, full subgroup of at most 32 lanes) with few
     * enough runs of equal cell keys scatters one atomic per run
     * (GRP_RUNS). Every shuffle runs in uniform control flow: a lane that
     * skipped one would hand its neighbour an undefined key. */
    uint run_start = 0u;
    bool run_tail  = false;
    if (RUNS != 0 && TILE_K == 1 && CLUSTER_ADD != 0 && grp == GRP_MIXED && sg_full
        && gl_SubgroupSize <= 32u) {
        uint S = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
        uint prv = lane == 0u ? 0u : lane - 1u;
        uint prev_valid = subgroupShuffle(valid[0] ? 1u : 0u, prv);
        bool differs = false;
        [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
            int kv = CELL_KEY(0, d);
            int kp = subgroupShuffle(kv, prv);
            differs = differs || kv != kp;
        }
        bool head = lane == 0u || !valid[0] || prev_valid == 0u || differs;
        uint hb = subgroupBallot(head).x;
        if (bitCount(hb) <= RUNS_MAX(S)) {
            grp       = GRP_RUNS;
            run_start = uint(findMSB(hb & (lane == 31u ? 0xffffffffu : ((2u << lane) - 1u))));
            run_tail  = lane == S - 1u || ((hb >> (lane + 1u)) & 1u) != 0u;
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

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, as in
         * the forward: each dim is re-evaluated once per change of its index
         * (stack_dim), on top of the order-1 dims the sample loader folded.
         * Every lane steps the same combos, so the loop control around the
         * scatter's subgroup operations is subgroup-uniform. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          if (top > 1) {                   /* dim 1 wrapped: the dims above it changed too */
              [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                  if (d <= top) stack_dim(d, idx_d[d], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                                     w_tail, p_tail);
          }
          if (NACT > 1)
              stack_dim(1, idx_d[min(1, NACT - 1)], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                        w_tail, p_tail);
          float wrest[TILE_K];
          int   prest[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              wrest[k] = (NACT > 1) ? wpart[min(1, NACT - 1)][k] : w_tail[k];
              prest[k] = (NACT > 1) ? ppart[min(1, NACT - 1)][k] : p_tail[k];
          }
          [[loop]] for (int i0b = 0; i0b < meta.dim[0].order; i0b += I0_UNROLL)   /* see forward */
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
            if (grp == GRP_ONE || grp == GRP_TWO) {
                scatter_group(uint(ch_base), MAX_CACHED_CH, dv, weight, prim, inA, inB,
                              grp == GRP_TWO, lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                scatter_runs(uint(ch_base), MAX_CACHED_CH, dv, weight, prim, valid[0],
                             run_start, run_tail);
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
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d]++;
              if (idx_d[d] < meta.dim[d].order) break;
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

        /* Combo loop: an odometer over dims 1 .. NACT-1 around dim 0, as in
         * the forward: each dim is re-evaluated once per change of its index
         * (stack_dim), on top of the order-1 dims the sample loader folded.
         * Every lane steps the same combos, so the loop control around the
         * scatter's subgroup operations is subgroup-uniform. */
        int n_outer = (NACT == 1) ? 1
                    : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
        int idx_d[NACT];
        [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = 0;
        float wpart[NACT][TILE_K];
        int   ppart[NACT][TILE_K];
        int top = NACT - 1;                /* the first step evaluates dims 1 .. NACT-1 */

        [[loop]] for (int o = 0; o < n_outer; o++) {
          if (top > 1) {                   /* dim 1 wrapped: the dims above it changed too */
              [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                  if (d <= top) stack_dim(d, idx_d[d], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                                     w_tail, p_tail);
          }
          if (NACT > 1)
              stack_dim(1, idx_d[min(1, NACT - 1)], wpart, ppart, valid, ix_int, ix_frac, p_off_base,
                        w_tail, p_tail);
          float wrest[TILE_K];
          int   prest[TILE_K];
          [[unroll]] for (int k = 0; k < TILE_K; k++) {
              wrest[k] = (NACT > 1) ? wpart[min(1, NACT - 1)][k] : w_tail[k];
              prest[k] = (NACT > 1) ? ppart[min(1, NACT - 1)][k] : p_tail[k];
          }
          [[loop]] for (int i0b = 0; i0b < meta.dim[0].order; i0b += I0_UNROLL)   /* see forward */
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
            if (grp == GRP_ONE || grp == GRP_TWO) {
                scatter_group(uint(ch_base), tail, dv, weight, prim, inA, inB,
                              grp == GRP_TWO, lead_a, lead_b, sg_full);
            } else if (RUNS != 0 && grp == GRP_RUNS) {
                scatter_runs(uint(ch_base), tail, dv, weight, prim, valid[0], run_start, run_tail);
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
          [[unroll]] for (int d = 1; d < NACT; d++) {
              top = d;
              idx_d[d]++;
              if (idx_d[d] < meta.dim[d].order) break;
              idx_d[d] = 0;
          }
        }
    }
  } /* end grid-stride for */
}
