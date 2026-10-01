/* gsvk scatter, functions: the atomic add, the plain aggregator and the
 * grouped scatter (scatter_group), and lane_add. Included after
 * kernel_apply_scatter_head.glsl and the includer's binding 2. */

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
