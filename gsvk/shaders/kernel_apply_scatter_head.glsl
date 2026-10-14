/* gsvk scatter, declarations: the adjoint aggregator spec constants, the
 * per-sample layout constants and the scattered-to buffer at binding 1.
 * Shared by the apply adjoint and the scatter (kernel_scatter), which
 * include it right after kernel_apply_common.glsl and declare their own
 * binding 2 next; kernel_apply_scatter.glsl follows. Textual include: the
 * apply adjoint builds to the same SPIR-V as when this text was inline. */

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

/* The sample a lane holds in slot k, for kernel_apply_samples.glsl in
 * main() (chunk_base, tid). */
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
