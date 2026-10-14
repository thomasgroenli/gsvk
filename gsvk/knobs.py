"""Runtime tuning knobs (``GS_VK_TUNED_*`` environment variables).

Each knob is read once on first use and cached for the process, the
same as the C kernel's function-local statics. Defaults, ranges and
the measurements behind them: docs/TUNING.md (§ numbers below).
"""

from __future__ import annotations

import os
from functools import cache


def _int_env(name: str) -> int | None:
    s = os.environ.get(name)
    if s is None:
        return None
    try:
        return int(s.strip() or 0)
    except ValueError:
        return 0  # atoi() semantics: garbage reads as 0


def _float_env(name: str) -> float | None:
    s = os.environ.get(name)
    if s is None:
        return None
    try:
        return float(s.strip() or 0)
    except ValueError:
        return 0.0  # atof() semantics: garbage reads as 0


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


@cache
def debug_enabled() -> bool:
    """GS_VK_TUNED_DEBUG: print per-call GPU time from timestamp queries."""
    return 'GS_VK_TUNED_DEBUG' in os.environ


@cache
def perf_enabled() -> bool:
    """GS_VK_TUNED_PERF: one-shot HW-counter profile per (ndim, direction)."""
    return 'GS_VK_TUNED_PERF' in os.environ


@cache
def async_dispatch() -> bool:
    """Kernel calls submit and return, waiting only at slot reuse, host reads
    and wait_idle (on by default); GS_VK_TUNED_ASYNC=0 waits after every call
    like the C kernel. Reads stay correct either way: every submission waits
    on the previous one's timeline value. §5."""
    v = _int_env('GS_VK_TUNED_ASYNC')
    return v is None or v > 0


@cache
def spin_us() -> int | None:
    """GS_VK_TUNED_SPIN_US: how long a host wait spins before blocking (µs).
    Unset: 500 where the driver spins inside a timed vkWaitSemaphores, 64
    where gsvk polls from Python (holding the GIL between polls; set 0 when
    several threads share the process). §1.5."""
    v = _int_env('GS_VK_TUNED_SPIN_US')
    return None if v is None else max(0, v)


@cache
def wait_mode() -> str:
    """GS_VK_TUNED_WAIT_MODE=timed|poll overrides the per-device probe of
    whether a short timed vkWaitSemaphores spins in the driver. §1.5."""
    v = os.environ.get('GS_VK_TUNED_WAIT_MODE', 'auto').strip().lower()
    return v if v in ('timed', 'poll') else 'auto'


@cache
def transfer_queue() -> bool:
    """GS_VK_TUNED_TRANSFER_QUEUE=1: Tensor.write / numpy on a transfer-only
    queue family (the copy engines) when the device has one. Off by default:
    it pays when other work time-slices the compute queue. Read at device
    creation."""
    return os.environ.get('GS_VK_TUNED_TRANSFER_QUEUE', '0').strip() not in ('', '0')


@cache
def uma_direct() -> bool:
    """GS_VK_TUNED_UMA=1: where device-local memory is also host-visible and
    coherent (the first device-local type; in practice CPU drivers such as
    llvmpipe), map tensors and write / read them directly instead of through
    staging copies. Needs the memory pool. Read at device creation."""
    return os.environ.get('GS_VK_TUNED_UMA', '0').strip() not in ('', '0')


@cache
def memory_pool() -> bool:
    """Tensors come from the caching sub-allocator (gsvk._pool);
    GS_VK_TUNED_POOL=0 allocates each tensor separately."""
    return os.environ.get('GS_VK_TUNED_POOL', '1').strip() != '0'


@cache
def _tile_k_env() -> int | None:
    v = _int_env('GS_VK_TUNED_TILE_K')
    return None if v is None else _clamp(v, 1, 16)


#: Most dims at which the grouped adjoint scatter takes TILE_K 2 with at
#: most 4 channels; with more it takes K=2 at any ndim. §1.1.
GROUPED_TILE_K2_FEW_CH_MAX_NDIM = 16


def tile_k_value(ndim: int, grouped_scatter: bool = False, n_channels: int = 0,
                 samples_per_cell: float = 0.0, k2_span: int = 64) -> int:
    """TILE_K spec const: samples per apply thread. §1.1.

    grouped_scatter: the adjoint's grouped CLUSTER_ADD scatter, which sums a
    lane's TILE_K samples before each combo's shuffle tree, so K=2 halves the
    trees per sample. RTX A6000, 1e6 sorted samples, order 4, 1-32 channels,
    at 244+ samples per cell: 3D -18..-29% and 4D -13..-20% against K=1; K=3
    is no better and K=4 collapses from 2D up.
    - Samples per cell: with the grouped scatter a lane's TILE_K samples
      are adjacent, so a K=2 subgroup's samples span k2_span = 2 x subgroup
      size consecutive samples (64 with 32 lanes). With no more samples per
      cell than that, some subgroups cover three or more cells and do not
      group. K=2 only above k2_span, in every ndim: RTX 3090, 4 ch, against
      K=1 it is 13-30% faster in 2D-4D at 64-131 samples per cell and 6% in
      1D. (With samples a workgroup apart, the span was WG_SIZE + 32 = 128
      and K=2 was 6-10x slower than K=1 at 32-100.)
    - Channels: K=2 does not halve the per-sample column loads, which grow
      with ndim. Orders 4,4,4 plus order-1 dims, K=2 against K=1: -6..-24%
      from 8 channels at 12-32D; at <= 4 channels -5..-27% up to 16D but
      +4..+26% from 18D.
    Without the grouped scatter the adjoint keeps the forward's rule (sparse
    cells, CLUSTER_ADD off: K=2 costs up to 4% in 3D / 4D)."""
    env = _tile_k_env()
    if env is not None:
        return env
    if grouped_scatter:
        wide = n_channels > 4 or ndim <= GROUPED_TILE_K2_FEW_CH_MAX_NDIM
        return 2 if wide and samples_per_cell > k2_span else 1
    return 2 if ndim < 3 else 1


@cache
def _max_wgs_env() -> int | None:
    v = _int_env('GS_VK_TUNED_MAX_WGS')
    return None if v is None else max(1, v)


def max_workgroups(device_max: int) -> int:
    """Most apply / gather / scatter workgroups along x: the device's
    maxComputeWorkGroupCount[0], or GS_VK_TUNED_MAX_WGS below it. Callers
    dispatch the natural count (one chunk per workgroup) up to this, and the
    grid-stride loop covers the rest. Striding hands a workgroup chunks a
    grid apart, so the resident workgroups split across distant samples: a
    sorted adjoint past 6.3M samples ran 1.37x the single-pass time at the
    former cap of 65535 (§1.4)."""
    env = _max_wgs_env()
    return device_max if env is None else min(device_max, env)


@cache
def _smem_cap() -> int:
    v = _int_env('GS_VK_TUNED_SMEM_CAP')
    return 0 if v is None else max(0, v)


_SMEM_TIERS = (1024, 2048, 4096, 8192)


def smem_floats_for_call(total_kv_floats: int, total_coefs_floats: int,
                         device_max_smem_floats: int) -> int:
    """SMEM_FLOATS spec const. 1 is the shader's "cache disabled" value
    (0 would be a zero-length OpTypeArray). §1.3."""
    user_cap = _smem_cap()
    if user_cap == 0:
        return 1
    needed = total_kv_floats + total_coefs_floats
    cap = min(user_cap, device_max_smem_floats // 2)
    if needed > cap:
        return 1
    for tier in _SMEM_TIERS:
        if tier <= cap and needed <= tier:
            return tier
    return 1


@cache
def _wg_size_env() -> int | None:
    v = _int_env('GS_VK_TUNED_WG_SIZE')
    return None if v is None else _clamp(v, 1, 1024)


def wg_size_value(ndim: int, adjoint: bool = False, register_only: bool = True) -> int:
    """Apply workgroup size (spec const 3). §1.2.

    With one pipeline per direction (spec const 11), register-only channel
    tiers run fastest at 96 for the adjoint (RTX 3090: 1D -20%, 3D/4D
    -11..-12% vs 64) and for 1D forward (-4%); 2D-4D forward stays at 64.
    Tiers with a shared-memory accumulator keep 64 (its size grows with
    the workgroup).
    """
    env = _wg_size_env()
    if env is not None:
        return env
    if register_only and (adjoint or ndim == 1):
        return 96
    return 64


@cache
def _max_cached_ch_env() -> int | None:
    v = _int_env('GS_VK_TUNED_MAX_CACHED_CH')
    return None if v is None else _clamp(v, 1, 256)


@cache
def _max_register_ch_env() -> int | None:
    v = _int_env('GS_VK_TUNED_MAX_REGISTER_CH')
    return None if v is None else _clamp(v, 0, 64)


def channel_tier(n_channels: int, ndim: int, cpu: bool = False) -> tuple[int, int]:
    """(MAX_CACHED_CH, MAX_REGISTER_CH): channels per pass over the combos
    (spec const 1) and how many of them sit in registers; the rest go to
    the shared-memory tier (spec const 5). §1.9.

    Register-only tiers of 4, 8 or 16 won every case of a sweep over
    {8, 16, 32, 64} channels, ndim 1-4, both directions (RTX 3090, 1e6
    sorted samples, against the old 16/64-wide tiers with 4 registers):
    8 for ndim <= 2 or <= 8 channels, 16 above. Adjoint: 8 ch -24..-47%,
    16 ch -30..-54%, 32-64 ch -72..-85%. Forward: 5-61% faster. On
    llvmpipe 16 is best (forward -44..-51%, adjoint -8..-16%).
    GS_VK_TUNED_MAX_CACHED_CH / _MAX_REGISTER_CH override; the register
    tier defaults to the whole chunk."""
    mcc = _max_cached_ch_env()
    if mcc is None:
        if n_channels <= 4:
            mcc = 4
        elif cpu:
            mcc = 16
        elif ndim <= 2 or n_channels <= 8:
            mcc = 8
        else:
            mcc = 16
    reg = _max_register_ch_env()
    return mcc, mcc if reg is None else min(reg, mcc)


@cache
def _histogram_mode_env() -> str | None:
    v = os.environ.get('GS_VK_TUNED_HIST_MODE', '').strip().lower()
    return v if v in ('rank', 'smem', 'atomic') else None


HIST_SMEM_MAX_B = 8192


def histogram_mode(B: int, n_samples: int, smem_floats_per_wg: int) -> str:
    """Histogram count / indices strategy. §1.12.

    'smem'   a workgroup-shared histogram for small, dense B
             (B <= min(HIST_SMEM_MAX_B, shared memory), n >= 64 B): global
             atomics on few addresses serialize;
    'rank'   the count pass records each sample's rank in its bucket, so
             the indices pass writes sample_indices without atomics;
    'atomic' the original count + cursor atomics.
    GS_VK_TUNED_HIST_MODE forces one (smem falls back to rank when B does
    not fit shared memory)."""
    fits = B <= min(HIST_SMEM_MAX_B, smem_floats_per_wg)
    env = _histogram_mode_env()
    if env is not None:
        return 'rank' if env == 'smem' and not fits else env
    return 'smem' if fits and n_samples >= 64 * B else 'rank'


@cache
def _chunk_split_env() -> int | None:
    v = _int_env('GS_VK_TUNED_CHUNK_SPLIT')
    return None if v is None else _clamp(v, 1, 65535)


RESIDENT_WG_TARGET = 1024


def chunk_split(n_channels: int, max_cached_ch: int, group_x: int, cpu: bool = False) -> int:
    """Apply grid y: channel chunks spread across workgroups (1 = the serial
    chunk loop). Fills about RESIDENT_WG_TARGET workgroups (RTX 3090: 82 SMs
    x 16 resident blocks = 1312) when the samples alone dispatch fewer, so
    only small-n, many-channel calls split. Off on CPU devices.
    GS_VK_TUNED_CHUNK_SPLIT caps y (1 disables). §1.9."""
    n_chunks = -(-n_channels // max_cached_ch)
    env = _chunk_split_env()
    if env is not None:
        cap = env
    elif cpu:
        return 1
    else:
        cap = max(1, RESIDENT_WG_TARGET // max(1, group_x))
    return max(1, min(n_chunks, cap))


@cache
def _combo_split_env() -> int | None:
    v = _int_env('GS_VK_TUNED_COMBO_SPLIT')
    return None if v is None else _clamp(v, 1, 64)


COMBO_SPLIT_TARGET_THREADS = 32768
COMBO_SPLIT_MAX = 16


def combo_split(ndim: int, adjoint: bool, n_samples: int, orders, tile_k: int, wg_size: int,
                max_cached_ch: int, max_register_ch: int, cpu: bool = False) -> tuple[int, int]:
    """(COMBO_SPLIT0, COMBO_SPLIT1) spec consts (14, 15): invocations per
    sample along dims 0 and 1 of the forward combo loop, so calls with too
    few samples to fill the GPU still launch about COMBO_SPLIT_TARGET_THREADS
    threads. The total is the power of two nearest below target / ceil(n /
    TILE_K), at most 16, stepped down until it divides the orders and the
    workgroup. RTX 3090, 4 ch, vs no split: 1k-4k samples 2D -48..-57%,
    3D -50..-65%, 4D -61..-78%; 16k -18..-31%; 1D (dim 0 only) -13..-23%;
    it turns off by 32k-64k threads, where splitting is up to 4x slower.
    Forward, register-only tiers, GPUs. GS_VK_TUNED_COMBO_SPLIT sets the
    total (1 disables). §1.9."""
    if adjoint or max_register_ch < max_cached_ch:
        return 1, 1
    want = _combo_split_env()
    if want is None:
        if cpu:
            return 1, 1
        threads = -(-n_samples // tile_k)
        want = 1
        while want < COMBO_SPLIT_MAX and threads * want * 2 <= COMBO_SPLIT_TARGET_THREADS:
            want *= 2
    cs = 1 << (max(want, 1).bit_length() - 1)   # power of two <= want
    while cs > 1:
        cs0 = 1
        while cs0 < cs and orders[0] % (2 * cs0) == 0:
            cs0 *= 2
        cs1 = cs // cs0
        if wg_size % cs == 0 and (cs1 == 1 or (ndim >= 2 and orders[1] % cs1 == 0)):
            return cs0, cs1
        cs //= 2
    return 1, 1


@cache
def _coalesce_env() -> int | None:
    v = _int_env('GS_VK_TUNED_COALESCE_DUAL')
    return None if v is None else int(v != 0)


COALESCE_MIN_CH = 16


def coalesce_dual(n_channels: int, ndim: int, adjoint: bool, max_cached_ch: int,
                  max_register_ch: int, cpu: bool = False) -> int:
    """COALESCE_DUAL spec const (13): the forward writes each chunk back
    through a padded shared tile, a warp storing whole rows. Register-only
    tiers only. On from COALESCE_MIN_CH channels on GPUs: RTX 3090, 1e6
    sorted samples, 16 / 32 / 64 ch, 1D -28/-43/-18%, 2D -23/-44/-37%,
    3D -14/-23/-22%, 4D -3/-6/-5%; +1..4% at 4-8 ch. Off on CPU devices
    (llvmpipe 5-40% slower in the audit). GS_VK_TUNED_COALESCE_DUAL=0/1
    overrides. §1.9."""
    if adjoint or max_register_ch < max_cached_ch:
        return 0
    env = _coalesce_env()
    if env is not None:
        return env
    return int(not cpu and n_channels >= COALESCE_MIN_CH)


@cache
def _dim0_cache_env() -> int | None:
    return _int_env('GS_VK_TUNED_DIM0_CACHE')


DIM0_CACHE_MAX = 16     # MUST equal DIM0_CACHE_MAX in kernel_apply_common.glsl
DIM0_CACHE_ADJ_MAX_CH = 8


def dim0_cache(ndim: int, order0: int, combo_split0: int, tile_k: int, adjoint: bool,
               max_cached_ch: int) -> int:
    """DIM0_CACHE spec const (17): dim-0 factors each lane evaluates once
    per sample and keeps in registers (order[0] / COMBO_SPLIT0), or 0 to
    evaluate dim 0 in the combo loop. NDIM >= 2 only (1D evaluates each
    once anyway), and at most DIM0_CACHE_MAX entries across the TILE_K
    samples. RTX 3090, 1e6 sorted samples, order 4: forward -16..-37% at
    1-32 channels. The adjoint gains -5..-16% up to 8-channel chunks; with
    16-channel chunks (3D / 4D from 16 channels) it spills and loses
    3-5%, so it is off there. GS_VK_TUNED_DIM0_CACHE=0 disables, 1 forces
    it on. §2.5."""
    env = _dim0_cache_env()
    if ndim < 2 or env == 0:
        return 0
    if env is None and adjoint and max_cached_ch > DIM0_CACHE_ADJ_MAX_CH:
        return 0
    n = order0 // combo_split0
    return n if n * tile_k <= DIM0_CACHE_MAX else 0


@cache
def _cluster_add_threshold() -> int | None:
    v = _int_env('GS_VK_TUNED_CA_MAX_NCH')
    return None if v is None else max(0, v)


def cluster_add_env_decision(n_channels: int) -> int | None:
    """Forced CLUSTER_ADD from GS_VK_TUNED_CA_MAX_NCH, or None if unset. §1.11."""
    thr = _cluster_add_threshold()
    if thr is None:
        return None
    return 1 if n_channels <= thr else 0


# Change rate (docs/ORDER.md §3: the share of consecutive samples in different
# cells, gsvk.order_stats) up to which CLUSTER_ADD pays for the grouped
# (_grp) adjoint. Its runs class scatters one atomic per run of equal cells,
# so it pays once runs are longer than one sample. 0.79 is sorted uniform
# input at 0.5 samples per cell, (1 - e^-0.5) / 0.5, where it was calibrated:
# RTX 3090, 4 channels, CLUSTER_ADD on against off, sorted: 0.69-0.94x at 0.5
# per cell in 1D-4D, 0.56-0.61x at 1, 0.26-0.27x at 4, 0.18-0.19x at 16; at
# 0.2-0.3 per cell (change rate 0.86-0.91), 3D loses 10%, and at 0.1 (0.95)
# every ndim 1.8-2.7x. Unsorted input (change rate ~1) takes per-lane atomics
# either way, and with residency_wgs they time alike (3D, 268 MiB: 350 ms
# each). §1.11.
CA_MAX_CHANGE_RATE = 0.79
# The plain module's probe pays from 32 samples per cell, sorted.
CA_MAX_CHANGE_RATE_PLAIN = 1 / 32


@cache
def _ca_max_change_env() -> float | None:
    v = _float_env('GS_VK_TUNED_CA_MAX_CHANGE')
    return None if v is None else max(0.0, v)


def cluster_add_default(n_channels: int, change_rate: float, grouped: bool = False,
                        subgroup_size: int = 32) -> int:
    """CLUSTER_ADD default from the samples' measured change rate
    (gsvk.order_stats): on up to CA_MAX_CHANGE_RATE with the grouped module
    (subgroups wider than 32 lanes need a subgroup's worth of samples per
    run, 1 / subgroup_size) or CA_MAX_CHANGE_RATE_PLAIN with the plain one,
    n_channels <= 256. GS_VK_TUNED_CA_MAX_CHANGE overrides the threshold (1:
    always on). §1.11."""
    if n_channels > 256:
        return 0
    thr = _ca_max_change_env()
    if thr is None:
        thr = CA_MAX_CHANGE_RATE if grouped else CA_MAX_CHANGE_RATE_PLAIN
        if grouped and subgroup_size > 32:
            thr = min(thr, 1 / subgroup_size)
    return int(change_rate <= thr)


def full_subgroups(wg_size: int, subgroup_size: int, cluster_add: int, grouped: bool) -> int:
    """SG_FULL spec const (21): 1 when the grouped adjoint's CLUSTER_ADD
    scatter runs in whole subgroups of at least 8 lanes (WG_SIZE a multiple
    of the subgroup size). Its four-channel trees are then certain, and the
    per-channel fallback, with the convergence masks NVIDIA builds around it
    on every combo, folds out of full chunks. The shader scatters a subgroup
    that is partial anyway per lane. §1.11."""
    return int(bool(cluster_add) and grouped and subgroup_size >= 8
               and wg_size % subgroup_size == 0)


#: L2 cache sizes by device name (substring), for adjoint_residency: Vulkan
#: reports none. Only devices the rule was measured on; GS_VK_TUNED_L2_BYTES
#: gives the size elsewhere, and without one the adjoint keeps the natural
#: grid. §1.4.
L2_BYTES_BY_NAME = (('GeForce RTX 3090', 6 << 20), ('RTX A6000', 6 << 20))
#: Resident threads per SM the residency rule assumes at full occupancy: 12
#: of the adjoint's 96-lane workgroups at its 48-56 registers (GA102).
RESIDENT_THREADS_PER_SM = 1152
#: Workgroups per SM the adjoint's residency rule chooses among.
RESIDENCY_STEPS = (1, 2, 3, 4, 6, 8, 12, 16)
#: Most workgroups per SM for per-lane atomics (CLUSTER_ADD off): they flood
#: the memory system whatever the working set (unsorted input timed alike at
#: 1-4 per SM; coarse-sorted 2-3 best, 1.28-1.34x at 8). §1.4.
PER_LANE_MAX_WGS_PER_SM = 3


@cache
def _l2_bytes_env() -> int | None:
    v = _int_env('GS_VK_TUNED_L2_BYTES')
    return None if v is None else max(0, v)


def l2_bytes(device_name: str) -> int:
    """The device's L2 size in bytes, 0 if unknown. §1.4."""
    env = _l2_bytes_env()
    if env is not None:
        return env
    for name, size in L2_BYTES_BY_NAME:
        if name in device_name:
            return size
    return 0


@cache
def _residency_env() -> int | None:
    return _int_env('GS_VK_TUNED_RESIDENCY')


def residency_steps(wg_size: int) -> tuple:
    """Workgroups per SM the residency rule may choose, up to full occupancy
    for `wg_size`-lane workgroups (RESIDENT_THREADS_PER_SM, at most 16)."""
    full = max(1, min(16, RESIDENT_THREADS_PER_SM // max(1, wg_size)))
    return tuple(sorted({min(k, full) for k in RESIDENCY_STEPS}))


def residency_override() -> int | None:
    """GS_VK_TUNED_RESIDENCY: workgroups per SM for both directions (0: the
    natural grid), or None for the defaults."""
    env = _residency_env()
    return None if env is None else max(0, env)


def residency_limit(l2: int, stencil: int) -> float:
    """Bytes of working set the adjoint keeps within: L2 x (stencil / 64) **
    0.25 (adjoint_residency)."""
    return l2 * (stencil / 64) ** 0.25


def adjoint_residency(working_set, stencil: int, l2: int, per_lane: bool) -> int:
    """Workgroups per SM for the adjoint, 0 for the natural grid
    (docs/ORDER.md §4.2). The natural grid when the working set at full
    occupancy (the last candidate) fits L2 x (stencil / 64) ** 0.25; else the
    most workgroups per SM whose working set fits, or the fewest.
    `working_set` maps each candidate (residency_steps) to the bytes of
    primal cells k workgroups per SM touch (gsvk.order_stats on k x SMs
    chunks); `stencil` is the combos per sample. A primal line serves more
    atomics per fetch the bigger the stencil, so larger stencils tolerate a
    larger working set (best caps on the RTX 3090 sat near 1, 2, 4-6 and
    6-10 MiB in 1D-4D). Per-lane atomics take at most PER_LANE_MAX_WGS_PER_SM.

    RTX 3090, 136 configurations (1D-4D, 4-32 channels, 0.5-16 samples per
    cell, sorted, block-shuffled, coarse-sorted and random orders), against
    the best of 1-12 per SM and the natural grid: median 1.00, 90th
    percentile 1.10, worst 1.47 (block-shuffled input, where the window's
    union of blocks overstates the reuse at stake). GS_VK_TUNED_RESIDENCY
    overrides: N workgroups per SM, 0 the natural grid (returned as 0)."""
    env = residency_override()
    if env is not None:
        return env
    steps = tuple(working_set)
    limit = residency_limit(l2, stencil)
    if working_set[steps[-1]] <= limit:
        return 0
    fits = [k for k in steps if working_set[k] <= limit]
    k = max(fits) if fits else steps[0]
    return min(k, PER_LANE_MAX_WGS_PER_SM) if per_lane else k


def runs_scatter(cluster_add: int, grouped: bool, tile_k: int, samples_per_cell: float,
                 subgroup_size: int) -> int:
    """RUNS spec const (28): compile the grouped adjoint's runs class, one
    atomic per run of equal cells in a group of three or more (TILE_K 1).
    Up to a subgroup's worth of samples per cell, where such groups occur:
    RTX 3090, sorted, 4 ch, 0.18-0.59x the adjoint at 1-16 per cell. Above
    it they are rare, and the code alone cost 5-10% (2D at 64, 4D at 37)
    through register allocation. §1.11."""
    return int(bool(cluster_add) and grouped and tile_k == 1
               and samples_per_cell <= subgroup_size)


NVIDIA_VENDOR_ID = 0x10de


def cluster_add_allowed(grouped: bool, vendor_id: int) -> bool:
    """Whether the adjoint module's CLUSTER_ADD scatter can be trusted.
    NVIDIA 595.91 miscompiles subgroupMin / subgroupMax: their helper's
    REDUX fast path is guarded by a caller predicate (UP3 encoded as P3), so
    in some pipelines both return the vote mask. The grouped module
    classifies with ballots, shuffles and votes only; the plain module's
    per-atomic address probe is min == max, so it stays off on NVIDIA
    (vendor ID, which also covers NVK). §1.11."""
    return grouped or vendor_id != NVIDIA_VENDOR_ID


@cache
def _group_reduce_env() -> bool | None:
    v = _int_env('GS_VK_TUNED_GROUP_REDUCE')
    return None if v is None else v != 0


def group_reduce(device_type: str) -> bool:
    """Load the grouped-adjoint apply module (_grp) where the device supports
    it. Default: GPUs only. On llvmpipe its shuffles are slow at widths
    other than the native one (Zen 2, 3D adjoint: -41% at 8 lanes, +28% at
    4, +78% at 16), so CPU devices keep the per-atomic probe.
    GS_VK_TUNED_GROUP_REDUCE=1 / 0 forces it on / off. §1.11."""
    env = _group_reduce_env()
    return (device_type != 'cpu') if env is None else env


@cache
def force_no_subgroup() -> bool:
    """GS_VK_TUNED_FORCE_NO_SUBGROUP: fail the subgroup probe (tests the
    CLUSTER_ADD=0 fallback on capable hardware)."""
    return 'GS_VK_TUNED_FORCE_NO_SUBGROUP' in os.environ


@cache
def force_cas() -> bool:
    """GS_VK_TUNED_FORCE_CAS: use the atomicCompSwap adjoint even when
    VK_EXT_shader_atomic_float is available. §2.2.1."""
    return 'GS_VK_TUNED_FORCE_CAS' in os.environ


@cache
def force_no_push_descriptor() -> bool:
    """GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR: take the allocated-descriptor-set
    apply path even when VK_KHR_push_descriptor is available. New in the
    Python port — lets the fallback run on hardware that has the extension."""
    return 'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR' in os.environ


def pipeline_cache_dir() -> str | None:
    """GS_VK_TUNED_CACHE_DIR: persist VkPipelineCache blobs. Re-read on every
    call, like the C kernel, so it can be cleared before release."""
    d = os.environ.get('GS_VK_TUNED_CACHE_DIR')
    return d or None
