# gsvk — tuning notes, driver quirks, and vendor matrix

**Reference sections:** §4 (extensions a device needs), §5 (every
`GSVK_*` knob, its default and range) and §6 (devices tested). The
rest is the lab notebook behind the defaults: each rule in `gsvk/knobs.py`
points at its section here.

The notebook began as genspline's `gs/src/kernel_vulkan_tuned.md`. Its
early measurements were taken with that **C host**
(`kernel_vulkan_tuned.c`) on the same GLSL, so shader-side conclusions
transfer; host-side numbers (per-call overhead, §1.5 spin budget) do not.

**apply is gone** (docs/CORE.md §7.5, 2026-10-14). Its forward and adjoint
are now the identity programs: gsvk.Gather and gsvk.Scatter with one tpb
and K = 1, which took apply's walk, tiers and knobs in phase 2 (§9.7). The
measurements below that name apply were taken on it; the knob functions
they tuned are the ones the gather and scatter call.

Name mapping for the C identifiers used below: `do_apply` → the gather /
scatter call (`gsvk/_launch.py` `call`, `prepare`, `run`),
`ensure_device_cache` → `Kernel.__init__` and the kernel families'
(`ProgKernel`, `EncodeKernel`, `OrderKernel`), `tile_k_value` /
`wg_size_value` / `smem_floats_for_call` / `cluster_add_default` / … → the
same names in `gsvk/knobs.py`, `probe_subgroup_caps` →
`_progkernel._subgroup_props` (the scatter's build choice in
`ProgKernel.__init__`), `alloc_host_visible_ubo` → `Device._create_host_visible`,
`slot->meta_ubo_mapped` → `RingSlot.meta_view`. `do_profile_pass` (the
`GSVK_PERF` counter profile) went with apply.

## 1. Hardware-tuned defaults

### 1.1 `TILE_K` — sample-tiling factor

Each apply thread processes `TILE_K` samples per outer iteration. Higher K
exposes more per-thread instruction-level parallelism (independent
dependency chains in the combo loop) but linearly grows per-thread live
state (`acc[K][N_CHANNELS]` / `dv[K][N_CHANNELS]`), risking register spill.

Default from `tile_k_value(ndim, grouped_scatter, n_channels, samples_per_cell)`:

| ndim | forward; adjoint without the grouped scatter | adjoint, grouped scatter |
|---|---|---|
| 1 | 2 | 2 above 64 samples per cell, else 1 |
| 2 | 2 | 2 above 64 samples per cell, else 1 |
| 3–16 | 1 | 2 above 64 samples per cell, else 1 |
| ≥ 17 | 1 | 2 above 64 samples per cell with more than 4 channels, else 1 |

64 is a K=2 subgroup's span with 32 lanes: with CLUSTER_ADD a lane's
TILE_K samples are adjacent, so a subgroup covers TILE_K × its size
consecutive samples. The host uses the actual subgroup size.

Override via `GSVK_TILE_K`.

Measurements:

| GPU (arch) | regfile | ndim=1 | ndim=2 | ndim=3 |
|---|---|---|---|---|
| Quadro T2000 (Turing, 32 KB effective) | small | K=2 wins ~8% over K=1; K≥4 spills | K=2 wins ~4%; K≥4 spills | K=1 best |
| RTX 3090 / A6000 (Ampere GA102, 64 KB) | larger | K=2 marginal win | K=2 win | **K=1 wins by ~45%** over K=2 — SPIR-V → SASS spills at K=2 even though CUDA's PTX → SASS handles the same shape in registers |
| RTX 4070 Laptop (Ada AD106, Windows) | mid | K=2 wins ~2% over K=1; K≥4 collapses | K=1 ≈ K=2 within noise; K≥4 collapses | K=1 best; K=2 −25%, K=4 −27%, K=8 −53% |

For ndim≥3 on Ampere, the inner combo loop runs `order^ndim = 64` iters
per sample. With K=2 the per-thread state crosses the spill threshold
because SPIR-V's life-range analysis isn't as tight as nvcc's. K=1 keeps
state small. Ada laptop measured the same — the SPIR-V compiler is the
binding constraint, not the regfile size. Desktop Ada (RTX 4090 / L40S)
not measured; the existing K=1 default is the safe bet there too unless
a sweep proves otherwise. Override via `GSVK_TILE_K=1|2|4|8` to
re-sweep on new hardware.

**The adjoint's grouped scatter (gsvk).** With CLUSTER_ADD on in the
grouped module, a lane sums its TILE_K samples before each combo's shuffle
tree (§1.11), so K=2 runs half the trees per sample. RTX A6000, 1e6 sorted
samples, order 4, SG_FULL on, 244+ samples per cell (the bench's extents),
GPU minimum against K=1:

| ndim | 1 ch | 4 ch | 8 ch | 16 ch | 32 ch |
|---|---:|---:|---:|---:|---:|
| 1 | −37% | −20% | −10% | −4% | −6% |
| 2 | −20% | −16% | −24% | −26% | −25% |
| 3 | −19% | −29% | −21% | −18% | −18% |
| 4 | −19% | −20% | −19% | −13% | −13% |

- K=3 is no better than K=2.
- K=4 is 2.4–7.9× slower than K=1 from 2D up.
- Without the grouped scatter (sparse cells, 3–10 samples per cell,
  CLUSTER_ADD off), K=2 is −2% to +4% in 3D / 4D (slower in 9 of 10
  cases), so those keep K=1.
- 1D / 2D keep K=2 there too, although it costs 1–6% from 4 channels
  (and gains 7–11% at 1 channel).
- **Samples per cell.** With no more samples per cell than a K=2
  subgroup's span, some subgroups cover three or more cells and do not
  group (§1.11), so the grouped scatter takes K=2 only above the span, in
  every ndim, and K=1 otherwise.
  - **Before the adjacent mapping** a lane's TILE_K samples were a
    workgroup apart (`sn = chunk_base + k · WG_SIZE + tid`, as the forward
    still is). A K=2 subgroup then held two 32-sample runs spanning
    WG_SIZE + 32 = 128 consecutive samples at WG 96, and below that K=2 was
    6–10× slower than K=1. RTX 3090, 1e6 sorted samples, order 4, 4 ch,
    CLUSTER_ADD on, adjoint ms, K=2 / K=1, with that mapping:

    | samples per cell | 1D | 2D | 3D | 4D |
    |---|---|---|---|---|
    | 32–37 | 0.36 / 0.059 | 1.46 / 0.165 | 5.35 / 0.61 | 20.4 / 1.97 |
    | 64–72 | 0.35 / 0.045 | 1.39 / 0.132 | 4.98 / 0.50 | 17.4 / 1.77 |
    | 96–131 | 0.16 / 0.044 | 0.136 / 0.122 | 0.380 / 0.480 | 5.40 / 1.69 |
    | 150–192 | 0.040 / 0.042 | 0.098 / 0.119 | 0.347 / 0.476 | 1.34 / 1.63 |
    | 256 | 0.039 / 0.042 | 0.096 / 0.118 | 0.325 / 0.460 | 1.25 / 1.58 |

    The crossover was the span: 1D at 128 and 2D at 127 samples per cell
    still favoured K=1 (by 4% and 10%), 3D at 131 K=2 (by 26%).
  - **Adjacent samples** (`sn = chunk_base + tid · TILE_K + k` with
    CLUSTER_ADD, the grouped builds only) put a K=2 subgroup's samples in
    64 consecutive slots, so K=2 groups from 64 samples per cell. Against
    K=1 below the old span, RTX 3090, 4 ch, adjoint time: 0.78 in 3D / 4D
    at 64, 0.70 in 3D and 0.82 in 2D at 96, 0.94 in 1D at 96–128; at 256
    0.95–0.98, since more subgroups hold one cell. Without CLUSTER_ADD the
    lanes stay a workgroup apart: there 1D / 2D run K=2 on per-lane atomics,
    and adjacent samples' stride-2 loads cost them 6–7%.
  - The bench's extents gave 244+ samples per cell, where none of this
    shows; `bench_evaluate.py --spc` (then `bench_apply.py`) sweeps it (found by another session,
    gsvk-53).
- **Few channels, many dims.** K=2 halves the trees, not the per-sample
  column loads, which grow with ndim. With at most 4 channels K=2 stops at
  `GROUPED_TILE_K2_FEW_CH_MAX_NDIM` = 16 dims; with more it runs at any
  ndim. RTX 3090, orders 4,4,4 plus order-1 dims (64 combos), 1e6 sorted
  samples, K=2 against K=1, with the order-1 dims folded at load (§2.6):

  | ndim | 1 ch | 4 ch | 8 ch | 16 ch | 32 ch |
  |---|---:|---:|---:|---:|---:|
  | 12 | −20% | −15% | −24% | −21% | −22% |
  | 16 | −12% | −5% | −20% | −19% | −22% |
  | 18 | −6% | +4% | −16% | −17% | |
  | 20 | −6% | +4% | −15% | −17% | −20% |
  | 24 | +2% | +15% | −12% | −16% | −19% |
  | 32 | +15% | +26% | −6% | −9% | −14% |

  One channel breaks even near 22 dims, so the rule gives up to 6% there
  (18–22 dims). More combos per sample should favour K=2 further.
- **Before the fold** every dim's state was live at once, so K=2 grew with
  ndim: 168 registers from 16D, and from 23D 255 with 2 KB of spill, 9–20×
  slower (1c60548 capped K=2 at 12 dims for that). Its note of 3–7× outliers
  at 14–16D was wrong: they did not recur on an idle GPU and came from
  another process sharing it.

### 1.2 `WG_SIZE` — workgroup width

`wg_size_value(ndim)` returns **64 uniformly across ndim** on Ampere.

**gsvk:** `wg_size_value(ndim, adjoint, register_only)` picks 96 for
register-only channel tiers in the adjoint and in 1D forward, and 64
otherwise. Tiers with a shared-memory accumulator also stay at 64, since
that accumulator grows with the workgroup.

The sweep behind it: RTX 3090, 500k sorted samples, 4 channels, WG 32–256,
with the directions in separate pipelines (§2.4). Against WG 64, the
adjoint at 96 was 20% faster in 1D and 11–12% faster in 3D/4D; 1D forward
was 4% faster. At WG 96 the adjoint pipelines spill 4–7 KB to shared
memory and still measured faster.

Override via `GSVK_WG_SIZE`.

History: an earlier version returned 512 for ndim=2 (measured ~4% faster
than WG=64 on Ampere at the time, when meta lived in an SSBO). Migrating
meta to push constants changed the per-WG register/cache profile enough
that WG=512 became **~80% slower** on ndim=2 fwd. WG=64 stayed roughly the
same. The heuristic collapsed to a single value. The apply meta later
moved back to a UBO (§1.7) — WG=64 still measured fine across both
moves, but the rule below stands.

**Lesson worth keeping in mind:** when changing host plumbing that affects
per-WG resource use (push constants vs UBO, push descriptors vs allocated
DS, SMEM tier, etc.), re-sweep `GSVK_WG_SIZE` before trusting the
previous default. Empirically-tuned scalars are fragile to plumbing
changes.

Per-ndim observations that still hold (shape-related, not size-related):
- ndim=2: TILE_K=2 with WG=64 keeps the ~3-channel-worth of per-thread
  state cleanly in the regfile.
- ndim=3: combo loop is already 64 iters at order=4. TILE_K=1 keeps state
  small; cross-WG warp interleaving wins over intra-WG.

Caveats:
- WG must be a multiple of the subgroup size (32 on NVIDIA / AMD, 8/16 on
  Intel) for full warp utilization. Non-multiples work but waste lanes.
- Capped at 1024 (Vulkan minimum-guarantee for the x dim).
- WG choice matters more when GPU work dominates wall clock. At the bench
  workload (n_samples = 1 M), 1D fwd is launch-overhead-bound so WG matters
  little. At larger n_samples (1e7+) the sweep should be re-run.

### 1.3 `SMEM_FLOATS` — LDS cache for kv + coefs

**Disabled by default.** `smem_floats_for_call(...)` returns 1 (the
shader's "cache disabled" size; 0 would be a zero-length array) unless
`GSVK_SMEM_CAP` is set to a non-zero tier ∈ {1024, 2048, 4096,
8192}.

Measurements (Quadro T2000, 48 KB max per-WG SMEM):
- The 4096-float tier (16 KB) limits the SM to ~3 concurrent WGs (down from
  ~8 without LDS) — the occupancy loss dwarfs the cache-locality win
  because L1 was already absorbing kv/coefs reads efficiently.
- Re-confirmed on Ampere (RTX A6000): SMEM hurts at all tiers tested.

LDS is left in the shader for workloads with very large `n_intervals`
where coefs L1-thrash — sweep `GSVK_SMEM_CAP=4096|8192` against your
real workload before enabling.

### 1.4 `max_workgroups()` — dispatched WG count cap

Apply dispatches the natural count, one chunk per workgroup, up to the
device's `maxComputeWorkGroupCount[0]` (2³¹−1 on NVIDIA, 65535 on
llvmpipe): `group_x = min(natural_wgs, max_workgroups(device_max))`.
`GSVK_MAX_WGS` caps it lower. The grid-stride loop covers the rest
on devices with a small limit. The adjoint's residency rule (below) caps it
further from the measured working set.

**Why not 65535 (until 2026-10).** 65535 is the Vulkan floor for the
limit, but a cap below the natural count makes the grid stride: workgroup
g takes chunks g, g + G, g + 2G. The hardware launches workgroups in order,
so at first the resident ones share a contiguous run of sorted samples.
But a workgroup that finishes its chunk stays resident and jumps G chunks
ahead while new ones still launch near the front, so the resident set
splits across distant samples, each part with its own stencil halo of cache
lines. Past 65535 chunks (6.3M samples for the adjoint's 96 × TILE_K 1) a
sorted CLUSTER_ADD adjoint paid for it. RTX 3090, 1 sample per cell, ms
(measured by the fit session against main 9533376):

| shape | samples | at 65535 | natural count |
|---|---:|---:|---:|
| 3D 4 ch, 268 MiB | 17.6M | 57.1 | 41.8 |
| 4D 4 ch, 272 MiB | 17.9M | 234.3 | 180.5 |
| 4D 4 ch, 129 MiB | 8.5M | 94.3 | 86.0 |

Per million samples the 3D case went from 3257 to 2344 µs, the same as a
single-pass run on that grid. A footprint experiment (3D, 4 ch, sorted,
CLUSTER_ADD forced on) separated the causes:
- **Allocation size:** samples in a 124 MiB slab of the 268 MiB primal and
  the same samples in a 124 MiB primal timed alike (21.60 / 21.61 ms).
- **Address spread:** a 200³ sub-box (122 MiB touched over a 206 MiB span)
  cost no more per sample than a contiguous slab (2450 against 2662 µs).
- **Sample count:** at 65535 workgroups the full grid (17.6M samples, about
  2.8 strides) cost 3257 µs per million, the 124 MiB slab (8.1M, about 1.3)
  2662, and runs under 6.3M samples about 2400.

So what looked like an effect of primal size was the sample count crossing
the cap. With one chunk per workgroup, launched in order, the resident
workgroups stay on one moving window of samples. The same drift is why a
capped grid takes its chunks from a queue (below).

bench_apply at 2e7 samples (1D–4D, 4 and 32 ch, 244 and 1 per cell, best of
two interleaved rounds against the 65535 cap, fit session):
- forwards 0.955–1.006 (−3 to −5% in 3D and 4D, and in 2D with 32 ch);
- adjoints 0.997–1.007.

Repeated on top of the working-set residency rule (below), interleaved
in-process A/B on the 3090: the three adjoints above 0.73 / 0.77 / 0.91;
other natural-grid calls past 65535 chunks (1D–4D, 4 and 32 ch, 1–16
samples per cell) 0.97–1.01; forwards 0.97–1.01; capped calls unchanged.

The apply shader is grid-stride-loop-aware: dispatching below the natural
chunk count just means each WG processes more chunks. The previous default
of 1024 was tuned on RTX 4090 / L40S; it **underfills the RTX 3090** (82
SMs). Measured on a 3090 (cubic, n_channels=4, `apply fwd sorted`,
steady-state, DVFS-ramp-controlled — see below), raising the cap from 1024
to ≥ the natural WG count gives:

| ndim | 1024 | uncapped | gain |
|---|---|---|---|
| 1D | 9117 | 11266 MS/s | +24% |
| 2D | 1241 | 1452 | +17% |
| 3D | 364 | 383 | +5% |
| 4D | 99 | 115 | +16% |

The win is from filling the machine / removing grid-stride tail imbalance
(at 1024 WGs each does `natural/1024` chunks with a ragged tail; at the
natural count each does exactly one). It helps in both the cold and fully
clock-ramped regimes. No dimension regresses. (That measurement predates
the move to the device limit; at the bench's 1e6 samples 65535 was already
the natural count.)

**DVFS measurement caveat (critical on this box):** the 3090's memory
clock ramps 405→9751 MHz (24×) over ~6 s of sustained load, and the
built-in `WARMUP=3` is far too short to ramp it — a single short bench
measures under-ramped and ~2.3× slow, which is *larger* than this tuning
effect. The numbers above are steady-state across `--repeat=10` (late
repeats fully ramped). `nvidia-smi -lgc/-lmc` clock-locking is not
permitted for the current user, so ramp-controlled `--repeat` + matched
within-session A/B is the only reliable protocol here.

**gsvk: adjoint residency from the working set** (docs/ORDER.md §4.2).
The adjoint's atomics are fire-and-forget, and how fast they retire depends
on whether the primal lines they hit stay in L2. The resident workgroups
sweep a window of consecutive samples; when the primal cells that window
touches (its working set) outgrow L2, every atomic goes to DRAM. So the
adjoint runs fewer workgroups per SM:
- **Measured, not assumed:** `gsvk.order_stats` measures the working set
  WS(k) of the window of k workgroups per SM, from the samples as stored
  and the basis's addressing, once per `x` contents.
- **The rule** (`knobs.adjoint_residency`): the natural grid while the
  working set at full occupancy fits L2 × (stencil / 64)^0.25; otherwise the
  most of 1, 2, 3, 4, 6, 8 per SM whose working set fits, or 1. A bigger
  stencil makes each line fetched serve more atomics, so it tolerates more.
  With per-lane atomics (CLUSTER_ADD off) at most 3 per SM: they flood the
  memory system whatever the working set.
- **The chunk queue** (`QUEUE`, spec id 30): a capped grid takes every chunk
  from an atomic counter, in launch order, instead of a grid-stride step.
  The chunks in flight then stay one contiguous window, which is what WS(k)
  measures. A grid-stride step hands each workgroup chunks a grid apart,
  workgroups drift apart, and the window spreads. The natural grid keeps the
  grid stride: on short dispatches the queue cost 3–13%.
- It needs the SM count (`VK_NV_shader_sm_builtins`, 82 on the RTX 3090, 84
  on the A6000) and the L2 size, which Vulkan does not report:
  `knobs.L2_BYTES_BY_NAME` holds the measured devices (6 MiB on GA102), and
  `GSVK_L2_BYTES` gives it elsewhere. Without either, the natural
  grid. `GSVK_RESIDENCY` sets workgroups per SM for both directions.

RTX 3090, against main a10a582 + 9533376 (96 MiB rule), adjoint time,
interleaved in-process A/B: sorted 16–32 channels at 1–4 samples per cell
0.15–0.71 (4D 32 channels 0.25 / 0.27 / 0.53 at 1 / 2 / 4; 1D–3D 32
channels at 1: 0.15–0.26); unsorted 0.32–0.60; dense, bench-sized and
few-channel calls 0.98–1.01; forwards unchanged. The RTX A6000 agrees
(sorted sparse 0.16–0.67, unsorted 0.31–0.56, dense 1.00–1.01). Over a sweep of 136
configurations (1D–4D, 4–32 channels, 0.5–16 samples per cell, sorted,
block-shuffled, coarse-sorted and random orders) the rule's grid ran within
0.2% of the best of 1–12 per SM and the natural grid at the median, within
10% at the 90th percentile, 1.47× at worst (block-shuffled input).

Until 2026-10 the rule was "one workgroup per SM for per-lane atomics from a
96 MiB primal". The primal's size stood in for the working set: at 4
channels and 1e6 samples the two grew together, which is where it was
measured. At 32 channels a 32 MiB sorted primal wanted the cap (0.24×), and
at 4 channels a 16 MiB unsorted one did too (0.53×); with CLUSTER_ADD on
the cap never applied (4D, 32 channels, 128 MiB: 617 ms against 150).

- **Not same-address contention:** dense primals with CLUSTER_ADD forced
  off (64 KiB, every lane of a cell on one address) moved 0.8–1.1× under
  any cap.
- **The forward keeps the natural grid.** Unsorted forwards ran 2–4 workgroups
  per SM up to 2.9× faster than the natural grid, and sparse sorted ones up to
  2.3×, but no working-set rule predicts them (docs/ORDER.md §9).

### 1.5 `TIMELINE_SPIN_BUDGET_NS = 64 µs`

Time to spin-poll `vkWaitSemaphores(timeout=0)` before falling back to a
blocking wait. Picked so:
- Short kernels (1D apply, ~120 µs GPU on Ampere) often finish *inside*
  the spin, skipping the syscall transition `vkWaitForFences` forces
  unconditionally.
- Long kernels (3D apply, multi-ms) blow past the spin and hit the
  blocking path, where 64 µs of wasted CPU is invisible against wall time.

`vkWaitSemaphores(timeout=0)` is a driver-side query on NVIDIA Linux
(~0.1–0.2 µs per poll), so the spin itself is cheap.

**gsvk:** a poll from Python costs about 2 µs and holds the GIL between
polls, so gsvk first probes whether a short timed `vkWaitSemaphores`
returns on time, which means the driver spins inside the call (NVIDIA
does for timeouts up to about 500 µs).

- Where it does, a wait is one timed call with the GIL released:
  - 500 µs of in-driver spin by default;
  - a wait expected (from recent waits) to run much longer sleeps first,
    until shortly before its expected end.
- Elsewhere, including CPU devices, gsvk polls from Python for up to
  64 µs.

`GSVK_SPIN_US` and `GSVK_WAIT_MODE` override (§5).

### 1.6 Pipeline variant cache — growing array

Each `pipeline_slot` owns a heap-allocated array of `(ndim, n_channels,
tile_k, wg_size, smem_floats) → VkPipeline` entries (encode keys on
`ndim` alone, other fields stored as −1). The array is empty at slot
init and doubles in capacity on overflow (8 → 16 → 32 → …); compiled
pipelines are kept alive for the slot's lifetime so a previously-seen
tuple is never recompiled. Lookup is a linear scan — ~10–20 ns at the
realistic N=2–8 in steady state, branch-predictor-friendly because the
hit nearly always lands on the same index across a sweep. No LRU
eviction: a cache miss costs `vkCreateComputePipelines` (1–10 ms of
SPIR-V → SASS), which dwarfs the few KB of host memory the array would
ever grow to even in pathological sweeps.

**gsvk:** a dict per PipelineSlot keyed by the full spec-constant tuple,
with the same no-eviction policy. Every gather and scatter program has its
own slot (its spliced module); the key is `gsvk._abi.PROG_SPEC`'s fields,
which also give each field's constant id.

### 1.7 `MAX_NDIM = 32`

Per-call `ndim` ceiling. Sizes the per-dim arrays in both meta UBOs:
apply meta is `4 + 9 × MAX_NDIM` int32 = 1168 bytes, encode meta is
`4 + 2 × MAX_NDIM` int32 = 272 bytes (gsvk; `gsvk/_abi.py`, checked
against the SPIR-V by tests/test_abi.py). It also sizes apply's per-dim
spec words.

**gsvk: 32, up from 16.** The C kernel's cap was the NTM-wide tensor cap
(`NTM_MAX_NDIM`), 16. gsvk has no such cap, and 32 is where more dims
stop meaning anything:
- **The primal fits one storage buffer** (< 4 GiB, so < 2³⁰ floats): at
  most 30 dims can have an extent of 2 or more.
- **The combo count is an int32:** Π order ≤ INT32_MAX (validated) allows
  at most 31 dims of order ≥ 2.
- **The identity mask** (spec id 10) is one int32, bit d for dim d, so it
  holds 32 dims (dim 31 is the sign bit).

The per-dim spec words were sized for 16 dims (two words each). They are
now: degp1 in 4 bits, 8 dims a word (spec ids 9, 16, 22, 23, §2.1); x's
column in 5 bits, 6 dims a word (ids 18, 19, 24–27, §2.6). Both still
fold at compile time once the dim loops unroll.

**Apply meta as a record per dim.** The apply meta used to hold one
MAX_NDIM-long array per field. At MAX_NDIM = 32 that spread a call's reads
over twice the bytes, and the 1D adjoint ran 1.6–1.8% slower on both GPUs
with SASS identical except for the constant offsets. Now each dim's nine
fields are one 36-byte record (`meta.dim[d]`), so the bytes a call reads
no longer depend on MAX_NDIM. Encode's two per-dim arrays stay arrays.
(The gather and scatter's one meta keeps eight fields a record, 32 bytes,
with what only some calls read after the records: §9.9.)

**Cost of the raise, measured.** RTX 3090 and RTX A6000, 1e6 sorted
samples, GPU median of interleaved bursts, both builds in one process, and
each pair run in both orders. An A/A control (the old build against a copy
of itself) moved ±0.9%.
- The forward, 1D–16D (order 4 to 4D, 2 at 8D; 4 / 32 ch): within ±1.3%,
  no consistent sign.
- The adjoint at 1D, 2D, 4D, 8D, 12D and 16D: within ±1.4%, no consistent sign.
- The 3D adjoint (order 4, 4 ch): 1.4–1.6% slower in all four runs. Its
  SASS has the same instruction and register counts and the same mix,
  scheduled differently after the spec-word change. It was not pursued.

Correctness at ndim 9, 12, 16, 17, 24 and 32: random order patterns,
shuffled so the column map crosses every spec word; mixed degrees, tables
and strides; NaN rows; both directions. 2,808 checks over 13 knob settings
on the RTX 3090, none failing. The adjoint fuzz grid (§1.11) passed
13,688 / 13,688 for both grouped builds.

**Both metas ride std430 UBOs** — apply at set=0, binding=5; encode at
set=0, binding=4. One persistently-mapped buffer per ring slot,
refreshed via memcpy before each dispatch. std430 on a UBO needs the
Vulkan 1.2 core `uniformBufferStandardLayout` feature (enabled by the
platform at `vkCreateDevice`) plus the GLSL `GL_EXT_scalar_block_layout`
extension (enabled in both shaders). Keeping std430 means the C-side
`apply_meta_t` / `encode_meta_t` structs are bytewise identical to the
GLSL blocks — no per-variant packers.

**Why neither meta uses push constants.** Both blocks exceed the 128-byte
`maxPushConstantsSize` floor (AMD Radeon 610M integrated, plenty of
mobile/Intel). Apply's did at any MAX_NDIM. Encode's fit only at
MAX_NDIM ≤ 14, and capping encode below apply just to keep push constants
added complexity for no measured win. Measurement showed UBO ≈ PC within
±2% on NVIDIA (RTX 4070, 5 trials/path) and UBO **+4% faster** than PC
on the AMD 610M for 1D fwd (with non-overlapping spreads), identical
elsewhere. With no measured device favoring PC, the dual-path machinery
was retired and both metas went UBO-only.

If a future device shows real PC-vs-UBO gap, the path back is to
re-introduce push-const variants gated on `(device.maxPushConstantsSize,
ndim)` — the SPV-variant + per-tier packer sketch from the retirement
discussion still applies.

### 1.8 `n_samples` lives in the meta UBO — decision record

`n_samples` is read twice in the apply shader: as the outer
grid-stride-loop bound (`chunk_base < n_samples`) and as the per-K
validity gate (`int(sn_k[k]) < n_samples`). Both reads come from the
meta UBO at binding=5. Promoting `n_samples` to a spec constant was
prototyped and rejected.

**Measurement.** Back-to-back UBO vs spec-const bench runs on RTX 4070
(Ada AD106, Windows 581.80) across ndim ∈ {1,2,3,4} × n_samples
∈ {1048576 clean, 1000003 ragged} × forward/adjoint = 16 cells.
Steady-state mins within ±2% in all cells, with one cell showing the
spec-const path **+4.6% slower** (4D clean fwd) — random noise, no
consistent sign or scaling. The UBO scalar load gets hoisted out of the
inner loops and lives in a register; NVIDIA's dedicated const cache
makes UBO reads essentially free at the granularity this shader hits
them.

**Why no env-var opt-in.** The other runtime knobs (`TILE_K`,
`WG_SIZE`, `SMEM_CAP`, `MAX_WGS`) all stay within a single compiled
pipeline — flipping them changes the perf curve, never the resource
shape. Promoting `n_samples` to a spec constant adds a high-cardinality
axis to the pipeline cache key: every distinct `n_samples` value pays a
fresh SPIR-V → SASS compile, and the variant cache + GPU memory grow
unboundedly under resampling-style workloads where `n_samples` varies
per call. That structural cost belongs to a different drawer than the
perf-tuning knobs, so the env-var path was withdrawn after measurement.
If a future device shows a real gap that justifies the cache axis, the
re-introduction should come with a variant-count cap + eviction policy,
not a bare env flag.

**Methodology note.** First-invocation bench numbers on NVIDIA mobile
Ada are 30–50% slower than steady-state on 1D/2D — the GPU clock
warmup takes longer than the bench's internal `WARMUP=3` iters. Run
the bench binary at least once before trusting numbers; back-to-back
invocations stabilize after the first run.

### 1.9 `MAX_CACHED_CH` — channel-chunk size for the register cache

`n_channels` is user-controlled and unbounded, so it cannot live in the
pipeline cache key without exposing resampling-style workloads to
pipeline-compile cliffs (every distinct channel count → fresh SPIR-V
→ SASS compile). It now rides the meta UBO. Replacing it on the
spec-const axis is `MAX_CACHED_CH` (constant_id = 1, default 4) — a
small bounded tier value that sizes the per-thread register cache
`acc[TILE_K][MAX_CACHED_CH]` (forward) / `dv[TILE_K][MAX_CACHED_CH]`
(adjoint) and the inner channel-loop unroll.

**Structure: chunks-outer / combo-inner with prologue-epilogue split.**
The shader iterates channels in `MAX_CACHED_CH`-wide chunks; each
chunk pre-loads its slice of `dual` into the cache, runs the *full*
combo loop accumulating into the cache, then writes the cache back
(forward) or atomic-scatters into primal (adjoint). The chunk loop is
split into:

1. **Prologue** — `n_full_chunks = meta.n_channels / MAX_CACHED_CH`
   iterations. Inner pre-load / combo / write-back fully unrolled, no
   break — every `ci ∈ [0, MAX_CACHED_CH)` is valid by construction.
   Vec4-chunk I/O on the pre-load and write-back encourages the driver
   to emit 128-bit LDG/STG instructions.
2. **Epilogue** — at most one tail chunk for the partial-width remainder
   (`tail = meta.n_channels - n_full_chunks * MAX_CACHED_CH`). Inner
   loops use `if (ci >= tail) break;` guards. Skipped entirely when
   `n_channels` is a multiple of `MAX_CACHED_CH`.

The combo arithmetic (NDIM horner evals, mixed-radix counter, weight
and prim computation) is duplicated `ceil(n_channels / MAX_CACHED_CH)`
times per sample. That's the price; in exchange, every chunk runs at
register-cache speed regardless of how large `n_channels` is, and the
pipeline cache stays bounded by the spec-const tier set instead of by
the user's channel count.

**Trade-off knobs:**
- *Lower* MAX_CACHED_CH: frees registers (more warps/SM, higher
  occupancy); more chunks per sample (more combo-arithmetic
  duplication). Better for high-ndim configs where per-thread state is
  already large.
- *Higher* MAX_CACHED_CH: fewer chunks (less combo duplication); larger
  acc[] / dv[] footprint can drop occupancy and spill. Better for
  low-ndim configs with wide channels where occupancy isn't the
  bottleneck.

**Measurement (RTX 4070 Laptop, Ada AD106, Windows 581.80; n_samples=1M,
forward fused).** Comparing against the prior spec-const-on-n_channels
baseline (which had specialized pipelines per n_channels value, no
runtime channel loop):

| ndim | n_ch | base (ms) | MAX_CACHED_CH=4 (ms) | Δ      |
|-----:|-----:|----------:|---------------------:|-------:|
| 1D   | 4    | 0.24      | 0.42                 | −74%   |
| 1D   | 16   | 2.85      | 1.31 *(MCC=32)*      | +118%  |
| 1D   | 64   | 22.1      | 5.86 *(MCC=32)*      | +277%  |
| 1D   | 1024 | 432       | 96.0 *(MCC=32)*      | +350%  |
| 2D   | 4    | 1.04      | 1.57                 | −51%   |
| 2D   | 64   | 85.6      | 18.4 *(MCC=64)*      | +365%  |
| 2D   | 256  | 383       | 131.6 *(MCC=8)*      | +191%  |
| 4D   | 16   | 38.1      | 58.4 *(MCC=16)*      | −35%   |
| 4D   | 64   | 1341      | 213.4 *(MCC=64)*    | +528%  |

The previous spec-const code had a hard ceiling at n_channels ≈ 64-1024
where the fully-unrolled SPIR-V produced gigantic shaders that hit
ICache/compile-time cliffs (e.g. 1341 ms on 4D-64). The chunked path
breaks both: never emits more unrolled iterations than MAX_CACHED_CH
per chunk regardless of `n_channels`.

**Cost**: ~1.5× regression on the n_channels=4 sweet spot (1D-4 from
0.24 → 0.42 ms, 2D-4 from 1.04 → 1.57 ms), where the baseline's
fully-specialized N_CHANNELS=4 pipeline had no chunk-loop overhead.
Absolute times in that regime are already sub-2 ms, so the regression
is small in wall-clock terms; the structural axis (unbounded n_channels
support without pipeline cache bloat) is the load-bearing win.

**Pick rule (gsvk, `knobs.channel_tier`).** Tiers are register-only:
`MAX_REGISTER_CH = MAX_CACHED_CH`, with no shared-memory tier.

| Condition | `MAX_CACHED_CH` |
|---|---|
| `n_channels ≤ 4` | 4 |
| CPU devices, above 4 channels | 16 |
| GPUs, ndim ≤ 2 or `n_channels ≤ 8` | 8 |
| GPUs, otherwise | 16 |

The old tiers were 16 / 64 channels with 4 in registers, so a
12- or 60-channel shared-memory accumulator. For 17–63 channels every
call then ran in the tail epilogue of a 64-wide chunk (156–204 registers,
15–31 KB of shared memory per workgroup).

Sweep: RTX 3090, 1e6 sorted samples, order 4, grouped adjoint
module, each tier against the old default, GPU minimum. MCC/REG are
`MAX_CACHED_CH` / `MAX_REGISTER_CH`.

| n_ch | ndim | adjoint 8/8 | adjoint 16/16 | forward 8/8 | forward 16/16 |
|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 0.76 | 0.97 | 0.62 | 0.84 |
| 8 | 3 | 0.53 | 0.65 | 0.69 | 0.95 |
| 16 | 2 | 0.52 | 0.56 | 0.72 | 0.75 |
| 16 | 4 | 0.50 | 0.48 | 0.74 | 0.55 |
| 32 | 2 | 0.15 | 0.15 | 0.47 | 0.47 |
| 32 | 4 | 0.20 | 0.20 | 0.49 | 0.39 |
| 64 | 1 | 0.28 | 0.27 | 0.94 | 0.98 |
| 64 | 3 | 0.20 | 0.20 | 0.73 | 0.61 |

Other tiers measured were 16/4, 16/8, 32/8, 32/16 and 32/32; none won
anywhere. 32/16 was up to 3.3× slower.

Adjoint TILE_K = 1 did not help under the grouped scatter, so TILE_K
stays per ndim.

On llvmpipe, register-only 16 beats 8 (the adjoint at 8 was 13% slower
in 3D). It is 44–51% faster than the old tiers forward and 8–16% faster
for the adjoint.

`GSVK_MAX_CACHED_CH` forces one tier. `GSVK_MAX_REGISTER_CH`
sets the register part; it defaults to the whole chunk.

**Coalesced write-back (`COALESCE_DUAL`, spec constant 13).** Each lane
owns one sample row, so a warp's forward write-back touches 32 rows spaced
`n_channels` floats apart. With `COALESCE_DUAL = 1` the forward writes its
accumulators into a padded shared tile instead: `TILE_K × WG` rows of
`MAX_CACHED_CH + 1` floats, where the pad word flags rows to write.
After a barrier the workgroup stores the tile cooperatively, with
consecutive invocations on consecutive (row, channel) pairs.

It is on for register-only tiers from 16 channels on GPUs
(`knobs.coalesce_dual`). Staging the loads as well, forward or adjoint,
measured slower everywhere (the adjoint up to +39%), so only the store is
staged.

RTX 3090, 1e6 sorted samples, forward, GPU minimum against the per-lane
store:

| n_ch | 1D | 2D | 3D | 4D |
|---:|---:|---:|---:|---:|
| 4 | +4% | +4% | +1% | +1% |
| 8 | −2% | 0% | +3% | +3% |
| 16 | −28% | −23% | −14% | −3% |
| 32 | −43% | −44% | −23% | −6% |
| 64 | −18% | −37% | −22% | −5% |

It is off on CPU devices: llvmpipe was 5–40% slower in the audit's
prototype. `GSVK_COALESCE_DUAL=0/1` overrides.

**Channel chunks across the grid (`gl_WorkGroupID.y`).** Each workgroup
used to walk all `ceil(n_channels / MAX_CACHED_CH)` chunks serially.
Small-n calls dispatch too few workgroups to fill the GPU, so the host now
spreads the chunks round-robin over a y dimension:
`y = min(chunks, RESIDENT_WG_TARGET / group_x)`, where the target is 1024
(`knobs.chunk_split`). The tail chunk goes to the y it would come next
to. Large n keeps y = 1. It is off on CPU devices;
`GSVK_CHUNK_SPLIT` caps y, and 1 disables it.

RTX 3090, GPU minimum against y = 1, for n = 4096 / 16384 / 65536 samples:

| Direction | Case | 4096 | 16384 | 65536 |
|---|---|---:|---:|---:|
| forward | 1D, 64 ch | −72% | −59% | −7% |
| forward | 2D, 64 ch | — | −58% | −22% |
| forward | 2D, 32 ch | −65% | — | — |
| forward | 3D, 32 ch | −31% | −18% | 0% |
| adjoint | 1D, 64 ch | −45% | −27% | −5% |
| adjoint | 2D, 64 ch | — | −29% | −9% |
| adjoint | 2D, 32 ch | −40% | — | — |
| adjoint | 3D, 32 ch | −17% | −14% | 0% |

At 262144 samples both directions are unchanged.

**Combo split (`COMBO_SPLIT0` / `COMBO_SPLIT1`, spec constants 14 / 15).** *Removed
2026-11 (owner).* A split serves calls too few to fill the GPU, and those
are not a tuning target: a call takes the launch for many samples. At
4M-16M samples the best split variant beat the best unsplit one on 2 of 24
gather calls. What follows is the record of it.
With few samples, the forward launches `ceil(n / TILE_K)` threads, too
few to fill the GPU, and each thread walks every combo. The combo split
instead gives each sample `CS = COMBO_SPLIT0 × COMBO_SPLIT1` consecutive
invocations. Slot `s` walks dim 0 from `s % COMBO_SPLIT0` and dim 1 from
`s / COMBO_SPLIT0`, each in steps of its split. The partial sums land in
the forward's staging tile (see above), and the cooperative store adds up
the CS rows while writing out. So the split needs no subgroup operations
and no full-subgroup guarantee; the prototype reduced with
`subgroupClusteredAdd` and needed REQUIRE_FULL_SUBGROUPS for exactly that.

`knobs.combo_split` targets 32k threads: CS is the power of two below
`32768 / ceil(n / TILE_K)`, at most 16. It then steps down until
`COMBO_SPLIT0 | order[0]`, `COMBO_SPLIT1 | order[1]` and `CS | WG`, so
order-3 bases do not split.

RTX 3090, 4 channels, GPU minimum against no split (the picked CS in
brackets):

| n | 2D | 3D | 4D |
|---:|---:|---:|---:|
| 1024 | −57% (16) | −65% (16) | −78% (16) |
| 4096 | −48% (16) | −50% (8) | −61% (8) |
| 16384 | −30% (4) | −18% (2) | −18% (2) |
| 65536 | off | off | off |

1D splits dim 0 only: −13..−23% up to 16k samples. At 32k–64k threads
every split is slower (2D +30% at CS 8, 4D +141% at CS 16), which is
where the picker turns it off. 16 channels behave alike.
`GSVK_COMBO_SPLIT` sets CS (1 disables). It is off on CPU devices.

### 1.10 Adjoint layout: sort-only

The adjoint apply has a single permutation: sort, produced by the
histogram pipeline and gathered into caller-allocated sort-order
tensors by the `permute` ABI entry. The caller composes the call
shape (`permute(x_enc)` + `permute(dual)` + `apply(adjoint=true)`);
no kernel-internal scratch, no hidden redirect flags.

Earlier revisions of this kernel carried an "anti-sort" alternative
(round-robin by bucket, theoretically distributing atomic-add
writes across cache lines) and a "warp-strided" variant. Both were
removed: anti was math-correct under CSR-based emit but pathologically
slow on Ada due to HW-predictor lockstep on its deterministic
address sequence, and warp-strided's closed-form emit produced
duplicate writes under non-uniform bucket counts. See
permutation_design.md §5 for the investigation trail and why the
final architecture has just sort.

The adjoint atomic-write strategy is the load-bearing decision that
replaced the layout picker: see §1.11.

### 1.11 `CLUSTER_ADD` — adjoint atomic-add aggregator

`apply_adj` writes are 32-wide atomic_adds into the primal grid.
Two strategies, selected by a single n_channels threshold:

- **CLUSTER_ADD = 0** (plain): each lane issues its own atomic_add.
  The L2 atomic unit aggregates same-address lanes in hardware via
  an identify-and-reduce pipeline stage before applying the reduced
  write.

- **CLUSTER_ADD = 1** (cluster-add): software fast-path detects
  warp-uniform addresses (`subgroupAll(idx == first_idx)`) and
  collapses 32 atomics into 1 via `subgroupAdd + leader-only write`.
  Boundary warps (lanes spanning two buckets at a sort permutation
  boundary) fall through to per-lane atomic. Universally math-correct.

The motivating mechanism (why HW aggregation isn't a free pass): the
L2 atomic unit's identify-and-reduce stage is a non-trivial pipeline
phase that consumes throughput. Under high cross-warp same-cell
pressure (low n_channels, where every warp's 32 lanes target the
same cache line), that stage becomes the serialization bottleneck.
CLUSTER_ADD = 1 moves the reduction onto the SM's subgroup-reduction
tree so the L2 unit sees 1-wide atomic requests instead of 32-wide
aggregation requests — skipping the identify-and-reduce stage
entirely. See permutation_design.md §3.2-§3.3 for the full cost model.

**Threshold measurement (RTX 4070 Laptop, 1D order=4, n_samples=500K,
uniform-random bucketing, min of 3 trials, each min-of-10 internally):**

| n_ch | plain (ms) | CLUSTER_ADD=1 (ms) | winner | gap |
|---:|---:|---:|---|---:|
|   1 | 0.374 | 0.058 | CLUSTER_ADD | 6.4× |
|   4 | 1.100 | 0.125 | CLUSTER_ADD | 8.8× |
|   8 | 0.610 | 0.129 | CLUSTER_ADD | 4.7× |
|  16 | 0.365 | 0.127 | CLUSTER_ADD | 2.9× |
|  64 | 0.332 | 0.318 | CLUSTER_ADD | 1.04× |
| 256 | 0.271 | 0.187 | CLUSTER_ADD | 1.45× |
| 384 | 0.299 | 0.286 | tie | 1.04× |
| 512 | 0.236 | 0.357 | **plain** | 1.51× |
| 768 | 0.363 | 0.533 | **plain** | 1.47× |
|1024 | 0.449 | 0.707 | **plain** | 1.57× |

Order and ndim sweeps confirm the threshold tracks n_channels alone.
At order=2 nc=4: 7.9× speedup. At order=6 nc=4: 9.3×. The mechanism
(same-cell saturation) depends only on the per-cell footprint
determined by n_channels, not on order or ndim.

**Default (C kernel):** `cluster_add_for_channels` enables CLUSTER_ADD = 1 for
`n_channels ≤ 256`. gsvk also requires enough samples per primal cell
(`knobs.cluster_add_default`; the thresholds are below). The crossover sits at ~384 (tied within noise);
256 is the conservative threshold that captures every measured ≥1.4×
win without crossing the noisy region.

**Disabled when subgroup features are missing.** SPIR-V capabilities
are module-wide, so gsvk picks the scatter module by the subgroup
operations it declares (`required_subgroup_ops`) against the device's
`VkPhysicalDeviceSubgroupProperties` on the compute stage: `_grp`
(basic + vote + arithmetic + ballot + shuffle) where the device has them
and `knobs.group_reduce` allows it (GPUs), else `_nosg`, which declares
none. Under `_nosg` CLUSTER_ADD is 0 and the adjoint uses per-lane
atomic_add. Vulkan 1.1+ guarantees basic subgroup support on compute,
but the other feature bits are device-optional; modern discrete GPUs
have them all.

**Knobs:**
- `GSVK_CA_MAX_NCH` (integer ≥ 0): threshold below which
  CLUSTER_ADD = 1 is selected. Default 256. Set to 0 to disable
  globally; set very large to force on for every config.
- `GSVK_FORCE_NO_SUBGROUP=1`: artificially fail the subgroup
  probe even on capable hardware. Lets us exercise the fallback path
  on any device for testing.

**Grouped scatter (gsvk, the `_grp` scatter modules).** Whether a
subgroup's samples share addresses is a property of the whole sample
group, so with CLUSTER_ADD = 1 the grouped modules classify each group
once per grid-stride step, instead of probing min/max/any around every
(k, combo, channel) atomic. The classes:

- **one cell:** every combo has one subgroup-uniform address;
- **two cells:** the subgroup straddles one sort boundary;
- **runs** (TILE_K 1, a full subgroup of at most 32 lanes, at most 24
  runs per 32 lanes): sorted samples in three or more cells form runs of
  equal cell keys. A segmented scan (five shuffles per channel) sums each
  run into its last lane, which issues one atomic per run instead of one
  per lane. It is compiled only up to a subgroup's worth of samples per
  cell (`RUNS`, spec id 28): past that such groups are rare, and the code
  alone cost 5–10% (2D at 64, 4D at 37 samples per cell) through register
  allocation;
- **mixed:** per-lane atomics.

A cell is compared by its key: the active dims' intervals, then the
order-1 dims' combined primal offset (§2.6). Equal keys give equal
addresses for every combo. Samples whose order-1 dims differ but wrap to
one offset share a group.

One- and two-cell groups reduce four channels at once in a transposed
shuffle tree, whose shape comes from `gl_SubgroupSize`. Channels outside
a full group of four, and partial subgroups (a workgroup size that is not
a multiple of the subgroup size), take one `subgroupAdd` per channel and
address.

The grouped modules also need subgroup shuffle and ballot. The host loads
the first build whose declared subgroup operations the device supports:
`_grp`, then plain, then `_nosg`.

Measured on an RTX 3090, sorted input, 1e6 samples, order 4, adjoint,
4 channels, GPU minimum:

| ndim | per-atomic probe | grouped | change |
|---|---:|---:|---:|
| 1 | 135.6 µs | 43.0 µs | −68% |
| 2 | 566 µs | 141 µs | −75% |
| 3 | 1838 µs | 679 µs | −63% |
| 4 | 6205 µs | 2567 µs | −59% |

At 2e5 samples, 16 channels are 52–63% faster in 1D and 3D, and 64
channels 56% (1D) and 12% (3D). Unsorted input with CLUSTER_ADD forced on
costs the same as the probe.

The cluster sum is a `subgroupShuffleXor` butterfly. It is 3–13% faster
than switching over literal-size `subgroupClusteredAdd`, and it does not
need the clustered capability.

**Whole subgroups: SG_FULL (spec 21).** The trees need every lane. So
`scatter_group` checks for a full subgroup at run time, and it keeps a
per-channel `subgroupAdd` fallback for partial subgroups and for channels
outside a group of four.
- **The cost.** NVIDIA builds a convergence mask around each of those
  `subgroupAdd` calls (two `MATCH.ANY` and a `VOTE.ALL`). It runs them on
  every combo, even when the fallback is skipped. At 4 channels in 4D that
  was about 28 of ~100 instructions per combo (§2.8).
- **The constant.** The host sets SG_FULL (`knobs.full_subgroups`) when the
  workgroup is a multiple of the subgroup size and the subgroup has at
  least 8 lanes. The trees are then certain, and in a full chunk the
  fallback is empty at compile time. The tail chunk keeps it.
- **The safety net.** A subgroup that is partial or narrower anyway is
  scattered per lane (GRP_MIXED), so results never rest on the host's
  assumption. `test_subgroups` forces SG_FULL on over partial subgroups,
  and on llvmpipe over 4-lane ones.

RTX 3090, 1e6 sorted samples, order 4, 4 channels, GPU minimum against the
runtime check: 1D −14%, 2D −27%, 3D −25%, 4D −35%. Two cruder variants were
measured against the same baseline (2D / 3D / 4D):
- the fallback compiled out everywhere, tail included (exact only for this
  shape): −23 / −32 / −32%;
- a uniform `4*nq < nch` guard around it: −13 / −19 / −20%.

On llvmpipe (Zen 2, AVX2) the grouped module is 27–49% faster at the
native 8 lanes. At 4 lanes it is 21–30% faster in 1D/2D but 28% slower in
3D, and at 16 lanes it is about 78% slower in 3D/4D. For that reason it is
a GPU default only.

**The NVIDIA 595.91 fault: subgroupMin / subgroupMax.** On NVIDIA 595.91
(RTX 3090 / A6000) the adjoint returned wrong results with CLUSTER_ADD = 1
at some knob shapes. Fuzzing both modules over TILE_K × WG × channel tiers
against `gsvk.reference` found them at TILE_K ≥ 3 and at TILE_K 2 from
WG 160, and later at default shapes too (below). The same SPIR-V was exact
on llvmpipe and with CLUSTER_ADD = 0, and neutral edits moved the failing
shapes.

The cause is in the driver's code for `subgroupMin` / `subgroupMax`. It
was found on 2026-09-27 from the SASS in the driver's shader cache and
reported to NVIDIA.
- **The helper.** Both compile to out-of-line helpers with a
  `REDUX.MIN/MAX` fast path for a converged subgroup.
- **The fault.** In some pipelines the helper computes the fast-path
  condition into the uniform predicate `UP3` but guards the `REDUX` with
  the per-thread `P3`, which it never writes. When the caller's `P3` is
  true, the `REDUX` is skipped and both helpers return the vote mask, so
  every `min == max` test passes. A two-cell group is then scattered as
  one cell.
- **Why it moved around.** Whether a pipeline gets that helper form, and
  what `P3` holds at the call, depend on the whole function. That is why
  workgroup size, `readonly`, dead code and loop nesting moved it.
- **Evidence.** In the captured repro, the unwritten guard matches the
  wrong result at all 32 workgroup sizes from 32 to 1024. Making the
  caller's `P3` false (negative cell indices in the dimension it tests)
  makes the fault disappear.
- **Checking a driver.** To re-check a new driver, disassemble the
  pipelines (`nvdisasm -b SM86` on the code in the shader-cache entry)
  and look for a `REDUX` whose guard its helper does not write.

So the grouped module's classification uses no `subgroupMin` /
`subgroupMax`. It shuffles the leader's cell and combines per-lane equality
with `subgroupAll`, and its compiled pipelines contain no `REDUX`.
In the adjoint fuzz grid (13,688 cases per build: 1D–4D, TILE_K 1–5,
WG 32–512, channel tiers; RTX 3090, 2026-09-27), the grouped float-atomic
and CAS builds had 0 failures with CLUSTER_ADD in 4,720 pipeline variants.
Those include every shape the old tile guard refused. The unmodified shader
failed 13 cases in the same harness, and every failing pipeline had the
faulty guard.
With that, CLUSTER_ADD is allowed at every tile shape for the grouped
module.

The plain module probed per atomic with `subgroupMin(i) == subgroupMax(i)`;
without shuffle it had no masked way to fetch the leader's address, so
CLUSTER_ADD stayed off for it on NVIDIA. It was removed on 2026-10-15 (CORE
§7.7): CPU devices and `GSVK_GROUP_REDUCE=0` load `_nosg`, per-lane atomics.
Skipped samples (NaN rows, the buffer tail) carry defined values
everywhere, because undefined ones changed results between identical calls.

History, before the cause was known. The fault also reached a default shape: TILE_K 2, WG 96, with an unrelated
shared array added to the adjoint pipeline. It was minimised to three
samples in one subgroup, a well-defined input:
- the leader's only sample is in slot 1, at cell −56;
- a second slot-1 sample is at cell −55;
- a slot-0 sample on a higher lane is at cell −58.

NVIDIA classified that group as two cells and moved the slot-0 sample to
the −55 cell. The group-membership flags `inA` / `inB` had been
`bool[TILE_K]` arrays, and the two-cell test read a stale `inB[0]`. The
same input is exact on llvmpipe at 4, 8 and 16 lanes.

Held as bitmasks, the grouped module was exact over TILE_K 2–3 × WG
96–256 (540 fuzz cases; 5 failures with bool arrays). The bitmask tests
cost 1.7–6% on the grouped adjoint.
`tests/test_subgroups.py::test_boundary_group_across_slots` keeps the
pattern. Full bitmasks, including `valid` / `in_range`, made the plain
module (since removed) worse, so those stay `bool` arrays.

The fault came back with the combo-loop work of §2.5, at a tile inside the guard.
- **Configuration:** TILE_K 2, WG 128, 16-channel chunks, the dim-0 factor cache forced on, 2D with ~7 samples per cell.
- **Symptom:** the grouped adjoint returned garbage (relative error 0.99) on both GPUs. llvmpipe was exact.
- **Structure sensitivity:** it tracked the combo loop's structure, not its semantics. The shipped two-level loop and a four-level one were exact; three-level and single-level forms with the same arithmetic were not. For 2D, three-level differs from four-level only by a one-trip loop.
- **Response:** the adjoint keeps its two-level combo loop, and `test_subgroups.py::test_knob_grid_dim0_cache` runs that tile with the cache forced on.
- **Recurrence:** declaring the adjoint's dual `readonly` (2026-09-27) brought the fault back at the same tile, with no change in registers or spills (§2.4). It ships `readonly` since the classification rewrite.

**CLUSTER_ADD threshold (grouped modules).** CLUSTER_ADD turns on while
the samples' change rate, the share of consecutive samples in different
cells (`gsvk.order_stats`, docs/ORDER.md §3), is at most
`CA_MAX_CHANGE_RATE` = 0.79 (`knobs.py`), with `n_channels ≤ 256`.
Subgroups wider than 32 lanes need 1 / subgroup size. 0.79 is sorted uniform input at 0.5 samples per cell,
(1 − e^−0.5) / 0.5, where the threshold was calibrated; below that density
runs are too short for the runs class. At 0.2–0.3 per cell (change rate
0.86–0.91) CLUSTER_ADD on costs 10% in 3D, while 1D, 2D and 4D still gain
11–29%. At 0.1 (0.95) it costs 1.8–2.7× in every ndim.

RTX 3090, 4 channels, 1e6 samples, CLUSTER_ADD on against off. The 0.5 and
0.75 rows are 1D–4D (unsorted at 0.75: 2D–3D), from an interleaved
in-process A/B in both orders; the others are 2D–4D:

| samples per cell | sorted | unsorted |
|---|---|---|
| 0.5 | 0.69–0.94 | 0.82–0.99 |
| 0.75 | 0.65–0.71 | 0.85–0.96 |
| 1 | 0.56–0.61 | 0.85–0.93 |
| 4 | 0.26–0.27 | 0.99–1.00 |
| 16 | 0.18–0.19 | 0.98–1.08 |

Unsorted input has a change rate near 1 and takes per-lane atomics either
way. The unsorted column's small gains were occupancy, and under the
residency rule (§1.4) CLUSTER_ADD on and off time alike: 3D, 268 MiB,
350 ms each; 3D–4D, 16–64 MiB, within 2%. So the measured change rate turns
it off there.

Until 2026-10 the threshold was a density, 0.5 samples per cell (1 before
a10a582), with 16 for primals of 96 MiB or more unless `SortPlan` flagged the
samples as sorted (`Tensor.cell_sorted`, now gone). Density stood in for the
change rate and the flag for the order; both are now measured.

**Runs gate.** A mixed group takes the runs class with at most 24 runs per
32 lanes (`RUNS_MAX`). From one sample per cell up, gates of 24 and 32 time
alike and 16 is up to 1.8× slower; at 0.5 per cell 32 is 20% better in
2D–4D and 10% worse in 1D; at 0.25 per cell and on sparse 268 MiB primals it
loses up to 1.7×.

**Net, against 7a09095** (the runs class, adjacent samples and these
thresholds; RTX 3090, default knobs, 1e6 samples, 4 ch, interleaved
in-process A/B, both orders), adjoint time: sorted 0.56–0.59 at 1 sample
per cell, 0.22–0.28 at 4, 0.18–0.24 at 16, 0.71–0.84 at 64–96 in 2D–4D,
0.96–0.99 at 244+; the bench's 8D (16 per cell) and 12D (4 per cell)
configs 0.22; unsorted input and sparse 268 MiB primals within ±2%;
forwards unchanged.

Before the runs class, mixed groups took per-lane atomics and CLUSTER_ADD
paid from 16 samples per cell (−13 to −20% there); the 1D / 2D thresholds
before that (48, 32) had been set at TILE_K 2.

**Rejected alternatives:**

- **Full O(SubgroupSize) value-keyed scan** (originally CLUSTER_ADD=1
  in the research phase, before the boolean collapse). Catches mixed
  clusters mode 1 misses, but the 32-iter `subgroupShuffle` loop pays
  per atomic site even on the uniform-warp common case. Loses to the
  fast-path-only variant in every measured config.
- **Hierarchical via subgroupClusteredAdd at K=16, K=8.** Underperforms
  in every measured config — the clustered ops only catch positional
  alignment, which doesn't correlate with value-based same-address
  patterns in any of the layouts we use.
- **Warp-aggregated atomics under sort with no fast-path probe**
  (`SUBGROUP_REDUCE`, an earlier mode that always issued
  `subgroupAdd + leader-only write`). Math-correct only when every
  warp is uniform; sort's bucket-boundary warps span two buckets and
  silently corrupt under this mode. Replaced by CLUSTER_ADD which
  adds the runtime check.

### 1.12 Histogram (sort pipeline)

`histogram` runs count → exclusive scan → indices in one recording.

**Count and indices strategy** (`knobs.histogram_mode`):
- `smem`: a workgroup-shared histogram when B ≤ min(8192, shared
  memory / 4) and n ≥ 64·B. The count pass runs grid-stride, 4096 samples
  per workgroup, and flushes one atomic per nonzero bucket. Global atomics
  on few addresses serialize. The indices pass takes per-bucket cursors.
- `rank`: the default otherwise. The count pass keeps its per-sample
  atomic but stores the returned rank, so the indices pass writes
  `sample_indices[offsets[b] + rank[sn]]` with no atomics.
- `atomic`: the original pair, kept as `GSVK_HIST_MODE=atomic`.
  `GSVK_HIST_MODE` forces any of the three.

**Scan.** With one scan tile (B ≤ 4096) the reduce and scan passes are
skipped: their only output was `partials[0] = 0`, now a 4-byte fill.
Every fill (counts, cursors, partials) sits in front of one barrier.
`scan_add` loads its 4096-count tile coalesced into a 16 KiB swizzled
shared tile, scans 16 contiguous counts per invocation (raking) plus one
256-wide scan, and stores coalesced. The old blocked scan ran 16 serial
Hillis-Steele blocks; it took 21 µs at B = 4096 and now takes 4 µs
(RTX 3090).

**Scratch.** Cursors, ranks and scan partials are kernel-wide buffers,
not per recording slot. Submissions run in timeline order, so one buffer
serves every recording. A regrow retires the old buffer through the
graveyard and changes the recording keys.

RTX 3090, uniform x, wall time per call in sync mode (host included),
against the previous pipeline:

| Case | Before (µs) | After (µs) |
|---|---:|---:|
| 1D, B = 1000, n = 1e6 | 265–290 | 163 |
| 1D, B = 1000, n = 1e5 | 62–67 | 47 |
| 1D, B = 8000 | 138–150 | 117 |
| 2D, B = 4096, n = 1e6 | 169–185 | 124 |
| 2D, B = 4096, n = 16384 | 53–56 | 35 |
| 3D, B = 4096 | 169–186 | 130 |
| 4D, B = 4096 | 171–186 | 137 |
| 2D, B = 5.29M | 873–879 | 519 |

## 2. Shader-level tuning lessons

### 2.1 `[[unroll]]` hints — big win

The NVIDIA Vulkan driver does **not** aggressively unroll spec-const-bounded
loops by default, even though the bounds are statically known at
pipeline-compile time. CUDA's PTX → SASS path does.

Measured on Ampere:
- 3D fwd: **−31%** (2.739 → 1.879 ms)
- 3D adj: **−23%** (5.446 → 4.195 ms)
- 1D / 2D moved marginally (smaller `order^ndim` combo body)

After hints, vulkan_tuned 3D fwd went from 25% slower than CUDA to tied.

`[[unroll]]` annotates loops bounded by NDIM / N_CHANNELS / TILE_K spec
consts. The combo loop stays `[[loop]]` (runtime bound `meta.num_combos`).

**gsvk: Horner degree per dim (`SPEC_DEGP1_0` .. `_3`, spec ids 9, 16, 22, 23).**
- **The old limitation.** Horner used to unroll only when every dim shared one degp1. With mixed degrees, every factor evaluation ran a loop bounded by `meta.degp1[d]`.
- **The change.** Each dim's degp1 now sits in 4 bits, 8 dims a word: dims 0–7 in id 9, 8–15 in id 16, 16–23 in id 22, 24–31 in id 23. A value above 15 stores 0, and that dim keeps the loop. `spec_degp1(d)` folds once the dim loops unroll, the same way `SPEC_IDENTITY_MASK` does. The driver then unrolls each dim's spec-bounded Horner.
- **Unrolling check.** A guarded fixed-length unroll measured the same, which confirms the driver unrolls the spec-bounded form.
- **Registers.** No variant spills. Mixed variants use 0–7 more registers, and uniform degrees compile as before.

RTX 3090, 1e6 sorted samples, order 4. GPU min, new / old; uniform degrees ±1%:

| degp1 | 4 ch fwd | 4 ch adj | 32 ch fwd | 32 ch adj |
|---|---:|---:|---:|---:|
| 2D [4,3] | 0.77 (129 → 99 µs) | 0.83 | 0.90 | 0.87 (948 → 825 µs) |
| 3D [4,4,3] | 0.74 (452 → 332 µs) | 0.84 | 0.87 | 0.92 |
| 3D [2,4,3] | 0.73 | 0.84 | 0.88 | 1.00 |
| 4D [4,4,4,3] | 0.71 (1944 → 1371 µs) | 0.81 | 0.83 | 0.92 |
| 4D [4,3,3,3] | 0.71 | 0.81 | 0.83 | 0.92 |

- **Result.** Mixed degrees now cost what their terms imply, between the uniform timings on either side. For example, 3D [4,4,3] forward takes 332 µs, between [3,3,3] at 311 µs and [4,4,4] at 368 µs.
- **How the table was measured.** Old and new ran interleaved in one process. The one exception is the 2D 32-channel adjoint, where separate processes were used, because the interleaved run's absolute adjoint times were inflated on that shared machine.

### 2.2 Warp atomic pre-reduction — regression on Ampere

Tried subgroupBallot + subgroupShuffle + subgroupAdd loop to merge
colliding adj scatter writes before atomicAdd. Theory: NVIDIA's atomic
unit serializes contended atomicAdds.

Result: **3× / 7.5× / 9× regression** on 1D / 2D / 3D adj. Reverted.

Why: NVIDIA's L2 atomic-float engine on Ampere processes contended
`atomicAdd(float)` in parallel at a throughput exceeding the per-iteration
cost of the reduction loop (one subgroup ballot + shuffle + add + atomic
per matched group). At low collision rates (1D, intvls=1000) every thread
has a unique key → 32 loop iterations → 30× more work. At high collisions
(3D, intvls=16, ~14 distinct keys / warp) the overhead still beats the
savings because it's multiplied by `num_combos × N_CHANNELS = 256` calls.

Don't re-implement on Ampere/Ada with `VK_EXT_shader_atomic_float`. The
technique can win on hardware without fast HW atomic-float (older GPUs,
AMD pre-RDNA2 emulation) — re-evaluate if porting there.

### 2.2.1 AF vs CAS adjoint — measured cost of the fallback

`VK_EXT_shader_atomic_float` (the AF path) vs the
`atomicCompSwap`-on-uint-aliased-primal fallback (CAS path), measured
on RTX 4070 Laptop GPU with 1M random samples, order=4, n_channels=4
(forward path is identical between the two binaries since it doesn't
touch atomics):

| Config | AF (default) | CAS forced | CAS slowdown |
|---|---|---|---|
| 1D adj | 1.777 ms | 9.515 ms | **5.4×** |
| 2D adj | 3.337 ms | 10.135 ms | **3.0×** |
| 3D adj | 8.911 ms | 39.864 ms | **4.5×** |

The HW L2 atomic-float engine parallelizes contended `atomicAdd(float)`
across L2 banks; the CAS retry loop serializes every contended write
through a compare-exchange retry, which is what the GPU treats it as.
3D is the worst case (high collision: `num_combos=64` scatters per
sample into only `intvls^3 = 4096` cells), 5× there is real
serialization. Forced via `GSVK_FORCE_CAS=1`.

### 2.3 Vec4-chunk channel I/O — generalizes the vec4 fast path

The cached fwd/adj load+store paths emit an N_CHANNELS-wide row as
`N_CHANNELS / 4` consecutive **vec4** chunks followed by an
`(N_CHANNELS % 4)`-wide **scalar** tail (0..3 scalar ops).

So `N=4`→vec4; `N=5`→vec4+1; `N=6`→vec4+2; `N=7`→vec4+3; `N=8`→two vec4;
`N=16`→four vec4; `N=66`→sixteen vec4 + 2 scalar; etc. GLSL has no
`vec8`/`vec16`, so the upper bits collapse into multiple vec4 emissions
automatically (handled by the unrolled `for q < N/4` loop). For
`N ∈ {1, 2, 3}` the vec4 loop runs zero times and the path is pure
scalars.

Both loop bounds are spec-const expressions so the compiler unrolls both
at pipeline creation. For `N=4` this produces the same SPIR-V as the
prior `if (N_CHANNELS == 4)` hardcoded branch (1 vec4, empty tail) —
keeping the −3%/−5% win measured on 1D/2D fwd+adj for the channels-4
case.

**Why vec4-only (no vec2 path).** An earlier draft included a vec2 tail
block (`if ((N_CHANNELS & 2) != 0) { vec2 ... }`). Dropped because:

- The vec4 win (3-5%) comes mostly from issuing a single aligned
  128-bit transaction per thread vs four 32-bit issues. vec2's
  64-bit-vs-two-32-bit advantage is expected to be in the noise band.
- The NVIDIA SPIR-V → SASS lowering coalesces stride-1 scalar loads
  with statically-known offsets — at the tail (1-3 scalars) the
  compiler already does the right thing.
- Removing the vec2 branch makes the per-N decomposition trivial:
  a single vec4 loop + a single scalar loop, both spec-const-bounded.

If a future N-sweep shows vec2 buying measurable margin at N ∈ {2, 3, 6, 7, 10, 11, ...},
re-introduce as a middle block between the vec4 loop and the scalar tail.

Not yet measured at N ∉ {4} on real workloads (bench config is N=4 only).
For a future N-sweep the data points worth collecting are:
- N ∈ {1, 2, 3}: pure scalar tail — baseline against the vec4 path.
- N ∈ {5, 6, 7}: vec4 + 1..3 scalar tail — overhead of the tail vs
  the vec4 baseline.
- N ∈ {8, 12, 16}: multiple vec4 chunks — does the unrolled `for q < N/4`
  hit register-pressure thresholds analogous to TILE_K?

Implementation gotchas (see §3.2): vec4 typing is via inline construction,
not buffer-block aliasing; all spec-const branching uses literal arithmetic
inside `if` / loop-bound expressions, never `const bool` at module scope.

### 2.4 IS_ADJOINT spec-const split — neutral in the C kernel, a win in gsvk

**gsvk:** after the forward rework (two-level combo loop, unrolled Horner),
the split paid off. One pipeline per direction lets each be compiled for
its own register demand: at WG 64 every 4-channel variant compiles without
spills (1D forward 47 registers instead of 61). It also lets each
direction pick its own workgroup size (§1.2).

RTX 3090, 200k samples, 4 channels, GPU minimum, against the combined
pipeline:

| Direction | ndim | Combined | Split |
|---|---|---:|---:|
| Forward | 1D | 10.8 µs | 9.9 µs |
| Forward | 2D | 27.7 µs | 24.4 µs |
| Adjoint | 1D | 44.4 µs | 37.3 µs |
| Adjoint | 2D | 239–250 µs | 215 µs |
| Adjoint | 3D | 978–990 µs | 945–960 µs |

**gsvk, 2026-09: one SPIR-V module per direction.**
- **What changed.** `IS_ADJOINT` (id 11) is gone. The forward (`kernel_apply_fwd_tuned`) and the adjoint (`kernel_apply_adj_tuned`, six builds) share `kernel_apply_common.glsl` (now `walk_common.glsl`; spec constants 0–5, 7–10, 16, 17; bindings; factor helpers) and `kernel_apply_samples.glsl` (the per-sample decode, included as text so both directions compile the same lines). Constant ids kept their numbers.
- **Adjoint codegen is unchanged.** On the 3090, 59 of 60 adjoint pipelines compile to the same registers, local memory and binary size across five knob shapes, including the §1.11 tile. The one difference is the plain (non-grouped) 4D 32-channel build: +128 bytes, same registers.
- **The forward can declare primal `readonly`.** The combined module could not, because the adjoint writes primal. On NVIDIA that is worth, forward GPU min new / old:
  - 1e6 sorted samples, 4 ch: 2D 0.92, 3D 0.80–0.86, 4D 0.80.
  - 1e6 sorted samples, 32 ch: 2D–4D 0.96–0.98.
  - The same module without `readonly` measures 0.99–1.00, so the split itself is neutral.
  - The cost: small n with the combo split runs 2–3.5% slower (0.3–0.7 µs).
- **Cold pipeline compiles** (20 variants per direction, driver cache off) on the 3090: forward 2.73 → 1.92 s, adjoint 3.41 → 2.82 s. llvmpipe is unchanged, since Mesa resolves spec constants when it translates the SPIR-V.
- **Capabilities.** The forward declares no subgroup or float-atomic capability, so its single build loads on every device. Only the adjoint walks the _grp / plain / _nosg chain.
- **The adjoint declares dual `readonly`.** The adjoint reads dual sequentially, once per sample per chunk, so the qualifier measured within ±1% (4 and 32 channels, small n). It first reshaped the compiled adjoint enough to trip the §1.11 fault (`test_knob_grid_dim0_cache` failed on both GPUs), so the binding stayed writable. Since the grouped classification no longer uses `subgroupMin` / `subgroupMax`, it is declared `readonly` like the forward's primal.

The C-kernel measurement follows.

Tried splitting fwd / adj into separate pipelines via an `IS_ADJOINT`
spec const. Theory: even with a uniform `if (meta.adjoint == 0) {...}`,
the SPIR-V compiler might allocate registers conservatively across both
paths' live ranges. Splitting would let it dead-eliminate the unused
path and tighten regfile use.

A/B on RTX 3090, 5 runs each, ±0.5% noise:

| | Pre-split | Post-split | Δ |
|---|---|---|---|
| 1D fwd | 0.163 ms | 0.167 ms | +2.5% |
| 1D adj | 0.821 ms | 0.823 ms | flat |
| 2D fwd | 0.601 ms | 0.606 ms | flat |
| 2D adj | 1.148 ms | 1.172 ms | +2% |
| 3D fwd | 1.918 ms | 1.885 ms | −1.7% |
| 3D adj | 4.473 ms | 4.434 ms | −0.9% |

Net: neutral. Most likely the SPIR-V compiler already does life-range
analysis correctly on the uniform `if` — adding the spec-const split gave
it no new information.

**Reopened pending hardware-counter profiling** (`VK_KHR_performance_query`
needs NVIDIA Linux driver 565+; ncu Vulkan compute support is Windows-only
through 2024.x). When proper profiling becomes available, the question
to answer is: *do merged vs split pipelines differ in regs/thread?* If
they're equal → compiler already optimizes; if split is smaller and still
no wall-clock win → bottleneck isn't occupancy.

### 2.5 Combo-loop factor hoisting: dim-0 cache and stacked partial products — gsvk

#### Dim-0 factor cache (`DIM0_CACHE`, spec constant 17)

**What changed.**
- In the two-level combo loop, dim 0's `order[0]` factors (weight and primal offset) depend only on the sample and `i0`. They used to be re-evaluated on every outer iteration: 64 times per sample in 4D at order 4.
- Now each lane evaluates its `order[0] / COMBO_SPLIT0` of them once per sample, before the channel-chunk loop, into registers.
- The inner loop becomes a one-pass runtime loop around an unrolled loop, so every cache read has a constant index.
- Factor evaluations per sample at order 4 fall from 20 / 96 / 448 to 8 / 36 / 196 (2D / 3D / 4D).
- Results are bit-identical to evaluating in the loop.
- 1D is unchanged: it evaluates each factor once anyway.

RTX 3090, 1e6 sorted samples, order 4. GPU min, new / old, interleaved in one process:

| | 1 ch | 4 ch | 8 ch | 16 ch | 32 ch |
|---|---:|---:|---:|---:|---:|
| 2D fwd | 0.77 | 0.76 (100 → 76 µs) | 0.85 | 0.81 | 0.84 |
| 3D fwd | 0.67 | 0.70 (368 → 256 µs) | 0.74 | 0.84 | 0.84 |
| 4D fwd | 0.63 | 0.66 (1465 → 972 µs) | 0.74 | 0.81 | 0.81 |
| 2D adj | 0.93 | 0.89–0.96 | 0.99 | 0.95 | 0.93 |
| 3D adj | 0.84 | 0.85 | 0.96 | off (1.00) | off (1.00) |
| 4D adj | 0.86 | 0.84 | 0.95 | off (1.01) | off (1.01) |

**Adjoint policy.**
- With 16-channel chunks (3D and 4D from 16 channels), the adjoint's grouped scatter runs four times per outer iteration and spills 16 bytes. The cache made it 3–5% slower there.
- `dim0_cache()` therefore leaves the adjoint's cache off once `MAX_CACHED_CH` exceeds 8 (`DIM0_CACHE_ADJ_MAX_CH`).
- 2D keeps 8-channel chunks at every channel count and gains throughout, despite 32 bytes of spill.
- The 4D adjoint's +1% with the cache off comes from the dead cache code alone. An adjoint block identical to the old one measures 1.00. A form without the spec-constant branch measured no better, and it made the 3D adjoint worse (+2.7%).

**Other cases.**
- **Small n** (4096 samples, 4 ch, combo split on, so 1–2 entries per lane): forward 0.89–1.01, adjoint 0.93–1.01.
- **Order 2, 4D:** forward 0.86 / 0.94 and adjoint 0.94 / 0.99 at 4 / 32 ch.
- **Registers.** Forward variants grow by up to 12 registers without spilling.
- **Limit.** The host caps the cache at `DIM0_CACHE_MAX` (16) entries across the TILE_K samples.

#### Dims ≥ 1: stacked partial products

Both directions run one odometer over dims 1 .. NACT−1 around dim 0 (the dim-0 cache or the inner loop).

**How it works.**
- `wpart[d]` holds the product of the factors of dims d .. NDIM−1 at their current indices; `ppart[d]` holds the sum of their primal offsets.
- A step changes dims 1 .. `top`. Only those are re-evaluated, from the highest down, each on top of its unchanged parent (`stack_dim`). So each dim is evaluated once per change of its index, for any NDIM.
- Dim 1 changes on every step, and the dims above it only when it wraps. The loop tests `top > 1` once per step instead of once per dim.
- The dims from NACT up have order 1 (spec constant 20, `SPEC_NACT`). They sort last (§2.6), and are evaluated once per sample, outside the odometer.
- The loop control is uniform across a subgroup: every lane steps the same combos, and the adjoint has no combo split.

**Evaluations per sample.** With the dim-0 cache, o₀ + Σ_{d≥1} Π_{e≥d} oₑ (4D order 4: 88; the two-level loop 196, the four-level one 88).
- **Keep the cache.** Dim 0 changes on every combo, so without it the count is 340.
- **Keep the sort.** A brute force over 3,004 random order sets found the descending sort optimal, with and without the cache.
- **Why not cache every dim.** One evaluation per factor (Σ oᵈ, 16) would mean caching every dim's factors under runtime indices, which puts them in local memory.

**Measured.** RTX 3090, sorted samples, GPU min, stacked / two-level (and / four-level for the forward):

| | fwd 1e6, 4 ch | / four-level | fwd 1e6, 32 ch | fwd 4096 samples | adj 1e6, 4 ch | adj 1e6, 32 ch | adj 4096 samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D / 2D | 0.99–1.01 | 0.99–1.00 | 1.00 | 0.98–1.01 | 1.00 | 1.00 | 1.00 |
| 3D order 4 / 3 | 0.91 / 0.95 | 1.06 / 1.04 | 0.98 | 1.04 / 1.00 | 0.99 / 0.99 | 1.01 / 0.99 | 1.00 / 0.99 |
| 4D order 4 / 2 | 0.76 / 0.90 | 0.98 / 1.00 | 0.92 / 0.99 | 0.96 / 1.01 | 0.93 / 0.96 | 0.99 / 1.02 | 1.00 / 1.01 |
| 5D order 4 | 0.68 | 1.00 | 0.87 | 0.87 | 0.89 | 0.99 | 1.00 |
| 6D [4,4,4,1,1,1] | 0.83 | 1.01 | 0.99 | 0.99 | 0.99 | 1.01 | 0.98 |
| 6D order 2 | 0.79 | 1.01 | 0.99 | 1.12 | 1.00 | 1.00 | 1.01 |

**Remaining costs.**
- **Against four levels.** Close to them everywhere, except 3D at 4 channels (+4–6%) and small n (up to +7%).
- **Against two levels.** Low orders at small n lose, up to +12% at 6D order 2: the inner loop is short there, so the bookkeeping shows.
- **Before the fast path and NACT,** the loop was 14% behind four levels on [4,4,4,1,1,1].
- **Registers.** 3D–6D adjoint variants grow by 8–16 registers. 6D at 4 ch and 4D at 32 ch spill 32 bytes, with no measurable cost.

#### Outer dims: multi-level loops (tried, removed)

Before the stacked partial products, both directions used the two-level loop: dims ≥ 1 evaluated once per outer step, dim 0 from the cache.

**What was tried.**
- The forward shipped for a while with a four-level loop: dims ≥ 3 (an odometer), then dim 2, then dim 1, each level evaluating its factor once per step.
- It cut evaluations of dims ≥ 1 per sample at order 4 from 32 / 192 to 20 / 84 (3D / 4D).

**Measured gain.** RTX 3090, 1e6 sorted samples, forward GPU min against the two-level loop with the dim-0 cache:

| | 4 ch | 32 ch |
|---|---:|---:|
| 1D / 2D | 0.99 | 0.99–1.00 |
| 3D order 4 | 0.90 (250 → 224 µs) | 0.98 |
| 4D order 4 | 0.82–0.84 (987 → 813 µs) | 0.92–0.93 |
| 4D order 2 | 0.91 | 0.99 |

At small n it gained 0–11%, except 4D order 2 at +3%.

**Measured again at removal** (2026-09-27, `audit/apply` with the four-level loop against the two-level tree with the sort and the `readonly` dual, same setup). The loop was worth more by then, because `readonly` primal had made the rest of the forward cheaper:

| two-level / four-level | 4 ch | 32 ch |
|---|---:|---:|
| 1D / 2D | 1.01 | 1.00 |
| 3D order 4 | 1.16 (220 → 255 µs) | 1.03 |
| 4D order 4 | 1.29 (696 → 899 µs) | 1.09 |
| 4D order 2 | 1.12 | 1.01 |
| 6D [4,4,4,1,1,1] | 1.23 | 1.01 |
| 6D [1,1,1,4,4,4] (sorted since §2.6) | 0.31 (923 → 284 µs) | 0.89 |

**Why it was removed (2026-09-27).**
- **Scope.** The gain was confined to the 3D / 4D forward at low channel counts.
- **Readability.** It was the hardest code in the shader, and it was duplicated in the prologue and the epilogue.
- **Position dependence.** Its saving depended on which dims had the high orders. Orders [4,4,4,1,1,1] took 27 factor evaluations per sample, and the same problem as [1,1,1,4,4,4] took 321.
- **What replaces it.** The stacked partial products above, one loop for any NDIM, and the host's dim sort (§2.6).

**Adjoint forms tried**, gaining 3–11% in 3D / 4D at 4 channels:
- **Four levels:** cost the 1D adjoint 2.6–4.1%.
- **Three levels, one level with uniform branches, and two levels with branches:** all tripped the §1.11 fault when the dim-0 cache was forced on at 16-channel chunks. That was the `subgroupMin` / `subgroupMax` miscompile, which the loop structure only exposed.

**Other forward alternatives.**
- **Stacked per-dim partial products:** 2–3% faster than four levels at 4D / 4 channels, but 2–6% slower at small n. Their bookkeeping cost 1–7%.
- **Dim-0 cache on in 1D**, which unrolls the dim-0 loop: 1D forward up to +9%, adjoint +7–14%.

### 2.6 Dims sorted by basis order on the host — gsvk

The apply shaders treat dims by position:
- the dim-0 cache holds dim 0's factors;
- dims ≥ 1 are evaluated once per outer step;
- the combo split divides dims 0 and 1.

Unsorted, a problem's cost therefore depended on the order of the caller's axes. Factor evaluations per sample with the dim-0 cache:

| orders | as given | sorted |
|---|---:|---:|
| [4,4,4,1,1,1] | 84 | 84 |
| [1,1,1,4,4,4] | 321 | 84 |
| [1,4,4,4] | 193 | 52 |

**What the host does.**
- The gather and scatter's `prepare` (`gsvk/_launch.py`) runs the dims in descending order of basis order. The sort is stable, so equal orders keep the caller's order, and uniform orders are unchanged.
- The per-dim meta arrays and the per-dim spec constants (the variant tables, identity mask, combo split, dim-0 cache size) are filled in that order.
- The shader reads x through a column map in spec constants 18, 19, 24–27 (`SPEC_X_COL_0` .. `_5`, 5 bits per dim, 6 dims a word), so the index folds at compile time.
- **Why not a meta array.** A first version read the map from the meta UBO. That put a dependent UBO load in front of every x load, and cost small dispatches (4096 samples, 4 ch) 6–14% in the forward. At 1e6 samples it was within 0.6%.
- **Variants.** Uniform orders always get the identity map, so they add no pipeline variants.
- A problem whose axes are permuted gets the same pipeline up to the column map, and a bit-identical forward. `test_identity.py::test_dim_order_independent` checks that across all six orders of a 4 / 2 / 1 problem.

RTX 3090, 1e6 sorted samples, 4 channels, GPU min, sorted / unsorted, interleaved:

| orders | forward | adjoint |
|---|---:|---:|
| [1,4,4,4] | 0.41 (565 → 233 µs) | 0.94 |
| [1,1,1,4,4,4] | 0.35 (746 → 258 µs) | 0.96 |
| already in order: uniform 3D | 0.999 | 0.996 |

The adjoint gains less because its atomics dominate. At small n (4096 samples, 1D–4D, uniform orders) the sorted build measures 0.98–1.03 in the forward and 0.99–1.01 in the adjoint.

**Order-1 dims folded as they load.** The dims from NACT up have order 1, so they contribute one factor per sample.
- **Before:** the sample loader held every dim's interval, fraction and coefficient-row offset, and the combo loop folded the order-1 dims into its root partial product (in the adjoint, once per channel chunk). The grouped scatter compared every dim's interval. Per-thread state grew with NDIM × TILE_K, not with the active dims. At 23D the grouped adjoint's TILE_K 2 hit 255 registers and 2 KB of spill and ran 20× slower (§1.1).
- **Now:** the loader keeps the NACT active dims and folds each order-1 dim into `w_tail` / `p_tail` as its column loads, last dim first, the order the stacked products took, so the numerics are unchanged. The stack's root is `w_tail`, and the classification compares `p_tail` (§1.11).
- **Registers** (RTX 3090, adjoint, orders 4,4,4 plus order-1 dims, 4 ch): flat at 48 (K=1) and 64 (K=2) from 4D to 32D, where they had climbed to 128 and 255.

Adjoint, best of TILE_K 1 / 2 against the same before, RTX 3090, 1e6 sorted samples, orders 4,4,4 plus order-1 dims, CLUSTER_ADD on:

| | 4D | 8D | 12D | 16D | 20D | 24D | 32D |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 ch | 1.00 | 0.88 | 0.90 | 0.85 | 0.80 | 0.75 | 0.55 |
| 32 ch | 0.93 | 0.87 | 0.84 | 0.76 | 0.76 | 0.67 | 0.61 |

Default knobs, interleaved in-process A/B, both orders: 1D–8D within ±1.5% (one 1D adjoint run read +2.8%, its reverse −0.3%); 12D (3 active dims) forward −14%, adjoint −3%.

One regression: 16D with 8 active order-2 dims (256 combos), CLUSTER_ADD off, 4 ch, adjoint +7%. SASS is shorter (2698 against 3586 instructions, spill stores 4 against 21) and needs 64 registers instead of 80. More workgroups are then resident, and the per-lane atomics contend. At equal residency (`GSVK_MAX_WGS` = 82 SMs × 8) it is 4% faster. See §1.4 for the residency rule this points to.

### 2.7 Encoded coordinates as (frac, interval) pairs — gsvk

genspline's `x_encoded` is one float32 per sample and dim, `interval + frac`. The fraction gets the significand bits the interval leaves, 24 − log2(interval), so B-spline weights lose accuracy toward the far end of a long axis. Cubic value error, unit-scale coefficients, rms:

| interval | float32 `interval + frac` | `gsvk.ENCODED` |
|---:|---:|---:|
| 1024 | 2.9e-5 | 1e-8 |
| 65 536 | 1.5e-3 | 8e-9 |
| 2^20 | 1.8e-2 | 8e-9 |
| 2^24 | 0.34 (odd intervals unreachable) | 9e-9 |

A sample within an ulp of an interval's right end also rounds into the next interval. A continuous spline hides that; a discontinuous basis (DG, random per-interval pieces) evaluates the wrong piece.

**The format.** `gsvk.ENCODED` is a numpy structured dtype `[('frac', f4), ('interval', i4)]`: 8 bytes, the fraction's float bits in the low word (the bytes of a little-endian `(interval << 32) | frac_bits`). The shaders read a `uvec2`, so no Int64 capability. Apply takes the interval and fraction as stored (no `floor`); a NaN fraction is the skip marker. `pack_encoded` / `unpack_encoded` convert from and to `interval + frac` floats, splitting in float64.

**What it buys end to end depends on the input.** Position error in interval units vs float64 truth, 2^20 intervals, rms (the reference encoders, float32 math as in the shaders):

| coordinates | float32 `i + f` | ENCODED |
|---|---:|---:|
| float32 world, knots [0, 1], far end | 1.8e-2 | 1.8e-2 |
| float32 world, knots [−1, 1], far end | 2.4e-2 | 9.0e-3 |
| float32 world, knots [−1, 1], centre | 1.4e-2 | 8.1e-5 |
| encoded on the host in float64 | 1.8e-2 | 1.3e-8 |

On a domain anchored at 0, a float32 world coordinate already has the float32 `i + f` quantization (the two round at the same magnitude), so encoding it is lossless either way. The pair keeps precision that the input has: host-side float64 coordinates, or world coordinates better resolved than their interval index (a domain centred on 0). A float64 `x_world` for `encode` would extend that to the GPU encode path (§7).

**Encode on a periodic axis.** A knot vector with finite ends is periodic, with period P = kv_hi − kv_lo. Encode takes whole periods off x until it lies in [kv_lo, kv_hi), then finds its interval and fraction:
- *x inside the period:* nothing is taken off; x is located as given. genspline computed `(x − kv_lo) + kv_lo` for every sample, which in float32 is not x. With knots on [−1, 1], x = 0.001 came back rounded to ulp(1) = 1.2e-7, 1/16 of an interval at 2^20 intervals.
- *x outside:* w = x − k·P, with k = floor((x − kv_lo) / P) and one rounding (fma). w is only as precise as x.
- *w just outside [kv_lo, kv_hi):* possible only when x is within rounding of a seam, and there kv_hi and kv_lo are the same point, so w = kv_lo.

The fraction is therefore always in [0, 1], which apply needs: it takes the fraction as given, where genspline's `floor` quietly moved an out-of-range fraction into the neighbouring interval. NaN, and ±∞ on a periodic axis, have no position: they encode to a NaN fraction, which apply skips (genspline put them at interval 0, fraction 0).

**What it costs: bytes.** x doubles, 4 → 8 bytes per dim. RTX 3090, 1e6 sorted samples, GPU median, ENCODED / float32, interleaved in one process (two runs agree within 1%):

| | 1 ch fwd | 1 ch adj | 4 ch fwd | 4 ch adj | 32 ch fwd / adj |
|---|---:|---:|---:|---:|---:|
| 1D order 2 | 1.19 (20.0 → 23.9 µs) | 1.01 | 1.09 | 1.14 | 1.00 / 1.00 |
| 1D order 4 | 1.14 | 1.00 | 1.09 | 1.02 | 1.00 / 1.00 |
| 2D order 2 | 1.18 | 1.04 | 1.16 | 1.04 | 1.00 / 1.01 |
| 2D order 4 | 1.05 | 1.01 | 1.08 | 1.01 | 1.00 / 1.00 |
| 3D, 4D order 4 | 1.00–1.01 | 0.99–1.01 | 1.00–1.01 | 0.99–1.01 | 1.00 / 1.00 |

- The extra time is the extra read, at about DRAM bandwidth (+4 µs for 4 MB in 1D order 2). It shows only where apply is memory-bound: 1D / 2D, low order, few channels.
- At 4096 samples every case is within 1%.
- The sort pays more: `permute` of x 1.55–1.75×, `histogram` 1.03–1.13×, `encode` 0.97–1.27× (1D–3D, async wall per call).

**Alternatives considered.**
- *Int64 in the shader* (`unpackUint2x32` on a `uint64_t`): the same bytes, and it needs `shaderInt64`; the `uvec2` read does not.
- *32-bit fixed point with a per-dim radix* (k = log2(intervals) integer bits): the old bandwidth and uniform accuracy along the axis, 32 − k fraction bits. That is 8 bits more than float32 `i + f` at the far end, but 12 bits at 2^20 intervals against the pair's 24, and it has no NaN to skip with.
- *Interval implied by the sort* (x_sorted holds only the fraction, the interval from `bucket_offsets`): the old bandwidth at full precision in sorted space, at the price of a bucket lookup per sample.

### 2.8 Why the adjoint scales worse with ndim than the forward — gsvk

Both directions cost about the same amount per combo for every sample,
with order^ndim combos. RTX A6000, `bench/bench_apply.py`, 1e6 sorted
samples, order 4, 4 channels, before SG_FULL and the adjoint's TILE_K 2.
GPU median ÷ combos, µs per combo per 1e6 samples:

| | 1D | 2D | 3D | 4D |
|---|---:|---:|---:|---:|
| fwd | 15.3 | 4.9 | 2.9 | 2.4 |
| adj | 11.4 | 7.4 | 8.1 | 8.7 |

- **Forward.** Its number keeps falling because a fixed ~40–60 µs is spread
  over more combos: the DRAM stream of x plus the dual's read and write.
  The primal (64 KB) stays in cache.
- **Adjoint.** It is bound by combo work from 2D on, so it grows about 4×
  per dimension from there.

**Not the atomics.** RTX 3090, same setup, against the adjoint before SG_FULL:
- a build that keeps the reduction but stores nothing is 4–6% faster;
- plain stores in place of the atomics are 0–2% faster;
- CLUSTER_ADD off is 14–43× slower.

**Instructions per combo.** The SASS of the 4D inner loop (the §1.11
recipe) shows the difference:
- **Forward:** about 24 instructions per combo: four `LDG`, four `FFMA`
  and addressing.
- **Adjoint:** about 100 on the one-cell path. Part is the leader shuffle
  and the six-shuffle transposed tree, with their selects and adds. That
  is the reduction over samples: the forward sums over combos in
  registers, but the adjoint must sum across lanes for every combo.
  About 28 more were the convergence masks of the per-channel fallback,
  which SG_FULL removes (§1.11).

With SG_FULL and TILE_K 2 for the grouped scatter (§1.1), RTX A6000, same
setup, GPU minimum, the adjoint gains −12% (1D), −27% (2D), −46% (3D) and
−47% (4D). adj / fwd at 4D goes from 3.4 to 1.8. The rest of the gap is
the tree.

## 3. Driver / SPIR-V quirks

### 3.1 NVIDIA Windows WDDM workarounds

**Owner's note (gsvk).** The DEVICE_LOST episodes below came from a
failing card, not from the driver patterns they were attributed to. gsvk
does not treat these workarounds as constraints. Where one cost
performance, it was dropped: gsvk is asynchronous by default (§5 ASYNC),
and a timed wait replaces the busy-poll. The history stays for reference.

These workarounds are **required** to avoid silent `DEVICE_LOST` on
discrete NVIDIA cards under Windows. Each was confirmed by stress-testing
the alternative until the GPU went `DEVICE_LOST` + `nvidia-smi` reported
"GPU is lost; reboot required." Validation (including
`SYNCHRONIZATION_VALIDATION`) finds zero issues with either pattern — the
bugs are in the driver, not the spec.

**Per-call map/unmap on the host-visible meta buffer.** Historically, a
persistently-mapped `HOST_VISIBLE | HOST_COHERENT` buffer written via
memcpy in a tight loop and read by the compute shader as an **SSBO**
triggered DEVICE_LOST after some number of cycles on NVIDIA Windows. The
workaround was `vkMapMemory + memcpy + vkUnmapMemory` per call (~5
µs/call, invisible vs any dispatch).

Status: both apply and encode meta now ride persistently-mapped
HOST_VISIBLE | HOST_COHERENT buffers — this time bound as **UBOs**, not
SSBOs. The bench's NVIDIA RTX 4070 Laptop (driver 581.80) ran the apply
path across thousands of dispatches with no DEVICE_LOST. The original
symptom may have been driver-version-bounded, or specific to the SSBO
read path rather than UBO. If DEVICE_LOST returns on older NVIDIA
Windows drivers in production, the fix is the same as before: revive
`vkMapMemory + memcpy + vkUnmapMemory` per dispatch around the
`slot->meta_ubo_mapped` write in `do_apply` / `do_encode`. The
`alloc_host_visible_ubo` helper is the only host-visible alloc
currently in the kernel — drop the `vkMapMemory` in its setup and add
the map/unmap pair around the memcpy sites.

**Per-slot concat buffer (merged coefs + kv) for ndim > 1.** A SHARED
long-lived device-local storage buffer used as `vkCmdCopyBuffer`
destination AND compute shader read across many submissions ALSO
triggered DEVICE_LOST. Per-slot ownership (each ring slot has its own
buffer, sees ~1/RING_SIZE of the submissions) plus only freeing on
capacity exceeded keeps each buffer's reuse rate below whatever threshold
the driver bug needs.

**Sync-only submission.** Concurrent ndim > 1 submissions reliably
triggered DEVICE_LOST on the original Turing/WDDM target — likely an
interaction between concurrent transfer→compute barriers, heavier 2D
dispatches, and non-atomic dual writes racing across slots. The ring
stays because per-slot concat ownership is the actual perf win; slots
just take turns instead of running concurrently.

*Update — Ada / NVIDIA Windows driver 581.80:* the historical
DEVICE_LOST symptom **was not reproduced** on RTX 4070 Laptop with
RING_SIZE-deep async submission under `GSVK_ASYNC=1`. All four
bench configs (ndim 1–4, including 4D adj with heaviest atomic
scatter) ran to completion with no DEVICE_LOST and no validation-layer
synchronization warnings during in-flight dispatches. The workaround
should be considered Turing/legacy-specific; the sync model is kept as
default for robustness but `GSVK_ASYNC=1` is safe to opt into
on Ada+.

### 3.2 NVIDIA SPIR-V quirks (Linux + Windows)

Two crash modes hit while tuning the apply shader. Both crash at apply
time with no validation-layer warning; bisecting cold takes hours.

**Buffer-block aliasing at the same `(set, binding)`.** Declaring two SSBO
blocks at the same `(set, binding)` with different `std430` types — the
standard GLSL trick for getting a `vec4`-typed view of a `float[]` buffer
— crashes NVIDIA Vulkan **even when the alias isn't used**:

```glsl
layout(set=0, binding=3, std430) buffer DualBuffer  { float dual[];  };
layout(set=0, binding=3, std430) buffer DualBuffer4 { vec4  dual4[]; };  /* CRASH */
```

Pipeline creation succeeds; the first apply dispatch segfaults inside the
driver. To force vec4 instructions we'd need separate bindings with
their own DSL entries — deferred because the inline-vec4-construction
approach (§2.3) gets ~the same SASS via compiler coalescing.

**Module-level `const bool` derived from a spec const.** Crashes at apply
time **even when unused**:

```glsl
const bool CH_VEC4 = (N_CHANNELS > 0) && ((N_CHANNELS % 4) == 0);  /* CRASH at apply */
```

Same with `for (int v = 0; v < CH_V4_macro; v++)` where the bound macro
expands to a spec-const-derived expression — crashes even without
`[[unroll]]`.

**The safe pattern** for spec-const-dependent branching is a literal-
equality `if` with a fully-hardcoded body:

```glsl
if (N_CHANNELS == 4) {
    vec4 row = vec4(dual[b], dual[b+1u], dual[b+2u], dual[b+3u]);
    /* ... hardcoded 4-wide body ... */
} else {
    /* generic per-channel scalar path */
}
```

The compiler folds the `N_CHANNELS == 4` branch at pipeline-creation time
based on the bound spec-const value. Generalizing to {8, 12, 16} means an
explicit `if / else if` cascade per literal value — ugly but works.

Likely a SPIR-V optimizer bug on whichever pass evaluates spec-const-bool
expressions or spec-const-derived loop bounds. Worked around, not pinned
down.

### 3.3 NVIDIA Linux driver version for `VK_KHR_performance_query`

The extension is not exposed by NVIDIA Linux drivers below ~565, and
driver 595.91 (RTX 3090 / A6000, Linux) does not expose it either. Driver
550 exposes 218 extensions on RTX 3090, **none** containing "performance"
or "profile" in the name. gsvk's counter profile (`GSVK_PERF`)
profiled apply only and went with it (CORE.md §7.5); SASS from the driver
cache is the deterministic check now (§9.8).

## 4. Vendor / extension matrix

| Extension / feature | When | Fallback | Status on target hw |
|---|---|---|---|
| `VK_KHR_timeline_semaphore` (1.2 core) | required | none — fails at device-create | always available on Vulkan 1.2+ |
| `uniformBufferStandardLayout` (1.2 core) | required for the walk's meta UBO std430 layout | none — UBO is unconditional now | always available on Vulkan 1.2+ |
| `VK_EXT_shader_atomic_float` | preferred for adj | CAS retry loop on uint-aliased primal | NVIDIA / AMD desktop: yes |
| `VK_KHR_push_descriptor` | required by every kernel: the gather, scatter, map, encode family and order statistics | every kernel raises `UnsupportedError` (apply had a descriptor-set path until CORE.md §7.5, order statistics until the 2026-10-15 cleanup) | NVIDIA / AMD desktop: yes (~2017+); core in Vulkan 1.4 |
| GLSL `GL_EXT_control_flow_attributes` | used for `[[unroll]]` / `[[loop]]` hints | hints are advisory; drivers may ignore | glslangValidator universal |
| GLSL `GL_EXT_scalar_block_layout` (shader-side) | paired with `uniformBufferStandardLayout` to allow std430 on the apply meta UBO | none — required at shader compile | glslangValidator universal |
| GLSL `GL_EXT_shader_atomic_float` (shader-side) | paired with the Vulkan ext above | CAS path compiled instead | matches the Vulkan-side fallback |

## 5. Runtime knobs (env vars)

| Env var | Default | Range | Effect |
|---|---|---|---|
| `GSVK_TILE_K` | from `tile_k_value(ndim, grouped_scatter, n_channels)` | 1..16 | Force a specific TILE_K, overriding the ndim heuristic |
| `GSVK_WG_SIZE` | from `wg_size_value(ndim)` | 1..1024 | Force a specific workgroup size |
| `GSVK_SMEM_CAP` | 0 (disabled) | 0, 1024, 2048, 4096, 8192 | Enable LDS cache for kv+coefs at the given tier |
| `GSVK_MAX_WGS` | the device's `maxComputeWorkGroupCount[0]` | ≥ 1 | Cap on dispatched WG count below the natural count (the grid-stride loop handles the rest). See §1.4 |
| `GSVK_RESIDENCY` | the adjoint's working-set rule where the SM count and L2 size are known; the natural grid otherwise and for the forward | ≥ 0 | *New in gsvk.* Workgroups per SM, grid x × y, both directions; `0` the natural grid. A capped grid takes its chunks from the queue. See §1.4 |
| `GSVK_L2_BYTES` | `knobs.L2_BYTES_BY_NAME` (6 MiB on GA102), else unknown | bytes | *New in gsvk.* The L2 size the adjoint's residency rule compares the working set with; unknown leaves the natural grid. See §1.4 |
| `GSVK_DEBUG` | unset | any value enables | Print per-call GPU time via timestamp queries |
| `GSVK_CACHE_DIR` | unset | directory path | Persist the per-device `VkPipelineCache` blob across runs. File name `gsvk_pipeline_cache_v<vendor>_d<device>_dv<driver>.bin` under the given dir. Saves ~5 ms × first-call-per-variant of cold-start SPIR-V → SASS compile after the first run. Driver validates and silently rejects stale blobs on load |
| `GSVK_ASYNC` | on (gsvk; the C kernel defaults to off) | `0` disables | Kernel calls submit and return; the next reuse of a ring slot waits on its prior signal. Every submission waits on the previous one's timeline value, so outputs are safe to read without `wait_idle` (a read waits for the work before it). `0` waits after every call, as the C kernel does. Wall-clock loops measure throughput under async and per-call latency under `0`; `bench/bench_evaluate.py --mode sync async` reports both next to GPU time. The C kernel kept sync as the default because of the §3.1 DEVICE_LOST reports, which came from a failing card, not a driver bug |
| `GSVK_SPIN_US` | 500 (timed wait) / 64 (poll) | ≥ 0 | *New in gsvk.* How long a host wait spins before blocking. Where the driver spins inside a timed `vkWaitSemaphores` (probed per device; NVIDIA does for timeouts up to ~500 µs) the wait is one timed call with the GIL released, and waits expected to run longer than the spin sleep first. Elsewhere gsvk polls from Python, holding the GIL between polls |
| `GSVK_WAIT_MODE` | auto | `timed`, `poll` | *New in gsvk.* Overrides the per-device probe that picks the wait strategy above |
| `GSVK_FORCE_CAS` | unset | any non-zero value enables | Force the `atomicCompSwap`-on-uint adjoint-scatter fallback even when `VK_EXT_shader_atomic_float` is available. Bench-only knob for re-measuring AF vs CAS on new hardware (see §2.2.1) |
| `GSVK_MAX_CACHED_CH` | tiered by `knobs.channel_tier`: 4 for ≤ 4 channels, else 8 (GPU, ndim ≤ 2 or ≤ 8 channels) or 16 | 1..256 | Channel-chunk size for the per-thread register cache (`acc[TILE_K][MAX_CACHED_CH]`). Lower → more chunks per sample but more occupancy; higher → fewer chunks but risk of register-spill / occupancy drop. Setting it forces one tier for every `n_channels`. See §1.9 |
| `GSVK_MAX_REGISTER_CH` | `MAX_CACHED_CH` (register-only) | 0..64 | Register tier of the layered acc/dv cache; the rest of each chunk lives in shared memory. 0 = pure SMEM, `MAX_CACHED_CH` = pure registers. See §1.9 |
| `GSVK_TRANSFER_QUEUE` | off | `1` enables | *New in gsvk.* `Tensor.write` / `numpy` on a transfer-only queue family (the copy engines) when the device has one; tensors are then shared CONCURRENT between the two families. It pays when other work time-slices the compute queue: on a contended RTX 3090, a 4 KB write went from 3.3 ms median to 0.05 ms and 16 MB from 4.2 to 2.2 ms. On an idle GPU, small transfers cost about 23 µs more (the cross-queue semaphore). `zero` / `copy_from` stay on the compute queue, where they run 10–20× faster. Read at device creation |
| `GSVK_UMA` | off | `1` enables | *New in gsvk.* Where the first device-local memory type is also host-visible and coherent (in practice CPU drivers; ANV, RADV and MoltenVK list a device-local-only type first), map tensors and `write` / `numpy` them in place instead of through staging copies. Each call first drains queued work, and every recording then ends with a barrier to the host. llvmpipe: 4 KB write / read 31 / 38 → 3 µs, 16 MB 1.86 / 1.95 → 0.83 / 0.95 ms. Needs the pool; read at device creation |
| `GSVK_POOL` | on | `0` disables | *New in gsvk.* Caching tensor allocator (`gsvk/_pool.py`): sub-allocation up to 1 MiB, cached size classes above; `0` gives each tensor its own `vkAllocateMemory`. Read when the device is created |
| `GSVK_HIST_MODE` | `smem` for small dense B, else `rank` | `smem`, `rank`, `atomic` | *New in gsvk.* Histogram count / indices strategy. See §1.12 |
| `GSVK_DIM0_CACHE` | on for the forward at ndim ≥ 2; adjoint up to 8-channel chunks | `0` disables, `1` forces on | *New in gsvk.* Evaluate dim 0's factors once per sample into registers instead of once per outer combo iteration (spec constant 17). See §2.5 |
| `GSVK_CHUNK_SPLIT` | fill ~1024 workgroups on GPUs, 1 on CPU | ≥ 1 | *New in gsvk.* Cap on the grid y dimension that channel chunks are spread over; 1 walks them serially per workgroup. See §1.9 |
| `GSVK_COALESCE_DUAL` | on for the forward from 16 channels on GPUs (register-only tiers) | `0`, `1` | *New in gsvk.* Stage the forward write-back through shared memory so each warp stores whole rows. See §1.9 |
| `GSVK_CA_MAX_NCH` | unset (occupancy-aware default) | ≥ 0 | Force CLUSTER_ADD on for `n_channels ≤` the value, off above it; 0 disables it everywhere. See §1.11 |
| `GSVK_CA_MAX_CHANGE` | 0.79 (1 / subgroup size past 32 lanes) | ≥ 0, a float | *New in gsvk.* Change rate (`gsvk.order_stats`) up to which the default turns CLUSTER_ADD on; 1 turns it on everywhere (`n_channels ≤ 256`). `GSVK_CA_MAX_NCH` takes precedence. See §1.11 |
| `GSVK_GROUP_REDUCE` | on for GPUs, off for CPU devices | `0`, `1` | *New in gsvk.* Load the grouped scatter module (`_grp`) where the device supports subgroup shuffle and ballot, else `_nosg` (per-lane atomics, no CLUSTER_ADD). See §1.11 |
| `GSVK_FORCE_NO_SUBGROUP` | unset | any value enables | Fail the subgroup probe: the `_nosg` build, CLUSTER_ADD = 0. See §1.11 |
| `GSVK_FORCE_NO_PUSH_DESCRIPTOR` | unset | any value enables | *New in gsvk.* Behave as a device without `VK_KHR_push_descriptor`: every kernel raises `UnsupportedError`. |

## 6. Test matrix

| GPU | Arch | Driver | OS | Status |
|---|---|---|---|---|
| RTX A6000 | Ampere GA102 | NVIDIA 550, 595.91 | Linux | confirmed working; primary tuning target |
| RTX 3090 | Ampere GA102 | NVIDIA 550, 595.91 | Linux | confirmed working; gsvk's tuning and fuzzing target |
| llvmpipe (lavapipe) | CPU, AVX2 | Mesa, LLVM 21.1.8 | Linux | gsvk: full suite, VVL synchronization validation, subgroup widths 4/8/16 |
| Quadro T2000 Max-Q | Turing | (legacy) | Windows | historical reference for original WDDM workarounds |
| RTX 4070 Laptop | Ada AD106 | NVIDIA 581.80 | Windows | confirmed working; K-sweep confirms K=1 best for ndim≥3 (same as Ampere), no Ada-specific tuning needed |
| RTX 4090 / L40S | Ada | — | Linux | not measured; defaults likely fine but unverified |
| AMD RX / Mesa RADV | RDNA2+ | — | Linux | not measured |
| Intel Arc / ANV | Xe-HPG | — | Linux | not measured |
| AMD Radeon 610M | RDNA2 integrated | AMD 24.10.02 | Windows | confirmed working (C kernel) with the meta on a UBO (max_pc=128 bytes wouldn't fit a push-constant meta) |
| Apple Silicon / MoltenVK | — | — | macOS | untested; the metas are UBOs, so the 128-byte push-constant floor is no obstacle; `uniformBufferStandardLayout` support is the open question |

## 7. Open follow-ups

- **IS_ADJOINT split**: landed in gsvk (§2.4), since 2026-09 as two SPIR-V modules.
- **float64 world coordinates for `encode` (gsvk)**: `gsvk.ENCODED` keeps
  the precision its input has (§2.7), but `encode` takes float32 world
  coordinates, which on a domain anchored at 0 carry the old float32
  `interval + frac` loss. A float64 `x_world` (the bisection and the
  fraction in fp64, a few ops per sample and dim) would carry full
  precision through the GPU encode path.
- **WG sweep at n_samples ≥ 1e7**: at that scale 1D fwd transitions from
  launch-overhead bound to compute bound, and WG choice gets real
  leverage. gsvk's per-direction picks (§1.2) were swept at 5e5–1e6.
- **Other architectures (gsvk)**: every gsvk default was measured on
  GA102 only. The WG / TILE_K pickers, channel tiers, coalescing and
  combo-split thresholds, and CLUSTER_ADD thresholds want a re-sweep on
  Ada, Hopper, AMD and Intel. An autotuner that sweeps them on the user's
  device is planned separately.
- **NVIDIA subgroupMin / subgroupMax miscompile (gsvk): closed
  (2026-10-15).** §1.11 describes the cause. No build uses an integer
  subgroup reduction any more (the plain module, the last one, was
  removed: CORE §7.7), and tests/test_abi.py checks every module, so no
  targeted fuzz or driver re-check is planned. A general grid sweep, for
  other kinds of faults, comes at a later stage.
- **Density (gsvk)**: the adjoint's regime turns on samples per cell
  (§1.1, §1.4, §1.11). Open:
  - **The sparse floor.** After the runs class the adjoint is still about
    4× the forward at 4–16 samples per cell and 6× at 1. 3D, 4 channels,
    sorted, CLUSTER_ADD on: 959, 844 and 2512 µs at 4, 16 and 1 per cell,
    against 229, 216 and 427 for the forward. Measured 2026-09-30 on the
    RTX 3090:
    - **At 4–16 per cell the cost is the segmented scan, not the
      atomics.** Dropping every atomic but keeping the scan saves 13–18%
      (959 → 789 µs at 4 per cell). Dropping the scan as well gives 188.
      At 1 per cell the atomics are 70% of the time.
    - **A global float atomic costs per 128-byte line per instruction,** at
      12–15 G line operations/s. 32 consecutive floats in one instruction
      run at 371 G floats/s; scattered ones run at 15 G/s. The runs class
      issues one atomic instruction per channel.
    - **Rejected:**
      - Shared-memory accumulation of a block's cells, then one global
        atomic per cell: 1.0–3.8× slower with a 4 KB box, 1.1–7× with
        24 KB. Shared float `atomicAdd` is a compare-and-swap loop
        (`ATOMS.CAST.SPIN`), and the box lowers occupancy. The driver also
        turns shared `atomicMin` / `atomicMax` into `REDUX` (§1.11).
      - A gather adjoint over the sort's bucket offsets, one thread per
        primal cell, with the halo's samples staged in shared memory:
        0.37–0.44× the time of forced CLUSTER_ADD at 1 per cell, about even
        at 4, and slower above. Its parallelism is the cell count.
      - A scan depth from the longest run: 15–50% slower at 4–16 per cell,
        because the variable bound stops the unrolling.
    - **Open:**
      - One atomic instruction for all channels of 8 runs (a transpose
        after the scan), where the atomics dominate, up to about 2 per cell.
      - Runs at TILE_K above 1: a lane's adjacent samples summed in
        registers before the scan, the one way below the scan's cost at
        4–16 per cell.
  - **Runs below half a sample per cell** lose to per-lane atomics; runs at
    TILE_K above 1, and subgroups wider than 32 lanes, take per-lane atomics.
  - **Residency** (§1.4, docs/ORDER.md §9): the rule was fitted on the RTX
    3090 and checked on the A6000, both GA102. Open there: the forward, which
    gains up to 2.9× from fewer workgroups per SM but follows no working-set
    rule yet; block-shuffled input; TILE_K and RUNS from the change rate.
  - **A miss on clustered data** (2026-10-15, RTX 3090, gsvk `prune-apply`).
    The case is rowsolve's CFD phantom: 2M data rows in 4D, order 4, 5
    channels. They are clustered in the vessel: 0.23 rows per finest cell
    overall, 1.19 per occupied cell, change rate 0.85.
    - **Where the step's GPU time goes:** the data term's scatter 40%, the
      physics term's scatter 35%, the gathers 17%, the BPX transfers 5%,
      `Map` 3%.
    - **Method:** each knob forced in its own process; every result
      matched the default's to 3e-7.
    - **Residency.** The rule takes 2 workgroups per SM: their working set
      is 5.8 MiB, against a limit of 8.5 (6 MiB L2 × 4^0.25). At 1 per SM
      (3.4 MiB) the scatter takes 0.84× the time. What counts is resident
      threads per SM:

      | Threads per SM | vs default |
      |---|---|
      | 64–96 (1 × 96, 1 × 64, 2 × 32, 3 × 32) | 0.83–0.85 |
      | 192 (the default) | 1 |
      | 288 | 1.18 |
      | 384 | 1.30 |
      | the natural grid | 2.16 |

      Counted in 128-byte lines instead of cells, the working set is only
      7–8% larger, so the measure holds. The 4D allowance is too generous
      here.
    - **CLUSTER_ADD** is off by the change rate (above 0.79). Forced on,
      the scatter takes 0.90× at 2 per SM and 0.98× at 1. Where §1.11 set
      the threshold, 3D at 4 channels lost 10% at a change rate of
      0.86–0.91.
    - **Best:** CLUSTER_ADD on, 2 × 32 lanes per SM: 0.81× (65.5 → 52.8 ms
      a call), about 7% of the step.
    - **No change:** TILE_K 2 0.99×. **Worse:** TILE_K 4 1.19×, WG 128 or
      256 1.16×.
    - **Splitting the rows by channel doesn't help.** Each row reads one
      channel (velocity rows w, wall rows the indicator). Two
      single-channel terms give the same residuals but cost 1.15× per
      Gauss–Newton product: the atomics cost per line, not per channel
      (the sparse floor above).
    - **Open:** both rules were fitted on uniform data at ≥ 0.5 per cell.
      A change has to hold against §1.4's 136-configuration sweep and
      §1.11's calibration. `GSVK_RESIDENCY` is no workaround: it
      sets both directions, and the gather goes from 14.7 to 26.5 ms.
  - The WG and channel-tier defaults were measured at 1–4 dims only.

## 8. gsvk after the 2026-09 audit, against the pristine port

Measured on 2026-09-26 with `bench/bench_apply.py` (the pristine tree ran
the same bench). Setup:
- 1e6 sorted samples, order 4, min of repeats;
- NVIDIA 595.91.07;
- the contention probe showed other tenants' processes resident but idle (≤ 1% SM).

The changes behind the numbers:
- **Shaders:** the forward rework (two-level combo loop, Horner), the IS_ADJOINT and OVERWRITE splits (§2.4), grouped scatter for the adjoint (§1.11), channel tiers, coalescing, chunk and combo splits (§1.9), and the histogram modes (§1.12).
- **Host:** lazy async (§5), the recording caches, the tensor pool, and the host fast path.

**GPU time per call, µs** (pristine → final, speed-up):

| | A6000 4 ch | A6000 32 ch | 3090 4 ch | 3090 32 ch |
|---|---|---|---|---|
| 1D fwd | 61.9 → 57.1 (1.08×) | 1406 → 534 (2.63×) | 53.6 → 47.7 (1.12×) | 1389 → 552 (2.52×) |
| 1D adj | 155 → 41.6 (3.72×) | 3746 → 303 (12.4×) | 152 → 39.6 (3.84×) | 3722 → 296 (12.6×) |
| 2D fwd | 204 → 94.8 (2.15×) | 2765 → 652 (4.24×) | 199 → 91.1 (2.18×) | 2749 → 643 (4.27×) |
| 2D adj | 647 → 134 (4.82×) | 14270 → 791 (18.0×) | 649 → 131 (4.95×) | 14205 → 780 (18.2×) |
| 3D fwd | 1008 → 343 (2.94×) | 5531 → 1444 (3.83×) | 986 → 337 (2.93×) | 5490 → 1425 (3.85×) |
| 3D adj | 2410 → 648 (3.72×) | 30108 → 3446 (8.74×) | 2380 → 640 (3.72×) | 29783 → 3427 (8.69×) |
| 4D fwd | 5042 → 1430 (3.53×) | 22327 → 5440 (4.10×) | 4925 → 1388 (3.55×) | 22096 → 5328 (4.15×) |
| 4D adj | 11546 → 2830 (4.08×) | 123262 → 14322 (8.61×) | 11439 → 2618 (4.37×) | 120518 → 14792 (8.15×) |

Two things to note about the GPU-time table:
- 1D forward at 4 channels is close to launch-bound, so it gains least.
- The 32-channel adjoint gains most, because the channel-tier cliff (§1.9) is gone.

**Wall time per call on the A6000 at 4 channels, µs**: a loop of calls on one input, drained at the end.
- **Default** is sync for pristine and async for final; this is what an unconfigured caller sees.
- **Sync** is `GSVK_ASYNC=0` on the final tree: the latency of one blocking call.

| | pristine sync → final async (default) | pristine sync → final sync | pristine async → final async |
|---|---|---|---|
| 1D fwd | 113 → 65.3 (1.73×) | 113 → 76.3 (1.48×) | 80.9 → 65.3 (1.24×) |
| 1D adj | 225 → 52.6 (4.27×) | 225 → 62.4 (3.60×) | 178 → 52.6 (3.38×) |
| 2D fwd | 272 → 114 (2.39×) | 272 → 122 (2.22×) | 238 → 114 (2.09×) |
| 2D adj | 754 → 159 (4.75×) | 754 → 167 (4.51×) | 722 → 159 (4.55×) |
| 4D fwd | 5505 → 1587 (3.47×) | 5505 → 1579 (3.49×) | 5641 → 1587 (3.56×) |
| 4D adj | 11760 → 3016 (3.90×) | 11760 → 2916 (4.03×) | 12124 → 3016 (4.02×) |

The 3090 shows the same wall-time pattern.

**Host cost per `apply` call, µs**: from `bench/bench_host.py` on llvmpipe with the submit stubbed out, 256 samples, 4 channels.

| | 1D | 2D | 4D |
|---|---|---|---|
| Cache hit, call period 1–2 | 8.2 → 1.5 | 11.4 → 2.7 | 15.5 → 2.8 |
| Call period 3–5 (pristine re-recorded every call) | 30 → 1.5 | 55 → 2.9 | 69 → 3.0 |
| Call period 9 (beyond the 8-recording LRU; records every call) | — → 10.0 | — → 12.2 | — → 13.0 |
| Of which input validation | 2.2 → 0.9 | 3.3 → 1.1 | 5.2 → 1.7 |

The final tree passed the following gates:
- the unit suite on the A6000, the 3090 and llvmpipe, in both the async and sync modes;
- VVL synchronization validation on llvmpipe with no messages, in six configurations: default, sync, grouped scatter forced, UMA, pool off, and transfer queue;
- the seeded stress test at 4 × 1500 ops on both GPUs;
- an 8-thread correctness run on both GPUs, in both modes.

## 9. The programmable kernels (`gsvk.Gather`, `gsvk.Scatter`)

`gather` and `scatter` (docs/GATHER.md) began as the fit
kernels; the least-squares Fit moved to rowsolve (its docs/FIT.md). §9.1–9.6
keep the measurements from the fit's time, §9.7 phase 2's (docs/CORE.md
§7.3), when the pair took apply's channel loop and dims. §9.1–9.6: RTX 3090 (595.91), 1e6 samples sorted by cell, a periodic uniform
cubic with value / first / second-derivative variants, 4 channels. The
prototypes are in the 2026-09-29/30 session scratchpad (`nop/`, `delayed/`).

### 9.1 Cost against N separate applies

The N-tpb term walks the combos once per pass for all its tpbs. The baseline
is N tuned forwards plus N tuned adjoints, timed one tpb at a time (cycling
eight different apply calls through the caches in one loop measured 2.5×
slower and is not a fair baseline).

| Term | N | Jet | Saved | `gradient` | `step` | N × (fwd + adj) | Ratio |
|---|---|---|---|---|---|---|---|
| 2D 64², data fit | 1 | 4 | 4 | 0.150 ms | 0.153 | 0.177 | 0.85 |
| 2D 64², Σ_j p_j E_j − y | 4 | 16 | 4 | 0.226 | 0.260 | 0.687 | 0.33 |
| 3D 16³, data fit | 1 | 4 | 4 | 0.456 | 0.516 | 0.507 | 0.90 |
| 3D 16³, Σ_j p_j E_j − y | 4 | 16 | 4 | 0.654 | 0.733 | 2.055 | 0.32 |
| 3D 16³, Navier–Stokes | 7 | 24 | 16 | 0.951 | 1.056 | 3.771 | 0.25 |
| 3D 24³ (72 per cell), Navier–Stokes | 7 | 24 | 16 | 0.971 | 1.085 | 4.222 | 0.23 |

Medians of three interleaved runs; the ratio is `gradient` against the
baseline.

- **At N = 1 the fit costs about the tuned apply pair** (0.85–0.90×), so
  the ratios measure the design, not a tuning gap.
- **Coefficient loads and scatters dominate a walk.** Navier–Stokes, with 7
  tpbs and a 24-entry jet, costs 2.0× a single-tpb step.
- **`step` costs 2–15% over `gradient`.**
- **`hvp` at a linearised primal costs 0.95–1.10× `gradient`** (two runs):
  0.14–0.15 / 0.24–0.25 / 0.48 / 0.69 / 0.91–0.92 / 0.98–0.99 ms down
  the table. It walks v once (the tangent forward, which reads the saved
  jet entries) and scatters once, as `gradient` walks the primal and
  scatters.
- **`diagonal` at a linearised primal costs 0.46–0.72× `gradient`** (two
  runs): 0.077 / 0.105 / 0.25 / 0.33 / 0.62–0.65 / 0.69–0.70 ms down the
  table. It is one adjoint pass. The Navier–Stokes terms keep 33 Jacobian
  entries per sample, so they run at TILE_K 1 (K 1 past 32).
- **The loss reduction costs 0.032–0.034 ms** for the four-residual terms,
  which read 16 MB of saved state, and 0.066–0.084 ms for Navier–Stokes. Its
  saved rows are 16 floats wide, of which the residuals are the first 4, so
  the pass reads every row's cache lines. `loss()` with current residuals
  is a 0.07–0.10 ms round trip; the host sum it replaced took 13.7–28.5
  ms.

### 9.2 Programs as straight-line SPIR-V

A fit program is compiled into its pipelines, never interpreted. The design
went through three forms, measured on an RTX 3090 (595.91) unless noted.

**A tape read from a buffer at runtime:** 256 B of local memory per
thread, a 233 KB binary and 9.7 KB of shared-memory spill. Rejected.

**The tape as specialisation constants, walked by an unrolled loop**
(through 7c668ea). After specialisation each index is constant, so the
walk folds to the program's instructions: 0 bytes of local memory, and the
NS program at 63 registers against 62 for straight-line GLSL. It held
only while the driver unrolled the loop, though:
- **Why it can fail.** The opcode comes from the tape word at the loop
  index, so nothing folds before unrolling. The driver costs the unroll
  as the whole dispatch chain times the tape length.
- **Five operations** (+ − × neg abs): forward tapes compiled straight-line
  up to 151 instructions (an 11 KB binary). At 215 the binary jumped to
  47 KB, an interpreter loop.
- **The full instruction set** (40 opcodes) in one chain: no unrolling
  from about 55 instructions. linear4 and NS forwards grew 2.7x, with
  local-memory spills. A program using sin interpreted its 55-instruction
  forward in 0.712 ms, against 0.181 ms for a polynomial program of the
  same length.
- **Nothing inside the shader fixed it:**
  - opcode guards, computed in a function or as global
    specialisation-constant expressions (OpSpecConstantOp);
  - a switch;
  - 512 straight-line call sites, which hit the inliner's budget (ns4
    forward 166 KB);
  - DontInline on the dispatch function: 112-426 KB binaries.
- **Two loops chosen by a specialisation constant** kept polynomial
  programs identical, but left programs with new operations interpreted.

**The program spliced in as SPIR-V** (gsvk/_spirv.py, GATHER.md §4). Each
tape becomes straight-line SSA code in place of a stub function, so the
driver never decides about unrolling. Against the interpreter of 7c668ea,
nine terms, all six pipelines each:

- **Compiled code.** Registers, shared and local memory are the same, and
  binaries are within 2%, except the scaling pipelines. Their tapes, the
  longest at 161+ instructions, had partly fallen off the cliff:
  - linear4 3D: 96 → 64 registers, 192 B of local memory → 0;
  - ns4: 400 B of local memory → 0, binary 95 KB → 71 KB.
- **Time** (in-process A/B):
  - gradient, hvp, diagonal and forward: 0.981-1.013;
  - scaling: 0.587 (linear4 3D), 0.89-0.90 (NS 3D), 0.97 (ns4).
  - The sin program's forward: 0.182 ms, the same as the polynomial
    program.
- **Code size** grows linearly with the tape: 10.0-11.9 KB for forward
  tapes of 55-215 instructions, 31 registers, no spills.
- **Pipeline creation:** 9-39% faster on NVIDIA (1.5-2.3 s for a term's
  six pipelines) and 45-60% faster on llvmpipe (0.22-0.44 s). The driver
  no longer unrolls a 512-step loop.

**The per-tap phase** was checked the same way when it replaced the
adjoint's hard-coded modes (Σ G·w, |w|, the jacobian groups' (Σ J·w)²),
then as interpreted words (RTX A6000):
- registers, shared and local memory are identical in all 54 pipelines;
- 27 of 44 distinct binaries are byte-identical;
- adjoint time 0.975-1.03, within the spread of an A/A control;
- no REDUX guard fault (§1.11).

It is now emitted with the rest of the adjoint program.

### 9.3 Knob choices

- **Forward TILE_K = 1.** In the prototype, K = 2 cost +16% for the 2D
  four-tpb term and +9% for the 3D data fit, and was within 4% for
  Navier–Stokes.
- **Adjoint TILE_K:** apply's density rule (§1.1: K = 2 only past a
  subgroup's span), with K = 1 above 32 jet entries. Navier–Stokes at K = 2
  takes 128 registers.
  - At 72 samples per cell (3D 24³ Navier–Stokes) K = 2 takes 0.91× the
    time of K = 1: `gradient` 0.97 ms against 1.07, `step` 1.09 against
    1.19. Before apply's adjacent sample mapping (e9426e3), a lane's
    samples were a workgroup apart, and a forced K = 2 there was the §1.1
    cliff: 4.9 ms against 0.68.
- **CLUSTER_ADD, SG_FULL, RUNS:** as the apply adjoint's, CLUSTER_ADD
  from the term's measured change rate (`gsvk.order_stats`, §1.11). The
  fit adjoint shares apply's sample mapping (adjacent with CLUSTER_ADD)
  and its runs class.
- **The residency cap only for per-lane atomics.** Apply's rule (§1.4)
  sizes the window that its chunk queue keeps contiguous. The fit kernels
  stride the grid, so with CLUSTER_ADD a capped grid spreads the
  workgroups apart instead. RTX 3090, 4D 48³×80, 5 channels, 6.4M
  samples, the vkjet phantom's shape:
  - sorted (CLUSTER_ADD on): every fit adjoint takes 123 ms on the natural
    grid, 179 at the rule's 8 workgroups per SM, 154-189 at 1-12 per SM;
  - unsorted (per-lane atomics): the rule's 1 per SM takes 634 ms, the
    natural grid 1208.

  With CLUSTER_ADD the fit kept the natural grid until its kernels took
  their chunks from the queue. Since phase 2 they do, and the cap is
  apply's (§1.4).
- **Order-1 dims fold at load** since phase 2, as apply's, into a factor
  per tpb (each distinct piece evaluated once).

### 9.4 Schemes measured and rejected

- **Scattering the step straight into the primal.** The fit stalls at
  |u − u_ls|/|y| ≈ 1e-6 (2D 64², ω 0.5–1.1) where the float64 model reaches
  1e-9: near convergence each atomic adds about 1e-9 to coefficients of order
  1, under half a float32 ulp. `step` gathers the whole gradient in a buffer
  and applies it with `kernel_fit_update`.
- **The delayed residual.** One walk per step, scattering the residual saved
  at the sample's previous visit while gathering the next.
  - It converges to least squares, and is stable to ω ≈ 1.3–1.6 on the GPU
    (the synchronous model: ω < 1), because updates within a dispatch
    shorten the delay.
  - It costs 0.75–1.13× a forward plus an adjoint, and needs about twice the
    updates of a fresh residual (stable to ω < 2): error 1.7e-6 against
    8.8e-7 after 400 updates.
- **Both walks fused in one dispatch.** Correct, and as fast to converge as
  separate dispatches, but 1.3–1.5× their cost on dense data: its first walk
  gathers with the adjoint's loop layout, at half the forward's speed.
- **Per-coefficient local updates**, `c_i += η w_i (y − c_i)`. This is exact
  SGD on the separable bound Σ w_i (y − c_i)².
  - It converges to a local average, with error about h² f''/3 for a cubic:
    1.3e-2 at 64 cells, against 3.5e-6 for least squares.
  - A stencil correction on the coefficients stalls at a sample-placement
    floor of about f'·h/√(samples per basis), 1.5e-3 at 256 cells.
  - With a derivative operator the error is O(1).

### 9.5 Precision of D

D sums positive terms, and float32 atomics limit it once one coefficient
receives about 1e4 additions or more. In the fuzz's worst case, 4D orders
(4, 4, 3, 5) on a 2⁴ grid put about 96,000 additions on each coefficient,
and D came within 7.5e-5 of the float64 oracle. The error was 1.2e-6 at
9,600 additions and 5e-7 at 960, and residuals and gradients stayed near
1e-6. The grouped scatter at TILE_K 2 adds its partial sums in another order.
One case was 4D, orders (5, 5, 5, 4), with about 62,500 additions a
coefficient. At that case's full size D was off by 1.2e-4 and the gradient by
3.6e-5; at 1/10 of the samples by 8.6e-6 and 1.9e-6, at 1/100 by 7.2e-7.
D only sets the step size, so this costs nothing. A fuzz tolerance has to
allow for how many additions a coefficient receives.

The fit fuzz ran 12 knob sets over 250 random cases each: the defaults,
TILE_K 1, 2, 3 and 5, workgroups of 48, 80 and 256 (partial subgroups), the
CAS build, the plain module, CLUSTER_ADD off, and no shared memory. The cases
drew 1D–4D, orders 1–5, up to 6 tpbs with random variants, 1–8 channels,
random polynomial programs, densities 0.5–400 per cell, and unsorted input,
NaN rows, negative intervals, explicit tables and strides.
- Residuals were within 1.2e-6 and gradients within 3.9e-5 of the float64
  oracle everywhere.
- The only results over its 1e-4 tolerance were D in four cases of 46,875 to
  100,000 additions a coefficient (at most 1.6e-4).

### 9.6 Accuracy and NaN of the instruction set

Each function on exact float32 inputs, the payload carrying the argument
so the GPU and float64 see the same value. RTX 3090, 2e5 inputs each:

| Function | max rel | p99 rel | max abs | Where |
|---|---|---|---|---|
| exp (−10..10), pow (x^0.7) | 5e-7, 9e-7 | ≤ 7e-7 | | GPU |
| sqrt, rsqrt, 1/x, a/b, atan2 | ≤ 1.8e-7 | | | GPU |
| tanh, log1p, expm1 | ≤ 3.2e-7 | | | series near 0 (gsvk/_spirv.py) |
| log (e^-20..e^20) | 1.6e-3 near 1 | 2.3e-7 | 2.3e-6 | GPU |
| sin, cos (−π..π) | 6e-3, 6e-2 near their zeros | 6e-6 | 4e-7 | GPU |
| sin (−200..200) | 1.0 near zeros | 5e-4 | 2e-5 | GPU |

The GPU's sin, cos and log have absolute error, and sin and cos lose
accuracy as |x| grows: reduce a phase before taking its sine. The owner
chose them over software versions (2026-10-06).

**NaN.** min, max and sign propagate NaN (as np.minimum, np.maximum and
np.sign), and comparisons with NaN are false, as on the host.
- The fit modules declare SignedZeroInfNanPreserve (float controls,
  capability 4466, mode 4461). Without it, NVIDIA turned
  `a < b ? a : b` into its min instruction, which returns the non-NaN
  operand: `min(x, NaN)` gave x on 60 of 300 rows.
- The mode cost nothing measurable here. The 3090, A6000 and llvmpipe all
  support it.

### 9.7 Phase 2: apply's channel loop and dims, against apply

The identity programs at K = 1 (`Gather(E + d)` with `masked='keep'` for
apply's accumulating forward, `Gather(E)` for its overwriting one,
`Scatter({(0, 0): d})` for its adjoint) take the same variant as apply on
every problem measured: the same tiers, TILE_K, workgroup, coalesce,
combo split, dim-0 cache, CLUSTER_ADD and RUNS. What differs is the code
around them. RTX 3090 (595.99), 1e6 sorted samples, order 4, GPU
timestamps, in-process and interleaved, clocks held up by load
(`bench/bench_identity.py`; the A/B script interleaves 6 rounds of
0.25 s of load and 20 timed calls each).

- **The program meta UBO.** Every weight read its coefficient offset from
  the program meta (binding 8), a second UBO beside apply's meta. Variant
  0's offset is apply's `coef_offset`, so it comes from there now, and the
  coefficient staging uses apply's total when every dim has one piece. At
  n = 64 (a dispatch's floor) the identity's GPU time over apply's went from
  +0.4–2.1 µs to +0.06–0.32 µs (1D–3D, both directions).
- **The program's inputs.** The gather's program read its input rows in
  the store phase: the cooperative store (the coalesced path) loops over
  its entries, so each invocation issued one dependent load at a time,
  after the barrier. Apply's forward loads the dual rows it accumulates
  into per lane, before the walk. Accumulating forward, identity / apply:

  | Inputs load | 1D 32 ch | 2D 32 ch | 2D 256 ch |
  |---|---|---|---|
  | in the store phase, one at a time | 1.22 | 0.95 | 1.14 |
  | per lane before the walk, into the tile | 0.90 | 1.12 | 1.02 |
  | in the store phase, batched (**kept**) | 1.12 | 0.91 | 1.04 |
  | batched, before the barrier | 1.17 | 1.00 | 1.04 |

  64 samples per cell. Loading before the walk needs the tile to carry
  the inputs to the invocation that runs the program: 9 → 17 floats a row
  at 32 channels, which costs 2D's 64-wide workgroups their occupancy;
  1D's 96-wide ones gain from the overlap. The overwriting forward reads no
  input and is within 1% of apply at all three.
- **The chunk's primal base.** The gather formed each group's primal
  address as `(prim + g_base + g) · K` per load; apply adds `prim +
  ch_base` once a combo and loads at immediate offsets. Hoisted as apply's:
  3D 4 ch 1.04 → 1.01, 4D 4 ch 1.12 → 1.07 (both forms).
- **The host.** A call validated every argument (24 µs over apply's
  10 µs a call at n = 64, async). Apply's validated-call cache, keyed on
  the arguments as passed and the device's free epoch, brings a repeated
  call to 0.5–0.9 µs over apply's host time (2.5–4.6 µs, submission
  stubbed out); the rest is the list arguments and the wider key.
- **Left at phase 2's end:** 4D 4 ch forward +7%, 1D adjoint at high
  density +10–14%; both closed in §9.8. On llvmpipe the identity runs
  1.2–1.37× apply in both directions with the same variants, with or
  without the IEEE-exact mode: Mesa / LLVM's code for the programmable
  modules, not the tiers.
- **Local memory in the scatter** (pipeline statistics, RTX 3090, 595.99):
  the 4D adjoint at 32 and 256 ch compiles to 80 registers and 48 B of
  local memory, where apply's took 96 and none (the 3D adjoint at 32 / 256
  ch spills 32 B in both; apply's 4D 4 ch spilled 16 B, the scatter's none).
  In the SASS none of the 35 local loads and stores sits in the two inner
  loops, which hold all 104 atomics: they keep values live through the
  whole kernel (the subgroup's lane mask for `sg_full`, thread ids, a
  predicate), read before the tail chunk, and two the chunk loop carries.
  80 registers fit 8 workgroups of 96 a SM by registers, 96 fit 7. The
  spilled build runs at 0.95–1.00× apply's on those rows; left as it is.

### 9.8 Closing the gaps, and what carries over (2026-10-14)

After apply's prune, each slower row of §9.7 was traced to its cause and
fixed in the gather or scatter. Method: package copies of the tree in one
process (the old tree for apply), interleaved bursts on a warm GPU, GPU
timestamps, an A/A copy for noise (within 1% on most rows, ±5% on 4D
before 12 rounds); the SASS of the hot loop (from the driver's shader
cache) where timing alone was ambiguous. RTX 3090, 595.99, 1e6 sorted
samples, order 4. Ratios are new / before.

- **`0 + x` under the IEEE-exact mode.** The modules run with
  SignedZeroInfNanPreserve for the programs' NaN semantics (§9.6), and
  under it `0 + x` does not fold (`0 + (-0)` is `+0`). The scatter zeroed
  each channel's `dv` and added the group's G: 16 extra FADDs in the 1D
  4 ch adjoint. Stripping the mode recovered 12%; nothing else moved (the
  4D forward stayed within 0.6%), so the mode stays and the code changes:
  a component's first G entry assigns (`prog_first_of_component`), 1D 4 ch
  adjoint 0.90 (apply 0.89). The same holds for every tap program, which
  ran `D[c] = 0; D[c] += value` per component, combo and group: the
  emitter now assigns a component's first write (gsvk/_spirv.py), two-tpb
  default-tap scatters 0.975–0.99, a squaring tap unchanged.
- **One base, constant offsets.** Addresses formed per group as
  `(s · B + g) · w` cost an IMAD and a shift each; one base per sample and
  chunk plus `g · w` lets the loads take immediate offsets, as the primal's
  did (§9.7). The scatter's input rows (`prog_in_rows`, `prog_in_step`)
  and the gather's per-lane inputs and outputs (`gather_load_rows`,
  `gather_out_at`): 1D 256 ch adjoint 0.90 (apply 0.90).
- **No default values across a guard.** The gather computed every
  sample's weights and address in one loop (defaults `1.0` / `0` for a
  masked sample), then guarded the loads in a second. The compiler
  hoisted the weights out of the guard and predicated them: the 4D 4 ch
  inner loop was 105 instructions (23 predicated) against apply's 95 (5).
  One guarded block per sample: 91 (5), 4D 4 ch forward 0.94–0.96 (apply
  0.93–0.95). At TILE_K 2 it is also 0.92–0.99, except 1D 32 ch (+2.5%).
  The scatter keeps its two loops: its grouped scatter needs every lane's
  values, masked ones included.
- **Where the accumulating forward loads its inputs.** Late and batched
  (the store phase) against early (each sample's first slot at the chunk's
  start, into the tile, behind the walk):

  | ch | 1D | 2D | 3D | 4D |
  |---|---|---|---|---|
  | 16 | 1.13–1.18 | 1.22–1.27 | 1.04–1.09 | 0.99–1.01 |
  | 32 | 0.79–0.87 | 1.22–1.25 | 1.12–1.13 | 1.03–1.04 |
  | 256 | 1.01–1.04 | 0.94–1.00 | 1.12–1.15 | 1.03–1.04 |

  early / late, 16 and 256 per cell. In 1D early wins from 24 to 128
  channels (0.79–0.98) and loses at 16 (1.155); no measured property of
  the call separated those, so the option was not kept: late, batched.
  Against apply's accumulating forward, late is ahead in 2D at 16–32 ch
  and 3D (2–15%), level in 4D and 1D at 16 and 256 ch, and behind at 1D
  24–48 ch (6–11%), 2D 256 ch (2–3%) and 4D 16 ch at 16 per cell (1.6%).
- **Carries over:** in a shared walk, form addresses from one base and
  constant offsets; never let a module-wide float mode meet `0 + x` or
  `x · 1` on a hot path (assign the first term); keep a value that a
  masked lane does not need inside the lane's guard, with no default; and
  read the hot loop's SASS before believing a few-percent timing.
- **Left:** the accumulating forward at 1D 24–48 ch (6–11% behind apply's)
  and 2D 256 ch (2–3%), 1D 32 ch overwriting +2.5% from the fused block,
  4D 4 ch forward ~1.5%.


### 9.9 Components a scatter never writes, and the subgroup flag (2026-10-20)

**Components a program never writes take no atomics** (`PROG_WRITES`, a
program constant: bit c where the tap's value for component c is not the
literal 0). A channel's component is its index mod K, because a chunk starts
at a group, so every check folds at compile time except the quad trees'
leader slot. Before, such a component took atomics of zeros. RTX 3090,
2M sorted samples on 60 × 50 × 50 cells, cubic, one component of K written,
today's variant (CLUSTER_ADD, runs, chunk K), GPU min over 30 calls, five
interleaved repeats:

| scatter | K | before | after |
|---|---|---|---|
| one tpb, linear (Doppler-like) | 3 | 1.52–1.60 ms | 0.86 ms |
| | 4 | 1.51–1.56 ms | 0.77–0.80 ms |
| three tpbs, a tap (Itoh-like) | 3 | 1.31–1.39 ms | 1.18 ms |
| | 4 | 1.22–1.26 ms | 0.98–1.02 ms |

**The full-subgroup flag is taken in each chunk** (`scatter_classify.glsl`)
rather than once before the chunk loop. NVIDIA 595 held the flag across the
loop as a predicate and spilled it to local memory: the K = 3 pilot's 16 B
(one `P2R`, one `STL [RZ]` in the prologue, one `LDL` per chunk). Moving it
does not end spills of this kind. Over 144 linear scatters (K 1-4, one or
every component written, chunks of 1, 2 and 4 groups, 64, 96 and 128 lanes,
runs on and off) 15 spilled before and 10 after, almost all at 96 lanes and
40 registers: the compiler holds each of those near its register target and
spills 16-32 B at small changes of the code's shape. Registers and spill
move with the workgroup size (4D 32-channel adjoint, TILE_K 2, chunk 16:
116 registers and no spill at 32 lanes, 80 and 48 B at 64-128, 96 and none
at 192).

### 9.10 The chunk queue is the only chunk loop (2026-10-21, owner)

Every gather and scatter workgroup takes each chunk, its first too, from the
queue's counters, and every dispatch zeroes its grid rows' counters; the
`QUEUE` spec constant (id 30) is retired. Before, a capped grid took the
queue and the natural grid a grid-stride step. Measured on the RTX 3090
(1M samples, 1D-4D, 4-32 channels, gather and scatter): the queue against a
grid-stride variant was faster on 18 of 37 pairs (8-40%; the 3D 32-channel
scatter at 4 samples a cell 0.60x), within 5% on 17, and 6-7% slower on two
single readings. Grid-stride workgroups drift apart and their window spreads
past L2 (ORDER.md §4.2).

### 9.11 End to end (2026-11-09)

§9.9-§9.10 and the combo split's removal, against main before them (8c3140a),
today's picker both, RTX 3090, interleaved runs, warm:
- the in vivo rowsolve fit (its scatters write some of K components), the
  step loop of 35 GN steps: 4.5-4.6 s before, 3.8-4.0 s after (a step
  0.11 s before, 0.09 s after), three runs each;
- the CFD phantom (every component written), 105 GN steps: 462 s before,
  463-464 s after, 4.3 s a step both, two runs each.
Losses and scores within their run-to-run spread.
