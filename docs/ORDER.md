# Sample order — design

**Status (2026-10-05):**
- **Implemented:**
  - the measurement of §5, as `gsvk.order_stats`;
  - CLUSTER_ADD from the change rate (§4.1);
  - the adjoint's residency from the measured working set, with the chunk
    queue (§4.2).
- **Not implemented:** TILE_K and RUNS from the change rate (§4.1), and any
  forward rule (§9).

Undecided points are marked **Open** and collected in §9.

## 1. Why

Sorting is preprocessing. `SortPlan` reorders the samples, the kernel stays
the same, and both directions get faster (TUNING §1.10, §1.11). What sorting
changes is one property of the sample sequence: how much consecutive samples
share cells, and how far a run of them reaches into the primal.

Several of the adjoint's launch-time defaults turned out to depend on that
property. The host never measured it, so each default took a stand-in:

| Default | Depends on | Stand-in before 2026-10 |
|---|---|---|
| TILE_K 2 | consecutive samples in at most 2 cells | samples per cell > 2 × subgroup, calibrated on sorted input |
| RUNS spec constant | groups of 3+ cells occurring | samples per cell ≤ subgroup size, sorted |
| CLUSTER_ADD | runs longer than one sample | samples per cell ≥ 0.5, sorted |
| CLUSTER_ADD for large primals | the same | 96 MiB primal size, overridden by the `Tensor.cell_sorted` flag |
| Residency cap | the in-flight working set against L2 | 96 MiB primal size, CLUSTER_ADD off only |

Each stand-in fails somewhere. Measured on the RTX 3090 (§8):
- **96 MiB proxy:** sorted 32-channel data at 1 sample per cell runs at
  about 4× its best, at any primal size from 32 MiB up. Unsorted 16–64 MiB
  primals run at 2–3× their best.
- **`cell_sorted` flag:** a working-set cap that branches on it is 2–5× slower
  than main on sorted data that nobody flagged.
- **Assuming sorted when unflagged:** the same cap misses 2–3× on unsorted
  data.

The fix is to name the property, measure it from the samples, and write each
default as a function of it. Sorted and unsorted input are then two ends of
one scale, and partly sorted input (concatenated batches, fit terms, clustered
data) gets the defaults it should.

## 2. What the kernel sees

**Processing order is memory order.** With CLUSTER_ADD, lane `tid` of a
workgroup takes samples `chunk_base + tid·K + k`, so a subgroup holds
`K × S` consecutive samples. Workgroup `w` takes chunk `w`, then `w + G`, and so on.
The resident workgroups therefore sweep a window of consecutive samples. Every
statistic below is over the samples in the order `x` stores them.

**Within a group the shader already measures order.** Each subgroup classifies
its own samples at run time: one cell, two cells, runs of equal cells (at most
`RUNS_MAX` = 24 per 32 lanes), or mixed (TUNING §1.11). That is exact and
needs no prior.

**The host needs a prior** only for what is fixed per dispatch:
- the spec constants (TILE_K, CLUSTER_ADD, RUNS);
- the grid size.

These are the defaults in the table above.

## 3. Order statistics

Let `c₁ … c_N` be the samples' cells in memory order, where the cell is the
interval index over the active dims. Let `S(c)` be the stencil of primal
cells a sample in cell `c` touches: `Π_d order_d` cells. Let `B = 4 ×
n_channels` be the bytes per primal cell.

- **Change rate** `p = P(c_i ≠ c_{i−1})`. One number, from one pass.
- **Runs in a window** of `L` consecutive samples: `R(L) = 1 + (L − 1)·p` in
  expectation. This is what the runs class pays: one atomic per run per combo.
- **Distinct cells in a window** `D(L) ≤ R(L)`. They are equal when every
  cell's samples are contiguous, as in sorted input.
- **Working set** `WS(L)`: the expected number of primal cells the window's
  stencils touch, times `B`. This is what the residency cap compares to L2.

**`WS` from the window's cells and the TPB.** Write `C` for a window's set of
distinct cells, so `D = |C|`. Each dim of the TPB is a relation `R_d` from
interval index to primal indices: `wrap(i · stride + table[i mod period][o])`
for `o < order_d`, as in `dim_factor`. A cell's stencil is the product
`Π_d R_d(c_d)`. A union of products is the image of `C` under the product
relation, and that image can be applied one dim at a time:

```
WS(C) = B · | R_{n−1} ∘ … ∘ R_1 ∘ R_0 (C) |      (each R_d applied along axis d only)
```

On a bitmap of `C`, each step maps one axis. For identity tables at stride 1
that is a shift-and-OR by `order_d − 1` (wrapping where the primal wraps).
This is exact for any order, stride, table or period, because the basis is a
tensor product.

**The count `D(L)` alone only brackets `WS`.** The stencils' overlap depends
on how the cells sit, so with `|S| = o^n`:

```
(D^{1/n} + o − 1)^n  ≲  WS / B  ≤  min(cells, D · o^n)
   compact cube-shaped C          disjoint stencils
```

For 4D at order 4 the bounds are 18× apart at `D = 100` and 90× at
`D = 10⁴`, too wide to set a cap. So §5 measures the cell set itself.

**In entropy terms.** A window of `L` samples carries `D(L)` distinct cells,
so `log₂ D(L)` bits is the most it can encode. Sorting minimizes it, a random
order maximizes it. The launch rules need the counts, not the bits, so §4
uses `p`, `R`, `D` and `WS` directly.

**Reference values.** Uniform samples, `λ` samples per cell, `cells` cells.
The two ends have closed forms, which serve as checks on the measurement:

| | sorted (row-major cell order) | random order |
|---|---|---|
| `p` | `(1 − e^{−λ}) / λ`, so ≈ 1/λ for λ ≫ 1 | `1 − 1/cells` ≈ 1 |
| `R(32)` | 20.6 at λ = 1, 14.4 at 2, 8.6 at 4 (matches a host replay) | ≈ 32 |
| `C` for a window of `L` | `L / λ` consecutive cells: whole rows plus a partial one | `≈ L` scattered cells |
| `WS(L) / B` | the rows' box grown by `order − 1` per dim | `cells · (1 − (1 − |S| / cells)^D)`, the Poisson coverage |

## 4. The defaults as functions of the statistics

### 4.1 Spec constants

Each threshold was calibrated on sorted input, where samples per cell `λ`
stands for `p` through `p = (1 − e^{−λ}) / λ`. Rewritten in `p`, a threshold
gives the same choice on sorted input and the right one on any other:

| Default | Sorted calibration | In `p` | Status |
|---|---|---|---|
| CLUSTER_ADD | `λ ≥ 0.5` | `p ≤ 0.79`, i.e. `R(32) ≤ 25.4` | **implemented** (`knobs.CA_MAX_CHANGE_RATE`) |
| TILE_K 2, grouped scatter | `λ > 2S` | `p < 1 / (2S)`, i.e. `R(2S) < 2` | still `λ` (**Open**) |
| RUNS compiled | `λ ≤ S` | `p ≥ 1 / S`, i.e. `R(S) ≥ 2` | still `λ` (**Open**) |

The channel and ndim terms in `tile_k_value` stay as they are; they don't
depend on order.

**CLUSTER_ADD on unsorted input.** With `p` near 1 the rule turns it off.
CLUSTER_ADD had measured 0.82–0.99× of off there at 0.5–1 samples per cell
on the natural grid. Under the residency rule of §4.2 the two time alike:
3D, 268 MiB, 350 ms each; 3D–4D, 16–64 MiB, within 2%. Every group was mixed
anyway, so the difference had been occupancy.

### 4.2 Residency

The adjoint's atomics are fire-and-forget. How fast they retire depends on
whether their lines stay in L2. With `G` resident workgroups of `chunk`
samples each, the in-flight window is `L = G × chunk`.

**The chunk queue.** A grid capped below the chunk count used to take
chunks a grid apart (`w`, `w + G`, …). Workgroups drift, and the resident
ones end up spread over the samples, so the window is not the `G × chunk`
consecutive samples that `WS` measures. The chunk queue instead gives every
workgroup each chunk, its first too, from an atomic counter, one per grid
row. The chunks in flight are then always the latest taken: a contiguous
window, whatever the grid, with the work shared out dynamically. It was a
spec constant (`QUEUE`, id 30) until 2026-11; it is now the only chunk loop
(TUNING §9.10).
- A static first chunk split the window once the grid outgrew residency:
  the 65535-workgroup natural grid ran 1.26× slower than 12 per SM with it.
- The natural grid runs one chunk per workgroup up to the device's
  `maxComputeWorkGroupCount[0]` (TUNING §1.4). On short dispatches the
  queue's atomic and two barriers per chunk cost 3–13% there (2026-10), and
  within 5% on the 2026-10-21 sweeps' natural grids (1M samples).
- Until 2026-10 the natural grid stopped at 65535 workgroups and strode
  past 6.3M samples, with the same drift. Dispatching the natural count
  instead (RTX 3090, against this rule with the 65535 grid): sorted 4-channel
  adjoints at 1 sample per cell 0.73 (3D, 17.6M samples), 0.77 (4D, 17.9M)
  and 0.91 (4D, 8.5M); other natural-grid calls 0.97–1.01, forwards
  0.97–1.01, capped calls unchanged.

**The rule** (`knobs.adjoint_residency`), per call:
- `WS(k)` is the working set of `k` workgroups per SM:
  `WS(k × SMs × chunk)` cells × 4 bytes × channels, measured by §5.
- **The natural grid** when the working set at full occupancy fits
  `L2 × (stencil / 64)^0.25`, with stencil the combos per sample (64 for 3D
  cubic).
- **Otherwise** the most of 1, 2, 3, 4, 6, 8 workgroups per SM whose working
  set fits, or 1, taking chunks from the queue.
- **Per-lane atomics** (CLUSTER_ADD off) take at most 3 per SM. They flood the
  memory system whatever the working set: unsorted input timed alike at 1–4
  per SM, and coarse-sorted input was best at 2–3 although its working set
  fitted at 8.
- **The stencil scaling**: a bigger stencil tolerates a bigger working set.
  The best caps in the sweep sat near 1, 2, 4–6 and 6–10 MiB in 1D–4D. A
  plausible reason: each primal line fetched serves more atomics in 4D (256
  combos per sample) than in 3D (64). The exponent 0.25 is fitted; 0, 0.4
  and 0.5 scored worse.

### 4.3 Hardware inputs

- **SM count:** `VK_NV_shader_sm_builtins`. Without it, the natural grid.
- **L2 size:** Vulkan reports none. `knobs.L2_BYTES_BY_NAME` lists the
  measured devices (RTX 3090 and A6000: 6 MiB), and `GSVK_L2_BYTES`
  gives it elsewhere. Unknown means the natural grid.
- **Resident workgroups per SM at full occupancy:** 1152 threads assumed (12
  of the adjoint's 96-lane workgroups at 48–56 registers). It sets the last
  candidate. **Open:** read it from the pipeline's register and shared-memory
  use instead.

## 5. Measuring the statistics

**Passes over `x`'s interval columns.** They read 4 bytes per dim per
sample and ignore the fractions. They produce:
- the change count over all samples, for `p`;
- for a few window starts (4 by default; **Open:** whether more are needed),
  the window's cells in a map over the cell keys. Each key holds the first
  window level that reaches it, out of up to 16 increasing window lengths;
- that map pushed through `R_0 … R_{n−1}` (§3), one axis at a time. Each
  primal cell takes the lowest level among its preimage keys;
- a histogram of levels for each map. Its running sums give `D(L)` (keys)
  and `WS(L) / B` (primal cells) for every window length at once.

The output is two counts per level plus two: under 1 KB. Marking is one
`atomicMin` per sample. The per-axis steps are plain gathers, and the
histograms use shared-memory trees: no integer subgroup reductions (§1.11's
REDUX fault).

**Implemented** as `gsvk.order_stats(tpb, x_encoded, primal_shape, windows,
starts=4)`:
- `gsvk/order.py`;
- shaders `order_{changes,mark,dilate,hist}.comp.glsl`;
- `gsvk.reference.order_stats`, the host version.

The maps take 4 bytes per key, three of them: 12 MB for 1M cells. The key
space is capped at 2²⁶ keys.

It takes one submission for the change count and one per window start.
Those submissions copy the basis tables in and the counts out themselves,
with no `Tensor` transfer: the measurement runs under the device lock, and a
transfer takes the transfer lock, which comes first (a transfer inside the
device lock deadlocked against another thread's transfer). Without
`VK_KHR_push_descriptor` the passes bind descriptor sets, so every device
measures.

`tests/test_order.py` checks three things:
- the device equals the reference over strides, random tables, wraps, NaN
  rows and order-1 dims;
- `WS(L)` equals the number of primal cells the adjoint writes from the
  window's samples (all-ones coefficients, dual 1 on the window only);
- the `D`-does-not-determine-`WS` example of §3.

**Cost.** RTX 3090, 4 starts × 12 window lengths (k × 82 × 96 samples,
k = 1–12) plus the change count: 1.1–2.0 ms per call for 0.26–4.2M samples
and 0.26–2.1M cells, waits included. The adjoints these defaults decide take
0.6–960 ms in that range. `prepare` caches the results (below).

**In `prepare`.** The adjoint's `prepare` asks for the change rate (one pass)
and, where the SM count and L2 size are known, the working sets at `k × SMs
× chunk` for the candidate `k`. The kernel keeps the last 64 results by `x`'s
uid and version, the basis addressing and the primal shape. A prepared call
is reused for the same tensors (the validated-call cache), so its launch
config is the one measured on its first call.

**Caching.** The statistics depend only on `x`'s contents. Every gsvk write
bumps `Tensor.version` (upload, fill, encode, permute), so they are cached
per `(uid, version)`.

**Where it runs.**
- `SortPlan.update` already passes over the samples three times (encode,
  histogram, permute). The statistics can be computed there, after the
  permute.
- A plain scatter on an `x` it hasn't seen pays the pass once.

**Open:** the readback is a sync point before the first scatter of each new
version. For fits that re-sort every iteration, using the previous version's
statistics avoids the wait; positions move little between iterations.

## 6. What went away

- `Tensor.cell_sorted`, which `SortPlan` set: the change rate replaces it.
- `RESIDENCY_CAP_MIN_PRIMAL_BYTES` (96 MiB) and
  `CA_MIN_SAMPLES_PER_CELL_LARGE` (16), with `knobs.residency_cap`.
- Samples per cell as the input to CLUSTER_ADD (TILE_K and RUNS still use
  it, §4.1).
- `GSVK_RESIDENCY_CAP` and `GSVK_CA_MIN_SPC`, replaced by
  `GSVK_RESIDENCY` (workgroups per SM, both directions; 0 the natural
  grid) and `GSVK_CA_MAX_CHANGE` (the change-rate threshold).

## 7. Validation

1. **A sweep of grids.** 136 configurations: 1D–4D at about 1M cells, 4–32
   channels, 0.5–16 samples per cell, in four sample orders:
   - row-major sorted;
   - block-shuffled (sorted, then blocks of 4096 samples shuffled);
   - coarse-sorted (by a 2× coarser grid, random within);
   - random.

   Each was timed at 1, 2, 3, 4, 6, 8 and 12 workgroups per SM with the
   queue, and on the natural grid, both directions, RTX 3090. Every grid
   was warmed for 1 s first and the minimum of 4 calls kept: the memory clock
   drops while the host reconfigures, and single warm-up calls had read up to
   4× slow, making the curves look jagged. The scratchpad of session 0ad26565
   has `ab/cap_sweep2.py`, `sr0.jsonl`, `sr2.jsonl` and `sr_rules.py`.
2. **A/B against main**, both directions, through `prepare` with no
   overrides: `ab/ab_dirs.py` and the `ab_final*.log` logs, on the RTX 3090
   and the A6000.
3. **Exactness:**
   - the queue in both directions, with channel chunks over grid rows, NaN
     rows, and CLUSTER_ADD on and off (then `tests/test_apply.py`, now
     `tests/test_identity.py`);
   - the full suite on a 3090, the A6000 and llvmpipe, and with the dim-0
     cache forced on (TUNING §1.11's fault).

## 8. Measurements

**The rule against the sweep** (adjoint, 136 configurations): its grid's
time over the best grid's.
- Median 1.002, 75th percentile 1.024, 90th 1.10, 95th 1.14, worst 1.47.
- The natural grid scored a geometric mean of 1.73 against the best, with
  62 configurations more than 5% off.
- The worst cases are block-shuffled input at 32 channels (1.47): its best
  grid matches the sorted input's, but the window's union of blocks
  overstates the reuse at stake.

**A/B against main** (RTX 3090, interleaved in-process, adjoint time new /
old):

| Input | Ratio |
|---|---|
| sorted, 32 channels, 1 sample per cell, 1D / 2D / 3D / 4D | 0.15 / 0.18 / 0.26 / 0.25 |
| sorted, 4D 32 channels, 2 / 4 / 8 per cell | 0.27 / 0.53 / 0.97 |
| sorted, 3D 32 channels at 4 per cell; 16 channels at 1 | 0.71; 0.65 |
| unsorted, 3D–4D, 4–16 channels, 1–4 per cell | 0.32–0.60 |
| dense, bench-sized, 4 channels, or the full working set fits | 0.98–1.01 |
| forward, every configuration | 1.00 |

Unsorted 3D 32 channels at 1 per cell was 0.98: main already capped it, under
the 96 MiB rule.

The RTX A6000 (84 SMs, also GA102, 6 MiB L2) agrees:
- sorted, 16–32 channels at 1–4 per cell: 0.16–0.67;
- unsorted: 0.31–0.56;
- dense, bench-sized and 4-channel: 1.00–1.01;
- forwards: 0.99–1.00.

**Earlier evidence** (2026-10-02, the residency-ws branch's box estimate,
same machine):
- **Mechanism:** the cap wins come from L2 residency of the working set, not
  from the subgroup class. A host replay at 1 sample per cell gives 20.6
  runs per 32-lane group, and 4% of groups exceed `RUNS_MAX`.
- **Not power-of-two effects:** the ratios hold at extents 60/64/68 and
  30/32/34.

## 9. Open

1. **TILE_K and RUNS from the change rate** (§4.1). RUNS on random order is
   compiled but unused, and costs registers (TUNING §1.11).
2. **The forward.** It keeps the natural grid. Over the sweep, 2–4 workgroups
   per SM ran unsorted forwards up to 2.9× faster, and 3–8 per SM sparse
   sorted ones up to 2.3×. But no working-set rule predicted them: the best
   scored a geometric mean of 1.10 with 45 misses over 5%, against the natural
   grid's 1.23. Limiting only input with a change rate above 0.95 to 2–4 per
   SM scored 1.04 on those 32 configurations, never worse than natural by
   more than 2%. It splits by channel count without a model, so it is not
   adopted.
3. **Block-shuffled input** (§8): a working set per contiguous run of the
   window, instead of its union, may fit it.
4. **Resident workgroups per SM** from pipeline statistics instead of a
   constant (§4.3).
5. **L2 sizes** beyond the measured devices (§4.3). The rule was fitted on
   GA102 only.
6. **Stale launch configs.** A prepared call keeps the grid measured on its
   first call. A `SortPlan.update` changes `x`'s contents but not the call, so
   its grid follows the first sort. Positions in a fit move little between
   iterations; re-measuring on each new version costs a pass and a sync.
7. **How many window starts** the measurement needs (§5), and whether `WS`
   varies along the samples enough to matter. Fit data may be denser in
   some regions than others.
