# Sample order — design

**Status (2026-10-02):**
- **Implemented:** the measurement of §5, as `gsvk.order_stats`.
- **Not implemented:** §4 and §6. No default reads it yet.
- **To be replaced:** branch `residency-ws` (uncommitted) holds a residency
  cap built on the `cell_sorted` flag, which this note replaces.

Undecided points are marked **Open** and collected in §9.

## 1. Why

Sorting is preprocessing. `SortPlan` reorders the samples, the kernel stays
the same, and both directions get faster (TUNING §1.10, §1.11). What sorting
changes is one property of the sample sequence: how much consecutive samples
share cells, and how far a run of them reaches into the primal.

Several of the adjoint's launch-time defaults turned out to depend on that
property. The host never measured it, so each default took a stand-in:

| Default | Depends on | Stand-in today |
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
| `WS(L) / B` | the rows' box grown by `order − 1` per dim (`knobs.window_cells` on the branch) | `cells · (1 − (1 − |S| / cells)^D)`, the Poisson coverage |

## 4. The defaults as functions of the statistics

### 4.1 Spec constants

Each current threshold was calibrated on sorted input, where samples per cell
`λ` stands for `p` through `p = (1 − e^{−λ}) / λ`. Rewritten in `p`, the
thresholds stay the same on sorted input and become correct on any other:

| Default | Today (sorted calibration) | Restated | Random order then |
|---|---|---|---|
| TILE_K 2, grouped scatter | `λ > 2S` | `p < 1 / (2S)`, i.e. `R(2S) < 2` | K = 1 |
| RUNS compiled | `λ ≤ S` | `p ≥ 1 / S`, i.e. `R(S) ≥ 2` (≈ `λ ≤ S`) | compiled, but every group is mixed: **Open** |
| CLUSTER_ADD | `λ ≥ 0.5` | `p ≤ 0.79`, i.e. `R(32) ≤ 25.4` | off |

The channel and ndim terms in `tile_k_value` stay as they are; they don't
depend on order.

**Open:** on unsorted input, CLUSTER_ADD on measured 0.82–0.99× of off at 0.5
samples per cell and 0.85–0.93× at 1 (TUNING §1.11), although every group is
mixed. The restated rule would turn it off there. That needs explaining
before the rule is adopted. A plausible cause is a different register
allocation, not the scatter itself.

### 4.2 Residency cap

The adjoint's atomics are fire-and-forget. How fast they retire depends on
whether their lines stay in L2. With `G` resident workgroups of `chunk`
samples each, the in-flight window is `L = G × chunk`:

- No cap when `WS(R_full × chunk) ≤ L2`, where `R_full` is the resident
  count at full occupancy.
- Otherwise the grid is `k × SMs`, with `k` the largest whole number for which
  `WS(k × SMs × chunk) ≤ L2`, and `k ≥ 1`.
  - Whole workgroups per SM, because each takes an equal grid-stride share. 896 workgroups on 82 SMs
    (11 or 10 per SM) ran 11–19% slower than 820.
  - **Open, hysteresis:** with the branch's box estimate, caps that removed
    less than half the residency measured 1.01–1.07×. Requiring
    `k ≤ R_full / (2 · SMs)` would skip them. Recheck with the exact `WS`
    before adding it: the box overstates `WS` most at those caps.

The rule applies with CLUSTER_ADD on or off. With the cap on both, CLUSTER_ADD
on and off time alike on unsorted input (3D, 4 channels, 256 MiB: 350 ms each).
So the large-primal CLUSTER_ADD threshold has no reason to exist.

### 4.3 Hardware inputs

- **SM count:** `VK_NV_shader_sm_builtins`. Without it there is no cap.
- **L2 size:** Vulkan reports none. A table of measured devices (RTX 3090 and
  A6000: 6 MiB) plus `GS_VK_TUNED_L2_BYTES`; unknown means no cap.
- **Resident workgroups per SM at full occupancy:** the branch assumes 1152
  threads (12 of the adjoint's 96-lane workgroups at 48–56 registers).
  **Open:** read it from the pipeline's register and shared-memory use
  instead.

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
- shaders `kernel_order_{changes,mark,dilate,hist}_tuned`;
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
0.6–960 ms in that range. Caching per version (below) is not built yet.

**Caching.** The statistics depend only on `x`'s contents. Every gsvk write
bumps `Tensor.version` (upload, fill, encode, permute), so they are cached
per `(uid, version)`.

**Where it runs.**
- `SortPlan.update` already passes over the samples three times (encode,
  histogram, permute). The statistics can be computed there, after the
  permute.
- A plain `apply` on an `x` it hasn't seen pays the pass once.

**Open:** the readback is a sync point before the first apply of each new
version. For fits that re-sort every iteration, using the previous version's
statistics avoids the wait; positions move little between iterations.

## 6. What goes away

- `Tensor.cell_sorted` (`SortPlan` sets it today): the statistics replace it.
- `RESIDENCY_CAP_MIN_PRIMAL_BYTES` (96 MiB) and
  `CA_MIN_SAMPLES_PER_CELL_LARGE` (16).
- Samples per cell as the input to TILE_K, RUNS and CLUSTER_ADD, replaced by
  `p` (§4.1).
- The branch's sorted/unsorted switch in `residency_cap`.

`GS_VK_TUNED_RESIDENCY_CAP` stays as an override (0 off, N workgroups per SM),
and so does the `GS_VK_TUNED_CA_*` pair.

## 7. Validation

1. **Sorted input reproduces today.** On the TUNING §1.1 and §1.11 density
   grids, the restated rules choose the same TILE_K, RUNS and CLUSTER_ADD.
   They differ only where the old stand-ins were off-calibration.
2. **The estimator against measurement.** For each order below, predict the
   best cap from the measured `WS` and compare with a sweep of caps at 1–12 workgroups
   per SM. Cover 3D and 4D, 4–32 channels, 0.5–8 samples per cell. Orders:
   - sorted;
   - random;
   - block-shuffled (sorted, cut into blocks of 2^10–2^16 samples, blocks shuffled);
   - k interleaved sorted streams;
   - sorted by a coarser grid (clustered);
   - Morton (the gsvk-52 exploration).
3. **Acceptance.**
   - No configuration slower than main by more than 3% at the median.
   - The gains in §8 kept, within 10% of the best measured cap.
   - Run on the RTX 3090 and on the A6000.

## 8. Measurements so far

RTX 3090, 595.91, order 4, identity tables, uniform samples sorted by
`sort_plan`. Branch `residency-ws` (flag-based window model, whole workgroups
per SM) against main `a10a582`. Adjoint time ratio, interleaved in-process A/B
(scratchpad of session 0ad26565: `ab/ab_res.py`, `ab_res1.log`,
`ab_res2.log`).

| Sorted, flagged | 1 per cell | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 4D, 32 ch (128 MiB) | 0.25 | 0.32 | 0.59 | 1.06 |
| 4D, 16 ch (64 MiB) | 0.51 | 0.80 | 1.07 | 1.00 |
| 3D, 32 ch (32 MiB) | 0.26 | | 1.01 | |
| 3D, 32 ch (256 MiB) | 0.28 | | 0.59 | |
| 4 ch, 3D and 4D | 1.00 | | 1.00 | |

The rows are also in the scratchpad (`res_a.log`–`res_d.log`):
- **Unsorted, 1 per cell:** 0.33–0.54 from 16 MiB primals up, any channel
  count; 1.00 at 4 MiB and at 256 MiB (main already capped there).
- **Sorted but unflagged, under the branch's unsorted assumption:** 2.2–5.2×
  slower than main. This failure is what §3–§5 remove.
- **Mechanism:** the cap wins come from L2 residency of the working set, not
  from the subgroup class. A host replay at 1 sample per cell gives 20.6 runs
  per 32-lane group, and 4% of groups exceed `RUNS_MAX`. The ratios hold at
  extents 60/64/68 and 30/32/34, so they are not power-of-two effects.

**The measured `WS` against the best measured caps** (scratchpad
`ab/order_check.py`, `order_check.log`). The rule of §4.2 at 6 MiB with the
measured `WS` (no hysteresis), compared per configuration with the best of
the grids timed this week:

- **Unsorted, 7 configs:** the best measured cap, or one within 1%, in all.
- **Sorted, 4D, 4–32 channels, 1–8 per cell:** within 7% of the best in
  every case. It caps at 82, 164, 328, 410 and 656, and leaves 4 channels,
  and 16 channels at 8 per cell, uncapped.
- **Sorted, 3D, 16–32 channels: three misses, 1.28×, 1.41× and 1.32× the
  best.** The best cap's measured `WS` is 2.7–3.5 MiB, against 5.5–9.5 MiB at
  the best caps in 4D.

Now that `WS` is exact, that gap is not estimation error: fitting L2 is not
the whole criterion (§9, item 9).

## 9. Open

1. Unsorted input with CLUSTER_ADD on is faster than off (§4.1): explain
   before restating the rule.
2. RUNS spec constant on random order: compiled but unused; it costs
   registers (TUNING §1.11).
3. Resident workgroups per SM from pipeline statistics instead of a constant
   (§4.3).
4. Readback timing for re-sorted fits (§5).
5. **The forward.** Sparse sorted forwards gained up to 30% at 4–8 workgroups
   per SM (TUNING §1.4). Its primal reads have the same working set, so
   `WS` may decide its grid too.
6. L2 sizes beyond the measured devices (§4.3).
7. How many window starts the measurement needs (§5), and whether `WS` varies
   along the samples enough to matter. Fit data may be denser in some
   regions than others.
8. The cap's hysteresis, rechecked with the exact `WS` (§4.2).
9. **The cap's criterion.** At their best caps, 3D adjoints run with
   2.7–3.5 MiB working sets and 4D ones with 5.5–9.5 MiB (§8).
   - A plausible reason is atomics per line: a 4D sample makes 256 combos
     against 3D's 64, so each line fetched into L2 serves more of them.
   - A rule could weigh the miss traffic `WS` causes against the occupancy a
     cap gives up, instead of a fixed share of L2.
   - It needs a model fit on the timed grids, then a check on new ones.
