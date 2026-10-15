# Sweeping for miscompiles and driver bugs

Design, 2026-10-15. Nothing here has been built or run; the owner
schedules it. It replaces the adjoint fuzz grid (`~/gsvk-audit/fuzz_adjoint_grid.py`,
last run at e9426e3), which targeted one fault, the NVIDIA 595 REDUX
miscompile. That fault is closed: no module uses an integer subgroup
reduction (TUNING §1.11, §7).

## 1. What it is for

The faults to find:

- **Miscompiles.** The REDUX fault showed what they look like here: the
  failing set moved with the workgroup size, a `readonly` qualifier, dead
  code and the nesting of a loop, because the fault depended on the whole
  function's register allocation. A second one read a stale `bool inB[0]`
  (TUNING §1.11). Both scattered a sample's value to a wrong cell. Any
  pipeline can be next, forward or adjoint.
- **Driver runtime faults:** a missing or ineffective barrier, a descriptor
  pushed to the wrong binding, a corrupt pipeline cache, a queue or timeline
  race.
- **gsvk's own bugs** on paths the unit suite reaches rarely: tails,
  partial subgroups, wrapped intervals, order-1 dims, degp1 past 15, large
  indices.

What the old grid could not see, and what this design changes:

- It compared norms against the oracle at a relative tolerance of 2e-5,
  which hides one dropped or misrouted term among thousands. Here most
  checks are exact (§2).
- It covered the identity scatter and four knob axes as a full grid. Here
  the gather and the programs are covered too, every compile-time axis
  takes part through a covering array (§4), and results are also compared
  across pipelines, builds and devices (§3).

## 2. Exact arithmetic: zero-tolerance cases

Most cases are built so that every float32 operation the kernels can do is
exact. Their results then do not depend on the order of additions, FMA
contraction, atomics, the build or the device, and any difference from the
float64 oracle is a bug.

- **Values on a dyadic grid.** Fractions `f ∈ {k / 2^q}` with q ≤ 2, piece
  coefficients small integers, primal, inputs and scalars small integers
  or dyadic values with few bits.
- **A bit budget, checked per case.** A weight of degree g − 1 in a dim
  has at most q·(g − 1) fractional bits; a product over dims and with a
  primal value adds them, F in all. M bounds every partial sum: the oracle
  run on absolute values (|pieces|, |inputs|) gives each output's Σ|term|
  exactly, since every f ≥ 0. A case is exact if log2(M) + F ≤ 23. The
  generator lowers q, the coefficients or a dim's degree until the case
  fits, so every case carries its proof.
- **Programs in exact cases** use `+ − ×`, negation, dyadic literals,
  `abs`, `ops.min` / `ops.max`, `ops.sign` and `ops.where` on comparisons.
  Each node's (F, M) is propagated through the graph, and the budget covers
  the program's own operations as well as the walk.
- **Comparison is by value**, with ±0 equal. Masked rows have defined
  results (zero or kept, as `masked=` says), so masking is exact too.
- **What it gives up:** values are small and transcendental ops are left
  out. A miscompile shows up as a wrong address, lane, predicate or term,
  whatever the values are; the float cases of §5 cover the rest.

## 3. Checks

**Oracles.** `gsvk.reference.gather`, `scatter`, `map`, `order_stats` and
`bucket_keys`, and `KnotVector.encode` for `gsvk.encode`, all on the call's
own arguments. In exact cases equality is required. In float cases each
output's bound is c · n · 2⁻²⁴ · Σ|term|, with Σ|term| from the
absolute-value oracle and n the number of terms. That bound is per output,
so one bad term in an otherwise accurate result still fails.

**Relations.** Pairs of calls whose results must agree. Every relation is
exact in exact cases. In float cases only R1 and R2 are bit-exact; they
compare within one pipeline.

| | Relation | What it exercises |
|---|---|---|
| R1 | The same call twice: identical (gather, Map, encode, permute; histogram offsets, and its indices as a set per bucket) | nondeterminism, races inside a dispatch |
| R2 | Samples permuted (x, inputs): the gather's rows permuted alike | lane and slot mapping, TILE_K, chunk queue |
| R3 | NaN rows inserted: the other rows unchanged, the masked rows zero or kept | masking, tails, the scatter's masked lanes |
| R4 | `table=None` against an explicit identity table | SPEC_IDENTITY_MASK against the table loads |
| R5 | One pieces tensor against two equal ones (two variants) | variants, the meta's offsets, the spec tables |
| R6 | A dim of extent 1 and order 1 (piece 1.0) added | NACT, the order-1 tail, the dim sort, x's columns |
| R7 | Dims permuted (x columns, tpbs, primal axes) | the dim sort, SPEC_X_COL |
| R8 | Intervals shifted by a whole period | wrap paths, `positive_modulo`, negative intervals |
| R9 | The channels split over separate calls | channel tiers, group chunks, the grid's y |
| R10 | Scatter sorted (histogram, permute) against unsorted | CLUSTER_ADD's classes (one, two, runs, mixed) against per-lane |
| R11 | Scatter: linearity, S(d₁ + d₂) = S(d₁) + S(d₂); `accumulate=True` onto old content | accumulation, the CAS loop, atomics |
| R12 | Gather against scatter: ⟨G p, d⟩ = ⟨p, S d⟩ for the identity programs and a program and its `Derivatives` vjp | the pair's addressing, taps, merges |
| R13 | A program against a rewrite (commuted, reassociated, distributed: exact on dyadic values) | the tape, the SPIR-V emitter, the driver's optimiser |
| R14 | Captured and replayed against direct calls | capture, recording reuse, barriers |
| R15 | Across builds (`_grp`, `_nosg`, `_af` and CAS) and devices (the two 3090s, the A6000, llvmpipe) | build and driver differences |

R15 in float cases is a report, not a failure: same-architecture GPUs
should agree bit for bit; llvmpipe within the bounds.

**The encode family** has its own checks:
- `encode` against `KnotVector.encode`: intervals equal except within one
  ulp of a knot, fractions within float32 rounding;
- `histogram`: bucket offsets exact; sample indices a permutation, equal
  per bucket as sets (every mode takes a sample's place in its bucket from
  an atomic, so the order inside a bucket is not fixed);
- `permute` and its inverse: bit-exact;
- `order_stats`: exact integers.

**Map** gets the same exact cases. Its sum is double-float, fixed in order
by the element count, and documented to give the same bits on every run
and device, so R1 and R15 are bit-exact for it in float cases too.

## 4. What varies

**Compile structure:** the knobs that become spec constants or choose a
build. Values within each knob's validity:

| Knob | Values |
|---|---|
| `GSVK_TILE_K` | 1, 2, 3, 4, 5 |
| `GSVK_WG_SIZE` | 32, 48, 64, 96, 128, 160, 256, 512 |
| `GSVK_MAX_CACHED_CH` / `GSVK_MAX_REGISTER_CH` | (1, 1), (4, 4), (5, 2), (8, 0), (8, 8), (16, 4), (16, 12), (32, 16) |
| `GSVK_DIM0_CACHE` | 0, 1 |
| `GSVK_COMBO_SPLIT` | 1, 2, 4, 8 |
| `GSVK_COALESCE_DUAL` | 0, 1 |
| `GSVK_CA_MAX_CHANGE` | 0, 1 (CLUSTER_ADD off, on) |
| `GSVK_GROUP_REDUCE`, `GSVK_FORCE_CAS`, `GSVK_FORCE_NO_SUBGROUP` | the four scatter builds |
| `GSVK_CHUNK_SPLIT` | default, 1, 3 |
| `GSVK_RESIDENCY`, `GSVK_MAX_WGS` | default, 1, 2, 4 per SM; 1, 3 workgroups (the chunk queue) |
| `GSVK_SMEM_CAP` | default, 0 (no staged coefficients) |
| `GSVK_HIST_MODE` | smem, rank, atomic |

A full grid would be about 10⁹ rows. A **3-wise covering array** has every
triple of values of every three axes in some row, in a few hundred rows
(greedy, AETG-style, with the constraints: register tier ≤ cached tier,
shared memory within the device's limit). Faults so far needed two or
three structural conditions at once (TILE_K × WG × the dim-0 cache;
`readonly` × a tile), which a 3-wise array covers. A combination the host
refuses (`InvalidError`) is recorded as skipped, not as a failure.

**Problem structure:**
- ndim 1–6, plus 8, 12, 16 and 32;
- orders 1–5, mixed per dim; degp1 1–5, 16 and 17 (the Horner loop);
- extents 1, below the order, small and large; strides 1, 2, 3 and −1;
- tables `None`, an explicit identity, random, with entries past the
  extent;
- channels 1–300, giving tails in every tier; components K 1–4 and 16;
- 1–16 tpbs, 1–4 variants a dim, jets up to 64;
- inputs 0–3, per group or shared; one or two outputs; `masked` zero or
  keep; up to 16 scalars in permuted slots; `accumulate` on and off.

**Layout:**
- order: sorted, unsorted, two-cell clusters, sort boundaries inside a
  subgroup;
- density: 0.1–1000 samples per cell;
- wrapped and negative intervals;
- NaN rows: 0, 1, 50 and 100%;
- n: 0, 1, a chunk ± 1, up to about 10⁶.

**Programs:** random graphs over the program language, depth up to 6,
mixing jet entries, inputs and scalars. Exact cases draw from the exact
subset (§2); float cases from the whole language. Scatter programs are
drawn with and without a tap, linear and nonlinear in w (the merge path),
and as `Derivatives` vjps of a drawn gather program.

## 5. Tiers

Times are estimates: cold pipeline compiles took 0.1–0.15 s each on the
3090 for apply's modules (TUNING §2.4; the programmable ones may take
longer), and n is small. Measure on the first run.

- **A. Covering sweep (exact).** Each row of the array × about 12 problem
  templates covering the kernels and layouts of §4, oracle and R1–R14.
  About 5,000 pipelines and 10⁵ checks a device: 1–2 h on a 3090, a
  quarter of the rows on llvmpipe (its rows decide nothing about tuning,
  but its portability failures count).
- **B. Random fuzz.** Random problems, programs and knob vectors, about a
  third of them float cases. Time-boxed (overnight), seeded, one seed per
  case.
- **C. Runtime sequences (exact).** Random chains of calls and transfers
  (gather, scatter, Map, encode, histogram, permute, Kron passes,
  `Tensor.write` / `fill` / `copy_from`, views and aliases) checked
  against a host mirror kept with the oracles, repeated many times because
  races are intermittent. Across `GSVK_ASYNC`, `GSVK_TRANSFER_QUEUE`,
  `GSVK_WAIT_MODE`, `GSVK_POOL`, capture and replay, and threads on one
  device. `tests/test_stress.py` does this with tolerances for a narrower
  set of calls; this is its exact, wider form.
- **D. The program language.** Small programs over every op with special
  inputs (±0, ±inf, NaN, denormals, huge and tiny values). NaN, inf and
  zero signs exact where the device keeps SignedZeroInfNanPreserve; values
  within TUNING §9.6's per-op accuracy, a difference of 10⁻³ or more
  failing outright. Also cases on a device without the mode (stripped), for
  the record.
- **E. Limits.** Index arithmetic near its ranges:
  - primal and input tensors near `maxStorageBufferRange`;
  - Π(order) near INT32_MAX;
  - grids at `maxComputeWorkGroupCount` and QUEUE_ROWS;
  - ndim 32, and 16 tpbs × 4 variants.

  A handful of large cases, run alone.
- **Caches, every tier:** each run starts with a fresh `GSVK_CACHE_DIR`
  and `__GL_SHADER_DISK_CACHE_PATH`. A rerun of a slice against the warm
  caches, and with `__GL_SHADER_DISK_CACHE=0`, must give the same results.

## 6. Running it

- `python fuzz/run.py --tier A --device 0 [--seed S] [--budget 2h]`, and
  `--plan` to list the rows and cases without touching a device. Devices 0
  and 2 (the 3090s), 1 (the A6000) when free, 3 (llvmpipe) with smaller
  budgets.
- Knob rows switch in-process (`tests.common.knob_env` clears the knob
  caches and drops the kernel, so the build choice follows too). Rows run
  in subprocess shards with a per-case timeout and `-X faulthandler`, so a
  crash or hang is a result (`kill -ABRT` prints the stuck stacks), not a
  stopped sweep.
- Every case writes a JSONL record: seed, case, knob row, the call's spec
  tuple (`last_prep.variant`), device, driver, result, worst error against
  its bound.
- A coverage report lists every spec value and pair reached, the CLUSTER_ADD
  classes the layouts were built to reach, and the skipped rows.

## 7. When something fails

1. **Reproduce** from the seed in a fresh process; run the same pipeline
   10 times (deterministic or intermittent).
2. **Locate:** the other GPU, llvmpipe, the other scatter builds, the disk
   cache off.
   - Failing on llvmpipe too is a gsvk bug.
   - Failing on GPUs only, and moving with changes that should not matter
     (the workgroup size, an unused binding), is a suspected miscompile.
   - Failing only with a cache warm is a cache fault.
3. **Shrink:**
   - samples by bisection while the failure holds, then channels, dims and
     program nodes;
   - each knob back to its default while the failure holds.
4. **For a suspected miscompile,** capture the SASS of the failing pipeline
   and of a passing neighbour (one knob apart) from fresh driver caches,
   one case per cache (the cache's entry format changes after about 390
   entries: `~/gsvk-audit/fuzz_grid_proto/scan_cache.py`, nvdisasm), and
   diff them.
5. **Keep a standalone repro script** with the shrunk case, and add the
   case to the unit suite once it is understood, as
   `test_boundary_group_across_slots` was.

## 8. Code

A top-level `fuzz/` package (not shipped, not in test discovery), on the
public API plus `gsvk.reference` and `tests.common`:

| File | What |
|---|---|
| `fuzz/gen.py` | problems, layouts and programs; the exact-case budget (§2) |
| `fuzz/cover.py` | the constrained 3-wise covering array |
| `fuzz/checks.py` | oracles with per-output bounds, R1–R15, the encode family's checks |
| `fuzz/sequences.py` | tier C's call chains and host mirror |
| `fuzz/run.py` | tiers, shards, timeouts, JSONL, coverage report |
| `fuzz/triage.py` | reproduce, locate, shrink, SASS capture, repro scripts |

Each part is small and testable on its own: the budget against brute
force on small cases, the covering array's coverage, the relations
against injected faults. Faults are injected by patching the host inside
the harness, never the shipped shaders: a meta offset off by one, a tape
with one term dropped, two bindings swapped, a spec word packed wrong
(x's columns, the jet table). Tier A must catch each of them before the
sweep is trusted.

## 9. Not covered

- **Value-dependent float errors** outside the exact subset are bounded,
  not exact; a fault that only perturbs low bits of float results can pass
  float cases (the exact cases still see it if it moves a term).
- **Hardware:** NVIDIA GA102 and llvmpipe only. The design is
  device-agnostic and should run on AMD and Intel GPUs when there are any.
- **Performance regressions** are the A/B's (TUNING §9.8).
- **Races** are found with some probability per repetition, never proven
  absent.
