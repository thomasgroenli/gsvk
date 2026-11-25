# gsvk core — design

**Status: every decision ruled (2026-10-13, §9; decision 5 settled 2026-10-14, decision 7 2026-10-15). Phase 1 built (§7.1) and through its gate (§7.2); phase 2 built (§7.3) and measured (§7.4): `apply` is pruned on branch `prune-apply`. Phase 3 investigated and not built (§7.6). Not merged.**

**Reading this document:** §1–§6 are the plan as written on 2026-10-12,
before phase 1, and describe that code (`apply`, `Fit`, the fit kernels)
in the present tense. §7 records what was built and measured; §9 the
rulings.

The owner's rule (2026-10-12): gsvk's kernels are **programmable gather and
scatter through tpbs**. Everything else belongs at a higher level. The aim
is a kernel surface that is small, testable primitive by primitive, and easy
to tune and optimise.

gsvk is also what a user downloads to evaluate, to write their own
programs, or to sit under a higher-level fitting library. Both of those
need bases: a knot vector, a space, its derivatives, and `x @ A @ c`. So
gsvk is one package in **two layers**:
- **the core:** the kernels and what they need;
- **the spline layer:** host-side basis construction on the core's public
  API, with no kernels and no knobs.

What leaves gsvk is the least-squares layer: `Fit`, `Term`, the losses
and the Gauss–Newton passes. Two kernels serve only that layer and go too.
The program language keeps its differentiation (decision 2), and the
spline layer keeps the transfers between spaces (decision 9). This document
draws the lines, defines the core's API, and plans the move.

## 1. What gsvk holds today

| Layer | Public names | Code | GPU modules |
|---|---|---|---|
| Device, tensors, errors | `Device`, `Tensor`, `device`, `devices`, `shutdown`, `flush`, `wait_idle`, `release`, 7 errors | device, _pool, _ring, _pipeline, _vk, _perf | — |
| Encode and sort | `ENCODED`, `pack_encoded`, `unpack_encoded`, `Axis`, `upload_axis`, `encode`, `histogram`, `permute`, `bucket_count`, `sort_plan`, `SortPlan`, `order_stats`, `OrderStats` | kernel, sortplan, order | encode, count, scan ×3, indices, permute, unpermute, order ×4 |
| Gather / scatter through a tpb | `Basis1D`, `upload_basis`, `identity_table`, `apply` | kernel, _kernel, basis, validate, knobs | apply fwd, apply adj ×6 |
| Programmable gather / scatter | (inside `Fit`) | _fitkernel, _spirv, _trace (Graph, Tape) | fit fwd, fit adj ×6 |
| Vector programs | `Map`, `ops` | map, _mapkernel | map |
| Capture | `Capture` | capture | — |
| Spline layer | `KnotVector`, `Space`, `Space1D`, `bspline`, `ispline`, `SpaceMatrix`, `Spline` | knot_vector, space, builders, spline, _reference_builders (1,562 lines) | — |
| **Least squares** | `Fit`, `Term` | fit (986 lines), _trace's least-squares graphs (losses, Gauss–Newton passes) | **fit loss, fit update** |
| Transfers between spaces | `AxisMatrix`, `Kron`, `prolongation`, `projection` | transfers (548 lines) | — |

In total there are 50 public names, 11,467 lines in `gsvk/`, 29 SPIR-V
modules, 54 `GS_VK_TUNED_*` knobs and about 8,000 lines of tests. The row
in bold leaves gsvk.

**The fit kernels are already the programmable primitives.** The forward
walks the stencil once for several tpbs that share addressing, gathers a
jet E[j][c], and runs a spliced-in per-sample program. The adjoint runs a
spliced-in program per sample, then a small per-tap program, and scatters
through apply's scatter. Neither kernel has modes of its own.
The least-squares part is all host code:
- **the tapes:** gradient, tangent, Gauss–Newton product, jacobian, scaling;
- **the losses** and their ψ and W;
- **the saved-state bookkeeping** and linearisation tracking;
- **the Fit API.**

The fit kernels also have narrower limits than `apply`: ndim ≤ 8 and
≤ 16 channels, because they bake the channel count into spec constants
(`max_cached_ch = C`). `apply` keeps it out of them on purpose: a channel
count is unbounded and lives in the meta UBO, chunked at run time (TUNING
§1.9), and ndim goes to 32. Measured on llvmpipe (2026-10-12): 1D
interpolation along axis 0 of a 100×50×50×100 grid, the other three axes as
250,000 channels, matches numpy to 5.4e-7, and the adjoint's dot test holds
to 1.6e-8. The ceiling is the device's storage-buffer range (128 MB on
llvmpipe, ~4 GB on the 3090s), not the channel count.

Four things in the kernels exist only to serve those tapes:
- an aux binding for the Gauss–Newton product's intermediate;
- `FIT_NEEDX`, a per-sample input of absolute weight sums for the scaling bound;
- a saved-state layout the loss kernel knows;
- a constants buffer of its own.

## 2. The lines

**The core** (the kernels; the only tuning surface):

| Stays | Why |
|---|---|
| Device, tensors (`view`, `fill`, transfers, pool) | every kernel's substrate |
| `encode`, `histogram`, `permute`, `sort_plan`, `order_stats` | the positions a gather reads and the order a scatter needs. The sort is row-major (last axis fastest), the primal's own layout |
| `apply` | gather / scatter through one tpb |
| **`Gather`, `Scatter`** (new public names, from the fit kernels, with apply's channel model) | programmable gather / scatter through tpbs (§3) |
| `Map` | the vector programs every client needs; without it, a client writes Vulkan (decision 4) |
| `Capture` | recording and replay of the above, with a generic replay hook in place of the Fit's |
| The program language: `ops`, the tracer's graph, tapes, SPIR-V emission | how the programmable kernels are programmed |
| Differentiation of a program: each op's reverse and tangent rules, `vjp`, `jvp`, the per-sample Jacobian (decision 2) | host-side transforms that give a client derivatives from one `Gather` and one `Scatter`; each op and its rules in one place |
| `reference`: an oracle per kernel | testability (§4) |

**The spline layer** (host-side, on the core's public API; decision 8):

| Stays | Why |
|---|---|
| `KnotVector` | its boundaries are encode's semantics, and `KnotVector.encode` is `gsvk.encode`'s oracle: knot vector and kernel stay together |
| `Space1D`, `Space`, `bspline`, `ispline` | how a user makes a tpb. A `Space1D` takes any `(period, order, degp1)` pieces, e.g. an interpolating basis whose coefficients are the samples, so interpolation needs no solve |
| `dx`, `integral` | derivative tpbs: the jets a program reads |
| `x @ A @ c` (`SpaceMatrix`, `Spline`) | interpolation in one line |
| `AxisMatrix`, `Kron`, `prolongation`, `projection` | maps between spaces (decision 9): exact and L2 transfers, applied separably on `apply`. Moving a field to another knot vector, coarse-to-fine starts, multilevel preconditioners |

The layer's boundary is enforced, not assumed.
- **Imports:** a test checks that the core never imports the spline layer,
  and that the spline layer uses only the core's public names. Today it
  already does, with one exception: the upload caches below.
- **Caches:** the space-upload caches on `Device` (`_space_uploads`,
  `_space_tensors`, `_axis_uploads`, `_grid_tensors`) move into the spline
  layer, keyed by device (done: `space.py`, `transfers.py`). The layer read
  three core internals, now public: `Tensor.alive`, `Tensor.aliases` and
  `Device.capturing`. `upload_axis` takes any array-like (a `KnotVector`
  converts through `__array__`), so the core imports nothing of the layer.
- **The test:** `tests/test_layers.py` checks the imports both ways and
  that the layer reads no private core attribute. `__init__` and
  `reference` gather both layers' names and sit on neither side.
- **Core tests use raw pieces,** as test_apply does now, so no kernel test
  depends on a builder.

**Moves up** (to a least-squares client package, decision 1):

| Moves | Why |
|---|---|
| `Fit`, `Term`, the losses, the loss and update kernels | least-squares policy, rebuilt on `Gather`, `Scatter`, `Map` |
| The least-squares graphs: ψ and W seeds, the Gauss–Newton product (`jvp`, then `vjp` seeded with W·y), the diagonal's tap, the saved-state layout | the solver's use of the derivatives, built on gsvk's `vjp` and `jvp` |

What leaves the kernels:
- **`kernel_fit_loss`:** a `Map` sum over the gather's ρ output does the
  same double-float, deterministic reduction, writing the (hi, lo) pair
  (decision A).
- **`kernel_fit_update`, `FIT_NEEDX` and the X code:** they serve only
  `step` and `scaling`, which go (decision D).
- **The Fit's constants buffer:** scalars come from a GPU tensor through a
  slot map, as in `Map` (`k=S, at=`; decision C).

After the move:
- **Public names:** `Fit` and `Term` out; `Gather`, `Scatter` and the
  differentiation API in (§3.2).
- **Code:** `fit.py` (986 lines) and the least-squares part of `_trace.py`
  leave.
- **SPIR-V modules:** 29 → 27, and 20 after phase 2 if `apply` is dropped (§7).

## 3. The core's API

### 3.1 `Gather` and `Scatter`

```python
g = gsvk.Gather(fn, components=4, k=('nu',))
g(tpbs, x, primal, outs, ins=(), k=S, at={'nu': 0})
# per sample s and channel group b:
#     E[j][c] = (A_j primal[..., b*K + c])(x_s)    c < K, for the (j, c) fn reads
#     outs[o][s, b] = fn(E, *[t[s] for t in ins], k)[o]

s = gsvk.Scatter(fn, components=4, tap=None, k=())
s(tpbs, x, out, ins=(), k=S, at={}, accumulate=True)
# per sample s and group b:   G = fn(*[t[s] for t in ins], k)     {(j, c): cotangent}
# per tap i:                  out[i, b*K + c] += tap(G, w, k)[c]   w[j]: tpb j's weight
#                             default tap: sum over j of G[(j, c)] * w[j]
```

**Channels: K components, B groups.** A program couples a fixed set of K
channels, its components: u, v, w, p and an indicator field for a
Navier–Stokes term, K = 5. K is part of the program, ≤ 16, and sizes its
registers. The kernel runs the program independently for each of B groups
of K channels. The primal's channel axis is B·K long, components innermost,
and B is a run-time value in the meta UBO, chunked over the grid's y
dimension as `apply` chunks its channels (TUNING §1.9). Nothing about B
reaches a spec constant or the pipeline key.

| Use | K | B |
|---|---|---|
| `apply`: the identity program | 1 | n_channels |
| 1D interpolation along axis 0 of a 100⁴ grid, the other axes as channels | 1 | 10⁶ |
| A 4D Navier–Stokes physics term | 5 | 1 |
| A data fit of one field over many right-hand sides | 1 | many |

- **Programs** are the program language (docs/GATHER.md §2): traced once, compiled to
  straight-line SPIR-V, and cached by content (as `Map`).
- **tpbs:** a call's tpbs share their addressing in every dim and may
  differ in their pieces. They are passed per call, as for `apply`; the
  recording cache keys them.
- **Per-sample tensors:** `ins` and `outs` are float32, up to 3 inputs and 2
  outputs. An output holds w values per group, `(n, B·w)`. An input is
  either shared by the groups, `(n, w)` (a payload), or per group,
  `(n, B·w)` (a previous gather's output); the call says which (decision 3).
  With two outputs, `fn` returns a tuple of lists.
- **Masking:** a sample with a NaN fraction in x is masked. Its outputs are
  0, and the scatter skips it.
- **Taps that share a coefficient.** When `tap` is not linear in `w`, taps
  of one sample that address one coefficient reach it as one tap carrying
  their summed weight. The tracer decides the linearity; the tables decide
  which dims merge (`FIT_MERGE` today). For a linear `tap` the merge changes
  nothing and is skipped.
- **Limits:** apply's where apply has them: ndim ≤ 32 and a channel count
  bounded only by the buffer range. A program's own limits: K ≤ 16
  components, ≤ 16 tpbs, ≤ 4 variants per dim, a jet of ≤ 64 (tpb,
  component) entries, tapes of ≤ 512 instructions. Today's fit kernels
  meet the program limits but not apply's: ndim ≤ 8 and B = 1 (§7).

The Fit's passes, as the least-squares client would issue them:

| Fit pass | Core calls |
|---|---|
| forward (residuals, saved state, ρ) | `Gather(primal) → outs = [saved, rho]` |
| `loss` | `Map` sum over `rho`, into a (hi, lo) pair |
| `gradient` | `Scatter(ins = [saved, payload])`, seeded with ψ |
| `hvp` | `Gather(v, ins = [saved, payload]) → y`, then `Scatter(ins = [saved, y, payload])`, seeded with W·y |
| `diagonal` | `Scatter(ins = [saved, payload])`: √W·J entries, a tap program squaring each residual's sum |

`step` and `scaling` are not ported (decision D).

### 3.2 The rest of the core

- **`apply`:** unchanged in phase 1. In meaning it already is the
  programmable pair with one tpb, K = 1 and B = n_channels:
  - **forward** (`dual += A(x) primal`): `Gather` with `out = E[0][0]`, or
    `out = d + E[0][0]` with the dual as a per-group input and the output
    (as `Map` allows), when accumulating;
  - **adjoint** (`primal += A(x)ᵀ dual`): `Scatter` with `G[(0, 0)] = d`,
    the dual a per-group input, and the default linear tap.

  The kernels differ.
  - **What apply has and the fit pair lacks** (their spec lists; the fit
    forward reuses the adjoint's):
    - channel chunking with register and shared-memory tiers (the fit sets
      the chunk to the channel count);
    - ndim to 32;
    - order-1 dims folded at load;
    - the forward's `DIM0_CACHE`, `COALESCE_DUAL` and
      `OVERWRITE`;
    - the chunk queue.
  - **What the fit pair adds:** several tpbs in one walk with piece
    variants, spliced programs, per-sample tensors, and the tap program
    with merging.

  Phase 2 closes the first list and measures whether `apply` can become
  the identity program (§7).
- **`Map`:** a sum may name two scalars, `sum=('hi', 'lo')`, and then
  writes the double-float pair (decision A).
- **`Capture`:** today it knows the Fit (`use_fit`, `lin`, a relinearise
  hook, the diagonal's merge check). It gets two generic hooks instead
  (decision E): `cap.before_replay(fn)`, run under the device lock before
  each replay, which may queue work (the client's relinearisation), and
  `cap.after_replay(fn)`, run after its submission (the client's
  linearisation state follows). The merge check belongs to `Scatter`, which
  decides the merge. Replay semantics otherwise stay as CAPTURE.md has
  them.
- **Encode axes:** unchanged. `upload_axis` takes a `KnotVector` or a
  breakpoint array, and `KnotVector.encode` stays the oracle.
- **The program IR becomes public:** the graph, its leaves and ops, the
  float64 evaluator, and compilation to a tape.
- **Differentiation stays with it** (decision 2), host-only, beside the op
  set:
  - **`vjp`:** from a program, a forward program that also stores what the
    backward reads (today's minimal saved state), and a backward program
    from those values and the outputs' cotangents (a per-sample input, or
    a seed program of the outputs) to each jet entry's cotangent, for a
    `Scatter`;
  - **`jvp`:** a tangent program for a `Gather` over v;
  - **the per-sample Jacobian:** each sample's nonzero ∂out/∂E.
  The API is designed in phase 1, step 1. The least-squares client builds
  its passes from these, and so can any client: an energy minimiser gets
  its gradient from one `Gather` and one `Scatter`.

## 4. Testability

Each core primitive gets one test suite with the same four parts:
1. **An oracle** in `gsvk.reference`, in float64:
   - `apply` (exists);
   - `KnotVector.encode` (exists);
   - `bucket_keys` (exists);
   - `map` (in test_map);
   - `gather` and `scatter`: the combo walk of today's `fit_term` with the
     host tape evaluator, without the least-squares graphs.
2. **The ABI:** bindings and spec ids against the committed SPIR-V, as
   test_abi and FitAbi do now.
3. **Forced knobs:** the knob grid every kernel already runs under
   (test_knobs, FitKnobs), on every device.
4. **Semantics:**
   - masking and NaN;
   - tap merging;
   - recording-cache invalidation;
   - capture and replay.

**The spline layer's tests stay as they are:** test_space, test_builders,
test_calculus, test_notation and test_knot_vector. They are host numerics
against the builder oracles, plus a few end-to-end evaluations. The import
test of §2 joins them.

**Tests that stay:** test_transfers, with the spline layer's; test_fit's
Tracer cases, rewritten against `vjp` and `jvp` (rules against finite
differences, the NaN gating, the saved state), with a conformance test that
every op has both rules.

**Tests that move to the client package:** test_loss and test_fit's
least-squares oracle cases (FitOracle), about 835 lines and 30 tests; part
of the oracle cases return as `Gather` / `Scatter` oracle tests. The client
tests its passes against dense Jacobians, as test_loss does today.

A core test then names a kernel and a property, and no core test needs a
solver or a builder.

## 5. Tunability

- **One programmable pair.** After phase 2, if `apply` folds into
  `Gather` / `Scatter`, the core has one gather kernel and one scatter
  kernel (in its 6 adjoint variants) to tune. Its channel loop is apply's:
  the same chunk tiers (`MAX_CACHED_CH`, `MAX_REGISTER_CH`), the same
  `CHUNK_SPLIT` and `COALESCE_DUAL`, with a chunk of channels becoming a
  chunk of groups.
  - Every knob in TUNING §5 then applies to both directions of one pair,
    instead of to two pairs with different choices (TUNING §9.3).
  - `bench_apply` and `bench_fit` merge into one bench over
    (ndim, channels, tpbs, jet, spc).
- **No solver policy and no basis math in a kernel.** Whatever a solver
  needs beyond gather, scatter and elementwise work is a program or a
  `Map`. Whatever a basis needs is host-side in the spline layer. Neither
  touches a kernel's specialisation, register budget or knob defaults.
- **Smaller per-sample state, not larger.** Moving ρ into its own output
  lets the loss's `Map` read one column. Today's loss pass reads whole
  saved rows (TUNING §9.1: 16-float rows for 4 residuals).

## 6. The higher layer

A least-squares client package receives `Fit`, `Term`, the losses and the
Gauss–Newton passes (decision 1). It is their only user today, and it
already uses every one of them; it keeps using gsvk's differentiation and
transfers.

A separate package between gsvk and that client (least-squares terms
without the solver) would pay only once a second client needs terms
without the solve; it can be split out then.

The layering stays the owner's (2026-10-06): volkano → gsvk (core and
spline layer) → the least-squares layer → applications.

## 7. Migration

**Phase 1 — move; kernel interfaces only** (decision B).
1. On a gsvk branch:
   - expose `Gather` / `Scatter` over the fit kernels, with Map-style
     scalars and the per-sample tensors of §3.1. The kernels' interfaces
     change (bindings, program stubs, metas: a second output and a third
     input for the forward, the scalar slot map); their walks and the
     scatter do not. The API takes K and B from the start, but phase 1 runs
     B = 1 and ndim ≤ 8 only, and raises otherwise: the fit kernels' reach;
   - `Map`'s (hi, lo) sum;
   - move the gather and scatter oracles into `reference`;
   - add the capture hook;
   - make the program IR public, and split `_trace.py`: differentiation
     (the rules, `vjp`, `jvp`, the Jacobian) public beside it, the
     least-squares graphs out;
   - move the space-upload caches off `Device` into the spline layer, and
     add the import test.
2. Port `Fit`, `Term` and the losses into the client package on those
   calls and on gsvk's `vjp` and `jvp`, without `step` and `scaling`. `Map`
   replaces the loss kernel.
3. Docs: the fit doc's least-squares half and the loss doc go with `Fit`; its
   kernel half becomes the `Gather` / `Scatter` doc, its program-language
   and derivative sections stay. The transfers stay where they are, in the
   spline layer, with TRANSFERS.md.
4. Remove the moved code from gsvk; rebuild the SPIR-V without the two
   kernels.
5. **Gate:**
   - every suite passes on devices 0–3;
   - two end-to-end 4D least-squares fits (one on phase-wrapped data)
     keep their scores, to the float atomics' noise;
   - their times, and `bench_fit`'s rows, stay within noise of today's.

### 7.1 Phase 1 as built (2026-10-13)

gsvk branch `phase1`.

- **The core's new surface:** `Gather`, `Scatter` (docs/GATHER.md),
  `Derivatives`, `vjp`, `jvp` (`gsvk/ad.py`, the rules moved there from
  the tracer); `Map`'s `sum=('hi', 'lo')`; `Capture.before_replay` /
  `after_replay`; and four small accessors a layer on the core needed in
  place of internals: `Tensor.alive`, `Tensor.aliases`, `Device.capturing`,
  `Device.current_capture`. Public names 50 → 53 (`Fit`, `Term` out).
- **The program IR stays internal** (`Graph`, `Tape`, `evaluate` in
  `gsvk/_trace.py`). §3.2 made it public so the client could build its
  derivative programs; with differentiation kept in gsvk (decision 2),
  the client needs only `Derivatives` and `vjp`, and a public IR would be
  contract without a user. The float64 evaluator is public through
  `reference.gather` / `scatter`.
- **Kernels:** the interface changes of decision B (in0 / in1 / in2,
  out0 / out1, the slot map, `FIT_NK`); `kernel_fit_loss`,
  `kernel_fit_update` and `FIT_NEEDX`'s X code gone; SPIR-V modules
  29 → 27. The walks and the scatter are as they were.
- **Gone from gsvk:** `fit.py` (986 lines), the tracer's least-squares
  graphs (about 530 lines; the rules moved to `ad.py`),
  `reference.fit_term`, `Capture.first_only` and its Fit internals;
  the fit benchmark and the fit and loss docs moved to the client package.
- **The spline layer:** its caches moved off `Device`; `upload_axis` takes
  any array-like (`KnotVector.__array__`); `tests/test_layers.py` holds the
  line.
- **The client package:** its `Fit` and `Term`, every pass a gsvk call;
  data errors surface at the first pass, where gsvk checks the call. Its tests moved with it, against a float64 oracle
  on gsvk's public API that equals the former `reference.fit_term` to
  3e-16.
- **Not done in phase 1:** the kernels and `_fitkernel.py` keep their
  `fit` names; a rename (`kernel_gather`, `kernel_scatter`) is mechanical
  and waits for phase 2, which rewrites them. Per-call host cost: a
  `Gather` / `Scatter` call validates every argument in Python, about
  25 µs a call where `Fit` recorded several passes in one; inside a
  capture it does not matter (CAPTURE §4).

### 7.2 Phase 1's gate (2026-10-13): passed

- **Suites:** gsvk's 350 tests and the client's 58 pass on devices 0–3
  (3090, A6000, 3090, llvmpipe).
- **The passes against `main`:** on the 4D fit's terms (a 3-level grid,
  one random primal), the old `gsvk.Fit` and the client's `Fit` give the
  same loss to the last bit, and gradient, diagonal and Gauss–Newton product
  within 3e-7 relative (the float atomics' order).
- **Two end-to-end fits** (the 4D least-squares problem on direct and on
  phase-wrapped data, 105 steps, RTX 3090, device 2 for both; scores per
  component u/v/w at two time frames A and B, over the field and over a
  shell region):

  | | `main` | phase 1 |
  |---|---|---|
  | Direct: solve | 602 s | **511 s** |
  | Direct: loss | 273.97 (a second run: 278.15) | 279.93 |
  | Direct: frame A u/v/w, shell | .942/.874/.996, .641/.486/.977 | .943/.875/.996, .643/.487/.978 |
  | Direct: frame B u/v/w, shell | .921/.917/.989, .881/.853/.969 | .921/.917/.989, .881/.854/.970 |
  | Wrapped: solve | 648 s | **543 s** |
  | Wrapped: loss | 622.263 | 622.183 |
  | Wrapped: scores, branch | as below, 96.926% | the same to 3 digits, 96.927% |

  The direct fit's loss differs within `main`'s own spread: its two runs
  end 1.5% apart, the trajectories parting after a few steps from the
  atomics' rounding. Wrapped scores: frame A .591/.386/.444, shell
  .365/.096/.140; frame B .225/.054/.184, shell .093/−.039/−.038, for both.
- **The step is 13–16% faster** (4.8 s against 5.5 s on the direct fit).
  On the 3-level problem the Gauss–Newton product is 8% faster (17.5 →
  16.1 ms on the A6000), gradient and diagonal the same, loss 0.09 →
  0.11 ms. The program tapes are the same length (the forward is 15
  instructions longer, for ρ); the product's cause is not isolated yet.
- **`bench_fit` rows** (ms per call, 1e6 samples, 3090; the bench moved
  with the Fit): GPU-bound rows within ±10% (ns3 3D: gradient 1.03 → 0.98, hvp 0.91
  → 0.88, diagonal 0.59 → 0.63). Small rows pay about 20 µs per pass for
  the second submission (data 2D 64²: gradient 0.159 → 0.184, loss 0.032 →
  0.052). Inside a capture, where the solver's CG runs, that cost is gone.

**Phase 2 — apply's reach, then `apply` as the identity program if
measured equal.**
- **Give the programmable pair apply's channel loop and dims:** the B
  groups chunked as apply chunks channels (`MAX_CACHED_CH`,
  `MAX_REGISTER_CH`, `CHUNK_SPLIT`, `COALESCE_DUAL`), ndim to 32, and the
  forward's `DIM0_CACHE`. This is needed for `Gather` /
  `Scatter` to reach B > 1 at all, whatever `apply`'s fate.
- **Measure:** `Gather` / `Scatter` with one tpb and the identity program
  (K = 1), against `apply`, over `bench_apply`'s sweep:
  - ndim 1–4, channels 4, 32 and 256, spc 1–256, sync and async;
  - many channels: 1D along axis 0 of a 100⁴ grid (10⁶ channels, 400 MB),
    on the NVIDIA cards;
  - on the 3090, A6000 and llvmpipe.
  At N = 1 the fit pair already costs 0.85–0.90× the tuned apply pair
  (TUNING §9.1), but only at 2D 64² and 3D 16³ with 4 channels, inside the
  fit's limits.
- **If every row is within noise or better,** `apply` is dropped
  (decision 5): its 7 modules and its name go, and its callers (the spline
  layer, `Kron`) call the identity program. Otherwise `apply` stays,
  with the rows that keep it recorded.

### 7.3 Phase 2 as built (2026-10-13)

gsvk branch `phase2`; the client needs no change.

- **The channel loop.** B groups of K components run through apply's
  loop: chunks of groups over grid y (`CHUNK_SPLIT`) with a tail chunk,
  a register tier and a shared-memory tier (`MAX_CACHED_CH`,
  `MAX_REGISTER_CH`). The gather's tiers count groups, a group's jet being
  its accumulators; the scatter's count channels. The default tap through
  one tpb scatters as apply's adjoint does (per channel the sum of its G
  entries times the weight, both tiers); a tap program keeps each group's
  G in registers (register tier only).
- **The dims.** ndim to 32. The host sorts dims by descending order, as
  apply; the order-1 dims fold into a factor per tpb as a sample loads
  (TUNING §9.3 said this needed per-tpb tails: they are there now). The
  forward's `DIM0_CACHE` and `COALESCE_DUAL` (the staged
  store, where the programs run cooperatively over the tile), and the
  adjoint's `CLUSTER_ADD`, `RUNS`, `SG_FULL`, chunk queue and residency
  cap, are apply's, chosen by apply's knob functions.
- **The call:** `shared=` (inputs every group reads) and, on `Gather`,
  `masked='zero' | 'keep'`. Outputs and per-group inputs are `(n, B·w)`.
- **Kernels renamed:** `kernel_gather` (one build) and `kernel_scatter`
  (apply's adjoint's six), with their per-chunk fragments,
  `kernel_prog_common.glsl` and `kernel_prog_samples.glsl`;
  `_fitkernel.py` is `_progkernel.py`. 27 SPIR-V modules, as before.
- **Found by measuring against apply** (§7.4 has the sweep):
  - the program's input columns load through a generated `prog_inputs`,
    in batches ahead of the programs that read them; the store phase
    issued one dependent load at a time;
  - variant 0's coefficient offset comes from apply's meta, so a call
    whose dims have one piece each never reads the program meta UBO
    (0.4–2 µs a dispatch);
  - the chunk's primal base is computed once a combo, as apply's, so loads
    take immediate offsets (3D 4 ch +4% → +1%);
  - the host keeps a validated-call cache, as apply's: a repeated call
    costs 0.5–0.9 µs more than an apply instead of 24 µs. A 1D call with
    one piece binds it directly, without the concat.
- **Tests:** `Groups` (B up to 70, shared inputs, `masked='keep'`),
  `Identity` (the identity programs against apply, then the oracle), MAX_NDIM and
  8-dim cases, and a knob grid of 22 forced configurations that each must
  show their path in the calls' variants (shared-memory tier, coalesced
  store, dim-0 cache, chunk queue, grid y, folded dims).
  The bench is `bench/bench_identity.py`: both on one problem in one
  process, interleaved.

### 7.4 Phase 2's measurement (2026-10-13/14): apply is pruned

`bench/bench_identity.py` runs apply and the identity programs on one
problem in one process, interleaved (ABBA windows), with GPU timestamps
for both: bench_apply's sweep (ndim 1–4; 4, 32 and 256 channels; 1, 16,
64 and 256 samples per cell; 1e6 sorted samples, order 4; sync and async),
the accumulating forms (apply's default) and the overwriting ones, and
the many-channel case. Ratios are identity / apply, GPU time.

- **RTX 3090, the 178 rows whose windows spread ≤ 5%** (of 288): median
  0.989, 10th percentile 0.948, 90th 1.017; 20 rows below 0.95, 145 in
  0.95–1.03, 13 above. The forward at 32 and 256 channels in 2D and 3D is
  the identity's best (0.89–0.93).
- **The rows that stay slower,** in every run, with tight windows:

  | Rows | Ratio |
  |---|---|
  | 1D forward, accumulating, 32 ch, 16–256 per cell | 1.09–1.12 |
  | 1D adjoint, 256 per cell, 4 and 256 ch, both forms | 1.10–1.15 |
  | 4D forward, 4 ch, 15–244 per cell, both forms | 1.05–1.09 |
  | 2D forward, accumulating, 256 ch, 64 per cell | 1.03 |

  Both take the same variant on every problem; the differences are code
  (TUNING §9.7): where the accumulating forward's input loads go (a knob
  each way wins somewhere), the walk's address arithmetic in 4D, and the
  1D adjoint's per-group arithmetic in a 40 µs kernel.
- **Many channels** (1D along axis 0 of a 100⁴ grid, 10⁶ channels, 100
  samples, 400 MB each way): 0.97–1.007 on the 3090 in all eight rows
  (forward 5.3 ms accumulating, 3.3 ms overwriting; adjoint 22 ms); 0.98–1.02
  async on the A6000.
- **The A6000's sweep is not a measurement:** another user's jobs shared
  the card that night, and most of its windows spread past 10%. Its slow
  rows are to be rerun on a free card.
- **llvmpipe** (1e5 samples; a fallback and CI device, not a target):
  1.1–1.8×, the same variants; Mesa / LLVM's code for these modules.
- **Ruled (owner, 2026-10-14):** the rows are not slow enough to keep a
  second kernel family. Apply is pruned (branch `prune-apply`); its
  callers use the identity programs, and the rows above are the
  programmable kernels' tuning items.

### 7.5 apply pruned (2026-10-14)

gsvk branch `prune-apply`, on `phase2`.

- **Gone:** `gsvk.apply` (`kernel.apply`, its prepare / run / recording ring
  and pipelines in `_kernel.py`, its validator), its two shader sources
  (`kernel_apply_fwd_tuned`, `kernel_apply_adj_tuned`) and sample loader,
  and their 7 SPIR-V modules (27 → 20); its hardware-counter profiler
  (`_perf.py`, `GS_VK_TUNED_PERF`, the device's performance-query feature),
  which only profiled apply; `bench/bench_identity.py`, which compared the
  two. Public names 53 → 52.
- **Its callers run the identity programs:** `SortPlan` through
  `gsvk/_identity.py` (core); the spline layer (`M.apply`, `M.T.apply`,
  `@`, `Kron`) through its own copy on the public `Gather` / `Scatter`
  (`spline.py`), as the layer rule asks (tests/test_layers.py).
- **Gained from apply's reach:** pieces of degp1 past 15 (the Horner loop,
  the degree from the meta), which apply took and the gather and scatter
  refused; the order-of-dim-0 ≤ 16 limit, which guarded nothing, is gone.
- **Changed:** without `VK_KHR_push_descriptor` nothing walks tpbs any more
  (apply had a descriptor-set path); every driver gsvk targets has it, and
  Vulkan 1.4 makes it core. The shared walk constants lost apply's name
  (`WALK_META_INTS`, `QUEUE_ROWS`, `_WALK_SPEC`).
- **Tests:** apply's suite is `tests/test_identity.py`, through
  `tests.common.apply`, which keeps apply's signature over the identity
  programs, so every case of the walk and the scatter stays. Checks of
  apply's internals moved to the gather's (`last_prep`, the scatter's
  build, its variants); those of apply's validator went with it.
  `scripts/pipeline_stats.py` reports the identity programs' variants.
- **Shader files renamed** (owner, 2026-10-14): no `kernel_` prefix or
  `_tuned` suffix (`gather.comp.glsl`, `scatter_af_grp.spv`,
  `encode.spv`, …), and apply's shared includes named for what they hold:
  `walk_common.glsl`, `scatter_head.glsl`, `scatter_ops.glsl`,
  `scatter_classify.glsl`. The SPIR-V is byte for byte what it was.

**Phase 3 (optional).** `Map` as a gather with no tpbs: one per-sample
program kernel with optional stencil and reductions. It only pays if it
runs as `Map` does now, at copy bandwidth (MAP §4).

### 7.6 Phase 3 investigated (2026-10-15): not built

The owner asked for it (decision 7). Two questions: can the gather do
`Map`'s work at `Map`'s speed, and does folding `Map` into it pay?
Nothing was built.

- **Bandwidth is not the obstacle.** A gather on a near-empty stencil
  (one dim of order 1 over 2 cells, the program reading `E[0][0]` beside
  its inputs) streams as fast as `Map`. RTX 3090, wall time per call,
  async; GB/s counts each stream once, x as 8 B a sample:

  | n | `Map` copy | `Map` axpy | `Gather`, 1 input | `Gather`, 2 inputs (axpy) |
  |---|---|---|---|---|
  | 2²⁴ | 170 µs, 788 GB/s | 248 µs, 811 | 321 µs, 837 | 398 µs, 843 |
  | 2²⁶ | 646 µs, 832 GB/s | 957 µs, 841 | 1241 µs, 865 | 1547 µs, 868 |

  The gather takes longer only by the x stream it reads; per byte moved
  it is as fast as `Map`. Other users' jobs shared every card that day.
  These runs fell in a window where the card sampled idle before and
  after, and two runs agreed within 1%.
- **`Map` is a small share of a solver step.** Calls were counted, not
  timed, over one Gauss–Newton step of the direct 4D fit (field
  (48, 54, 54, 86, 5), 24 CG iterations, BPX over 4 levels).
  - 215 `Map` calls move 110.6 GB: about 135 ms at the 3090's measured
    790–840 GB/s, about 3% of the 4.8 s step (§7.2). They already run at
    copy bandwidth.
  - The loss's sums move 0.28 GB, about 0.35 ms. A reduction that fuses
    the loss into the forward would save nothing measurable.
  - The rest of the step is gathers and scatters. Timed with GPU
    timestamps on the second step (the first also builds the
    preconditioner), with no other process active on the card:
    - the data term's scatter (2M rows, 1 tpb), 1.74 s;
    - the physics term's scatter (6.5M nodes, 8 tpbs), 1.54 s;
    - their gathers, 0.39 s and 0.36 s;
    - the BPX transfers' 600 1D gathers, 0.20 s.
- **What the gather would have to take on:**
  - **`Map`'s tensors.** The client's CG passes read and write up to six
    distinct vectors: 5 in and 3 out in the Jacobi update, 2 in and 4
    out at init. They pair element by element in memory order, and any
    output may also be an input. The gather has 3 inputs and 2 outputs,
    in rows of groups, and an output may alias an input only at the same
    shape.
  - **A mode with no tpbs and no x.**
  - **A deterministic reduction.** `Map` fixes the order of its additions
    by n and a capped grid. The gather's chunk queue hands out chunks in
    a dynamic order, so the gather would need a partial per chunk, and
    an uncapped number of them to fold.
- **What it would remove:** `map.comp.glsl` (161 lines), `_mapkernel.py`
  (96), the Map splicer in `_spirv.py` (about 40), and one SPIR-V module
  (20 → 19). `Map` keeps its API (decision 4), so its validation and
  tests stay. It has no knobs, so it adds nothing to tune.
- **Ruled (owner, 2026-10-15):** not built. There is no speed to gain,
  and the merge would give the tuned gather a second mode to save one
  small kernel's code. `Map` stays its own kernel.

### 7.7 The cleanup (2026-10-15)

An audit of the tree at 91ebd48 (the contract, layout, structure, and
patterns that could be general), worked through in its order on branch
`cleanup`:

1. **No API change** (7ed5e2b): dead code (four spec ids and five shader
   functions read by nothing, tracer opcodes and the pre-SPIR-V tape
   encoding, host leftovers), apply- and Fit-era leftovers, docs that
   described older code, the recording-cache test bounded by the wrong ring.
2. **The API** (8bf04f4, ae9fd26):
   - `evaluate` / `spread` (named `interpolate` until 2026-10-16), the
     identity programs, are public (one copy; the tests' `apply` shim is
     gone);
   - `SortPlan` is the sort (`x_sorted`, `sample_indices`, `update`);
   - the oracles take their call's own arguments;
   - `Basis1D.pieces`, and identity addressing is the basis's (`table=None`),
     not a flag on a tensor;
   - one error per kind, `GSVK_*` knobs, `Device` / `Tensor` / `Capture`
     narrowed to the contract, `Kron.tune` explicit.
3. **Internals** (de3e629): one tracing front-end over generic leaves
   (`_program.py`), one dispatch path (`Kernel.run`), the kernel's families
   split out of `_kernel.py`, launch planning out of `gather.py`; the ABI
   tests complete (the order family, the program meta, spec ids nothing
   reads).
4. **A value type for the tpbs' shared addressing: not built.** It would
   have described each dim's order, coef_period, stride and table once for
   all tpbs of a call. With identity addressing on the basis, what is left
   is one rule, "the same table tensor, or None for each", which the call's
   check states and `Space.on` meets by construction (uploads deduplicated
   by content). A type would be a second way to describe a tpb for that one
   case. Revisit if clients' hand-built chains grow.
5. **Shaders** (TUNING §9.9): one meta UBO, in device-local memory where
   the device has it (the dispatch floor 0.5–0.6 µs lower), with one
   binding numbering for the gather and the scatter; one walk (`main()`,
   the combo odometer); the encode family's shared declarations and
   `permute`'s inverse as a spec constant; one SPIR-V emitter; the spec constants a program fixes baked into its module
   (identical SASS); the scatter's grid named `primal`, as everywhere else.
   The plain scatter build is gone (owner, 2026-10-15): the grouped `_grp`
   where the device has its subgroup operations (GPUs), else `_nosg`, each
   with `_af`; CPU devices scatter per lane. 17 modules, and none uses an
   integer subgroup reduction.

Not done, and why:

- **A generated ABI header.** Every value mirrored between `_abi.py` and
  the GLSL is checked by `tests/test_abi.py`, reflected from the committed
  SPIR-V or read from the GLSL; a header would carry only the eight or so
  numeric constants.
- **One stub protocol** (the memory traffic in GLSL, the stubs taking
  arrays alike). The emitter is one; the scatter and `Map` still load their
  inputs in the emitted code. Moving them changes the compiled adjoint for
  consistency alone, and `Map`'s cost is unmeasured.
- **Sorting as composition** (`x @ A` holding a permutation, so `M.T @ r`
  runs sorted: 0.89 against 4.50 ms in the README's table). Not in the
  audit's order; when to sort is a policy to measure first.

## 8. Risks

- **Performance of the split passes.**
  - The loss as a `Map` over a separate ρ output adds one output stream
    to the forward, M floats a sample, for every term.
  - Each pass is a call of its own (a submission outside a capture) where
    the Fit recorded all its terms' passes in one.
  - Both are measured in phase 1's gate.
- **Capture semantics.** The Fit's relinearisation-at-replay moves behind
  a generic hook. CAPTURE.md's guarantees stay; their test moves with the
  Fit.
- **Other clients of `Fit`.** One experimental probe calls `gsvk.Fit` and
  breaks. It is a probe, not a maintained client.
- **A public program IR is a contract.** Ops, their float64 semantics,
  their NaN rules and their derivative rules become API that the
  least-squares client depends on. Rules and ops stay in one package, and the conformance test
  ("every op has both rules") is gsvk's.
- **Two layers in one package can drift together again.** The import test
  is what keeps the spline layer from reaching into the core's internals,
  and the core from depending on it.

## 9. Decisions

**Ruled (owner, 2026-10-13):**
1. **Home of the least-squares layer:** a client package above gsvk.
2. **Differentiation stays in gsvk,** beside the op set (§3.2): a client
   writing its own solver gets derivatives without reimplementing the
   rules. What moves is the least-squares use of them (§2).
3. **`Gather` / `Scatter` as named in §3.1:** classes compiled once and
   called with tensors, as `Map`; tpbs per call, as `apply`; scalars from a
   GPU tensor; channels as K components (in the program) by B groups (run
   time, unbounded); an input marked shared or per group at the call.
4. **`Map` stays in the core.**
5. **`apply` is dropped if phase 2 measures the identity program equal;**
   otherwise it stays, with the rows that keep it recorded. Settled
   2026-10-14 (§7.4): equal on balance, with a few rows 3–15% slower on
   the 3090; the owner judged those not enough to keep it. It is pruned,
   and the rows are tuning items.
6. **The capture hook:** generic replay hooks in place of the Fit's (their
   exact form is E).
7. **Phase order:** phase 1 now; phase 2 next, on its own branch, gated on
   the bench sweep; phase 3 only if asked. Settled 2026-10-15 (§7.6):
   phase 3 was asked for, investigated and not built.
8. **The spline layer stays in gsvk, its names flat** (`gsvk.Space`,
   `gsvk.bspline`).
9. **The transfers stay in gsvk,** in the spline layer: `AxisMatrix`,
   `Kron`, `prolongation`, `projection`. No other space operations are
   added until a need makes them necessary. Considered and not added:
   evaluation on a tensor grid through a `Kron`, Gauss and Greville points,
   Gram and stiffness matrices, knot insertion at given positions, degree
   elevation.

**Ruled (owner, 2026-10-13), found reading the kernels for phase 1:**
- **A. The loss's precision.** A `Map` sum may name two scalars,
  `sum=('hi', 'lo')`, and writes the double-float pair. `Map`'s sum wrote
  hi + lo rounded to float32, and a least-squares step acceptance takes
  `loss − new`, which near convergence is below float32's resolution of
  the loss.
- **B. Phase 1 changes kernel interfaces,** not walks or scatters: the
  forward gets a second output and a third input (§3.1's 3 in, 2 out), and
  every term writes ρ (½ r² for a plain residual) in its own tensor, which
  the loss's `Map` sums (`Map` cannot pick columns out of the saved rows,
  and `Tensor.view` has no offset). The extra stream is measured at the
  gate.
- **C. Scalars through a slot map** in the fit meta, as `Map`: one pipeline
  serves every `at=`.
- **D. `step` and `scaling` are not ported,** nor the update kernel,
  `FIT_NEEDX` and its in-kernel code. The client uses neither (its
  Levenberg–Marquardt uses `diagonal`); a |w| tap stays expressible as a
  tap program.
- **E. Replay hooks:** public `before_replay(fn)` and `after_replay(fn)`;
  the merge check stays in the core, with `Scatter`.
- **F. Channel reductions** (map–reduce over a program's channels, for
  coupling beyond K = 16): in no phase; a note for later work.
- **G. No compatibility shim:** `gsvk.Fit` and `gsvk.Term` leave without
  aliases; the experimental probe on `gsvk.Fit` breaks (it is a probe).
