# gsvk core — design

**Status: design; decisions open (§9).**

The owner's rule (2026-10-12): gsvk is **programmable gather and scatter
through tpbs**. Everything else belongs at a higher level. The aim is a gsvk
whose surface is small, testable primitive by primitive, and easy to tune
and optimise.

gsvk has grown past that line. A least-squares solver API (`Fit`, `Term`,
losses, automatic differentiation) and a spline layer (knot vectors, spaces,
builders, calculus, transfers) now live in it, and two kernels serve only
the solver. This document draws the line, defines the core's API, and
plans the move.

## 1. What gsvk holds today

| Layer | Public names | Code | GPU modules |
|---|---|---|---|
| Device, tensors, errors | `Device`, `Tensor`, `device`, `devices`, `shutdown`, `flush`, `wait_idle`, `release`, 7 errors | device, _pool, _ring, _pipeline, _vk, _perf | — |
| Encode and sort | `ENCODED`, `pack_encoded`, `unpack_encoded`, `Axis`, `upload_axis`, `encode`, `histogram`, `permute`, `bucket_count`, `sort_plan`, `SortPlan`, `order_stats`, `OrderStats` | kernel, sortplan, order | encode, count, scan ×3, indices, permute, unpermute, order ×4 |
| Gather / scatter through a tpb | `Basis1D`, `upload_basis`, `identity_table`, `apply` | kernel, _kernel, basis, validate, knobs | apply fwd, apply adj ×6 |
| Programmable gather / scatter | (inside `Fit`) | _fitkernel, _spirv, _trace (Graph, Tape) | fit fwd, fit adj ×6 |
| Vector programs | `Map`, `ops` | map, _mapkernel | map |
| Capture | `Capture` | capture | — |
| **Least squares** | `Fit`, `Term` | fit (986 lines), _trace's differentiation (569 of 1147) | **fit loss, fit update** |
| **Spline layer** | `KnotVector`, `Space`, `Space1D`, `bspline`, `ispline`, `SpaceMatrix`, `Spline`, `AxisMatrix`, `Kron`, `prolongation`, `projection` | knot_vector, space, builders, spline, transfers, _reference_builders (2,110 lines) | — |

In total there are 50 public names, 11,467 lines in `gsvk/`, 29 SPIR-V
modules, 54 `GS_VK_TUNED_*` knobs and about 8,000 lines of tests. The two
rows in bold are not gather or scatter.

**The fit kernels are already the programmable primitives.** The forward
walks the stencil once for several tpbs that share addressing, gathers a
jet E[j][c], and runs a spliced-in per-sample program. The adjoint runs a
spliced-in program per sample, then a small per-tap program, and scatters
through apply's scatter. Neither kernel has modes of its own (FIT §3).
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

## 2. The line

| Stays in gsvk | Why |
|---|---|
| Device, tensors (`view`, `fill_`, transfers, pool) | every kernel's substrate |
| `encode`, `histogram`, `permute`, `sort_plan`, `order_stats` | the positions a gather reads and the order a scatter needs. The sort is row-major (last axis fastest), the primal's own layout |
| `apply` | gather / scatter through one tpb |
| **`Gather`, `Scatter`** (new public names, from the fit kernels, with apply's channel model) | programmable gather / scatter through tpbs (§3) |
| `Map` | the vector programs every client needs; without it, a client writes Vulkan (decision 4) |
| `Capture` | recording and replay of the above, with a generic replay hook in place of the Fit's |
| The program language: `ops`, the tracer's graph, tapes, SPIR-V emission | how the programmable kernels are programmed |
| `reference`: an oracle per kernel | testability (§4) |

| Moves up | Into |
|---|---|
| `Fit`, `Term`, losses (LOSS.md), the loss and update kernels | the solver layer, built on `Gather`, `Scatter`, `Map` |
| Differentiation: the reverse and tangent rules, and the backward, tangent, jacobian and scaling graphs | the solver layer (decision 2) |
| `KnotVector`'s construction helpers (`left_pad`, `refine`, ghosts), `Space`, builders, calculus, `x @ A @ c`, `AxisMatrix`, `prolongation`, `projection`, `Kron` | the spline layer. Its tpbs are `Basis1D`s and its encode axes are breakpoint arrays |
| The device-side caches for spaces (`_space_uploads`, `_space_tensors`, `_axis_uploads`, `_grid_tensors`) | the spline layer's own caches, keyed by device |

What leaves the kernels:
- **`kernel_fit_loss`:** a `Map` sum over the gather's ρ output does the
  same double-float, deterministic reduction.
- **`kernel_fit_update`:** a `Map` (`c -= ω g / D`, `g = 0`).
- **`FIT_NEEDX`:** the scaling's X_e = Σ_k |w_e(k)| is a gather through
  |pieces| of a primal of ones.
- **The Fit's constants buffer:** scalars come from a GPU tensor, as in
  `Map` (`k=S, at=`).

After the move:
- **Public names:** 50 → 39 (13 out, `Gather` and `Scatter` in).
- **Code:** about 3,500 lines of `gsvk/` leave.
- **SPIR-V modules:** 29 → 27, and 20 after phase 2 if `apply` folds in (§7).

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
channels, its components: u, v, w, p and the indicator for the phantom's
Navier–Stokes, K = 5. K is part of the program, ≤ 16, and sizes its
registers. The kernel runs the program independently for each of B groups
of K channels. The primal's channel axis is B·K long, components innermost,
and B is a run-time value in the meta UBO, chunked over the grid's y
dimension as `apply` chunks its channels (TUNING §1.9). Nothing about B
reaches a spec constant or the pipeline key.

| Use | K | B |
|---|---|---|
| `apply`: the identity program | 1 | n_channels |
| 1D interpolation along axis 0 of a 100⁴ grid, the other axes as channels | 1 | 10⁶ |
| The phantom's physics term | 5 | 1 |
| A data fit of one field over many right-hand sides | 1 | many |

- **Programs** are the program language (FIT §2): traced once, compiled to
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

The Fit's passes, as the solver layer would issue them:

| Fit pass | Core calls |
|---|---|
| forward (residuals, saved state, ρ) | `Gather(primal) → outs = [saved, rho]` |
| `loss` | `Map` sum over `rho` |
| `gradient` | `Scatter(ins = [saved, payload])`, seeded with ψ |
| `hvp` | `Gather(v, ins = [saved, payload]) → y`, then `Scatter(ins = [saved, y, payload])`, seeded with W·y |
| `diagonal` | `Scatter(ins = [saved, payload])`: √W·J entries, a tap program squaring each residual's sum |
| `scaling` | `Gather(abs-pieces tpbs, ones) → X`, then `Scatter(ins = [saved, X, payload])` with tap \|w\| |
| `step` | `Map`: `c -= ω g / D`, `g = 0` |

### 3.2 The rest of the surface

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
    - the forward's `COMBO_SPLIT`, `DIM0_CACHE`, `COALESCE_DUAL` and
      `OVERWRITE`;
    - the chunk queue.
  - **What the fit pair adds:** several tpbs in one walk with piece
    variants, spliced programs, per-sample tensors, and the tap program
    with merging.

  Phase 2 closes the first list and measures whether `apply` can become
  the identity program (§7).
- **`Map`:** unchanged.
- **`Capture`:** today it knows the Fit (`use_fit`, `lin`, a relinearise
  hook, the diagonal's merge check). It gets one generic hook instead:
  `cap.before_replay(fn)`, a callable run under the device lock before each
  replay, which may queue work. The solver layer registers its
  relinearisation there. Replay semantics otherwise stay as CAPTURE.md has
  them.
- **Encode axes:** `upload_axis(breakpoints)` takes a breakpoint array,
  ±∞ ghosts included. The encode oracle becomes
  `reference.encode(breakpoints, x)`. The spline layer's `KnotVector` keeps
  its construction helpers and calls that oracle.
- **The program IR becomes public:** the graph, its leaves and ops, the
  float64 evaluator, and compilation to a tape. The solver layer builds its
  derivative programs with it.

## 4. Testability

Each core primitive gets one test suite with the same four parts:
1. **An oracle** in `gsvk.reference`, in float64:
   - `apply` (exists);
   - `encode` (moved from `KnotVector`);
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

Tests that move with their code:
- `test_loss.py`, most of `test_fit.py`'s least-squares cases;
- `test_space`, `test_builders`, `test_calculus`, `test_notation`,
  `test_transfers`;
- `KnotVector`'s construction tests.

About 2,800 lines and 115 tests leave gsvk.

A test of the core then names a kernel and a property, and no core test
needs a solver. The solver layer tests its differentiation on the host
against finite differences, and its passes against dense Jacobians, as
test_loss does today.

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
- **No solver policy in a kernel.** Whatever a solver needs beyond
  gather, scatter and elementwise work is a program or a `Map`. A solver
  change then never touches a kernel's specialisation, register budget or
  knob defaults.
- **Smaller per-sample state, not larger.** Moving ρ into its own output
  lets the loss's `Map` read one column. Today's loss pass reads whole
  saved rows (TUNING §9.1: 16-float rows for 4 residuals).

## 6. The higher layer

Two homes are possible (decision 1):
- **(A) rowsolve.** It is the only client, and it already uses every name
  that moves: `Fit`, `Term`, `Space`, `bspline`, `KnotVector`,
  `prolongation`, `projection`, `Kron`. cardiacrows is to move onto
  rowsolve's API anyway.
- **(B) a new package between gsvk and rowsolve:** the spline layer and the
  least-squares terms, with rowsolve keeping only solver policy. It pays
  off once a second client needs spaces or terms without the solver.

The layering stays the owner's (2026-10-06): volkano → gsvk → solver →
cardiacrows. With (A), "solver" is rowsolve with its spline layer inside.

## 7. Migration

**Phase 1 — move, no kernel change.**
1. On a gsvk branch:
   - expose `Gather` / `Scatter` over the fit kernels, with Map-style
     scalars and the per-sample tensors of §3.1. The API takes K and B from
     the start, but phase 1 runs B = 1 and ndim ≤ 8 only, and raises
     otherwise: the fit kernels' reach;
   - move the oracles into `reference`;
   - add the capture hook;
   - make the program IR public.
2. Port `Fit`, `Term`, the losses and differentiation into the higher
   layer on those calls. `Map` replaces the loss and update kernels, and
   the |pieces| gather replaces `FIT_NEEDX`.
3. Move the spline layer, its tests and docs (SPACES, TRANSFERS, FIT,
   LOSS).
4. Remove them from gsvk; rebuild the SPIR-V without the two kernels.
5. **Gate:**
   - every suite passes on devices 0–3;
   - the CFD phantom and the wrapped phantom keep their scores, to the
     float atomics' noise;
   - their times, and `bench_fit`'s rows, stay within noise of today's.

**Phase 2 — apply's reach, then `apply` as the identity program if
measured equal.**
- **Give the programmable pair apply's channel loop and dims:** the B
  groups chunked as apply chunks channels (`MAX_CACHED_CH`,
  `MAX_REGISTER_CH`, `CHUNK_SPLIT`, `COALESCE_DUAL`), ndim to 32, and the
  forward's `COMBO_SPLIT` and `DIM0_CACHE`. This is needed for `Gather` /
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
- **If every row is within noise or better,** `apply` becomes a thin call
  of the identity program and its 7 modules go. Otherwise `apply` stays,
  with the rows that keep it recorded.

**Phase 3 (optional).** `Map` as a gather with no tpbs: one per-sample
program kernel with optional stencil and reductions. It only pays if it
runs as `Map` does now, at copy bandwidth (MAP §4).

## 8. Risks

- **Performance of the split passes.**
  - The loss as a `Map` over a separate ρ output adds one output stream
    to the forward.
  - The scaling's X becomes an extra gather. Only `step` uses `scaling`;
    rowsolve does not.
  - Both are measured in phase 1's gate.
- **Capture semantics.** The Fit's relinearisation-at-replay moves behind
  a generic hook. CAPTURE.md's guarantees stay; their test moves with the
  Fit.
- **Clients outside rowsolve.**
  - The vkjet-on-gsvk probe in `~/gsvk-audit/vkjet-gsvk` calls `gsvk.Fit`
    and breaks. It is a probe, not a maintained client.
  - vkflow and cardiacrows do not import gsvk.
- **A public program IR is a contract.** Ops, their float64 semantics and
  their NaN rules become API that the solver layer's differentiation
  depends on. Adding an op then needs its derivative rules upstairs. A
  conformance test there, "every core op has rules", catches the gap.

## 9. Decisions

1. **The higher layer's home:** (A) rowsolve (recommended), or (B) a new
   package between gsvk and rowsolve (§6).
2. **Differentiation:** with the least-squares code in the higher layer
   (recommended, the rule read strictly), or kept in gsvk as host-only
   graph transforms beside the op set. Keeping it would put each op and
   its derivative in one place, at the cost of surface that is not gather
   or scatter.
3. **`Gather` / `Scatter` as named in §3.1:** classes compiled once and
   called with tensors, as `Map`; tpbs per call, as `apply`; scalars from a
   GPU tensor; channels as K components (in the program) by B groups (run
   time, unbounded); an input marked shared or per group at the call
   (recommended).
4. **`Map` stays in the core** (recommended): it is the only kernel that
   is not gather or scatter, but without it a client must write Vulkan.
5. **`apply` folds into the programmable pair only if phase 2 measures it
   equal** (recommended), or the two pairs stay side by side.
6. **The capture hook:** one generic `before_replay(fn)` (recommended), or
   the solver layer re-records instead of replaying when its state moved.
7. **Phase order:** phase 1 now; phase 2 next, on its own branch, gated on
   the bench sweep; phase 3 only if asked.
