# Spaces — design

**Status: first version built** (2026-10-08, §8 steps 1–5):
`gsvk/space.py` (`Space1D`, `Space`, `on`, `dx`, `integral`),
`gsvk/builders.py` (`bspline`, `ispline`) and their oracles in
`gsvk.reference`, `gsvk/spline.py` (`SpaceMatrix`, `Spline`, the `@`
notation), and the README's "Spaces" section. The transfers between
spaces (§8, "Later") are built too: docs/TRANSFERS.md. First written
2026-09-29; rewritten 2026-10-08 for the knot-vector boundary model. §8
gives the build order, and §9 the decisions and what is deferred. Sorting
is explicit, `M.sorted()` (§3.4, 2026-10-16).

This layer sits on top of gsvk's kernel surface (`KnotVector`, `Axis`,
`Basis1D`, `Gather`, `Scatter`, `encode`). It brings genspline's basis
construction (B-splines, I-splines, tensor-product bases) into gsvk under one
contract: **a 1D space is a knot vector plus polynomial pieces and their
addressing.**
- **Boundaries are the knot vector's** (decided 2026-10-07, §4). Periodicity,
  clamping (padding) and saturation (±∞ ghosts) are `KnotVector` semantics,
  as in genspline. `gsvk.KnotVector.encode` is the oracle, and gsvk's encode
  shader matches it to float32 rounding.
- **The builders keep genspline's layout** (decided 2026-10-08, §4.3). Every
  interval of the knot vector gets pieces, including zero-width and ghost
  intervals, with identity addressing.
- **Other spaces** with arbitrary strides, lookup tables and coefficient
  periods are direct constructor calls (§5).

## 1. Why

Today a caller builds a space by hand. They supply:
- polynomial pieces `(coef_period, order, degp1)` in the LOOKBACK convention;
- a matching `Axis` for encode;
- a primal extent per dim.

They then have to keep three integers consistent: the axis's interval count,
the coefficient and table periods, and the primal extent. The kernel wraps
each modulo its own period and never cross-checks them (ABI v9). Nothing ties
`axes[d]` to `tpb[d]`, and nothing in gsvk builds a B-spline.

genspline has the math: `compute_bspline`, `compute_ispline`, `Basis.dx`,
`Basis.integral`, and `Matrix`/`BoundMatrix` in `compute/matrix.py`. Its
model is the one this layer keeps:
- every basis is periodic over its knot vector, with
  `coef_period = n_intervals` and identity addressing;
- boundaries come from padding and ±∞ ghost knots.

gsvk adds v9 addressing (`stride`, `table`, a `coef_period` smaller than the
interval count) for spaces that need it, and one object that holds the knot
vector and the basis together. `x @ A` then encodes with the space's own knot
vector, so an axis can no longer disagree with its basis.

## 2. Notation: `x @ A @ c`

`A` is a space: the synthesis map from coefficients to functions. `x`, world
coordinates of shape `(n_samples, ndim)`, stands for the point-evaluation
functionals at the samples.

| Expression | Result | Holds |
|---|---|---|
| `x @ A` | `SpaceMatrix` `M`, with `M[i, j] = φ_j(x_i)` | the space and the encoded `x` |
| `A @ c` | `Spline` `f` | the space and its coefficient tensor |
| `M @ c`, `x @ f` | `Tensor (n_samples, n_ch)` | `f(x)` |
| `M.T @ r` | `Tensor (*A.shape, n_ch)` | `Aᵀ(x) r` |

`(x @ A) @ c` and `x @ (A @ c)` are both `f(x)`. The two ways of bracketing
correspond to two uses:
- **`M = x @ A`** encodes once and keeps the encoded positions. This is for
  solvers and fitting: many `M @ c` and `M.T @ r` calls per set of positions.
- **`x @ f`** encodes into a scratch tensor and runs one forward apply. This
  is for one-shot evaluation.

```python
KV = gsvk.KnotVector
clamped = KV(ty).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1)
A = gsvk.Space([gsvk.bspline(KV(tx), 4),     # periodic cubic
                gsvk.bspline(clamped, 4)])   # clamped cubic, a saturation coefficient per side
M = x_world @ A          # encode, kept
d = M @ c                # forward, new tensor
g = M.T @ r              # adjoint, new tensor
M.apply(c, d)            # forward, accumulating into d
M.T.apply(r, g, accumulate=False)
M.update(x_new)          # re-encode in place

f = A @ c                # a spline
y = x_eval @ f           # one-shot evaluation
gx = x_eval @ f.dx(0)    # ∂f/∂x₀
```

Builders take the order (degree + 1), as genspline and `Basis1D.order` do.

Rules:
- **Accepted `x`.** `x` is always world coordinates.
  - In `x @ A`, `x` must be a float32 `gsvk.Tensor`. The space is not tied to
    a device, so `x` chooses it.
  - In `x @ f`, `x` may also be a numpy array; it is uploaded to the device of
    `f`'s coefficients.
  - Encoded `x` (`gsvk.ENCODED`, as gathers and scatters take) is not accepted by
    `@`. An encoded `x` belongs to one set of knot vectors, and `@` would wrap
    it silently if they differ. A separate, explicitly named entry point for
    it is deferred (§9).
- **No contraction.** The last axis of `x` is not contracted. `x @ A` is
  notation for sampling, not shape algebra.
- **numpy on the left.** `Space` and `Spline` set `__array_ufunc__ = None`, so
  `ndarray.__matmul__` returns `NotImplemented` and Python calls their
  `__rmatmul__` (checked with numpy 2.5.3). `gsvk.Tensor` has no
  `__matmul__`, so it needs nothing.
- **`@` allocates.** `@` returns a new tensor and overwrites it, following
  numpy semantics (`accumulate=False`). Each new output is a new tensor uid,
  so the prep and recording caches miss on every call. Measured 2026-10-08
  (RTX 3090, 2D cubic, 64² cells):
  - 1000 samples: `M @ c` costs ~150 µs of host time (allocation ~35 µs,
    the NaN fill ~22 µs, the apply recorded for a new output ~80 µs),
    `M.apply(c, d)` into a kept tensor ~7–18 µs;
  - 1e6 samples: 196 µs against 138 µs per call, GPU time included.

  Hot loops should use `M.apply(src, out, accumulate=...)`, which keeps
  gsvk's accumulate-by-default convention, or a capture (CAPTURE.md).
- **Hoist `M` out of loops.** `(x @ A) @ c` written inline in a loop
  re-encodes on every iteration. Hoist `M`, or use `x @ f`.
- **Derivatives share the bound positions.**
  - `M.dx(d, k)` reuses `M`'s plan.
  - `f.dx(d, k)` is `A.dx(d, k) @ c`, with the same coefficient tensor.
  - The x-gradient columns are `[x @ f.dx(d) for d in range(ndim)]`, which
    replaces genspline's `BoundMatrix.grad_x_columns`.

## 3. Layers

### 3.1 `Space1D` — the contract

A `Space1D` lives on the host: numpy arrays and a `KnotVector`, immutable,
not tied to a device. Its fields are the whole contract, and a custom space
is a direct constructor call.

| Field | Type | Meaning |
|---|---|---|
| `kv` | `gsvk.KnotVector` | the knots encode locates `x` in, and the boundaries (§4); `n = kv.n_intervals` |
| `pieces` | float64 `(coef_period, order, degp1)` | `[I mod coef_period, idx, k]` is the k-th coefficient (low→high) of slot `idx` on interval `I`, in local `f ∈ [0, 1]` |
| `table` | int `(period, order)` | addressing rows; default the identity `[[0 … order−1]]` |
| `stride` | int | primal index `= I·stride + table[I mod period, idx]`, wrapped mod `extent`; default 1 |
| `extent` | int | number of coefficients along this dim (the primal extent); default `n` |

The addressing is the same as `Basis1D` and BASIS_LAYOUTS §2. The space layer
adds `kv`, `extent` and the invariants below; it does not add new addressing.

**Invariants.** They are checked at construction. Violations raise
`InvalidError` or `ShapeError`, never `assert`, which `python -O` strips.
1. **Shapes.** `pieces.shape[1] == table.shape[1] == order ≥ 1`; `degp1`,
   `coef_period`, `period` and `extent` are all ≥ 1; table values fit int32.
2. **Periodic over the knot vector.** A knot vector is always periodic
   (§4.1), and so is every space:
   - `n % coef_period == 0`;
   - `n % period == 0`;
   - `(n·stride) % extent == 0`.

   The pieces and the table then tile the knot vector, and an address that
   wraps past `extent` at the seam continues the pattern from the start. That
   wrap is what makes a periodic spline periodic, and what gives a one-sided
   ghost its shared saturation coefficient (§4.2). An `extent` that breaks it
   would alias coefficients instead.
3. **Finite pieces, constant on unbounded intervals.** Every piece coefficient
   is finite. On an interval of infinite width, only the constant term may be
   non-zero. Encode puts finite `x` there at fraction 0, and ±∞ (asymptotic,
   §4.1) at fraction 1, so a constant piece is what makes ±∞ the limit of
   large `x`. genspline's builders satisfy it on every recipe in §4.2.

Zero-width intervals have no constraint. Encode never lands in one, because
`x` at a repeated knot goes to the last interval that starts there, and the
builders leave their pieces empty.

**Not invariants.** Following BASIS_LAYOUTS §6, the kernel accepts anything
here and the space layer does not police it:
- table values may be negative;
- stride may be 0 or negative;
- `coef_period` need not equal `period`;
- a coefficient may be addressed by no non-zero piece (dead coefficients,
  §4.3).

**Builders ignore knot spacing** (decided 2026-10-08). They emit
full-period pieces, `coef_period = n`, whatever the spacing, so no float
comparison or tolerance decides a layout. The walk has no fast path for a
period of 1: it reads the pieces of interval `I mod coef_period` either way.
The cost is the upload and the pieces' cache footprint, `(n, order, degp1)`
float32 per dim. A hand-built `Space1D` may still use a shorter period, such
as a cardinal spline with `coef_period = 1`.

### 3.2 `Space`

A `Space` is a tuple of `Space1D`, with `1 ≤ ndim ≤ MAX_NDIM`:
- **Per-dim parameters.** Knot vector, order, `degp1` and addressing are all
  per dim. Tests must mix them; an order-4 I-spline has `degp1 = 6`, next to
  a cubic B-spline's 4.
- **Shape.** `shape = tuple(s.extent for s in dims)`.
- **Coefficient tensors** are `(*shape, n_ch)`.

Transforms return new spaces:
- **`dx(d, k=1)`** differentiates dim `d`'s pieces `k` times and scales them
  by `width**-k`, the world-coordinate chain rule from genspline's
  `Basis._derivative`.
  - On an unbounded interval the scale is `∞**-k = 0`: the derivative past a
    ghost knot is 0. Unreached intervals carry zeros.
  - The pieces become full period, `coef_period = n`: each interval scales by
    its own width (knot spacing is not inspected, §3.1). `dx(0)` is the space.
  - Unchanged: `kv`, `table`, `stride` and `extent`.
  - `degp1` shrinks by `k` (to no less than 1).
  - Because the addressing stays identical, a derivative bundle can share one
    set of encoded positions now and one fused apply later (v10_plan §3, and
    the derivative descriptors in KEYED_TABLES).
- **`integral(d)`** is genspline's `Basis.integral`. It returns the order `p+1`
  antiderivative basis plus the coefficient transform, a weighted forward
  cumsum. It changes the order and therefore the addressing, so it returns
  `(space, transform)`.
  - **Basis.** New function `i` is `A_{i−1}/K_{i−1} − A_i/K_i`, with `A_c(x)`
    function `c`'s integral up to `x` and `K_c` its full integral; a function
    with `K = 0` or `∞` has no `A/K` term. It needs the builders' layout
    (identity table, stride 1, extent `n`).
  - **Transform.** `transform(c, c0=0.0)` walks `c'[i+1] = c'[i] + c[i]·K[i]`
    around the cycle of coefficients, from just after a *break* (a function
    with `K = 0` or `∞`), with `c'` there `c0`. A saturating function
    (`K = ∞`) must have `c = 0`.
  - **Which antiderivatives the space holds.** The cycle has one link more
    than the walk sets, and next to a break the new basis does not return to
    0. So the old spline has an antiderivative in the new space only under
    conditions that depend on the space. Measured on the builders' recipes
    (2026-10-08):

    | Space (order 4 unless noted) | `Σ c K ≠ 0` | `c0 ≠ 0` |
    |---|---|---|
    | B- or I-spline, periodic | no (no periodic antiderivative) | yes |
    | B-spline, padded (still periodic) | no | no |
    | B-spline, one ghost, padded or not; `right_pad_inf(3)` | no (the ghost closes the line) | no |
    | B-spline, ghosts both sides (one or two each, padded or not) | yes: `∫` from −∞ | no |
    | I-spline, one ghost | no | no |
    | I-spline, one ghost each side, centered | no (functions wrap through the ghosts) | no |
    | I-spline, ghosts both sides: forward bias, order 3, or two ghosts each | yes | no |

    The transform checks its result (the closing link, and continuity at
    every knot `x` reaches) and raises `InvalidError` where there is none,
    rather than return a spline that is not an antiderivative.
  - **I-splines** can have functions that integrate to almost 0; `A/K` then
    amplifies rounding (pieces up to ~5e4 at order 6).

### 3.3 Device residency

`space.on(dev)` returns `(axes, tpb)`, the existing `gsvk.Axis` and
`gsvk.Basis1D` lists. Axes come from each `kv` through `upload_axis`, which
casts the knots to float32. Results are interned per device, keyed weakly on
each `Space1D` object, in the spline layer's own caches (the core knows
nothing of spaces; docs/CORE.md §2). That gives three things:
- **Stable tensors.** Repeated use passes the same tensors to the kernels, so the
  recording caches, which key on tensor uid, stay warm.
- **Shared uploads.** Dims with byte-identical pieces, tables or knots share
  one tensor: the same builder on the same knot vector in 4 dims uploads its
  pieces and knots once.
- **Identity tables** are no table: a dim with the identity layout gets
  `Basis1D(table=None)`, which the walk addresses without a table load
  (`SPEC_IDENTITY_MASK`).

`x @ A` and `A @ c` call `on` themselves. It stays public for callers who mix
the space layer with their own gsvk.Gather / gsvk.Scatter programs.

### 3.4 `SpaceMatrix` and `Spline`

**`M = x @ A` does not sort**: it holds the encoded positions in the
caller's order, and both directions run on them. **`M.sorted()`** (owner,
2026-10-16: sorting is the caller's explicit choice, not a measured
crossover) is the same matrix on the positions in cell order:
- **The sort** is `gsvk.sort_plan(axes, M.x_encoded)`: a histogram and a
  permute of the positions `M` already encoded, copied, so an update of
  either matrix leaves the other as it was. `Ms.plan` exposes it for callers
  that keep their own per-sample tensors in sorted order.
- **The same results:** rows in the caller's order, a masked row as before.
  The forward gathers into scratch rows on the sorted positions and permutes
  them back (`apply` permutes `out` in first, so a masked row keeps what it
  held): bit for bit `M`'s, since a sample's arithmetic does not depend on
  where it sits. The adjoint permutes `r` in and spreads; the grid needs no
  permute, and the result differs from `M`'s by its addition order.
- **What it costs and gains** (README "Spaces"): the adjoint takes the
  grouped scatter, 4.6–15x faster (1D, 1000 cells: 0.72 against 0.16 ms; 3D,
  64³: 16.2 against 1.11 ms); the forward pays its permutes, slower on small
  grids (1D, 1000 cells: 0.10 against 0.29 ms), faster on large ones (3D,
  64³: 4.37 against 0.47 ms). Keep both matrices to choose per direction.
- **One call at a time:** a sorted matrix's scratch rows (one tensor per
  channel count, shared with its `dx`) are behind a lock.
- **`M.update(x_new)`** re-encodes in place (and re-sorts a sorted matrix).
  `M.x_encoded` holds the positions; `M.dx(d, k)` is the derivative's matrix
  on that same tensor (and sort), so an update moves the whole bundle.
- **Masked samples.** A position that encode masks (NaN, or ±∞ on a periodic
  axis) reads NaN in `M @ c` and `x @ f`, and adds
  nothing to `M.T @ r`. `@` fills its new output with NaN
  (`Tensor.fill`, a `vkCmdFillBuffer`) and gathers with
  `masked='keep'`, which writes every unmasked row. `M.apply` keeps the
  same rule: a masked row keeps what it held. Both directions run the
  identity programs, gsvk.Gather and gsvk.Scatter with one tpb and K = 1.
- **Capture.** `M @ c`, `M.apply` and `M.T.apply` record into a capture and
  replay; the first `on(dev)` of a space uploads, so it must come before
  the block.

`Spline` holds `(space, coefficients)`:
- **`x @ f`** encodes into a scratch tensor and runs one forward apply with
  `accumulate=False`.
- **`f.dx(d, k)`** is `Spline(space.dx(d, k), coefficients)`.

### 3.5 Spaces as data

A space is described in full by its fields, and they are data:
- **`Space1D.arrays()`** holds all five fields: `kv` (the knot vector's
  `base`, its pads and ±∞ ghosts included, float64), `pieces` (float64),
  `table` (int32), `stride` and `extent` (int64 scalars).
- **`Space.arrays()`** adds `version` and `ndim`, then each dim's arrays
  under `'{d}/'`.
- **`from_arrays`** rebuilds a Space or Space1D through `Space1D`'s own
  checks, so arrays that break an invariant (§3.1) are refused, as are
  missing or extra keys and a newer `version`.

Every field is needed. The same knots with other pieces are another space,
and so are the same knots and pieces with another table, stride or extent.
That's why all five fields are stored, not a builder's arguments.
`Space1D` keeps identity semantics: compare two spaces by their arrays.
Programs have a data form as well (docs/PROGRAM.md).

## 4. Boundaries: the knot vector

### 4.1 Encode

`gsvk.encode` matches `gsvk.KnotVector.encode`, the oracle: a knot vector is
always periodic.
- **Both end knots finite:** the period is `kv_hi − kv_lo`. `x` outside it
  wraps; `x = kv_hi` is `kv_lo`.
- **Padding** (`left_pad`, `right_pad`) repeats an end knot. It adds
  zero-width intervals, which shape clamped B-spline pieces and are never
  reached by `x`.
- **±∞ ghost knots** (`left_pad_inf`, `right_pad_inf`) make the period
  infinite, with the seam inside the unbounded interval.
  - With one ghost, x past either end lands in that one unbounded interval at
    fraction 0: one shared saturation coefficient.
  - With ghosts at both ends, each side has its own ghost interval.
- **±∞ with ghosts is asymptotic:** it addresses the coefficients that x
  approaching it addresses. +∞ with +∞ ghosts is the end (fraction 1) of
  [last finite knot, +∞), not interval 0 (genspline's `x >= base[-1]` takes
  +∞ ≥ +∞) and not a zero-width interval past it. −∞ with −∞ ghosts lands
  in [−∞, first finite knot).
- **NaN, and ±∞ on a periodic axis,** mask the sample: a NaN fraction, so
  apply writes nothing for it. genspline puts them at interval 0, fraction 0.
- **Reflection** is not a knot-vector property: it needs a dense lookup
  table.

### 4.2 What the recipes compute

The recipes are genspline's (the `compute_bspline` and `compute_ispline`
docstrings). The owner verified them with plots against the oracle.

**Outside the domain.** Checked numerically (2026-09-29): genspline's builders
on breaks `[0, 0.7, 1.5, 2, 3.1, 4, 5.2, 6]` with random coefficients,
evaluated through `KnotVector.encode` and the pieces. The right column
compares `f(b + 3)` with `f(b⁻)`, just inside the right end; the left column
compares `f(a − 3)` with `f(a)`.

| Recipe (order 4) | outside `b` | outside `a` |
|---|---|---|
| `compute_ispline(kv.right_pad_inf(1))` | = `f(b⁻)`: clamp | = `f(b + 3)`: the one-sided wrap sends it to the right tail |
| `compute_ispline(kv.left_pad_inf(1).right_pad_inf(1))` | clamp | clamp |
| `compute_bspline(kv.right_pad_inf(3))` (I-spline shape) | clamp | 0, and `f(a) = 0`: same as clamp |
| `compute_bspline(kv.left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1))` | one free coefficient, weight 1 | another free coefficient, weight 1 |
| `compute_bspline(kv.left_pad(3).right_pad(3).right_pad_inf(1))` | one free coefficient | the same coefficient (one-sided wrap) |

So a ghost interval means one of two things:
- **Constant continuation of the boundary value, which is clamping x.** This
  holds for the I-spline recipes and for the right tail of the I-spline-shaped
  B-spline.
- **A separate degree of freedom.** This holds for the clamped B-spline
  recipes. The value outside the domain is its own "saturation coefficient":
  one per side, or one shared.

Padding alone (`kv.left_pad(3).right_pad(3)`) is a periodic spline whose
pieces are clamped at both ends: `x` outside `[a, b)` wraps, and the spline
jumps at the seam.

**Layout.** Measured 2026-10-08 with genspline's builders on 7, 12 and 20
random intervals: B-splines of orders 2–5, I-splines of orders 3–5. With `n`
base intervals and `p = order − 1`, under the layout of §4.3:

| Recipe | intervals = extent | live coefficients | dead |
|---|---|---|---|
| B-spline, periodic (also with repeated interior knots) | `n` | `n` | 0 |
| B-spline, `left_pad(p).right_pad(p)` | `n + 2p` | `n + p` | `p` |
| … `.right_pad_inf(1)` | `n + 2p + 1` | `n + p + 1` | `p` |
| … `.left_pad_inf(1).right_pad_inf(1)` | `n + 2p + 2` | `n + p + 2` | `p` |
| B-spline, `right_pad_inf(p)` (I-spline shape) | `n + p` | `n − p + 1` | `2p − 1` |
| I-spline, periodic | `n` | `n` | 0 |
| I-spline, `right_pad_inf(1)` | `n + 1` | `n + 1` (even order), `n` (odd) | 0, 1 |
| I-spline, `left_pad_inf(1).right_pad_inf(1)` | `n + 2` | `n + 1` (even order), `n` (odd) | 1, 2 |

On every recipe, the pieces on unbounded intervals are constant and finite,
and zero-width intervals carry no pieces (invariant 3).

### 4.3 Layout: every interval is a slot (decided 2026-10-08)

Builders take the knot vector as the caller composed it. They emit pieces for
every interval, zero-width and ghost ones included, with genspline's
look-back identity addressing: identity table, stride 1, extent `n`.
- **No boundary-specific addressing.** Periodic, clamped, saturating and
  interior-multiplicity spaces all use the identity table. A repeated
  interior knot is a zero-width interval, and the periodic B-spline count
  (knots per period, with multiplicity) equals `n`, that interval included.
- **Dead coefficients.** With padding `p` at both ends, `p` basis functions
  are supported on zero-width intervals only, and are identically 0. A dead
  coefficient has weight 0 at every sample, though an interval may still
  address it (an I-spline's ghost interval does): a zero column, with zero
  gradient and zero diagonal. Solvers already meet zero diagonal entries for
  coefficients no sample reaches.
  - **Cost:** a tensor product of clamped cubics at 64 intervals per dim has
    70³ coefficients against 67³ live, 1.14× in 3D.
- **Builders keep this layout** (decided 2026-10-08). A generic `compact()`
  transform could drop dead coefficients later: same knot vector and pieces,
  stride 0, absolute table rows over the live coefficients, extent = their
  count. Invariant 2 holds (stride 0). It would cost a full-period table, and
  the walk would lose the identity skip. It is not planned.

**Rejected:**
- **Compacting in the builders**, as KEYED_TABLES pin 11 (§6.2) has it:
  "boundaries are table content (map rows + upstream saturation), never
  kernel semantics and never degenerate intervals". Its clamped cubic has
  `n + 3` coefficients and no zero-width intervals or ghosts. That is a second
  boundary model next to the knot vector, and it needs upstream clamping of
  `x`.
- **Per-axis encode modes** (`periodic`, `clamp`, `skip`, `extend`; this
  document's 2026-09-29 draft). Rejected 2026-10-07: the knot vector already
  expresses each of them. The draft rested on reading the one-sided wrap as a
  bug (beaa9b8, reverted as 6c34f12).

### 4.4 What the builders emit

- **`bspline(kv, order)`.** Cox–de Boor on `kv`, with genspline's limit
  branches:
  - the ±∞ forms of the additive and multiplicative factors
    (`_add_factor`, `_mul_factor`);
  - the short-circuit for a function whose support starts at `+∞`;
  - phantom suppression on a knot vector with a `−∞` ghost only.

  It needs `order ≤ n` (genspline asserts; gsvk raises `InvalidError` and
  says to pad). `coef_period` is `n` (§3.1).

  Each piece is computed in its own interval's local coordinate (§6, "Fix
  on the way"): the recurrence runs once per supporting interval, and only
  over the nodes whose support covers it.
- **`ispline(kv, order, bias=0.0, continuity=order − 1)`.** FD-matching
  pieces: endpoint values and derivatives up to `continuity − 1` match FD
  stencils on the surrounding knots. `degp1 = 2·continuity`.
  - **Ghosts.** `util.FD` drops ±∞ abscissae, and the unbounded intervals
    carry constant saturation pieces.
  - **Padding** is rejected with `InvalidError`: a repeated knot makes the FD
    Vandermonde singular (genspline: "not supported").
  - **Odd orders.** A centered odd-order stencil samples the knot vector at
    half-integer indices, linearly between knots (`KnotVector.__getitem__`),
    as genspline does.
  - **Labels** are genspline's. Forward bias interpolates `c[j] = f(kv[j])`;
    a centered even order has `f(kv[c]) = c[(c + (o−2)/2) mod n]`. A table
    offset could relabel them; that is not planned.
- **`Space1D.dx`, `Space1D.integral`:** §3.2.

## 5. Builders and extensibility

Space constructors are free functions returning `Space1D`. This follows the
genspline convention: no basis subclassing and no registry. A new space is a
new function, or a direct `Space1D(...)` call.

With `n` base intervals and `p = order − 1`:

| Space | `kv` | `pieces` | `table` | `stride` | `extent` |
|---|---|---|---|---|---|
| B-spline, periodic (repeated knots included) | `t` | `(n, o, o)` | identity | 1 | `n` |
| B-spline, clamped | `t.left_pad(p).right_pad(p)` | `(n + 2p, o, o)` | identity | 1 | `n + 2p` |
| B-spline, clamped, saturation per side | `… .left_pad_inf(1).right_pad_inf(1)` | `(n + 2p + 2, o, o)` | identity | 1 | `n + 2p + 2` |
| I-spline, periodic | `t` | `(n, o, 2(o−1))` | identity | 1 | `n` |
| I-spline, saturation per side | `t.left_pad_inf(1).right_pad_inf(1)` | `(n + 2, o, 2(o−1))` | identity | 1 | `n + 2` |
| Cardinal B-spline (hand-built) | uniform `t` | `(1, o, o)` | identity | 1 | `n` |
| Textbook labels, periodic | `t` | as look-back | `[[−p … 0]]` | 1 | `n` |
| DG / spectral, order o | `t` | `(1 or n, o, degp1)` | identity | o | `n·o` |
| Dilated stencil | `t` | per construction | `[[0, 2, 4, 6]]` | 1 | `n` |
| Shared patch | `t` | `(1, o, degp1)` | custom | 0 | any |

The last five rows are hand-built. They come from BASIS_LAYOUTS §2.3 and §3,
plus CONFIG_DATA_MODEL §4.4 for stride 0 with period 1.
- **Keyed maps are the compact form.** KEYED_TABLES would store the interior
  once plus the end rows and an `(n,)` map. Its theorem says a mapped table
  equals the same data stored at full period, so keyed maps can later become
  an upload detail of `Space1D`, with no API change.

**Performance.** Builders are vectorized over intervals in numpy:
- **genspline's builders are too slow for large grids.** They run on sparse
  `Polynomial` dicts at about 0.33 ms per interval. On 1e4 non-uniform
  intervals, a cubic B-spline took 3.3 s and an order-4 I-spline 1.9 s
  (measured 2026-09-28). That rules them out for grids of 1e5–1e6 intervals.
- **gsvk's** take about 1.2 µs per interval for a cubic B-spline (1.2 s at
  1e6 non-uniform intervals, clamped with ghosts included), 3.8 µs at order
  6, and 1.6 µs for an order-4 I-spline (measured 2026-10-08). The scalar
  oracles in `gsvk.reference` run at genspline's speed.
- **Precision.** Builders work in float64 in local coordinates; the upload
  casts to float32.

## 6. Porting from genspline

**Take:**
- `compute_bspline`: Cox–de Boor with its limit branches (§4.4).
- `compute_ispline` with `util.FD` and `_compute_poly_matrix`, plus
  `Basis._derivative`, `Basis.integral`, its transform and `antideriv_coefs`.
  These are the math to carry over, rewritten vectorized.
- The shape of `Matrix`/`BoundMatrix` from `compute/matrix.py`: bind the
  positions, `.T`, and the derivative bundle for x-gradients. It becomes
  `SpaceMatrix`.
- `KnotVector` is already in gsvk, with padding, ghosts and the one-sided
  wrap.

**Fix on the way:**
- **Slot-0 docstring.** `genspline/basis.py:37-39` says both that coefficient
  `c` is the function whose support ends at interval `c`, and that slot 0 on
  interval `I` is the function whose support "just started here". The
  scatter at `bspline.py:134` (`polynomials[(i + j) % n][k - j]`) puts a
  function's *last* piece in slot 0, and genspline's CLAUDE.md agrees with
  the code. gsvk follows the code: slot 0 is the function whose support ends
  on this interval.
- **Validation** by `assert` becomes exceptions.
- **B-spline pieces in local coordinates.** genspline runs a function's
  recurrence in `u = x − kv[i]` and then substitutes `u = (kv[i+j] − kv[i])
  + width·f`. On an interval much narrower than the support, that
  substitution cancels: the error grows as `eps·(support/width)^degree`.
  - Measured 2026-10-08: off by 1.3e-7 at order 6 on ordinary random knots
    (width ratio 43, against the textbook recursion); an order-7 basis on an
    interval 2353 wide among knots ~1e7 apart summed to −1.3e5 instead of 1.
  - gsvk runs the same recurrence, with the same limit branches, in each
    supporting interval's own `f`: every factor is `α + β·f` with
    `|α|, |β| ≤ 1` where it matters. The pieces then match the textbook
    recursion to ~3e-15.
- **Exact zeros.** genspline's `Polynomial` drops `|c| < machine epsilon`,
  an absolute threshold. With its `u` coordinates that lost real
  coefficients at knot spacing far from 1: a cubic off by up to 25 at
  spacing 1e5 or 1e-6, order 5 already at 1e4. gsvk drops exact zeros only;
  in local coordinates nothing smaller matters.
- **Unreached intervals carry zeros.** genspline leaves what the recurrence
  gives on a zero-width interval: 1 at order 1, and at the seam of a padded
  knot vector, where the periodic extension's `a + (b − a)` can miss `b` by
  an ulp, pieces of an almost zero-width interval.
- **Unbounded I-spline intervals** get their constant pieces directly;
  genspline solved the Hermite system there and dropped the round-off with
  its epsilon.
- **The integral transform** starts its walk just after a break, not at 0.
  genspline's start at 0 leaves the link from function `n − 1` back to 0
  open: unless `Σ c K = 0` or `K_{n−1}` is 0 or ∞, its antiderivative's
  derivative was wrong over function `n − 1`'s whole support (not only "at
  the wraparound", as its docstring says). gsvk also checks the result
  (§3.2). genspline's "with bilateral ±∞ ghosts this is moot" holds for its
  B-spline recipes, where the last function saturates, but not for
  I-splines.
- **`K < 0`.** An I-spline function can integrate to a negative `K`;
  genspline keeps its `A/K` term, and so does gsvk (`K ≠ 0`, finite).

**Leave behind:**
- **`genspline/c/basis.py`.** It predates v9: the knot vector sits on the basis,
  and there is no stride or table.

**Naming:**
- **`Axis`** stays the encode side, as in abi_v9's `gs_axis` and in gsvk
  today. CONFIG_DATA_MODEL uses "Axis" for the apply side; gsvk does not.
- **`stride`** is the basis's I-multiplier. Tensor layout strides are `pstride`.

## 7. Testing

- **Builder oracle** (decided 2026-10-08): genspline's scalar builders,
  ported into `gsvk.reference` with the fixes of §6. The vectorized builders
  must match them on every recipe in §4.2 and on random knot vectors, orders
  1–6, ghosts and padding included. The limit cases are where a textbook
  oracle has nothing to say. On 2026-10-08 the oracles matched genspline
  wherever genspline is accurate: B-splines to 1.7e-16 before the
  local-coordinate fix, I-splines to 7e-13, over 1800 cases.
- **Independent checks** (tests/test_builders.py):
  - B-splines against the textbook recursion on values at random points on
    finite knot vectors, padding and interior multiplicity included, at
    spacing 1 and 1e7;
  - partition of unity where the recipes have it (periodic, padded, padded
    with ghosts, two-sided ghosts; not the one-sided ghosts);
  - pieces unchanged when the knots are scaled by 1e±9, and accurate on an
    interval 1e-4 as wide as its neighbours;
  - I-splines reproduce polynomials of degree ≤ order − 2 for every bias,
    and forward bias interpolates `c[j] = f(kv[j])`; ghosts clamp.
- **Ghosts:** ±∞ evaluates to the limit of large `x`, through the GPU encode.
- **Dead coefficients:** on the clamped and ghost recipes, the adjoint adds
  0 to them and a finite value in them does not change the forward.
- **`Space1D` invariants:** each one rejects a hand-built space that violates
  it. The fall-through cases construct: negative table values, stride 0, DG,
  dilated.
- **Mixed spaces:** knot vector, order, `degp1` and addressing differ per dim
  within one `Space`, run through the identity programs and compared with the
  oracle.
- **Notation:**
  - `(x @ A) @ c` equals `x @ (A @ c)` to float32 rounding;
  - `M.T @ r` matches the oracle's transpose;
  - numpy works on the left.

## 8. Implementation order

1. **`Space1D` and `Space`:** the invariants and `on(dev)` interning, tested
   with hand-built spaces (DG, textbook, cardinal, dilated, stride 0, mixed).
2. **The builder oracle** in `gsvk.reference`, then the vectorized
   **`bspline`** and **`ispline`**, checked against it on the §4.2 recipes.
3. **`dx` and `integral`.**
4. **`SpaceMatrix`, `Spline` and the `@` notation,** unsorted; `sorted()`
   since 2026-10-16 (§3.4).
5. **README:** a section on spaces, and rows in the kernel-surface table.

**Later:**
- **Refinement and transfers:** docs/TRANSFERS.md (axis matrices, exact
  prolongation and L2 projection between spaces, separable application,
  `KnotVector.refine`). The multilevel solver itself is a client.

## 9. Decisions

Ruled 2026-10-08:
1. **Builder oracle:** genspline's scalar builders (`Polynomial`,
   `compute_bspline`, `compute_ispline`, `FD`), ported into `gsvk.reference`,
   pure Python, as `KnotVector.encode` is for encode.
2. **Knot spacing:** builders ignore it, and pieces are full period (§3.1).
3. **Dead coefficients:** builders keep the layout (§4.3).
4. **Sorting:** none in the first version (§3.4). Ruled 2026-10-16: explicit,
   `M = (x @ A).sorted()`, never chosen behind the caller's back.
5. **`f(x)`:** no alias of `x @ f` for now.

Settled before: the boundary model (the knot vector, §4, 2026-10-07) and the
layout (§4.3, 2026-10-08). Two former open points follow from the layout:
odd-order centered I-spline labels are genspline's (§4.4), and a bounded
I-spline's extent is its interval count (§4.2).

**Deferred:** an entry point for pre-encoded `x` (§2). It would build a
`SpaceMatrix` from `gsvk.ENCODED` positions the caller already has, such as
a gather program's, without encoding them again. Until a caller needs it, `x @ A`
takes world coordinates only.
