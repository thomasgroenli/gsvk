# Spaces — design

**Status: design only. Nothing here is implemented.** First written
2026-09-29; rewritten 2026-10-08 for the knot-vector boundary model. Undecided
points are marked **Open** and collected in §9, each with a recommendation;
§8 gives the build order.

This layer sits on top of gsvk's kernel surface (`KnotVector`, `Axis`,
`Basis1D`, `apply`, `encode`, `SortPlan`). It brings genspline's basis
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
| `x @ A` | `SpaceMatrix` `M`, with `M[i, j] = φ_j(x_i)` | the space and a `SortPlan` of `x` |
| `A @ c` | `Spline` `f` | the space and its coefficient tensor |
| `M @ c`, `x @ f` | `Tensor (n_samples, n_ch)` | `f(x)` |
| `M.T @ r` | `Tensor (*A.shape, n_ch)` | `Aᵀ(x) r` |

`(x @ A) @ c` and `x @ (A @ c)` are both `f(x)`. The two ways of bracketing
correspond to the two cost regimes:
- **`M = x @ A`** encodes and sorts once and keeps the plan. This is for
  solvers and fitting: many `M @ c` and `M.T @ r` calls per set of positions.
- **`x @ f`** encodes and runs one unsorted forward apply with no plan. This
  is for one-shot evaluation. For comparison, README "When sorting pays" has
  a 1D forward on 1000 cells at 0.13 ms unsorted vs 0.33 ms through `plan.apply`.

```python
KV = gsvk.KnotVector
clamped = KV(ty).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1)
A = gsvk.Space([gsvk.bspline(KV(tx), 4),     # periodic cubic
                gsvk.bspline(clamped, 4)])   # clamped cubic, a saturation coefficient per side
M = x_world @ A          # encode + sort, kept
d = M @ c                # forward, new tensor
g = M.T @ r              # adjoint, new tensor
M.apply(c, d)            # forward, accumulating into d (gsvk.apply's convention)
M.T.apply(r, g, accumulate=False)
M.update(x_new)          # re-sort in place (SortPlan.update)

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
  - Encoded `x` is not accepted by `@`. An encoded `x` belongs to one set of
    knot vectors, and `@` would wrap it silently if they differ. Pre-encoded
    input gets its own explicitly named entry point (**Open**: the name).
- **No contraction.** The last axis of `x` is not contracted. `x @ A` is
  notation for sampling, not shape algebra.
- **numpy on the left.** `Space` and `Spline` set `__array_ufunc__ = None`, so
  `ndarray.__matmul__` returns `NotImplemented` and Python calls their
  `__rmatmul__` (checked with numpy 2.5.3). `gsvk.Tensor` has no
  `__matmul__`, so it needs nothing.
- **`@` allocates.** `@` returns a new tensor and overwrites it, following
  numpy semantics (`accumulate=False`). Each new output is a new tensor uid,
  so the prep and recording caches miss on every call: about 10–13 µs of host
  time vs 1.5–3 µs on a hit (TUNING.md, "Host cost per `apply` call"). Hot
  loops should use `M.apply(src, out, accumulate=...)`, which keeps gsvk's
  accumulate-by-default convention, or a capture (CAPTURE.md).
- **Hoist `M` out of loops.** `(x @ A) @ c` written inline in a loop re-sorts
  on every iteration. Hoist `M`, or use `x @ f`.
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
| `table` | int `(period, order)` | addressing rows |
| `stride` | int | primal index `= I·stride + table[I mod period, idx]`, wrapped mod `extent` |
| `extent` | int | number of coefficients along this dim (the primal extent) |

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

**Minimal periods come from the builders.** Each builder emits the smallest
`coef_period` and `period` its structure allows (uniform knots give 1). It
does not get there by comparing floats afterwards: Cox–de Boor in float64 on
knots spaced 0.1 apart gives 10 pieces on 10 intervals that differ by up to
7e-15 (genspline, measured 2026-10-08). An exact comparison would miss them,
and a tolerant one would be a silent approximation. Builders decide
uniformity from the knot vector's widths, using a documented relative
tolerance (**Open**: its value), and then build one representative interval.
Padding and ghosts make a knot vector non-uniform.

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
    ghost knot is 0. Zero-width intervals are skipped, as genspline does.
  - Unchanged: `kv`, `table`, `stride` and `extent`.
  - `degp1` shrinks by `k` (to no less than 1).
  - Uniform widths keep `coef_period = 1`.
  - Because the addressing stays identical, a derivative bundle can share one
    `SortPlan` now and one fused apply later (v10_plan §3, and the derivative
    descriptors in KEYED_TABLES).
- **`integral(d)`** is genspline's `Basis.integral`. It returns the order `p+1`
  antiderivative basis plus the coefficient transform, a weighted forward
  cumsum. It changes the order and therefore the addressing, so it returns
  `(space, transform)`.
  - The transform requires a zero coefficient wherever a basis function's
    integral is infinite (a saturation coefficient), as genspline asserts.
    It raises `InvalidError` instead.

### 3.3 Device residency

`space.on(dev)` returns `(axes, tpb)`, the existing `gsvk.Axis` and
`gsvk.Basis1D` lists. Axes come from each `kv` through `upload_axis`, which
casts the knots to float32. Results are interned per device, keyed weakly on
each `Space1D` object. That gives three things:
- **Stable tensors.** Repeated use passes the same tensors to `apply`, so the
  recording caches, which key on tensor uid, stay warm.
- **Shared uploads.** Dims with byte-identical pieces, tables or knots share
  one tensor. A uniform cubic on 4 dims uploads a single `(1, 4, 4)`
  coefficient tensor (CONFIG_DATA_MODEL §6).
- **Identity tables** come from `gsvk.identity_table`. It already shares one
  per `(device, order)` and lets apply skip the table load (`SPEC_IDENTITY_MASK`).

`x @ A` and `A @ c` call `on` themselves. It stays public for callers who mix
the space layer with raw `gsvk.apply`.

### 3.4 `SpaceMatrix` and `Spline`

`SpaceMatrix` wraps a `SortPlan`, which already keeps both `x_encoded` in the
caller's order and `x_sorted`. It picks the layout per call:
- **Adjoint:** sorted, so it takes the grouped scatter (TUNING §1.11). It does
  the same dual permutes as `SortPlan.apply`.
- **Forward:** unsorted `x_encoded` on small grids, which needs no permutes,
  and sorted on large ones. README "When sorting pays" has, for 1D forward,
  0.13 ms unsorted vs 0.33 ms sorted at 1000 cells, but 0.61 vs 0.34 at 1e5
  cells. The crossover becomes a knob with a measured default (**Open**).
- **Lazy sorting.** `x @ A` should only encode, and sort on the first call that
  wants the sorted layout. A space matrix used only for small-grid forward
  calls then never pays for a sort (**Open**: this needs `SortPlan` split into
  encode and sort steps).

`Spline` holds `(space, coefficients)`:
- **`x @ f`** encodes into a scratch tensor and runs one forward apply with
  `accumulate=False`.
- **`f.dx(d, k)`** is `Spline(space.dx(d, k), coefficients)`.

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
- **`compact()`** (**Open**) would drop them as a generic transform: same
  knot vector and pieces, stride 0, absolute table rows over the live
  coefficients, extent = their count. Invariant 2 holds (stride 0). It costs
  a full-period table, and apply loses the identity skip. Whether it pays,
  and whether builders apply it by default, is to be measured.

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
  says to pad). `coef_period` is 1 on a uniform knot vector and `n` otherwise.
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
| B-spline, periodic, uniform | `t` | `(1, o, o)` | identity | 1 | `n` |
| B-spline, periodic, non-uniform or repeated knots | `t` | `(n, o, o)` | identity | 1 | `n` |
| B-spline, clamped | `t.left_pad(p).right_pad(p)` | `(n + 2p, o, o)` | identity | 1 | `n + 2p` |
| B-spline, clamped, saturation per side | `… .left_pad_inf(1).right_pad_inf(1)` | `(n + 2p + 2, o, o)` | identity | 1 | `n + 2p + 2` |
| I-spline, periodic, uniform | `t` | `(1, o, 2(o−1))` | identity | 1 | `n` |
| I-spline, saturation per side | `t.left_pad_inf(1).right_pad_inf(1)` | `(n + 2, o, 2(o−1))` | identity | 1 | `n + 2` |
| Textbook labels, periodic | `t` | as look-back | `[[−p … 0]]` | 1 | `n` |
| DG / spectral, order o | `t` | `(1 or n, o, degp1)` | identity | o | `n·o` |
| Dilated stencil | `t` | per construction | `[[0, 2, 4, 6]]` | 1 | `n` |
| Shared patch | `t` | `(1, o, degp1)` | custom | 0 | any |

The last four rows come from BASIS_LAYOUTS §2.3 and §3, plus
CONFIG_DATA_MODEL §4.4 for stride 0 with period 1.
- **Clamped needs full-period pieces in v9.** The end intervals differ from
  the interior, so even a uniform clamped space has `coef_period = n + 2p`.
- **Keyed maps are the compact form.** KEYED_TABLES would store the interior
  once plus the end rows and an `(n,)` map. Its theorem says a mapped table
  equals the same data stored at full period, so keyed maps can later become
  an upload detail of `Space1D`, with no API change.

**Performance.** Builders are vectorized over intervals in numpy:
- **genspline's builders are too slow for large grids.** They run on sparse
  `Polynomial` dicts at about 0.33 ms per interval. On 1e4 non-uniform
  intervals, a cubic B-spline took 3.3 s and an order-4 I-spline 1.9 s
  (measured 2026-09-28). That rules them out for grids of 1e5–1e6 intervals.
- **Uniform knots build one representative interval.**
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

**Leave behind:**
- **`genspline/c/basis.py`.** It predates v9: the knot vector sits on the basis,
  and there is no stride or table.

**Naming:**
- **`Axis`** stays the encode side, as in abi_v9's `gs_axis` and in gsvk
  today. CONFIG_DATA_MODEL uses "Axis" for the apply side; gsvk does not.
- **`stride`** is the basis's I-multiplier. Tensor layout strides are `pstride`.

## 7. Testing

- **Builder oracle** (**Open**: where it lives). The vectorized builders must
  match genspline's scalar builders on every recipe in §4.2 and on random
  knot vectors, orders 1–6, ghosts and padding included. The limit cases are
  where a textbook oracle has nothing to say.
- **Independent checks:**
  - B-splines against de Boor's algorithm at random points on finite knot
    vectors, interior multiplicity included;
  - partition of unity where genspline's recipes have it;
  - I-splines: endpoint values and derivatives up to `continuity − 1` equal
    the FD stencils, and forward bias interpolates `c[j] = f(kv[j])`.
- **Ghosts:** ±∞ evaluates to the limit of large `x`, through the GPU encode.
- **Dead coefficients:** on the clamped and ghost recipes, the adjoint adds
  0 to them and a finite value in them does not change the forward.
- **`Space1D` invariants:** each one rejects a hand-built space that violates
  it. The fall-through cases construct: negative table values, stride 0, DG,
  dilated.
- **Mixed spaces:** knot vector, order, `degp1` and addressing differ per dim
  within one `Space`, run through `apply` and compared with `reference.apply`.
- **Notation:**
  - `(x @ A) @ c` equals `x @ (A @ c)` to float32 rounding, in both the sorted
    and unsorted layouts;
  - `M.T @ r` matches `reference.apply(adjoint=True)`;
  - numpy works on the left.

## 8. Implementation order

1. **`Space1D` and `Space`:** the invariants and `on(dev)` interning, tested
   with hand-built spaces (DG, textbook, cardinal, dilated, stride 0, mixed).
2. **The builder oracle** (§9 decision 1), then the vectorized **`bspline`**
   and **`ispline`**, checked against it on the §4.2 recipes.
3. **`dx` and `integral`.**
4. **`SpaceMatrix`, `Spline` and the `@` notation,** on `SortPlan`, with the
   forward layout crossover measured.
5. **`compact()`,** measured against the identity layout on clamped
   tensor-product spaces.
6. **README:** a section on spaces, and rows in the kernel-surface table.

**Later: refinement and BPX transfers.** The solver's multigrid
preconditioner needs prolongation between nested spaces (knot insertion).
That gets its own design once this layer exists.

## 9. Open decisions

1. **Builder oracle.** Recommended: port genspline's scalar builders
   (`Polynomial`, `compute_bspline`, `compute_ispline`, `FD`) into
   `gsvk.reference`, pure Python, as `KnotVector.encode` is for encode. The
   alternative is the independent checks of §7 alone, plus a one-off
   cross-check against genspline, which then never runs again.
2. **Uniform-knot tolerance** (§3.1). Recommended: widths equal within a
   relative 1e-12 of their mean. The representative interval is then built
   at the mean width.
3. **Dead coefficients** (§4.3). Recommended: builders keep the identity
   layout, and `compact()` is an opt-in transform until measured.
4. **`SpaceMatrix` forward layout** (§3.4): the crossover between unsorted and
   sorted, to be measured; and lazy sorting.
5. **Name of the entry point for pre-encoded `x`** (§2). Suggested:
   `A.encoded(x_enc)`, returning a `SpaceMatrix`.
6. **Whether `Spline` also supports `f(x)`** as an alias of `x @ f`.
   Recommended: no, one spelling.

Settled: the boundary model (the knot vector, §4, 2026-10-07) and the
layout (§4.3, 2026-10-08). Two former open points follow from the layout:
odd-order centered I-spline labels are genspline's (§4.4), and a bounded
I-spline's extent is its interval count (§4.2).
