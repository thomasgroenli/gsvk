# Spaces — design

**Status: design only (2026-09-29). Nothing here is implemented.** Undecided
points are marked **Open** and collected in §9; §8 gives the build order.

**Boundaries (decided 2026-10-07): the knot vector describes them, as in
genspline.** Periodicity, clamping (padding) and saturation (±∞ ghosts) are
`KnotVector` semantics. `gsvk.KnotVector` (ported from genspline, `encode`
returning `(interval, frac)`) is the oracle; gsvk's encode shader matches it
to float32 rounding.
Reflection needs a dense lookup table. §4.3's explicit encode modes are
withdrawn. The parts that assumed them (§3.1's `boundary` field and its
invariant 3, §4.4's modes, §8 step 1, §9 decision 1) are to be rewritten
when this layer is built.

This layer sits on top of gsvk's kernel surface (`Axis`, `Basis1D`, `apply`,
`encode`, `SortPlan`). It brings genspline's basis construction (knot
vectors, B-splines, I-splines, tensor-product bases) into gsvk under one
contract. It also leaves room for spaces that are neither B- nor I-splines,
with arbitrary strides, lookup tables and coefficient periods.

## 1. Why

Today a caller builds a space by hand. They supply:
- polynomial pieces `(coef_period, order, degp1)` in the LOOKBACK convention;
- a matching `Axis` for encode;
- a primal extent per dim.

They then have to keep three integers consistent: the axis's interval count,
the coefficient and table periods, and the primal extent. The kernel wraps
each modulo its own period and never cross-checks them (ABI v9). Nothing ties
`axes[d]` to `tpb[d]`, and nothing in gsvk builds a B-spline.

genspline has the math: `KnotVector`, `compute_bspline`, `compute_ispline`,
`Basis.dx`, `Basis.integral`, and `Matrix`/`BoundMatrix` in
`compute/matrix.py`. It is built on the pre-v9 model:
- every basis is periodic, with `coef_period = n_intervals` and identity addressing;
- boundaries come from ±∞ ghost knots and zero-width intervals.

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
A = gsvk.Space([gsvk.bspline(tx, 3, boundary='periodic'),
                gsvk.bspline(ty, 3, boundary='clamp')])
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

Rules:
- **Accepted `x`.** `x` is always world coordinates.
  - In `x @ A`, `x` must be a float32 `gsvk.Tensor`. The space is not tied to
    a device, so `x` chooses it.
  - In `x @ f`, `x` may also be a numpy array; it is uploaded to the device of
    `f`'s coefficients.
  - Encoded `x` is not accepted by `@`. An encoded `x` belongs to one set of
    axes, and `@` would wrap it silently if the axes differ. Pre-encoded input
    gets its own explicitly named entry point (**Open**: the name).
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
  accumulate-by-default convention.
- **Hoist `M` out of loops.** `(x @ A) @ c` written inline in a loop re-sorts
  on every iteration. Hoist `M`, or use `x @ f`.
- **Derivatives share the bound positions.**
  - `M.dx(d, k)` reuses `M`'s plan.
  - `f.dx(d, k)` is `A.dx(d, k) @ c`, with the same coefficient tensor.
  - The x-gradient columns are `[x @ f.dx(d) for d in range(ndim)]`, which
    replaces genspline's `BoundMatrix.grad_x_columns`.

## 3. Layers

### 3.1 `Space1D` — the contract

A `Space1D` lives on the host: numpy arrays, immutable, not tied to a device.
Its fields are the whole contract, and a custom space is a direct constructor
call.

| Field | Type | Meaning |
|---|---|---|
| `breaks` | float64 `(n+1,)` | strictly increasing, finite breakpoints; `n` intervals |
| `boundary` | `'periodic'` \| `'clamp'` \| `'skip'` \| `'extend'` | what encode does outside `[breaks[0], breaks[-1]]` (§4) |
| `pieces` | float64 `(coef_period, order, degp1)` | `[I mod coef_period, idx, k]` is the k-th coefficient (low→high) of slot `idx` on interval `I`, in local `f ∈ [0, 1]` |
| `table` | int `(period, order)` | addressing rows |
| `stride` | int | primal index `= I·stride + table[I mod period, idx]`, wrapped mod `extent` |
| `extent` | int | number of coefficients along this dim (the primal extent) |

The addressing is the same as `Basis1D` and BASIS_LAYOUTS §2. The space layer
adds `breaks`, `boundary`, `extent` and the invariants below; it does not add
new addressing.

**Invariants.** They are checked at construction. Violations raise
`InvalidError` or `ShapeError`, never `assert`, which `python -O` strips.
1. **Shapes.** `pieces.shape[1] == table.shape[1] == order ≥ 1`; `degp1`,
   `coef_period`, `period` and `extent` are all ≥ 1; table values fit int32.
2. **Periodic.** Three divisibility conditions must hold:
   - `n % coef_period == 0`;
   - `n % period == 0`;
   - `(n·stride) % extent == 0`.

   Otherwise interval `I` and interval `I + n`, which are the same place on a
   periodic axis, would read different pieces or address different
   coefficients.
3. **Bounded** (`clamp`, `skip`, `extend`). Every reachable `(I, idx)` with a
   non-zero piece must address `[0, extent)` before the wrap, so the modulo
   never silently aliases a coefficient. Reachable `I` is `[0, n)`, plus `−1`
   and `n` under `extend`. The check is one vectorized pass over `n·order`
   entries.

**Not invariants.** Following BASIS_LAYOUTS §6, the kernel accepts anything
here and the space layer does not police it:
- table values may be negative;
- stride may be 0 or negative;
- `coef_period` need not equal `period`.

**Minimal periods come from the builders.** Each builder emits the smallest
`coef_period` and `period` its structure allows (uniform knots give 1). It
does not get there by comparing floats afterwards. Cox–de Boor in float64 on
knots spaced 0.1 apart gives pieces that differ in the last bits from one
interval to the next: an exact comparison would miss them, and a tolerant one
would be a silent approximation. Builders decide uniformity from `breaks`,
using a documented relative tolerance (**Open**: its value).

### 3.2 `Space`

A `Space` is a tuple of `Space1D`, with `1 ≤ ndim ≤ MAX_NDIM`:
- **Per-dim parameters.** Order, `degp1`, boundary and addressing are all per
  dim. Tests must mix them; an order-4 I-spline has `degp1 = 6`, next to a
  cubic B-spline's 4.
- **Shape.** `shape = tuple(s.extent for s in dims)`.
- **Coefficient tensors** are `(*shape, n_ch)`.

Transforms return new spaces:
- **`dx(d, k=1)`** differentiates dim `d`'s pieces `k` times and scales them
  by `width**-k`, the world-coordinate chain rule from genspline's
  `Basis._derivative`.
  - Unchanged: `breaks`, `boundary`, `table`, `stride` and `extent`.
  - `degp1` shrinks by `k` (to no less than 1).
  - Uniform widths keep `coef_period = 1`.
  - Because the addressing stays identical, a derivative bundle can share one
    `SortPlan` now and one fused apply later (v10_plan §3, and the derivative
    descriptors in KEYED_TABLES).
- **`integral(d)`** is genspline's `Basis.integral`. It returns the order `p+1`
  antiderivative basis plus the coefficient transform, a weighted forward
  cumsum. It changes the order and therefore the addressing, so it returns
  `(space, transform)`.

### 3.3 Device residency

`space.on(dev)` returns `(axes, tpb)`, the existing `gsvk.Axis` and
`gsvk.Basis1D` lists. Results are interned per device, keyed weakly on each
`Space1D` object. That gives three things:
- **Stable tensors.** Repeated use passes the same tensors to `apply`, so the
  recording caches, which key on tensor uid, stay warm.
- **Shared uploads.** Dims with byte-identical pieces or tables share one
  tensor. A uniform cubic on 4 dims uploads a single `(1, 4, 4)` coefficient
  tensor (CONFIG_DATA_MODEL §6).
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

## 4. Boundaries

### 4.1 Today

`gsvk.encode` matches `gsvk.KnotVector.encode`, the oracle: a knot vector is
always periodic.
- **Both end knots finite:** the period is `kv_hi − kv_lo`.
- **±∞ ghost knots** make the period infinite, with the seam inside the
  unbounded interval.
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

(beaa9b8 had made a one-sided ghost axis skip x beyond its finite end. That
broke the shared-saturation recipes and was reverted.)

genspline expresses boundaries by composing the knot vector on a basis that is
otherwise periodic (genspline CLAUDE.md, `KnotVector` docstring):
- `right_pad(p)` adds zero-width intervals;
- `right_pad_inf(k)` and `left_pad_inf(k)` add ±∞ ghosts.

KEYED_TABLES pin 11 (§6.2), the newest genspline position, rules this out:

> boundaries are table content (map rows + upstream saturation), never kernel
> semantics and never degenerate intervals.

Its clamped cubic has `n+3` coefficients, piece rows for 3 left intervals,
1 cardinal and 3 right, an identity table, stride 1, and upstream saturation
of world x: "no zero-width intervals, no ±∞ ghosts, no empty-piece semantics".

### 4.2 What genspline's ghost recipes compute

This was checked numerically (2026-09-29):
- **Setup.** genspline's builders on breaks `[0, 0.7, 1.5, 2, 3.1, 4, 5.2, 6]`,
  with random coefficients, evaluated through `KnotVector.encode` and the pieces.
- **Right column.** `f(b + 3)` compared with `f(b⁻)`, just inside the right end.
- **Left column.** `f(a − 3)` compared with `f(a)`.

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

The one-sided wrap (the left column of rows 1 and 5) is the shared saturation
coefficient, and gsvk's encode reproduces it.

### 4.3 Proposal: an explicit mode per axis (**withdrawn** 2026-10-07)

Kept for the record. The knot vector already expresses every boundary below.
The proposal rested on reading the one-sided wrap as a bug, and that reading
was wrong.

Encode reads the boundary as an explicit per-axis mode instead of inferring it
from infinite knots. Breakpoints are always finite.

| Mode | `x` in `[a, b]` | `x < a` | `x > b` | NaN | Covers |
|---|---|---|---|---|---|
| `periodic` | located | wrapped | wrapped | skip | today's finite-knot behaviour |
| `clamp` | located; `b` → `(n−1, 1)` | `(0, 0)` | `(n−1, 1)` | skip | KEYED_TABLES clamped; the clamp rows of §4.2 |
| `skip` | located; `b` → `(n−1, 1)` | skip | skip | skip | bounded, nothing outside |
| `extend` | located; `b` → `(n−1, 1)` | `(−1, 0)` | `(n, 0)` | skip | genspline's saturation coefficients |

±∞ is handled per mode:
- `periodic`: skip, as today;
- `clamp`: goes to the ends;
- `skip`: skip;
- `extend`: goes to the ghost cells.

**How `extend` works.** It is a ghost interval without an infinite knot. The
out-of-range cells are interval indices `−1` and `n`, which apply already
accepts, since it wraps each period independently (ABI v9).
- **Rows.** A builder in `extend` mode emits full-period rows in the order
  interior, then `I = n`, then `I = −1`. That makes
  `coef_period = period = n + 2`, since `−1 mod (n + 2) = n + 1`.
- **Ghost rows** are constant pieces that address the saturation coefficient:
  - two coefficients, one per side;
  - or one shared coefficient, by pointing both ghost rows at it.
- **Sorting.** Histogram buckets wrap mod `n`, so ghost samples sort together
  with the edge cells. That affects locality only, not correctness.

**Kernel cost.** Small, and confined to encode:
- **Meta.** Word 3 of the encode meta is padding in the encode shader
  (`_pad1`). 2 bits per dim × `MAX_NDIM = 16` dims is 32 bits, so the modes
  fit there and the meta block does not grow.
- **Host.** `Axis` gains a `boundary` field. `reference.encode` handles the
  modes, and the encode prep and recording keys include them.
- **Unchanged:** apply, histogram and permute.

Sub-decisions:
- **±∞ knots in raw `gsvk.encode`.** No builder needs them under this
  proposal, since `extend` replaces them. Recommendation: `Axis` rejects
  non-finite knots, and beaa9b8's ghost logic becomes `extend`.
- **Whether saturation coefficients are wanted at all.** They are the only
  genspline recipe that `clamp` cannot express (§4.2), and `extend` exists
  only for them.
- **Reflection** (KEYED_TABLES §6.2) needs no new mode. It is expected to be
  `periodic` over a mirrored axis, with stride 0 and pre-folded table rows.
  It still has to be worked out.

### 4.4 What the builders emit

- **Periodic B-spline.** Identity table, stride 1, extent `n`. Look-back labels
  (below) give coefficient index `c + p` to textbook `N_c`.
- **Clamped or open B-spline** (knot vector `t` of length `m+1`, degree `p`):
  - The axis is the distinct breaks on the domain `[t_p, t_{m−p}]`, with mode
    `clamp` or `skip`, and extent `m − p`.
  - Knot multiplicity only shapes the pieces. Zero-width intervals never reach
    the axis.
- **Interior knots of multiplicity > 1** move the window. On break interval
  `I` the active functions are textbook `N_{μ(I)−p} … N_{μ(I)}`, where `μ(I)`
  is the knot-span index of `breaks[I]` in `t`.
  - **Bounded:** table row `I` is `μ(I) − p − I + idx`, with stride 1 and
    period `n`. With simple knots `μ(I) = p + I`, so the table is the shared
    identity.
  - **Periodic:** the extent is the total multiplicity per period, which is not
    `n`, so stride 1 would break invariant 2 (`n·1 mod extent ≠ 0`). Use
    stride 0 with absolute rows `(μ(I) − p + idx) mod extent`.
- **I-spline.**
  - **Pieces** come from the FD-matching construction on the breaks.
  - **Boundaries.** One-sided boundary stencils use `util.FD`'s ±∞-drop
    inside the builder, so ±∞ never reaches the axis. The saturation recipes
    in §4.2 use `clamp` mode.
  - **Centered bias** is expressed through the table instead of genspline's
    kv t-shift (BASIS_LAYOUTS §3.1):
    - identity for the forward stencil;
    - `[−(o−2)/2 … (o−2)/2]` for a centered stencil with `c[j] = f(breaks[j])`;
    - `[−(o−2) … 0]` for textbook labels.
  - **Odd orders.** A centered odd-order stencil has half-integer offsets that
    no integer table can express (**Open**: keep a label shift, or disallow it).
  - **Bounded extent and labels.** These still have to be derived (**Open**).
    The oracle is genspline's bilateral-ghost recipe, which §4.2 shows is
    clamp-equivalent.

## 5. Builders and extensibility

Space constructors are free functions returning `Space1D`. This follows the
genspline convention: no basis subclassing and no registry. A new space is a
new function, or a direct `Space1D(...)` call.

| Space | `pieces` | `table` | `stride` | `extent` |
|---|---|---|---|---|
| B-spline degree p, periodic, uniform | `(1, p+1, p+1)` | identity | 1 | n |
| B-spline, periodic, non-uniform | `(n, p+1, p+1)` | identity | 1 | n |
| B-spline, clamped | `(n, p+1, p+1)`: the end intervals differ | identity | 1 | n + p |
| B-spline, interior multiplicity | `(n, p+1, p+1)` | `(n, p+1)` offsets (§4.4) | 1; 0 if periodic | `len(t) − p − 1` |
| Textbook labels, periodic | as look-back | `[[−p … 0]]` | 1 | n |
| DG / spectral, order o | `(1 or n, o, degp1)` | identity | o | n·o |
| Dilated stencil | per construction | `[[0, 2, 4, 6]]` | 1 | n |
| Shared patch | `(1, o, degp1)` | custom | 0 | any |

The rows come from BASIS_LAYOUTS §2.3 and §3, plus CONFIG_DATA_MODEL §4.4 for
stride 0 with period 1.
- **Clamped needs full-period pieces in v9.** A clamped uniform space still
  needs `coef_period = n`, because its end intervals differ from the interior.
- **Keyed maps are the compact form.** KEYED_TABLES would store the same space
  as 7 rows plus an `(n,)` map.
- **Switching later costs no API change.** Its theorem says a mapped table
  equals the same data stored at full period. So keyed maps can later become
  an upload detail of `Space1D`.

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
- `compute_bspline`: Cox–de Boor with the ±∞ limit branches `_add_factor` and
  `_mul_factor`.
- `compute_ispline` with `util.FD`, plus `Basis._derivative`,
  `Basis.integral` and `antideriv_coefs`. These are the math to carry over,
  rewritten vectorized.
- The shape of `Matrix`/`BoundMatrix` from `compute/matrix.py`: bind the
  positions, `.T`, and the derivative bundle for x-gradients. It becomes
  `SpaceMatrix`.

**Fix on the way:**
- **Slot-0 docstring.** `genspline/basis.py:38-40` says slot 0 on interval `I`
  is the function whose support "just started here". But the scatter at
  `bspline.py:134` (`polynomials[(i + j) % n][k - j]`) puts a function's
  *last* piece in slot 0, and genspline's CLAUDE.md agrees with the code. gsvk
  follows the code: slot 0 is the function whose support ends on this interval.
- **Validation** by `assert` becomes exceptions.

**Leave behind:**
- **`genspline/c/basis.py`.** It predates v9: the knot vector sits on the basis,
  and there is no stride or table.
- (Withdrawn 2026-10-07.) This list had knot composition (`left_pad`,
  `right_pad`, `*_pad_inf`), the one-sided-ghost wrap and
  `KnotVector.__getitem__`. All three are in `gsvk.KnotVector` now: the knot
  vector is the boundary model.

**Naming:**
- **`Axis`** stays the encode side, as in abi_v9's `gs_axis` and in gsvk
  today. CONFIG_DATA_MODEL uses "Axis" for the apply side; gsvk does not.
- **`stride`** is the basis's I-multiplier. Tensor layout strides are `pstride`.

## 7. Testing

- **B-spline oracle:** textbook point evaluation (de Boor's algorithm) in
  `gsvk.reference`, independent of how the pieces are built. Every builder
  output is checked against it at random points, including interior
  multiplicity and every boundary mode.
- **I-spline:**
  - its defining properties: endpoint values and derivatives up to
    `continuity − 1` equal the FD stencils;
  - forward bias interpolates, `c[j] = f(breaks[j])`;
  - a one-off cross-check against genspline's builder, which is not a test
    dependency.
- **`Space1D` invariants:** each one rejects a hand-built space that violates
  it. The fall-through cases construct: negative table values, stride 0, DG,
  dilated.
- **Mixed spaces:** order, `degp1`, boundary and addressing differ per dim
  within one `Space`, run through `apply` and compared with `reference.apply`.
- **Notation:**
  - `(x @ A) @ c` equals `x @ (A @ c)` to float32 rounding, in both the sorted
    and unsorted layouts;
  - `M.T @ r` matches `reference.apply(adjoint=True)`;
  - numpy works on the left.
- **Encode modes:** the expected value is stated for each mode at the ends,
  outside, at ±∞ and at NaN, in the shader and in the reference, as beaa9b8's
  tests already do.

## 8. Implementation order

1. **Encode boundary modes** (§4.3): `Axis.boundary`, the shader, the
   reference, tests. This settles what the builders emit.
2. **`Space1D` and `Space`:** invariants and `on(dev)` interning, tested with
   hand-built spaces (DG, textbook, cardinal, dilated, mixed).
3. **Builders:** `bspline`, `ispline`, `dx`, `integral`, checked against the
   oracles in §7.
4. **`SpaceMatrix`, `Spline` and the `@` notation,** on `SortPlan`.
5. **README:** a section on spaces, and rows in the kernel-surface table.

## 9. Open decisions

1. **Boundary model** (§4.3): explicit modes; whether `extend` (saturation
   coefficients) stays; whether `Axis` rejects ±∞ knots.
2. **Uniform-knot tolerance** for the builders (§3.1).
3. **`SpaceMatrix` forward layout** (§3.4): the crossover between unsorted and
   sorted, to be measured; and lazy sorting.
4. **Odd-order centered I-spline labels** (§4.4).
5. **Bounded I-spline extent and labels** (§4.4).
6. **Name of the entry point for pre-encoded `x`** (§2).
7. **Whether `Spline` also supports `f(x)`** as an alias of `x @ f`.
