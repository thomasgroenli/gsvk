# Axis operators and transfers — design

**Status: first version built** (2026-10-09; decisions in §9):
`Tensor.view`, `gsvk/transfers.py` (`AxisMatrix`, `prolongation`,
`projection`, `Kron`), `KnotVector.refine`, and the README's "Transfers"
section.

gsvk provides primitives. Multilevel solvers (BPX-preconditioned
Gauss–Newton CG, say) are clients in their own package (the architecture
split of 2026-10-06). This document defines the primitives such a client
needs:
- **1D operators along one axis** of a coefficient tensor: `AxisMatrix`.
- **Transfers** between two spaces: exact prolongation where the coarse space
  lies in the fine one, and L2 projection for any pair.
- **Separable application on the GPU**: `Kron`, the tensor product of axis
  matrices, with its transpose.
- **Knot refinement**, `KnotVector.refine`, and **tensor views**,
  `Tensor.view`.

What a client also needs is already a gsvk primitive: a `Scatter` with a
squaring tap for level diagonals (a least-squares client's diagonal is
one), `Map` for divisions, sums and max reductions, and `dev.capture()` to
record a whole preconditioner apply.

## 1. What a client builds

A BPX preconditioner, as a client applies it every CG iteration:

    z = r / (d_L + f_L) + Σ_{l<L} P_l [ (P_lᵀ r) / (d_l + f_l) ],   f_l = 0.01 max d_l

Each coarse level `l` is transferred straight to the finest; `d_l` is the
diagonal of the same rows rebuilt on level `l`'s space, at coefficients 0.

| Part | gsvk primitive |
|---|---|
| Level spaces | the builders on `kv.refine()` chains (§5) |
| `P_l`, exact or approximate | `gsvk.prolongation`, `gsvk.projection`, `@`, `prune` (§3) |
| `P_lᵀ r`, `P_l y` on `(*shape, n_ch)` tensors | `Kron.T.apply`, `Kron.apply` (§4) |
| `d_l` | a squaring-tap `Scatter` (a least-squares client's diagonal) on terms built on level `l`'s space |
| `max d_l`, the division, the sum | `gsvk.Map` (max reduction, elementwise) |
| One apply per CG iteration | `dev.capture()` |

```python
# a client, not gsvk
P = [gsvk.prolongation(level[l], fine) for l in coarse_levels]   # Kron, one AxisMatrix per dim
for l, Pl in enumerate(P):
    Pl.T.apply(r, rl[l], accumulate=False)                         # restrict: gather
    divide([rl[l]], [rl[l], d[l]], k=S, at=floor_slot[l])          # Map
    Pl.apply(rl[l], z)                                             # prolong, accumulating into z
```

What stays in the client: the hierarchy (how many levels, which spaces), the
formula and its floors, level weights, how the diagonals are built and when
they are refreshed, and CG / Levenberg–Marquardt.

## 2. `AxisMatrix`

A sparse `(n_out, n_in)` matrix acting along one axis, on the host,
immutable, float64. It is stored in row form: per output index a fixed
number of `(column, weight)` pairs, zero-padded, which is the layout apply
takes as a table and constant pieces (§4).

| Operation | Result |
|---|---|
| `M.T` | the transpose, in its own row form (restriction gathers, §4) |
| `M @ N` | composition |
| `M.prune(rtol)` | entries below `rtol × (the row's largest)` dropped (**Open**: criterion) |
| `M.dense()`, `AxisMatrix.from_dense(D)` | conversion |
| `M.shape`, `M.width` | `(n_out, n_in)`, entries per row |

One object covers every per-axis linear map: transfers and their transposes,
projections, compositions, and whatever a client writes itself (smoothing,
a change of basis).

## 3. Transfers

### 3.1 `gsvk.prolongation(coarse, fine)`: exact

`P` with `f_fine(P c) = f_coarse(c)` for every `c`. It exists exactly when the
coarse space lies in the fine one, and it is built from the pieces alone,
for any layout:
1. For each fine interval `J` inside coarse interval `I`, the coarse slots'
   pieces are rewritten in `J`'s coordinate (`f_I = a + b f_J`) and expressed
   in the fine slots' pieces by least squares: a block `G_J`.
2. `G_J` is scattered through both addressings, `P[addr_fine(J, s),
   addr_coarse(I, t)] = G_J[s, t]`, so tables, strides and extents need
   nothing special.

Two checks decide whether the result is exact, and it raises `InvalidError`
otherwise:
- **Local:** on every fine interval, the coarse pieces lie in the span of the
  fine ones (the least-squares residual).
- **Global:** every interval that shares a fine coefficient asks for the same
  value.

The fine knot vector must refine the coarse one: every coarse knot is a fine
knot, with at least its multiplicity, ghosts included. Constant pieces on
unbounded intervals map to constants.

Measured 2026-10-08, dyadic refinement:

| Pair | Local residual | Disagreement | `f_fine(Pc) − f_coarse(c)` |
|---|---|---|---|
| B-spline order 4: periodic, clamped, non-uniform | 3e-15 | 3e-14 | 4e-15 |
| B-spline order 3, one knot inserted | 2e-15 | 2e-15 | 2e-15 |
| DG, any basis of P2 | 7e-16 | 0 | 1e-15 |
| DG P2 → P1 | 0.4 | 0 | 0.8 (raises) |
| Random pieces | 8e-14 | 97 | 98 (raises) |
| I-spline order 4 | 1.6 | 7.6 | 8.7 (raises) |

On uniform periodic cubics it equals the Oslo-algorithm matrices to
2.2e-16, and the uniform cubic column is the subdivision mask
`[1 4 6 4 1]/8`. Unlike a construction for uniform periodic knots, it
covers clamped, ghost and non-uniform knots.

### 3.2 `gsvk.projection(src, dst)`: L2

`P = G_dst⁻¹ G_dst,src` for any pair of spaces, with the Gram matrices
integrated exactly by Gauss quadrature on the common refinement of both
knot vectors. It equals `prolongation` when the spaces are nested, to
rounding.
- **Rows are dense** in principle but decay fast. Measured for B-spline →
  I-spline, both order 4 on the same knots: entries of 0.7, 0.2, 8e-3, 1e-3,
  1e-4 and 1e-5 at distances 0, 1, 2, 4, 6 and 8 from the diagonal.
  `prune` makes it local.
- **Dead coefficients** (identically zero functions, from padding) make
  `G_dst` singular. They are left out of the solve and stay 0.
- **Unbounded intervals:** a function with a constant piece on a ghost
  interval has infinite L2 norm, so a mismatch there is infinitely costly:
  on each ghost interval the projection matches the source's constant
  exactly (an equality constraint), and minimizes the L2 error on the finite
  knots over what is left (§9 decision 3).

### 3.3 Non-nested fine spaces

A non-nested fine space, an I-spline say, needs no special support: the
client builds its coarse levels as B-splines, nested among themselves, and
composes one projection into the fine space at the top:

```python
P_l = gsvk.projection(B_fine, I_fine).prune(0.02) @ gsvk.prolongation(B_l, B_fine)
```

Measured 2026-10-08/09: a 2D periodic least-squares fit (data rows plus
`λ ∫ (f_xx² + f_yy²)`), 64² fine coefficients, levels 32², 16² and 8², the
BPX formula and floor of §1, PCG iterations to 1e-8:

| Fine I-spline space | λ 1e-2, 2500 pts | λ 1, 2500 | λ 1e-2, 300 | λ 1, 300 |
|---|---|---|---|---|
| Jacobi only | 534 | 1527 | 1158 | 1687 |
| I-spline coarse levels, local least squares averaged | 107 | 215 | 127 | 252 |
| I-spline coarse levels, L2 projection | 41 | 88 | 51 | 105 |
| I-spline coarse levels, nodal interpolation | 35 | 78 | 45 | 92 |
| **B-spline coarse levels + B→I projection on top** | **33** | **35** | **31** | **41** |
| *Reference: B-spline fine space, exact BPX* | *35* | *35* | *33* | *42* |

- The composed transfers match the nested reference in every regime.
- Keeping only ±1 around the diagonal of the top projection (3 entries per
  row) gives the same iteration counts as the full matrix (34 and 41 in the
  two stiffest regimes).
- How well a transfer reproduces the coarse functions does not predict any
  of this: the composed transfer reproduces them only to about 1%.
- At a light penalty (λ = 1e-6) BPX lost to Jacobi even with exact nested
  transfers (230 against 130 iterations): it pays where a stiff operator
  leaves smooth modes that data barely constrain.
- **Caveat:** a 2D model problem on uniform periodic knots with one I-spline
  variant (order 4, centered), not a production row system. It says which
  constructions work, not the iteration counts in production.

## 4. `gsvk.Kron`: separable application

`gsvk.Kron([M_0, …, M_{D−1}])` is `⊗_d M_d`, with `None` for an identity
axis. It maps a coefficient tensor `(*shape_in, n_ch)` to `(*shape_out,
n_ch)`:
- `K.apply(src, dst, accumulate=True)`, `K @ src` (a new tensor), and `K.T`,
  whose axis matrices are the transposes in their own row form.
- `gsvk.prolongation(A_coarse, A_fine)` and `gsvk.projection` on two `Space`s
  return a `Kron` of the per-dim matrices.

**Implementation: one gather per non-identity axis** (the identity
program). The axis
matrix is the basis of its axis: constant pieces (`degp1 = 1`) holding the
row's weights, an absolute-column table, stride 0.
- **The axes before the active one** are merged into one sample dimension
  with an identity basis (order 1): a view of the tensor as `(outer, n_d,
  …)`, so a sample reads one coordinate for all of them.
- **The axes after it** stay sample dimensions with identity bases. Folding
  them into the channels (they are contiguous with them) was measured equal
  or slower (§4.1).
- **The samples** are the points of the pass's output grid, interval = index
  and fraction 0, encoded once per `(device, shape)` and cached. The passes
  chain through two scratch tensors, viewed to each pass's shape (§6).

**Restriction gathers.** `K.T` is a forward apply with the transposed rows,
never the adjoint of the prolongation: scattering was 2.5–5× slower.

**Built (2026-10-09).** Per device, channel count and input shape, a `Kron`
keeps a plan: the axis uploads and position grids (cached per device and
shared between `Kron`s), and an exactly sized buffer per intermediate pass.
An axis whose matrix is `None` or the identity takes no pass. At the
production shape the built `Kron` takes 0.81 / 0.59 / 0.49 ms to prolong and
0.60 / 0.46 / 0.62 ms to restrict at ratios 2 / 4 / 8, the measured order
choosing descending, descending and ascending for restriction: the best
numbers of the table below.

**Pass order matters** (§4.1): prolongation runs fastest from axis 0 up;
for restriction the better order depends on the shapes (**Open**).

Measured 2026-10-09 on an RTX 3090 at a production shape: finest
`(48, 48, 48, 80)`, 3 channels, each coarse level straight to the finest,
against a CSR axis-matrix kernel that computes each output point's position
from its index. Every result matches a host tensordot to about 1e-7. Clocks
are warmed (0.3 s of calls first, then the median of 5 batches of at least
50 ms); the first, cold-clock measurements of 2026-10-08 overstated the gap
to the CSR kernel.

| ms per coarse level | ratio 2 | ratio 4 | ratio 8 |
|---|---|---|---|
| **Prolong**, one apply per axis, from axis 0 up | 0.82 | 0.59 | 0.48 |
| CSR axis kernel, captured / one dispatch at a time | 0.66 / 1.19 | 0.44 / 1.14 | 0.37 / 0.75 |
| One tensor-product apply | 3.70 | 8.37 | 8.08 |
| **Restrict**, one apply per axis, gathering, the better order | 0.60 | 0.46 | 0.62 |
| CSR axis kernel, captured / one dispatch at a time | 0.59 / 1.32 | 0.51 / 1.26 | 0.53 / 1.33 |
| Restrict, per-axis adjoint (scatter) | 1.76 | 1.92 | 2.18 |
| Restrict, tensor-product adjoint | 27 | 146 | 286 |

- **Prolongation runs at 1.25–1.35× the CSR kernel's captured time:** apply
  reads each output point's encoded position, where the CSR kernel computes
  it from the index. Restriction matches it. Dispatch by dispatch, gsvk is
  faster in both directions.
- **A whole BPX apply** (three coarse levels) would take about 3.6 ms,
  against 3.1 ms captured and 7.0 ms dispatch by dispatch with the CSR
  kernel: at most about 2% of a CG iteration of a least-squares solve at
  this shape.
- **Memory:** the encoded positions of the finest grid take 141 MB at
  `(48, 48, 48, 80)` (two coordinates per point: the merged outer axes and
  the last), shared by every level's last prolongation pass; the other
  passes' grids are smaller.
- **Later, if measured to matter:** an apply mode that derives the positions
  from the sample index (a dense grid) would remove the position reads and
  the cached grids. A dedicated axis kernel is the other route.
- An adjoint apply with long tables (period 48–80 on 4 dims) overflowed an
  int32 in the order statistics; fixed in ca2e470.

### 4.1 Folding axes into channels, and pass order

The axes after the active one are contiguous with the channels, so a pass
can treat them as channels: a view `(outer, n_d, inner·n_ch)`, which is
`axis_csr`'s own layout. Measured for every split, from folding all of them
to folding none (2026-10-09, warm clocks, ms per level):

| | ratio 2 | ratio 4 | ratio 8 |
|---|---|---|---|
| Prolong, all folded / none folded / the best split per pass | 0.99 / 0.82 / 0.79 | 0.60 / 0.59 / 0.56 | 0.47 / 0.48 / 0.47 |
| Restrict (from axis 0 up), all folded / none folded / best split | 1.68 / 0.90 / 0.90 | 1.14 / 0.68 / 0.68 | 1.55 / 0.62 / 0.62 |

- **Prolongation gains at most 5%.** Its costly pass is the last one, onto
  the finest grid, and nothing follows the last axis: it has `n_ch` channels
  in any split. Folding speeds up only the cheap early passes.
- **Restriction loses up to 2.5×.** Folding everything after axis 0 gives
  552,960 channels on a pass with 48 output rows, a shape apply's channel
  tiling was not built for.

Pass order, no folding:

| | ratio 2 | ratio 4 | ratio 8 |
|---|---|---|---|
| Prolong, from axis 0 up / from the last axis down | 0.82 / 1.33 | 0.59 / 1.19 | 0.48 / 1.09 |
| Restrict, from axis 0 up / from the last axis down | 0.89 / 0.60 | 0.68 / 0.46 | 0.62 / 0.79 |

## 5. `KnotVector.refine`

`kv.refine(times=1)` inserts the midpoint of every finite interval of
non-zero width, `times` times:
- padding (zero-width intervals) and ghost knots are kept as they are;
- a periodic knot vector keeps its period;
- each refinement doubles the finite intervals of non-zero width, so
  `refine(k)` is the level `2^k` finer, nested by construction.

A client builds a hierarchy from its coarsest knots up. Going down from a
fine knot vector is **Open** (§9).

## 6. `Tensor.view`

`t.view(shape)` is a tensor over the same allocation with another shape,
the same element count and dtype (built 2026-10-09):
- a view and its tensor are **one allocation**: a write through either is a
  write to both (they share the version counter the caches key on),
  freeing either frees it for both, and it lives while either does;
- a view has its own uid (the recording caches key on it with the shape);
- a view is read-only if its tensor is.

`Kron` needs it to chain its passes (apply writes `(n, n_ch)`; the next pass
reads `(*shape, n_ch)`), and a client to treat a CG vector as a coefficient
tensor.

## 7. Testing

- **`AxisMatrix`:** transpose, composition and pruning against dense numpy.
- **`prolongation`:** reproduction to rounding on B-splines (periodic,
  clamped, ghosts, non-uniform, interior multiplicity, every order to 6)
  and DG; `InvalidError` for I-splines, random pieces, a lower degree and
  non-refining knots; the Oslo-algorithm matrices of uniform periodic
  cubics, from their formula.
- **`projection`:** against a dense Gram solve; equal to `prolongation` on
  nested pairs; dead coefficients stay 0.
- **`Kron`:** forward and transpose against a host tensordot on mixed shapes,
  identity axes and channels; accumulate; inside a capture and replayed;
  results with dirty scratch (`Device.empty` filled with garbage).
- **`refine`:** midpoints, padding and ghosts kept, nesting
  (`prolongation(space(kv), space(kv.refine()))` exists).
- **`view`:** shared writes, versions, lifetime, read-only.

## 8. Build order

1. **`Tensor.view`.**
2. **`AxisMatrix`, `prolongation`, `projection`** on the host, the 1D and the
   `Space` forms.
3. **`Kron`:** the per-axis passes, cached grids, transposes.
4. **`KnotVector.refine`.**
5. **README:** a section on transfers; the measurements stay here.

## 9. Decisions

Ruled 2026-10-09: the recommendations, as written.
1. **Names:** `AxisMatrix`, `Kron`, `prolongation`, `projection`.
2. **Pruning:** by magnitude, `rtol` relative to each row's largest entry.
3. **Projection on unbounded intervals:** the Gram matrices integrate over
   the finite knots, and on each ghost interval the projection matches the
   source's constant exactly (a constraint): a mismatch there has infinite
   L2 error. *Changed while building (2026-10-09) from the ruling, which
   continued the finite neighbour's value instead: that rule broke
   `projection == prolongation` on nested pairs with saturation
   coefficients (the exact transfer maps a coarse saturation coefficient
   onto the fine one; the neighbour rule overrode it). With the constraint
   the two agree to 1.6e-14 on periodic, clamped and ghost B-spline pairs.*
4. **Coarsening:** none; `refine` only.
5. **`Kron`'s implementation:** per-axis apply.
6. **Pass order:** ascending, unless `K.tune(src)` has measured both
   orders for the device, input shape and channel count (interleaved, the
   fastest of three calls each). *Changed 2026-10-15: the first apply
   measured it, silently waiting on the device; the measurement is
   explicit now, and a client's BPX calls it at setup.*
