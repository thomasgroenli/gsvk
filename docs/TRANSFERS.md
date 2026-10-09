# Axis operators and transfers — design

**Status: design only (2026-10-09).** Nothing here is implemented. Undecided
points are marked **Open** and collected in §9, each with a recommendation;
§8 gives the build order.

gsvk provides primitives. Multilevel solvers (vkjet's BPX-preconditioned
Gauss–Newton CG) are clients in their own package (the architecture split of
2026-10-06). This document defines the primitives such a client needs:
- **1D operators along one axis** of a coefficient tensor: `AxisMatrix`.
- **Transfers** between two spaces: exact prolongation where the coarse space
  lies in the fine one, and L2 projection for any pair.
- **Separable application on the GPU**: `Kron`, the tensor product of axis
  matrices, with its transpose.
- **Knot refinement**, `KnotVector.refine`, and **tensor views**,
  `Tensor.view`.

What a client also needs is already a gsvk primitive: `Fit.diagonal` for
level diagonals, `Map` for divisions, sums and max reductions, and
`dev.capture()` to record a whole preconditioner apply.

## 1. What a client builds

A BPX preconditioner, as vkjet applies it every CG iteration
(`vkjet/bpx.py`):

    z = r / (d_L + f_L) + Σ_{l<L} P_l [ (P_lᵀ r) / (d_l + f_l) ],   f_l = 0.01 max d_l

Each coarse level `l` is transferred straight to the finest; `d_l` is the
diagonal of the same rows rebuilt on level `l`'s space, at coefficients 0.

| Part | gsvk primitive |
|---|---|
| Level spaces | the builders on `kv.refine()` chains (§5) |
| `P_l`, exact or approximate | `gsvk.prolongation`, `gsvk.projection`, `@`, `prune` (§3) |
| `P_lᵀ r`, `P_l y` on `(*shape, n_ch)` tensors | `Kron.T.apply`, `Kron.apply` (§4) |
| `d_l` | `Fit.diagonal` on terms built on level `l`'s space |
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

On vkjet's uniform periodic cubics it equals vkjet's Oslo matrices to
2.2e-16, and the uniform cubic column is the subdivision mask
`[1 4 6 4 1]/8`. Unlike vkjet's construction, it covers clamped, ghost and
non-uniform knots.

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
  interval has infinite L2 norm (**Open**: project on the finite knots only,
  and what the saturation coefficients get).

### 3.3 Non-nested fine spaces

A non-nested fine space, an I-spline say, needs no special support: the
client builds its coarse levels as B-splines, nested among themselves, and
composes one projection into the fine space at the top:

```python
P_l = gsvk.projection(B_fine, I_fine).prune(0.02) @ gsvk.prolongation(B_l, B_fine)
```

Measured 2026-10-08/09: a 2D periodic least-squares fit modelled on vkjet's
(data rows plus `λ ∫ (f_xx² + f_yy²)`), 64² fine coefficients, levels 32², 16²
and 8², vkjet's BPX formula and floor, PCG iterations to 1e-8:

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
  variant (order 4, centered), not vkjet's rows. It says which constructions
  work, not the iteration counts in production.

## 4. `gsvk.Kron`: separable application

`gsvk.Kron([M_0, …, M_{D−1}])` is `⊗_d M_d`, with `None` for an identity
axis. It maps a coefficient tensor `(*shape_in, n_ch)` to `(*shape_out,
n_ch)`:
- `K.apply(src, dst, accumulate=True)`, `K @ src` (a new tensor), and `K.T`,
  whose axis matrices are the transposes in their own row form.
- `gsvk.prolongation(A_coarse, A_fine)` and `gsvk.projection` on two `Space`s
  return a `Kron` of the per-dim matrices.

**Implementation: one `gsvk.apply` per non-identity axis.** The axis
matrix is the basis of its axis: constant pieces (`degp1 = 1`) holding the
row's weights, an absolute-column table, stride 0. Every other axis has an
identity basis (order 1). The samples are the points of the pass's output
grid, interval = index and fraction 0, encoded once per `(device, shape)`
and cached. The passes chain through two scratch tensors, viewed to each
pass's shape (§6).

**Restriction gathers.** `K.T` is a forward apply with the transposed rows,
never the adjoint of the prolongation: scattering was 2.5–5× slower.

Measured 2026-10-08 on an RTX 3090 at vkjet's production shape: finest
`(48, 48, 48, 80)`, 3 channels, each coarse level straight to the finest.
Every result matches a host tensordot to about 1e-7.

| ms per coarse level | ratio 2 | ratio 4 | ratio 8 |
|---|---|---|---|
| **Prolong**, one apply per axis | 1.03 | 0.72 | 0.82 |
| vkjet `axis_csr`, captured / one dispatch at a time | 0.54 / 1.00 | 0.42 / 0.92 | 0.35 / 0.79 |
| One tensor-product apply | 3.70 | 8.60 | 8.29 |
| **Restrict**, one apply per axis, gathering | 0.72 | 0.44 | 0.44 |
| vkjet `axis_csr`, captured / one dispatch at a time | 0.59 / 1.04 | 0.52 / 1.05 | 0.55 / 1.03 |
| Restrict, per-axis adjoint (scatter) | 1.78 | 2.00 | 2.12 |
| Restrict, tensor-product adjoint | 29 | 151 | 281 |

- **Prolongation runs at about half vkjet's captured speed:** apply reads
  each output point's encoded position (8 bytes per dim per point), where
  `axis_csr` computes it from the index. Restriction matches or beats it.
  Uncaptured, as vkjet's CFD phantom runs, the two are about equal.
- **A whole BPX apply** (three coarse levels) would take about 4 ms, against
  about 3 ms captured and 6 ms uncaptured in vkjet: at most about 2% of a CG
  iteration there.
- **Memory:** the encoded positions of the finest grid take 283 MB at
  `(48, 48, 48, 80)`, shared by every level's last prolongation pass; the
  other passes' grids are smaller.
- **Later, if measured to matter:** an apply mode that derives the positions
  from the sample index (a dense grid) would remove the position reads and
  the cached grids. A dedicated axis kernel is the other route.
- An adjoint apply with long tables (period 48–80 on 4 dims) overflowed an
  int32 in the order statistics; fixed in ca2e470.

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

`t.view(shape)` is a tensor over the same buffer with another shape, the
same element count and dtype:
- the view keeps the parent alive, and freeing either frees neither while
  the other lives;
- a write through either is a write to both: they share the version counter
  that the caches key on;
- read-only and capture tracking follow the buffer.

`Kron` needs it to chain its passes (apply writes `(n, n_ch)`; the next pass
reads `(*shape, n_ch)`), and a client to treat a CG vector as a coefficient
tensor.

## 7. Testing

- **`AxisMatrix`:** transpose, composition and pruning against dense numpy.
- **`prolongation`:** reproduction to rounding on B-splines (periodic,
  clamped, ghosts, non-uniform, interior multiplicity, every order to 6)
  and DG; `InvalidError` for I-splines, random pieces, a lower degree and
  non-refining knots; vkjet's Oslo matrices, from their formula.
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

## 9. Open decisions

1. **Names:** `AxisMatrix`, `Kron`, `prolongation`, `projection`.
   Recommended as written.
2. **Pruning criterion:** by magnitude relative to the row's largest entry
   (`rtol`), or a band around the diagonal. Recommended: magnitude, which
   works for rectangular matrices too. On §3.3's knots `0.02` keeps exactly
   the ±1 band: the neighbours are 0.24 of the row's largest, the next ones
   0.012.
3. **Projection on unbounded intervals** (§3.2). Recommended: integrate over
   the finite knots only, and give a saturation coefficient the value its
   interval's constant takes from the finite neighbour.
4. **Coarsening:** `KnotVector.coarsen()` (drop every other finite knot,
   valid only where that reverses `refine`), or refinement only.
   Recommended: refinement only until a client needs to go down.
5. **`Kron`'s implementation:** per-axis apply now; an index-derived-grid
   mode or a dedicated axis kernel only if a client measures the transfers
   mattering.
