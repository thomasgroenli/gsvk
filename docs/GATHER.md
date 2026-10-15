# Gather and Scatter — programmable gather and scatter through tpbs

**Status: built (docs/CORE.md phases 1 and 2, 2026-10-13).** Channels as
K components by B groups, ndim ≤ 32; the groups run through a tuned
channel loop (chunks, register and shared-memory tiers, grid y), with the
walk's dim handling (order-1 dims folded, dim-0 cache, combo split, chunk
queue).

gsvk's programmable kernels. A program is a Python function in the program
language (§2), compiled into the kernel as straight-line code. A gather
evaluates tpbs at sample positions and runs the program per sample; a
scatter runs a program per sample and scatters its values through tpbs.
Least squares, losses and solvers are built on them in rowsolve.

## 1. Usage

```python
import gsvk
from gsvk import ops

# Gather: per sample, the jet of the tpbs, then the program -> output rows.
g = gsvk.Gather(lambda E, p, k: ([E[0][0] - p[0], k.nu * E[1][1]],   # output 0: 2 columns
                                 [E[0][0] * E[0][0]]),             # output 1: 1 column
                components=2, k=('nu',))
g(tpbs, x, primal, [out0, out1], ins=[payload], k=S, at={'nu': 3})

# Scatter: per sample a G, per tap the default tap sum_j G[(j, c)] w[j].
s = gsvk.Scatter(lambda r, k: {(0, 0): r[0], (1, 1): k.nu * r[1]}, components=2, k=('nu',))
s(tpbs, x, primal, ins=[out0], k=S, at={'nu': 3})   # primal (+)= ...

# A tap program that is not linear in w: taps that share a coefficient merge first.
sq = gsvk.Scatter(lambda r, k: [r[0]], components=1,
                  tap=lambda G, w, k: [(G[0] * w[0]) ** 2])
```

- **`Gather(fn, components, k=())`** traces `fn(E, *ins, k)` once.
  - `E[j][c]` is tpb j of the call applied to channel c (< K) of the
    primal at the sample. Only the (tpb, channel) pairs the outputs read
    are gathered: the jet.
  - `ins` are the call's per-sample inputs, `t[c]` column c of the sample's
    row; at most 3.
  - `k.name` is a scalar from `k=('name', ...)`.
  - It returns a list of values (one output) or a tuple of two lists (two
    outputs).
- **`g(tpbs, x, primal, outs, ins=(), k=None, at=None, shared=(), masked='zero')`**
  runs it.
  - `tpbs`: a list of tpbs, each a list of `Basis1D` per dim. They share
    their addressing in every dim (order, coef_period, stride, the same
    table tensor or `table=None`, the identity); their pieces may differ.
  - `x`: `(n, ndim)` `gsvk.ENCODED`. `primal`: `(*extents, B·K)` float32:
    B groups of the program's K components, group b's channel c at b·K + c.
    The program runs once per sample and group.
  - `outs`: `(n, B·width)` float32 per output, group b's values at columns
    b·width .. (b+1)·width. `ins`: `(n, B·width)` float32 likewise, or
    `(n, width)` for an input in `shared`, which every group reads. Rows in
    x's order.
  - `k`, `at`: as `Map`'s: a float32 tensor and each scalar's element of it.
  - `shared`: indices into `ins` of the inputs the groups share.
  - `masked`: a masked sample (a NaN fraction in x) gets output rows of
    zeros (`'zero'`) or keeps what they held (`'keep'`).
  - Returns once queued.
- **`Scatter(fn, components, tap=None, k=())`** traces `fn(*ins, k)`.
  - With no tap, `fn` returns a dict `{(j, c): value}`: the cotangent of
    `E[j][c]`. At each tap the scatter adds `Σ_j G[(j, c)]·w[j]` to channel c
    of the coefficient, `w[j]` being tpb j's weight at the tap.
  - With `tap(G, w, k)`, `fn` returns a list G (at most 128 values), and the
    tap program returns the value added per component: a list of K, or a
    dict `{c: value}`.
- **`s(tpbs, x, primal, ins=(), k=None, at=None, accumulate=True, shared=())`**:
  `primal` is the grid, `(*extents, B·K)`, as the gather's; the program runs per
  sample and group, its inputs per group or shared as the gather's, and
  group b's component c scatters into channel b·K + c. `accumulate=False`
  clears `primal` first, in the same submission. A masked sample adds nothing.
- **`gsvk.reference.gather(prog, tpbs, x, primal, outs, ins, k, at, shared, masked)`**
  and **`gsvk.reference.scatter(prog, tpbs, x, primal, ins, k, at, accumulate, shared)`**
  are the float64 oracles. They take the call's own arguments, tensors or
  numpy arrays alike (a tpb's `Basis1D` may hold arrays), and return the
  arrays the call leaves in the tensors it writes.

**The identity programs** are interpolation and its transpose, what
`gsvk.apply` did until it was pruned (CORE.md §7.5): one tpb, K = 1, so every
channel is a group. `gsvk.interpolate` and `gsvk.spread` are these
(`gsvk/identity.py`):

```python
gsvk.interpolate(tpb, x, c, dual)                  # dual  = A(x) c (accumulate=True: +=)
gsvk.spread(tpb, x, c, dual)                       # c    += Aᵀ(x) dual (accumulate=False: =)
# the same, as programs:
A   = gsvk.Gather(lambda E, k: [E[0][0]], components=1)              # dual  = A(x) c
Add = gsvk.Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)    # dual += A(x) c
AT  = gsvk.Scatter(lambda d, k: {(0, 0): d[0]}, components=1)        # c    += Aᵀ(x) dual
A([tpb], x, c, [dual], masked='keep')
Add([tpb], x, c, [dual], ins=[dual], masked='keep')
AT([tpb], x, c, ins=[dual])
```

A masked sample keeps its dual row in `interpolate` and adds nothing in
`spread`. The spline layer (`M @ c`, `M.apply`, `M.T.apply`, `Kron`) runs
them.

## 2. The program language

```python
def program(E, p, k):      # a Gather's; a Scatter's is program(*ins, k)
    E[j][c]                # tpb j at channel c
    p[i]                   # column i of the sample's row of an input
    k.name                 # a scalar of the call
```

- **Operators:** `+ - * /`, unary minus, `**`, `abs()` and `round()` (half
  to even, as Python's). Integer powers multiply out, and negative ones
  take the reciprocal; `** 0.5` is `sqrt` and `** -0.5` is `rsqrt`; any
  other exponent is `pow`.
- **Functions (`gsvk.ops`):**

  | Function | Value |
  |---|---|
  | `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh` | as named |
  | `log1p`, `expm1` | accurate near 0 |
  | `pow(x, y)` | x > 0 |
  | `atan2(y, x)` | y first, as `math.atan2` |
  | `min`, `max`, `sign` | |
  | `wrap(x, m)` | x − m·round(x/m), into [−m/2, m/2] |
  | `where(cond, a, b)` | a where cond holds, else b |
  | `isnan(x)` | a condition: x is NaN |

  On numbers and numpy arrays they evaluate with numpy and the same
  semantics, so a program also runs on the host.
- **Conditions:** comparisons of traced values (`< <= > >=`) and
  `ops.isnan`, combined with `& | ~`, are usable only in `ops.where`.
  `if`, `==` and the builtin `min` / `max` raise `InvalidError` with a
  pointer to `ops.where`, `ops.min` and `ops.max`.
- **IEEE semantics:** NaN propagates through `min`, `max` and `sign` as
  through arithmetic, and a comparison with NaN is false. Tracing simplifies
  a program only by identities that hold for every input (`x * 1`, `x / 1`,
  `x + (-0)`, `x - 0`, `--x`), so `0 * x` and `x - x` are computed. The
  kernels run with SignedZeroInfNanPreserve, so the compiler keeps this;
  on a device without the mode, gsvk strips it and NaN operands are
  implementation-defined.
- **Accuracy:** `sin`, `cos` and `log` are the GPU's: absolute error 4e-7
  for `sin` and `cos` on [−π, π] on an RTX 3090, 2e-6 for `log` near 1; the
  rest stay within 1e-6 relative (TUNING §9.6).
- **Python numbers are compiled in;** changing one builds a new pipeline.
  Scalars (`k.`) are read on the GPU through the call's slot map: values
  and slots change for free.
- **Python control flow runs at trace time.** Loops and helper functions
  unroll.

## 3. Differentiation

The rules are the op set's own (`gsvk/ad.py`), in two forms.

- **On traced values, in any program** (a Map's, a Gather's, a Scatter's):
  `out, pullback = gsvk.vjp(f, *xs)` and `out, tangent = gsvk.jvp(f, xs,
  ts)`. `xs` are traced values of the program; f's other operands are
  constants of the derivative.
- **Across passes:** `D = gsvk.Derivatives(fn)` for a gather program
  `fn(E, *ins, k)`. A later scatter (or a tangent gather over v) does not
  see the jet, only what the gather stored for it:
  - `D.saved`: the jet entries the derivatives read, the minimal state (none
    for a linear program);
  - `D.vjp(saved, seeds, *ins, k=k)`: `{(j, c): Σ_m seeds[m] ∂out_m/∂E[j][c]}`;
  - `D.jvp(saved, Ev, *ins, k=k)`: the outputs' tangents along the tangent
    gather's own jet;
  - `D.jacobian(saved, *ins, k=k)`: per output, its nonzero ∂out_m/∂E[j][c].

  `saved` are the program's values of `D.saved` (the columns a gather
  stored them in). `fn` is traced again in that program, on those values;
  an entry not saved is a placeholder the derivatives never read, and
  compiling a tape that reads one raises.

**Guards.** Only the chosen value of `where` reaches a result and its
derivatives: a NaN or inf in the dropped branch (`sqrt` of a negative in a
Huber residual's other branch, `x * log(x)` at x < 0) does not leak into a
derivative. The chain rule's products through non-polynomial operations,
and through products below a branch of `where`, `min` or `max`, are 0 ×
anything = 0. The derivative's own arithmetic folds the zeros a derivative
has for every input.

A least-squares client, from the core alone (rowsolve's Fit;
tests/test_gather.py `LeastSquares`):

| Pass | Calls |
|---|---|
| forward | `Gather` of the residuals and the `D.saved` values, ρ in a second output |
| loss | `Map` sum of ρ into a (hi, lo) pair |
| gradient | `Scatter(D.vjp(saved, ψ))` |
| Gauss–Newton product | `Gather(D.jvp(saved, Ev)) → y`, then `Scatter(D.vjp(saved, W·y))` |
| diagonal | `Scatter(D.jacobian)` with a tap squaring each (residual, channel) group's sum |

## 4. How a call runs

- **The gather** (`gather.comp.glsl`): one walk over the combos accumulates
  each group's jet. Every tpb shares that walk: one primal load per channel
  per combo, a stacked partial product per tpb, each distinct piece
  (variant) of a dim evaluated once per index change. Then the program per
  group: the jet and the input rows to the output rows. The input columns
  the program reads load through a generated `prog_inputs`, a batch of
  rows at a time ahead of the programs that read them (TUNING §9.7). An
  output can be an input, with its shape and read per group (not
  shared): each row is read before it is written.
- **The scatter** (`scatter.comp.glsl`): the program turns each group's
  input rows into G. One walk scatters through the grouped scatter
  (`scatter_head.glsl`, `scatter_ops.glsl`, `scatter_classify.glsl`): with
  the default tap through one tpb, each channel's sum of its G entries
  times the tap's weight; otherwise the tap program's values per tap and
  group.
- **The channel loop.** The walk covers a chunk of groups at a time,
  chunks over grid y, a register tier and a shared-memory tier (TUNING
  §1.9); the gather's tiers count groups (a group's jet is its
  accumulators), the scatter's channels. The order-1 dims fold into a
  per-tpb factor as a sample loads; the gather has a dim-0 cache, a combo
  split and a staged store, the scatter grouped scatters, cluster add and
  the chunk queue (TUNING §1.11, §9.7).
- **Taps that share a coefficient.** A dim whose extent is below the order,
  or whose table has a row with entries equal mod the extent, maps two taps
  of a sample to one coefficient. A tap program that is not linear in w
  (the tracer decides) must see such taps as one, with their summed weight:
  for those dims (`PROG_MERGE`, from the tables, read again when they change
  and checked at a capture's replay) the walk merges them. A linear tap
  needs nothing.
- **Programs as straight-line SPIR-V.** The kernels call stub functions
  where a program runs. At pipeline creation `gsvk/_spirv.py` replaces each
  stub's body with the tape's instructions in SSA form: no interpreter, no
  unrolling decision. The tables (per dim, which variant each tpb uses;
  each variant's degp1; the jet's tpbs and channels) stay specialisation
  constants.
- **Recordings.** A call's derived state (shader dims, variants, the
  coefficient and table concat, the metas, the specialisation, the grid)
  is cached per call identity; its recording lives in a ring of 16.

## 5. Limits of this version

| Limit | Value |
|---|---|
| Primal | ndim ≤ 32 (`MAX_NDIM`); K ≤ 16 components a group, any number of groups |
| Per program | ≤ 16 tpbs, ≤ 4 distinct pieces per dim (degp1 ≤ 15 unrolled, more in a loop) |
| Jet | ≤ 64 (tpb, component) pairs |
| Scatter | G ≤ 128 values |
| Per-sample tensors | ≤ 3 inputs, ≤ 2 outputs (gather) |
| Scalars | ≤ 16 |
| Tapes | ≤ 512 instructions each, ≤ 32 distinct literals, ≤ 256 registers |
| Device | needs `VK_KHR_push_descriptor` |

## 6. Design decisions

Measured on an RTX 3090, 1e6 sorted samples (TUNING §9, from when these
were the fit kernels).

- **One walk per pass for all tpbs, not one per tpb.** Coefficient loads
  and scatters dominate a walk; weight arithmetic is cheap. An N-tpb
  gradient costs 0.32–0.33× N separate forward and adjoint applies at
  N = 4, and 0.23–0.25× for 3D Navier–Stokes (7 tpbs, 24 jet entries).
- **Programs are compiled in, not interpreted.** A tape walked by an
  unrolled loop compiled to the same code as hand-written GLSL only while
  the driver unrolled the loop; with the full instruction set it stopped,
  and a program using `sin` ran 4× slower (TUNING §9.2).
- **The scatter's per-tap step is a program, not kernel modes.** The kernel
  knows nothing of derivatives or losses.
- **Minimal saved state.** A gather stores what the derivatives read
  (`Derivatives.saved`), so the backward runs in the scatter: 5–15% less
  traffic per step than storing G.

## 7. Files

| File | What |
|---|---|
| `gsvk/gather.py` | `Gather`, `Scatter`: their programs, traced |
| `gsvk/_program.py` | tracing a program (shared with `Map`, `Derivatives`): its leaves by name |
| `gsvk/_launch.py` | a call: validation, call caches, launch planning, recording |
| `gsvk/ad.py` | `vjp`, `jvp`, `Derivatives`; each op's rules |
| `gsvk/_trace.py` | the graph, tapes, `evaluate` (float64) |
| `gsvk/_spirv.py` | programs written into the modules as straight-line SPIR-V |
| `gsvk/_progkernel.py` | per-device modules, limits, the recording ring, timestamps, order statistics |
| `gsvk/ops.py` | the program language's functions |
| `gsvk/shaders/walk_common.glsl` | the walk's spec constants, the meta UBO and bindings, coefficient staging, the chunk queue |
| `gsvk/shaders/prog_common.glsl` | the programs' spec constants, tables, the per-tpb stack |
| `gsvk/shaders/walk_main.glsl` | `main()` of both modules: the sample loop, the dim-0 cache, the group chunks |
| `gsvk/shaders/prog_samples.glsl` | a chunk's samples: positions, offsets, the order-1 tails |
| `gsvk/shaders/combo_open.glsl`, `combo_close.glsl` | the combo odometer around each module's combo body |
| `gsvk/shaders/gather.comp.glsl`, `gather_chunk.glsl` | the gather; one chunk of groups |
| `gsvk/shaders/scatter.comp.glsl`, `scatter_chunk.glsl` | the scatter, four builds (_grp, _nosg, each _af too); one chunk |
| `tests/test_gather.py` | the oracles, a least-squares composition, semantics, validation, knob grid |
| `tests/test_abi.py` | bindings, meta layouts and spec ids against the committed SPIR-V |
| `tests/test_ad.py`, `tests/test_program.py` | differentiation; the program language |
