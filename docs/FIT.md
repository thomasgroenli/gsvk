# gsvk.fit — least squares with programmable residuals

`gsvk.Fit` fits one primal (a coefficient grid, `(*extents, n_channels)`)
against any number of **terms**. A term is a set of sample positions, the
tpbs evaluated there, per-sample data, and a **residual program**: a Python
function that the tracer compiles into the kernels. One kernel pair serves
data fits, linear PDEs with variable coefficients, boundary conditions,
regularisers and polynomial nonlinear PDEs (Burgers, Navier–Stokes). Measured
numbers are in TUNING §9.

## 1. Usage

```python
import gsvk

B, Bxx, Byy = ...                         # gsvk.Basis1D: value and second-derivative pieces,
                                          # same table / stride / coef_period / order per dim
data = gsvk.Term([[B, B]], lambda E, p, k: [E[0][0] - p[0]],
                 x_data, payload=y)                          # y: (n, 1) targets
pde = gsvk.Term([[Bxx, B], [B, Byy]],                        # tpb 0 = d2/dx2, tpb 1 = d2/dy2
                lambda E, p, k: [k.w * (E[0][0] + E[1][0] - p[0])],
                x_col, payload=f, consts={'w': 0.1})         # weight: scale the residual

fit = gsvk.Fit(primal, [data, pde])
fit.scaling()                             # D: the Jacobi scaling (once per positions / payload)
for _ in range(500):
    fit.step(omega=1.5)                   # primal -= omega * grad / D, on the GPU
print(fit.loss())                         # sum of every residual's loss: 1/2 r^2 here (GPU)

fit.gradient(g)                           # or: g += d loss / d primal, for your own optimiser
fit.hvp(v, Hv)                            # Hv += J^T W J v at that gradient's primal (CG)
fit.diagonal(d)                           # d += diag(J^T W J) there (Marquardt, Jacobi)
fit.set_consts(1, w=0.5)                  # constants change without recompiling
```

- **`Term(tpbs, program, x, payload=None, consts=None, loss=None)`**
  - `tpbs`: a list of tpbs, each a list of `Basis1D` per primal dim.
  - `x`: `(n, ndim)` `gsvk.ENCODED` positions.
  - `payload`: `(n, P)` float32, rows in `x`'s order.
  - `consts`: `{name: value}`.
  - `loss`: each residual's loss ρ(r), by default ½r² (docs/LOSS.md). A
    callable `loss(r, p, k) -> rho` or `-> (rho, W)` for every residual, or
    a list with one per residual (`None` for ½r²), written in the program
    language. The gradient is Jᵀψ with ψ = ρ'(r), which the tracer derives.
    `hvp`, `diagonal` and `scaling` use JᵀWJ, W the loss's Gauss–Newton
    weight, by default 1.
- **`Fit(primal, terms)`** traces every program and builds the pipelines.
  Calls record their passes once and resubmit them, like `apply`; they return
  once the work is queued.
- **`residuals()`** returns each term's `(n, n_residuals)` array.
  - A masked sample (a NaN fraction in x) reads as NaN. It adds nothing to
    the loss, the gradient or the products.
  - Inside, the forward stores zeros for it, so the loss pass leaves it out
    without reading x; `residuals()` sets the NaN rows from x on the host.
  - A NaN residual at an unmasked sample (a NaN observation in the payload,
    or the program outside its domain) is not a mask. It stays NaN in the
    loss and in the gradient at the coefficients the sample addresses.
    Masking only comes from x, so the fit cannot drop a sample by driving
    its residual to NaN. Mask a missing observation by giving its x a NaN
    fraction.
- **`loss(out=None)`** is Σ ρ(r) over every term, sample and residual at
  the current primal (½ Σ r² without losses), reduced on the GPU (§4).
  - The forwards run only if their inputs (primal, positions, bases,
    payload, constants) changed since the last forward. After `gradient`,
    `loss` only reduces.
  - Returns a float, reading back two floats. With `out`, a `(2,)` float32
    tensor, it writes (hi, lo), the loss being hi + lo, and returns without
    waiting.
- **`gradient(out, accumulate=True)`**: `out (+)= ∂loss/∂primal`.
- **`hvp(v, out, accumulate=True)`**: `out (+)= JᵀWJ v`, the loss's
  Gauss–Newton matrix times v, with J (every residual's Jacobian in the
  primal) and W (each residual's loss weight, 1 for ½r²) at the primal of
  the last forward pass: `residuals`, `loss`, `gradient` or `scaling`. If
  the primal, a term's `x` or a basis has changed since (`step` included),
  the call runs the forwards first. See §3.
- **`diagonal(out, accumulate=True)`**: `out (+)= diag(JᵀWJ)`, per
  coefficient Σ over samples and residuals of W (∂r/∂c_i)², at the same J as
  `hvp` (and with the same rule for running the forwards). This is the
  diagonal Marquardt damping and a Jacobi preconditioner need. `scaling`
  is a bound on the matrix's absolute row sums, not its diagonal.
- **`scaling(out=None)`**: D, see §4. **`step(omega)`**: one Jacobi step, see §4.
- **`gsvk.reference.fit_term`** is the float64 oracle of one term.

Sorted positions (by cell, `gsvk.sort_plan`) matter as much as for
`apply(adjoint=True)`: the adjoint pass uses the same grouped scatter. With
a plan, pass `plan.x_sorted` as `x` and the payload in the same order:
`gsvk.permute(payload, payload_sorted, plan.sample_indices)`.

## 2. The program language

```python
from gsvk import ops

def program(E, p, k):          # returns a list of residuals; loss = 1/2 sum r^2,
                               # or each residual's Term(loss=...)
    E[j][c]    # tpb j of the term applied to primal channel c at the sample
    p[i]       # payload column i
    k.name     # a constant from the term's consts
```

- **Operators:** `+ - * /`, unary minus, `**`, `abs()` and `round()` (half
  to even, as Python's).
  - Integer powers multiply out, and negative ones take the reciprocal.
  - `** 0.5` is `sqrt` and `** -0.5` is `rsqrt`; any other exponent is
    `pow`.
- **Functions (`gsvk.ops`):**

  | Function | Value |
  |---|---|
  | `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh` | as named |
  | `log1p`, `expm1` | accurate near 0 |
  | `pow(x, y)` | x > 0 |
  | `atan2(y, x)` | y first, as `math.atan2` |
  | `min`, `max`, `sign` | |
  | `wrap(x, m)` | x − m·round(x/m), into [−m/2, m/2]: a phase or an aliased velocity |
  | `where(cond, a, b)` | a where cond holds, else b |
  | `isnan(x)` | a condition: x is NaN |

  On numbers and numpy arrays they evaluate with numpy and the same
  semantics, so a program also runs on the host.
- **Conditions:** comparisons of traced values (`< <= > >=`) and
  `ops.isnan`, combined with `& | ~`, are usable only in `ops.where`.
  `isnan(x)` compiles to `not (x >= x)`; `where(isnan(p[0]), 0.0, r)`
  drops a residual whose observation is missing. `if`, `==` and the builtin
  `min` / `max` raise `InvalidError` with a pointer to `ops.where`,
  `ops.min` and `ops.max`.
  - Only the chosen value of `where` reaches the result and its
    derivatives.
  - A NaN or inf in the dropped branch does not leak into the gradient,
    hvp or diagonal, for example `sqrt` of a negative in a Huber
    residual's other branch, or `x * log(x)` at x < 0. The chain rule's
    products through non-polynomial operations, and through products
    below a branch of `where`, `min` or `max`, are 0 × anything = 0.
- **IEEE semantics:**
  - NaN propagates through `min`, `max` and `sign` as through arithmetic,
    and a comparison with NaN is false.
  - Tracing simplifies a program only by identities that hold for every
    input: `x * 1`, `x / 1`, `x + (-0)`, `x - 0`, `--x`. So `0 * x` and
    `x - x` are computed (NaN or inf in x gives NaN, as numpy does), and
    `0 + x` keeps IEEE's +0 for x = −0.
  - The derivative tapes also take a derivative that is 0 for every input
    as exactly 0, whatever it multiplies.
  - The fit modules run with the SignedZeroInfNanPreserve float-controls
    mode, so the compiler keeps this. Without it NVIDIA folds the
    comparisons into its min instruction, which drops the NaN.
  - On a device without the mode, gsvk strips it and NaN operands are
    implementation-defined.
- **Accuracy:** `sin`, `cos` and `log` are the GPU's.
  - Their error is absolute, not relative: on an RTX 3090, 4e-7 for `sin`
    and `cos` on [−π, π], 2e-5 at |x| ≈ 200, and 2e-6 for `log` near 1.
  - The rest stay within 1e-6 relative (TUNING §9.6).
- **Python numbers are compiled in.** Changing one builds a new pipeline;
  `k.` values change for free.
- **Python control flow runs at trace time.** Loops and helper functions
  unroll.
- **Weighting:** weight a term by scaling its residuals.
- **Coupling:** residuals may mix channels and tpbs freely (div u, u·∇u).
- **Only what the program reads is evaluated.** Unread tpbs, and entries
  multiplied by a literal 0, drop out of the jet.

The language knows only tpbs: what a tpb means (a derivative, an integral, a
custom table) belongs to whoever built its pieces.

Not in this version: constants per channel; several primals per term; tpbs
with different addressing in one term; world coordinates in the program.

## 3. How a term runs

The tracer (`gsvk/_trace.py`) derives:
- **the jet:** the `(tpb, channel)` pairs the program reads;
- **the saved state:** every residual, then the jet entries that the
  backward reads. This is the minimal state: for linear programs, only the
  residuals;
- **three tapes:**
  - forward: jet → saved state;
  - backward: saved state → G = J_Rᵀ R per jet entry;
  - scaling: see §4.

Each tape is a hash-consed graph (common subexpressions merged, literals
folded), register-allocated and encoded one word per instruction. `hvp`
adds two:
- tangent: (saved state, jet of v) → y = J_R v per residual, forward mode;
- hvp: the backward with y in place of the residuals, G = J_Rᵀ y.

`diagonal` adds a third, jacobian: the sample's nonzero ∂r_m/∂E_e,
grouped by residual and channel.

**Losses** (docs/LOSS.md). A residual's loss ρ(r, p, k) is traced on the
program's graph, with a leaf for r:
- the forward also stores ρ for each residual of the term (½r² for its
  plain ones), after the saved jet entries;
- the backward seeds the reverse sweep with ψ = ρ'(r) instead of r: the
  loss's own reverse sweep, on the saved r;
- the hvp seeds it with W·y; the jacobian and scaling tapes seed it with
  √W, so their J is √W·J. W is recomputed from the saved r.

With the default W = 1 the products by 1 fold, and the tangent, hvp,
jacobian and scaling tapes are word for word a plain term's. A linear
program needs no forward before `hvp` or `diagonal` unless a W depends on r.

Every adjoint tape also has a **per-tap phase**: instructions that run once
per tap and turn G and the tap's weight in each tpb into the values
scattered per channel. The tracer writes it (`_trace.tap_phase`):
- the gradient and `hvp`: `Σ_e G[e]·w_op(e)` per channel;
- `scaling`: the same with |w|;
- `diagonal`: each jacobian group's `(Σ J_me·w_e)²`, into the group's
  channel.

The kernel has no modes of its own. It runs the per-sample program once,
then the per-tap program at every tap.

Per call, every term's forward runs before any adjoint:

- **Forward** (`kernel_fit_fwd`): one walk over the combos accumulates the
  jet. Every tpb shares that walk: one primal load per channel per combo, a
  stacked partial product per tpb, each variant's factor evaluated once per
  index change. The forward tape then writes the saved state.
- **Adjoint** (`kernel_fit_adj`): the backward tape turns the saved state
  (plus payload and constants) into G. One walk runs the per-tap phase at
  each tap and scatters its values (`Σ_e G[e]·w_op(e)` per channel)
  through the apply adjoint's grouped scatter
  (`kernel_apply_scatter*.glsl`).
- **`hvp`** runs the same two kernels with the other tapes. The forward
  walks v, and its tangent tape writes y from v's jet and the saved state.
  The adjoint's hvp tape reads y. Both read their second input through
  binding 9 (`FIT_OP_LDA`). The primal's own jet is gathered once per
  linearisation, not once per product: a CG solve inside a Gauss–Newton
  step calls `gradient` once, then `hvp` per iteration, two walks each. A
  linear program's J is constant: its saved state holds no jet entries and
  `hvp` never runs a forward.
- **`diagonal`** is one adjoint pass with the jacobian tape. At each tap,
  its per-tap phase sums each group's J_me·w_e, which is that residual's
  ∂r_m/∂c_i, and adds the square to the group's channel.
  - **Taps that share a coefficient.** That sum must cover every tap of
    the sample that reaches c_i before it is squared. A dim whose extent is
    below the order, or whose table has a row with entries equal mod the
    extent, maps two taps to one coefficient. For such dims (`FIT_MERGE`,
    found from the tables and re-checked when they change), the walk
    merges those taps: the first carries their summed weight and the rest
    carry 0. Without merging, a 1D extent-3 cubic is off by 35%.
  - The gradient and `hvp` are linear in the weights, so they need no
    merging. `scaling` takes |w| and does not merge either: D only has to
    be an upper bound, and |w_a| + |w_b| ≥ |w_a + w_b|.

**Programs as straight-line SPIR-V.** The fit kernels call stub
functions where the program runs:
- `fit_prog` in the forward;
- `fit_prog_adj` and `fit_prog_tap` in the adjoint.

At pipeline creation, `gsvk/_spirv.py` replaces each stub's body with the
tape's instructions, in SSA form: the tape's registers become SPIR-V ids.
- **Operations:** the exact ones become core SPIR-V instructions; exp, sin,
  pow and the like become GLSL.std.450 instructions; tanh, log1p and expm1
  become short series.
- **What the driver compiles:** straight-line code for any program, one
  shader module per distinct program. No GLSL compiler runs, and there is
  no interpreter.
- **Tables:** per dim, which variant each tpb uses; each variant's degp1;
  the jet's operators and channels. They stay specialisation constants.

An interpreter loop over the tape was the first design. It compiled to
straight-line code only while the driver chose to unroll it, and on NVIDIA
that stopped past ~150-200 instructions, or past ~50 with the full
instruction set (TUNING §9.2).

## 4. The step and the scaling D

`step(omega)` is one Jacobi-scaled gradient step:
`primal -= omega · g / D`. It runs every forward, then every adjoint
scattering into a gradient buffer g, then `kernel_fit_update`. Gathering g
first matters: scattering straight into the primal stalls once each
atomic's increment falls below half an ulp of the coefficient, near 1e-6
relative (TUNING §9).

**D** bounds the absolute row sums of the loss's Gauss–Newton matrix. It is
computed by the scaling tape and an adjoint pass with absolute weights:

```
D_i = Σ_s Σ_m ( Σ_e |J_me| |w_e(i)| ) · ( Σ_e |J_me| Σ_k |w_e(k)| )
      J_me = ∂r_m/∂E_e at the sample,  w_e(i) = jet entry e's weight on coefficient i
```

Each factor bounds |∂r_m/∂c_i| and Σ_k |∂r_m/∂c_k| by the triangle
inequality, and is exact when one jet entry reaches the coefficient. With a
loss, residual m's product carries its weight W_m (J is √W_m·J in both
factors), so D bounds JᵀWJ.

- **Why this D:** by Gershgorin, the eigenvalues of D⁻¹JᵀJ are at most 1,
  so omega in (0, 2) is stable for a linear program with any signs: data
  terms, derivatives and coupled residuals alike. With a loss whose
  ρ'' ≤ W (LOSS §3), omega ≤ 1 lowers the loss at every step.
- **How it is computed:** the per-entry row sums `Σ_k |w_e(k)|` are exact
  products of per-dim sums of |pieces|, computed on the GPU.
- **Nonlinear programs:** D depends on the primal, so call `scaling()`
  again as the fit moves.

**The loss** (`kernel_fit_loss`) is two passes. Up to 256 workgroups per
term sum r² over their samples, then one workgroup sums the partials.
- **Precision:** every sum is double-float, a (hi, lo) pair of floats added
  by TwoSum under `precise`. That gives about float64's accuracy over the
  float32 residuals without a float64 capability. Each square rounds once in
  float32 and all are positive, so the loss is within 6e-8 relative of the
  exact sum of the residuals' squares (1e-9 typical).
- **With losses**, a term's pass sums 2ρ from the forward's ρ columns
  instead (exact for the plain residuals' ½r², so their bits are the same).
  Each ρ rounds once, and the bound is relative to Σ|ρ|: write ρ with
  ρ(0) = 0 (LOSS §5.4).
- **Reproducible:** the order of every addition follows from the sizes, with
  no atomics, so the same residuals give the same bits. An LM gain ratio or
  a stopping test then compares two losses with no reduction-order noise.

Jacobi-scaled gradient descent reduces smooth error quickly and oscillatory
error slowly. The rate is set by the conditioning of the Gauss–Newton
matrix. For B-spline data fits that is mild; a second-derivative operator
is conditioned about h⁻⁴. For a PDE on a fine grid, solve the Gauss–Newton
system with `gradient()` and `hvp()` inside a Krylov method (with a
preconditioner, such as multigrid), and keep `step` for data fits or as a
smoother.

## 5. Limits of this version

| Limit | Value |
|---|---|
| Primal | ndim ≤ 8, ≤ 16 channels |
| Per term | ≤ 16 tpbs, ≤ 4 distinct pieces per dim, degp1 ≤ 15 |
| Jet | ≤ 64 (tpb, channel) pairs |
| Order | the highest-order dim ≤ 16 |
| Tapes | ≤ 512 instructions each, ≤ 32 distinct literals, ≤ 256 registers |
| `diagonal` | ≤ 128 nonzero ∂r_m/∂E_e per sample |
| Device | needs `VK_KHR_push_descriptor` |

Order-1 dims run in the combo loop, not folded at load as in apply.

## 6. Design decisions and the experiments behind them

Measured on an RTX 3090, 1e6 sorted samples. The details and the prototypes
are in TUNING §9.

- **One walk per term and pass, not one per tpb.** Coefficient loads and
  scatters dominate a walk, and weight arithmetic is cheap. An N-tpb
  gradient therefore costs 0.32–0.33× N separate forward and adjoint
  applies at N = 4, and 0.23–0.25× for 3D Navier–Stokes (7 tpbs, 24 jet
  entries).
- **A fresh residual, two walks per step.**
  - **The delayed residual** scatters the residual saved on the previous
    visit, in the same walk that gathers the next one. It reaches the same
    least-squares answer, but costs as much as a forward plus an adjoint, and
    its delay limits ω to about 1.3, against 2.
  - **Fusing both walks into one dispatch** cost 1.3–1.5×, because the
    adjoint's loop layout gathers at half the forward's speed.
- **No per-coefficient local update.** `c_i += η·w_i·(y − c_i)` is exact
  gradient descent on Σ w_i (y − c_i)², a Jensen upper bound of the data
  fit. It converges to a local average of the data, which is only h²
  accurate. A fit needs the whole row's residual.
- **`hvp` costs about a `gradient`** (0.95–1.10× on the §9.1 terms): two
  walks, one over v and one scatter, with the primal's jet in the saved
  state. Gathering the primal's jet again inside every product would add a
  third walk.
- **`diagonal` costs one adjoint pass** at a linearised primal: 0.46–0.55×
  a `gradient` for the data and linear terms, 0.65–0.72× for Navier–Stokes.
  A row-sum bound such as `scaling` is cheaper to build into a step but is
  not the diagonal: Marquardt damping must inflate each coordinate by the
  same relative amount, which needs the diagonal itself.
- **The loss is reduced on the GPU.** Reading every residual back and
  summing on the host cost 13.7 ms (data fit) and 28.5 ms (3D
  Navier–Stokes) at 1e6 samples. `loss()` costs 0.14 / 0.61 ms with the
  forwards, and 0.07 / 0.10 ms when the residuals are current. The
  reduction alone is 0.03–0.08 ms. A plain float32 tree loses a small sum
  next to a large one, which test_loss_reduction checks: one r² of 2³⁰
  among 300k ones.
- **Minimal saved state (option B),** so the backward runs in the adjoint.
  It saves 5–15% of a step's traffic over saving G. For linear programs only
  the residuals are saved.
- **Programs are compiled in, not interpreted.** A tape read from a buffer at
  runtime spilled every register to local memory. A tape in specialisation
  constants walked by an unrolled loop compiled to the same code as
  hand-written GLSL, but only while the driver unrolled the loop. With the
  full instruction set it stopped doing so, and a program using `sin` ran
  4x slower interpreted. gsvk now writes each program into the module as
  straight-line SPIR-V (§3, TUNING §9.2).
- **The adjoint's per-tap step is tape, not kernel modes.** The gradient,
  scaling and diagonal were three hard-coded combine steps. As per-tap
  phases they compile to the same code (TUNING §9.2), and the kernel knows
  nothing about derivatives: new products are tracer work. Only an
  operation that is nonlinear in the tap weights and doesn't fit the
  per-tap phase would need the kernel to change.
- **Terms per set of positions.** Data and collocation points get their own
  tpbs and programs, so no sample pays for operators it does not use.

## 7. Files

| File | What |
|---|---|
| `gsvk/fit.py` | `Term`, `Fit`: validation, plans, recordings |
| `gsvk/_trace.py` | tracer, tapes, float64 evaluators |
| `gsvk/_fitkernel.py` | per-device pipelines and recycled slots |
| `gsvk/shaders/kernel_fit_common.glsl` | fit spec constants, tables, the per-tpb stack |
| `gsvk/_spirv.py` | the programs written into the fit modules as straight-line SPIR-V |
| `gsvk/ops.py` | the program language's functions (`ops.exp`, `ops.where`, ...) |
| `gsvk/shaders/kernel_fit_fwd.comp.glsl` | forward |
| `gsvk/shaders/kernel_fit_adj.comp.glsl` | adjoint, six builds as apply's |
| `gsvk/shaders/kernel_fit_update.comp.glsl` | Jacobi step |
| `gsvk/shaders/kernel_fit_loss.comp.glsl` | the loss reduction |
| `gsvk/shaders/kernel_apply_scatter_head.glsl`, `kernel_apply_scatter.glsl`, `kernel_apply_classify.glsl` | the apply adjoint's scatter, shared (apply's SPIR-V is unchanged) |
| `tests/test_fit.py` | tracer, oracle, step, validation, knob grid, ABI |
