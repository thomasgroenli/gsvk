# Per-residual losses — design

**Status: first version built** (2026-10-09; decisions in §8): `Term(loss=...)`
(`gsvk/fit.py`), the loss's graphs and tapes (`gsvk/_trace.py`), ρ columns in
`kernel_fit_loss`, `reference.fit_term(loss=...)`, `tests/test_loss.py`, FIT.md
and the README.

A plain term's loss is ½ Σ r². Clients need other losses per residual:
- **vkjet's wrapped rows.** An aliased Doppler reading asserts r ≡ 0 (mod m),
  m = 2·venc. Its loss is the wrapped Gaussian at temperature τ (σ = τm,
  branches −1, 0, 1).
  - τ = 0.10 in the in vivo production runs, 0.25 in the phantom's wrapped
    recipe (vkflow `flow5_vkjet_video.py --venc`).
  - τ < 0 is the cosine loss.
  - τ = 0 is a plain residual: `ops.wrap(r, m)`.
- **Robust data terms** (Huber, Cauchy) and **one-sided penalties**
  (inequality constraints, which an ALM will need) have the same shape.

This adds one primitive: a per-residual loss ρ(r) on `gsvk.Term`. gsvk
derives its derivative. The losses themselves, the wrapped Gaussian
included, are the client's functions.

## 1. What a client writes

```python
from gsvk import ops

def wrapped(r, p, k):                  # period p[1], σ = k.tau·m
    m = p[1]
    s2 = ops.max((k.tau * m) ** 2, (1e-3 * m) ** 2)
    rr = ops.wrap(r, m)                # into [-m/2, m/2]: the centre branch dominates
    em = ops.exp(-m * (m - 2 * rr) / (2 * s2))      # the -1 and +1 branches,
    ep = ops.exp(-m * (m + 2 * rr) / (2 * s2))      # relative to the centre
    c = 2 * ops.exp(-m * m / (2 * s2))
    return 0.5 * rr * rr - s2 * ops.log1p(em + ep) + s2 * ops.log1p(c)

term = gsvk.Term([tpb], lambda E, p, k: [E[0][2] - p[0]], x,
                 payload=np.stack([s, m], 1), consts={'tau': 0.1}, loss=wrapped)
```

This ρ is vkjet's −σ² log Σ_b exp(−u_b²/2σ²) less its value at 0. Its
Gauss–Newton weight is the default, 1 (§3).
- **Checked:** ρ traces to 40 forward instructions. On the float64 host
  tapes it matches vkjet's `wrapped_half_sq` to 1.7e-16·m², and
  the tracer's derivative matches `soft_unwrap` (vkjet's hand-written ψ) to
  1.2e-15 (τ = 0.1 and 0.25, 20k rows).
- **Weights:** fold √w into the residual and the period, as vkjet does.
- **Annealing τ:** `fit.set_consts(t, tau=...)` needs no new pipeline.

## 2. Semantics

Residual m of a term at a sample is r_m. Its loss is ρ_m, by default ½r².
- `loss()` is Σ ρ_m(r_m) over terms, samples and residuals.
- `gradient()` is Jᵀψ, where ψ_m = ρ'_m(r_m) is derived by the tracer.
- **Products with J:**
  - `hvp(v)` is JᵀWJ v;
  - `diagonal()` is diag(JᵀWJ);
  - `scaling()` bounds the absolute row sums of JᵀWJ.

  Here W_m ≥ 0, per residual and sample, is the loss's Gauss–Newton weight
  (§3).
- `residuals()` still reads r.
- A masked sample adds nothing, as in a plain term, even where ψ(0) ≠ 0.
- A NaN residual stays NaN in ρ, in ψ, in the loss and in the gradient.

**The model.** Per residual, each Gauss–Newton step minimises

    ρ(r + Jδ) ≈ ρ(r) + ψ·Jδ + ½ W (Jδ)²

- **LM:** rowsolve's needs no change. Its predicted reduction ½(μxᵀDx − gᵀx)
  holds for any such model with g = Jᵀψ and H = JᵀWJ. The gain ratio
  compares it with the actual decrease of Σρ.
- **`step(omega)`:** D bounds JᵀWJ. If ρ'' ≤ W, ω ≤ 1 lowers the loss
  monotonically. The (0, 2) stability range holds only where ρ is quadratic.

## 3. The Gauss–Newton weight

ψ is fixed by ρ, but W is a choice. There are three candidates for the
default:

| W | Exact (W = ρ'') for | Upper bound (ρ'' ≤ W) for | Fails on |
|---|---|---|---|
| **1** (vkjet) | ½r² | losses normalised to ½r² at 0: Huber, Cauchy, the wrapped Gaussian, the cosine | a scaled loss (w·½r²), which gets the wrong curvature |
| **ρ''(0)** | any scaled quadratic | losses whose curvature peaks at 0 (the same family, scaled) | a branch tie at 0 (`where(r > 0, ½r², 0)` gives 0). It also needs second derivatives |
| **max(ρ'', 0)** (generalised GN) | piecewise quadratics: one-sided penalties | none in general | residuals where W = 0 but ψ ≠ 0: Huber's linear part, Cauchy's tail, a wrapped row near a branch point |

In the last case the gradient has no curvature behind it, and Marquardt's
μ·diag(H) adds none either.

**Why an upper bound matters.** Suppose ρ'' ≤ W everywhere and the residual
is linear. Then the model lies above the loss, so a step lowers the loss by
at least the model's predicted amount: actual ≥ predicted.
- **vkjet's "soft EM":** this is that property. Each step is a least-squares
  solve against a soft-unwrapped target.
- **Measured:** numerical ρ'' of vkjet's oracle (`eqrow.wrapped_half_sq`,
  `soft_unwrap`), m = 1:

| τ | 0.05 | 0.1 | 0.2 | 0.3 | cosine |
|---|---|---|---|---|---|
| max ρ'' (at r = 0) | 1.000000 | 1.000000 | 0.999814 | 0.914750 | 1 |
| min ρ'' (at m/2) | −99 | −24 | −5.25 | −4.02 | −1 |

**Recommendation:** default W = 1, with an explicit override (return
`(rho, W)`).
- It is vkjet's choice, used in production.
- It is an upper bound for every loss normalised to ½r² at 0.
- It is never singular: every residual keeps its own J.
- It needs no second derivatives.
- **Cost:** a client that scales ρ must pass its W, or weight the residual
  instead.

## 4. Why a primitive

**τ = 0** is a plain residual: `ops.wrap(r, m)`. Its loss is ½wrap(r)², and
the derivative of wrap is 1.

**τ > 0 as a residual.** Write r̃ = sign(wrap(r))·√(2ρ), so that ½r̃² = ρ.
- **The gradient is right:** Jᵀr̃ = ψ·J_r.
- **The Gauss–Newton weight is not a choice:** it is (dr̃/dr)² = ψ²/2ρ.
  Measured on gsvk's host tapes (τ = 0.1, m = 1):

| r | 0 | 1e-30 … 0.2 | 0.4 | 0.4999 |
|---|---|---|---|---|
| dr̃/dr | **0** | 1 | 0.99989 | 0.0049 |

- **At r = 0 exactly,** sign(0) = 0 and the residual drops out of `hvp` and
  `diagonal`. That hits every wrapped row whose reading is exactly 0 at
  c = 0: static tissue reads 0.
- **In float32,** 2ρ also underflows below |r| ≈ 1e-19.

gsvk must therefore see the composition ρ ∘ r. Only then can ψ and W be set
separately.

## 5. How it runs

### 5.1 Tracing

- **Where:** `loss(r, p, k)` is traced on its own graph, with leaves r,
  p[i], k.name and literals. One trace serves every residual that shares the
  callable.
- **ψ** is the reverse sweep from ρ to r, by the program's own rules
  (MULZ, gating).
- **W** is the returned expression, by default the literal 1.
- **Errors:** ρ must depend on r. k names are checked as the program's.

### 5.2 Tapes

ρ, ψ and W are copied into the existing tapes, with r read from the saved
state:

| Tape | Plain term | With a loss on residual m |
|---|---|---|
| forward | saves r, then the jet entries the backward reads | also stores ρ for every residual of the term, after them |
| backward (`gradient`) | seeds the reverse sweep with r_m | seeds it with ψ_m(r_m) |
| tangent (`hvp`, first half) | y = Jv | unchanged |
| hvp (second half) | seeds with y_m | seeds with W_m(r_m)·y_m |
| jacobian (`diagonal`) | J_me | √W_m·J_me (the per-tap phase squares it) |
| scaling | Σ_m \|J_me\| a_m | Σ_m W_m \|J_me\| a_m |
| loss pass | ½ Σ r² | ½ Σ 2ρ over the ρ columns |

The graph folds products by a literal 1. With W = 1, the tangent, hvp,
jacobian and scaling tapes are therefore a plain term's, word for word. Such a loss
costs ψ in the backward and one stored float per residual in the forward.

**ρ for every residual.** A term with any loss stores ρ for all its
residuals, ½r² for its plain ones, so the loss pass reads one block of
columns (`LOSS_COL0`, `LOSS_RHO`). ½r² is computed as 0.5·(r·r): r·r rounds
once and the half is exact, so the pass's 2ρ is the plain term's r², bit
for bit.

**Linearisation.** A linear program's `hvp` and `diagonal` skip the forward
(J is constant). A W that depends on r reads the saved r, so such a term
runs the forward first when the primal has moved (`Trace.reads_lin`), in a
capture's replay too.

### 5.3 Saved state

The saved row is [r (M) | saved jet entries | ρ (M), with a loss].
- **ψ and W are recomputed** from r in each tape that needs them, not
  saved. The tapes are straight-line code, and the adjoint's cost is its
  traffic, not its arithmetic (FIT §6, minimal saved state).
- **Masking:** the forward writes zeros for a masked sample, but ψ(0) need
  not be 0 (ρ = ½(r − 1)²). The adjoint never runs the tape on a masked
  lane (its G stays 0), so that ψ cannot leak; `test_masked_samples` pins
  it.

### 5.4 Precision

**The loss sum.** The loss pass sums each ρ (float32, rounded once) in
double-float, as it sums r² now. With signed ρ, the error bound is relative
to Σ|ρ|, not to the loss. A constant offset in ρ therefore costs digits
near convergence.

**vkjet's form** has ρ(0) = −σ² log(1 + 2e^{−m²/2σ²}): 0 at τ = 0.1,
−3e-7 m² at 0.2, −6.9e-4 m² at 0.3. Measured on 1M rows near convergence
(|wrap r| ~ 0.01 m, m ∈ [0.5, 2]), float32 against float64:

| τ | offset / loss | Error of the sum, vkjet's form | Error of the sum, §1's form (ρ(0) = 0) |
|---|---|---|---|
| 0.1 | 0 | 8.6e-10 | 8.3e-10 |
| 0.2 | 6.0e-3 | 2.7e-8 | 7.3e-9 |
| 0.3 | 15 | 8.3e-6 | 2.2e-7 |

- **§1's form** agrees with vkjet's oracle, less its value at 0, to
  7.8e-8·m² per row.
- **The cosine** has a similar trap: cancellation near 0. In float32 at
  kr = 1e-3, 1 − cos kr is 4.6% off. Write (1 − cos kr)/k² as
  2 sin²(kr/2)/k², which keeps ½r²'s digits.

**The branches** are vkjet's three. They are exact while σ ≪ m, but above
τ ≈ 0.3 they stop being smooth at half a period: vkjet's ψ is 1.1e-5 off
the derivative of its own ρ at 0.3, and 1.4e-2 off at 0.5. That is a client
choice, not gsvk's.

## 6. API

```
gsvk.Term(tpbs, program, x, payload=None, consts=None, loss=None)
```
- **`loss=None`:** ½r² on every residual, a plain term.
- **`loss=f`:** f on every residual.
- **`loss=[f0, None, ...]`:** one entry per residual; `None` means ½r².
- **`f(r, p, k)`** returns ρ, or `(ρ, W)`.
  - r is the residual, a traced value.
  - p and k are the program's.
  - f is written in the program language, with `gsvk.ops`.
- **Limits:** the tape limits (512 instructions, 32 literals) include the
  loss's instructions. §1's wrapped Gaussian is 40 forward instructions;
  Cauchy with its IRLS weight on all 16 residuals of a 16-channel term
  takes the scaling tape to 546, over the limit.

A client's loss library lives in the client: the wrapped Gaussian and the
cosine now, Huber and Cauchy when needed. rowsolve's `Term(loss=...)` passes
it through.

## 7. Testing and build order

**gsvk tests** (device and host):
- **Each quantity against references** (dense J from the reference apply,
  float64 host tapes):
  - loss = Σρ at the GPU's residuals;
  - gradient = Jᵀψ;
  - hvp = JᵀWJ v;
  - diagonal;
  - scaling bounds the row sums of JᵀWJ.
- **W = 1:** the tangent, hvp, jacobian and scaling tapes equal a plain
  term's, word for word.
- **An explicit ½r² loss** reproduces the plain term: the loss to rounding,
  the gradient bit for bit.
- **Other cases:**
  - a per-residual list with `None`;
  - a W that depends on r;
  - `k.tau` changed by `set_consts` without a new pipeline;
  - capture and replay.
- **Masking:** a masked sample under ρ = ½(r − 1)² adds nothing to the loss,
  gradient, hvp or diagonal.
- **Errors:** a loss that does not depend on r, or returns the wrong thing,
  raises.

**rowsolve:**
- `Term(loss=...)`, passed through.
- The wrapped Gaussian and the cosine against vkjet's numpy oracle (copied
  into its tests), to float32 rounding.
- The phantom with raw wrapped rows (`--venc 0.308 --tau 0.25`, no
  pre-unwrap): score parity with vkjet, then τ annealing.
  - **Done (2026-10-09):** rowsolve puts 96.93% of the 12.7M lumen samples
    on the correct wrap branch, vkjet 96.72%, and matches or beats vkjet's
    correlations on every component but diastole's shell w (.140 against
    .154), in about vkjet's time (rowsolve README). τ annealing waits for a
    schedule hook in rowsolve's solve.

**Measured** with warm clocks (RTX 3090): the CFD phantom's data term, 2M
rows on the finest field (48, 54, 54, 86, 5), plain and with §1's wrapped
loss (τ = 0.25) on its residual, A and B interleaved, best of three:

| Pass | plain | wrapped | ratio |
|---|---|---|---|
| `gradient` | 98.79 ms | 98.83 ms | 1.000 |
| `hvp` | 98.87 ms | 98.96 ms | 1.001 |
| `diagonal` | 84.32 ms | 84.38 ms | 1.001 |
| `loss`, forward included | 14.46 ms | 14.45 ms | 1.000 |
| `loss`, reduction only | 0.023 ms | 0.031 ms | 1.31 |

- The forward tape grows from 24 to 56 words and the backward from 16 to
  53, with no measurable cost: the passes are bound by the walk.
- The hvp, diagonal and scaling tapes are the plain term's (W = 1).
- The reduction reads a second column per row: 8 µs.

**Build order:**
1. The tracer: the loss graph, ψ, W, the tape changes, the host tapes.
2. The saved layout and the loss pass's ρ column; the `Fit` docstrings and
   FIT.md.
3. The gsvk tests; the README.
4. rowsolve: the pass-through, the losses, the wrapped phantom.

## 8. Decisions

Ruled 2026-10-09: the recommendations, as written.
1. **Where ρ is given:** `Term(loss=...)`, one callable or a per-residual
   list (recommended). The alternative is inside the program,
   `ops.loss(r, f)` per returned residual. That keeps the loss next to its
   residual, but the program then returns a mix of residuals and losses.
2. **The default W:** 1, with an explicit `(ρ, W)` override (recommended,
   §3). The alternatives are ρ''(0) and the clipped generalised GN.
3. **ρ's normalisation:** documented, not enforced (recommended). ρ(0) = 0
   keeps the loss's precision, but gsvk cannot check it for every p and k.
4. **Saved state:** recompute ψ and W from r (recommended). Save them only if
   the measurement shows the recompute.
5. **Block losses** ρ(R) over a sample's residual vector: deferred. Examples
   are a rotation-invariant robust loss on the three momentum residuals, or
   Ceres's per-block loss. W would become a matrix per sample.
6. **Per-sample outputs:** `residuals()` keeps reading r. ψ and ρ per sample
   are not exposed in this version; the ALM gap may want them.
7. **The loss library** belongs to the client, rowsolve, not to gsvk
   (recommended). gsvk ships the primitive, and its tests carry a wrapped
   Gaussian as a case.
