# gsvk

genspline's tuned Vulkan spline kernel (`vulkan_tuned`), driven from
Python. The GLSL shaders started as the C kernel's and have since been
reworked (docs/TUNING.md §2.4, §2.5, §8). The host side
(device setup, pipeline variants, ring slots, recording cache,
timeline-semaphore dispatch) is a port of `gs/src/kernel_vulkan_tuned.c`
onto [volkano](https://pypi.org/project/volkano/), a pure-ctypes Vulkan
binding. Nothing is compiled at install time: the wheel ships
prebuilt SPIR-V.

```sh
pip install -e .          # deps: volkano, numpy; needs a Vulkan 1.2 driver
```

## Usage

```python
import numpy as np
import gsvk

dev = gsvk.device(0)                                   # or $GSVK_DEVICE
print(gsvk.devices())                                  # [(index, name, type), ...]

# Basis: (coef_period, order, degp1) polynomial pieces, LOOKBACK addressing
# (stride 1, identity table) unless you pass stride= / table=.
tpb = [gsvk.upload_basis(dev, coefs_x), gsvk.upload_basis(dev, coefs_y)]

x_enc  = dev.tensor(gsvk.pack_encoded(x))             # (n_samples, ndim) gsvk.ENCODED
primal = dev.tensor(grid)                              # (*extents, n_channels)
dual   = dev.zeros((n_samples, n_channels))

# The identity programs: one tpb, K = 1 component, every channel a group.
A  = gsvk.Gather(lambda E, k: [E[0][0]], components=1)
AT = gsvk.Scatter(lambda d, k: {(0, 0): d[0]}, components=1)
A([tpb], x_enc, primal, [dual])                        # dual    = A(x) primal
AT([tpb], x_enc, primal, ins=[dual])                   # primal += Aᵀ(x) dual
values = dual.numpy()
```

Encoded coordinates are `gsvk.ENCODED`: per sample and dim, the interval
index (int32) and the fraction across it (float32), kept apart so the
fraction has full float32 precision at any interval index (genspline's C
ABI stores one float32 `interval + frac`, which keeps 24 − log2(interval)
bits of the fraction). `gsvk.pack_encoded(x)` splits `interval + frac`
coordinates, in float64 if you have them; `gsvk.unpack_encoded` joins them.
A NaN fraction masks a sample: the gather writes zeros for its rows
(`masked='keep'` leaves them as they were) and the scatter adds nothing for
it. `encode` gives one to NaN world coordinates.

A gather writes its outputs; to add into one, read it as an input too:
`gsvk.Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)` called with
`ins=[dual]`, `[dual]` as the output and `masked='keep'`. A scatter
**accumulates** into its output; `accumulate=False` overwrites it, the
clearing folded into the same submission. gsvk.apply, the kernel these
replaced, is gone (docs/CORE.md §7.4); docs/GATHER.md has the rest.

Kernel calls return as soon as their work is queued. Reading a result
(`numpy()`) waits for exactly the work queued before it, so no explicit
synchronization is needed; `gsvk.wait_idle()` is for timing and teardown.
While the GPU is busy, up to four calls are handed to the driver in one
submission; `gsvk.flush()` submits queued work early (before long host-side
work, say) without waiting for it.

The sort-layout fast path composes the same way as the C ABI:

```python
axes = [gsvk.upload_axis(dev, kv) for kv in knot_vectors]
gsvk.encode(axes, x_world, x_enc)                      # world → (interval, frac)
si = dev.zeros((n,), np.int32)
bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
gsvk.histogram(axes, x_enc, si, bo)                    # counting sort, composite key
gsvk.permute(x_enc, x_sorted, si)                      # gather into sort order
A([tpb], x_sorted, primal, [dual_sorted])
gsvk.permute(dual_sorted, dual, si, inverse=True)      # scatter back (forward only)
```

`gsvk.sort_plan` packages this. It sorts once and then applies with duals
in your own sample order, doing the permutes itself. `update` re-sorts new
positions into the same tensors, so every recording cache stays warm:

```python
plan = gsvk.sort_plan(axes, x_world)                   # encode + histogram + permute
plan.apply(tpb, primal, dual)                          # dual   += A(x) primal
plan.apply(tpb, grad, dual, adjoint=True)              # grad   += Aᵀ(x) dual
x_world.write(new_positions); plan.update(x_world)     # same shapes, new positions
```

### When sorting pays

A sort (encode, histogram, permute) cost 0.25–0.34 ms for 1e6 samples on
an RTX 3090. Per call, with 4 channels (measured with gsvk.apply, which
the identity programs match within ±10%, CORE.md §7.4):

| ms per call | unsorted | `plan.apply` | in sorted space |
|---|---:|---:|---:|
| 1D forward, 1000 cells | 0.13 | 0.33 | 0.07 |
| 1D adjoint, 1000 cells | 0.86 | 0.19 | 0.07 |
| 1D forward, 1e5 cells | 0.61 | 0.34 | 0.08 |
| 2D adjoint, 64² cells | 1.11 | 0.29 | 0.17 |
| 3D forward, 16³ cells | 1.11 | 0.67 | 0.39 |
| 3D adjoint, 16³ cells | 4.50 | 0.89 | 0.71 |

- **The adjoint:** sort. Sorted samples take the grouped scatter
  (docs/TUNING.md §1.11), and one or two calls repay the sort.
- **Forward on a small grid:** sort only if you keep the duals in sorted
  order (next section). The locality gain there is smaller than the two
  permutes `plan.apply` adds; see the 1D, 1000-cell row.
- **Large grids and repeated calls with the same positions** repay the sort
  in both directions.

### Working in sorted space

Iterative solvers can keep every per-sample vector in sorted order and
skip the permutes. Pass `plan.x_sorted` to the gather and scatter directly:

```python
Ab = gsvk.Gather(lambda E, b, k: [E[0][0] - b[0]], components=1)
b_s, r = dev.empty(b.shape), dev.empty(b.shape)
gsvk.permute(b, b_s, plan.sample_indices)              # b, once, in sorted order
Ab([tpb], plan.x_sorted, p, [r], ins=[b_s])            # r = A p - b     (sorted)
AT([tpb], plan.x_sorted, grad, ins=[r], accumulate=False)   # grad = Aᵀ r
```

Results agree with the unsorted computation to float32 rounding.

### Spaces

`gsvk.Space` builds the bases and axes from knot vectors, and `@` binds
them to positions (docs/SPACES.md):

```python
KV = gsvk.KnotVector
clamped = KV(ty).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1)
A = gsvk.Space([gsvk.bspline(KV(tx), 4),              # periodic cubic
                gsvk.bspline(clamped, 4)])            # clamped, a saturation coefficient per side
c = dev.tensor(coefs)                                 # (*A.shape, n_channels)
M = x_world @ A                                       # encode once (float32 Tensor (n, ndim))
y = M @ c                                             # f(x): a new tensor
g = M.T @ r                                           # Aᵀ(x) r: a new tensor
M.apply(c, d)                                         # d += f(x)
gx = M.dx(0) @ c                                      # ∂f/∂x₀ on the same encoded positions
f = A @ c; y = x_eval @ f                             # one-shot evaluation; x_eval may be numpy
axes, tpb = A.on(dev)                                 # what encode, Gather and Scatter take
```

- **Boundaries are the knot vector's.** Plain knots are periodic;
  `left_pad` / `right_pad` repeat an end knot (clamped pieces); ±∞ ghosts
  (`left_pad_inf` / `right_pad_inf`) add saturation. SPACES.md §4.2 has
  what each recipe computes outside the knots.
- **Builders.** `gsvk.bspline(kv, order)` and `gsvk.ispline(kv, order,
  bias, continuity)` return a `gsvk.Space1D`: every interval of the knot
  vector gets pieces, with identity addressing. A `Space1D(kv, pieces,
  table, stride, extent)` built directly covers anything else (DG, dilated
  tables, shared patches); its construction checks the layout against the
  knot vector.
- **Calculus.** `A.dx(d, k)` keeps the knot vectors, so a derivative shares
  the encoded positions. `A.integral(d)` returns the antiderivative space
  and a coefficient transform, which raises where the spline has no
  antiderivative in that space (SPACES.md §3.2).
- **`@` allocates** and costs ~150 µs of host time per call at small sizes;
  loops should use `M.apply` / `M.T.apply` or a capture. A masked position
  reads NaN. This version does not sort, so `M.T @ r` runs the unsorted
  adjoint ("When sorting pays").
- **Oracles.** `gsvk.reference.bspline`, `ispline`, `dx` and `integral` are
  genspline's scalar builders, ported with fixes to their numerics
  (SPACES.md §6).

### Transfers

Primitives for multilevel methods between spaces; the method itself (levels,
a BPX preconditioner, CG) is a client (docs/TRANSFERS.md):

```python
coarse = gsvk.Space([gsvk.bspline(kv, 4) for kv in kvs])            # a level
fine = gsvk.Space([gsvk.bspline(kv.refine(), 4) for kv in kvs])     # nested by construction
P = gsvk.prolongation(coarse, fine)          # a Kron: one exact AxisMatrix per axis
y = P @ c                                    # (*fine.shape, n_ch): the same spline
P.T.apply(r, g, accumulate=False)            # restriction (gathers)
Q = gsvk.projection(fine, I_fine)            # L2, for any pair (non-nested too)
P_I = gsvk.Kron([q.prune(0.02) @ p for q, p in zip(Q.mats, P.mats)])   # into an I-spline space
v = r.view((n, n_ch))                        # one allocation, another shape
```

- **`AxisMatrix`** is a sparse operator along one axis: `T`, `@`, `prune`,
  `dense`.
- **`prolongation`** is built from the pieces for any layout and raises
  unless the coarse space lies in the fine one. **`projection`** works for
  any pair; on a ghost interval it keeps the source's constant.
- **`Kron`** runs one gather per axis. Its pass order is measured on the
  first `K.apply`, which must come before any capture. At 48³×80 with 3 channels
  a level transfers in 0.5–0.8 ms, about vkjet's `axis_csr`.

### Programmable gather and scatter

`gsvk.Gather` and `gsvk.Scatter` run a program per sample through tpbs
(docs/GATHER.md). A program is a Python function of its tpbs' values
`E[j][c]`, per-sample inputs `p[i]` and scalars `k.name`, compiled into the
kernels as straight-line code:

```python
pde = gsvk.Gather(lambda E, p, k: [E[0][0] + E[1][0] - p[0]], components=1)
pde([Bxx_tpb, Byy_tpb], x_col, primal, [r], ins=[f])        # r = u_xx + u_yy - f
back = gsvk.Scatter(lambda r, k: {(0, 0): r[0], (1, 0): r[0]}, components=1)
back([Bxx_tpb, Byy_tpb], x_col, g, ins=[r])                 # g += A^T r
```

A program's N tpbs share one walk over the combos: 0.32–0.33× the cost of
N separate forward and adjoint applies at N = 4, and 0.23–0.25× for 3D
Navier–Stokes (TUNING §9).

**Differentiation** stays with the op set: `gsvk.vjp` and `gsvk.jvp` in any
program, and `gsvk.Derivatives(fn)` for a gather program's derivatives in a
later scatter that sees only what the gather stored (`D.saved`, the minimal
state). Least squares with per-residual losses, Gauss–Newton and BPX are
built on these in rowsolve (`rowsolve.Fit`; its docs/FIT.md and LOSS.md).

### Vector programs

`gsvk.Map` runs a program in the same language element by element over
float32 tensors of one length, with an optional sum, max or min in the same
pass. Scalars are read from a GPU tensor when the call runs, so a solver's
step lengths never visit the host (docs/MAP.md):

```python
S = dev.zeros((8,))
axpy = gsvk.Map(lambda x, y, k: [y + k.alpha * x], k=('alpha',))
axpy([y], [x, y], k=S, at={'alpha': 2})               # y += S[2] x
dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
dot([], [p, ap], k=S, at={'out': 3})                  # S[3] = sum p ap (double-float)
```

### Capture and replay

`dev.capture()` records a block of calls into one command buffer, run when
the block exits; `replay()` issues them again in one submission. A replay
acts as re-issuing the calls: it relinearises a fit whose inputs moved, and
refreshes bases that changed (docs/CAPTURE.md):

```python
with dev.capture() as cg:                             # one CG solve
    for _ in range(24):
        fit.hvp(p, Ap, accumulate=False)
        update([x, r, z], [x, r, p, Ap, d], k=S, at=slots)
        ...
cg.replay()                                           # the same calls, one submit
```

| C ABI (`gs_kernel_vtable`)         | gsvk                                                  |
|------------------------------------|-------------------------------------------------------|
| `gs_axis` / `gs_axes`              | `gsvk.Axis` / a list of them                          |
| `gs_basis_1d` / `gs_tpb`           | `gsvk.Basis1D` / a list of them                       |
| `ntm_tensor` on the Vulkan platform| `gsvk.Tensor` (device-local, float32, int32 or ENCODED) |
| `apply`                            | the identity `gsvk.Gather` / `gsvk.Scatter` (above)    |
| `encode`, `histogram`, `permute`   | same names, module-level functions                    |
| `wait_idle`, `release`             | `gsvk.wait_idle()`, `gsvk.release()`                  |
| (none)                             | `gsvk.flush()`: submit queued work without waiting    |
| `gs_encode_host`, cpu_naive        | `gsvk.KnotVector.encode` (the encode oracle), `gsvk.reference.apply` (numpy oracle) |
| genspline `compute_bspline`, `compute_ispline`, `Basis.dx`, `Basis.integral` | `gsvk.bspline`, `gsvk.ispline`, `Space1D.dx`, `Space1D.integral`; scalar oracles in `gsvk.reference` |
| genspline `Matrix` / `BoundMatrix` | `x @ A` (`gsvk.SpaceMatrix`), `A @ c` (`gsvk.Spline`)  |
| `NTM_ERR_NDIM` / `_SHAPE` / `_INVALID` / `_DEVICE_MISMATCH` | `NdimError` / `ShapeError` / `InvalidError` / `DeviceMismatchError` |

Every `GS_VK_TUNED_*` knob from the C kernel works under the same name,
with the same default except `GS_VK_TUNED_ASYNC` (on here; see below).
[docs/TUNING.md](docs/TUNING.md) has the table, the measurements behind
each default, and the driver-quirk notes.

## Threads and multiple GPUs

- **One device, several threads.** Calls from any thread are safe. Each
  device serializes its host-side work under one lock, and the GPU runs
  everything in submission order on one timeline.
- **Waits and the device lock.** Transfers (`Tensor.numpy`, `write`, `zero`, `fill_`,
  `copy_`) and `wait_idle` wait outside the device lock, so a large
  `numpy()` in one thread does not stall another thread's kernel calls. On
  an RTX 3090, an async loop of gsvk.apply calls went from 25–28k to 56–60k calls/s
  next to a thread reading 16 MB in a loop.
- **Sync mode.** With `GS_VK_TUNED_ASYNC=0`, kernel calls wait under the
  lock. With two threads, waiting outside it measured 0–26% slower for
  30–40 µs calls, and neither reliably better nor worse for longer ones.
- **Freeing tensors.** Dropping or freeing a tensor never waits for the
  device lock or the GPU. Its memory is reclaimed once the GPU has finished
  with it.
- **Several GPUs.** Use one thread per device and call `gsvk.wait_idle(dev)`
  with the device: `gsvk.wait_idle()` with no argument drains every device.
- **The GIL.** A CPU-bound Python thread in the same process holds the GIL
  for up to the switch interval (5 ms) between the submitting thread's
  calls. That made sync calls 31–73× slower in the audit.
  `sys.setswitchinterval(1e-4)` restores most of the rate.

## Differences from the C kernel

- **Asynchronous by default, no `stream` argument.** Kernel calls return once
  their work is submitted; the C kernel waits for the GPU after every call.
  `GS_VK_TUNED_ASYNC=0` restores that. Reads need no `wait_idle()` in either
  mode (next bullet). A GPU error such as device loss surfaces at the next
  call that waits rather than at the call that caused it.
- **Submissions are ordered.** Each submission on a device, including tensor
  transfers, waits on the previous one's timeline value, so a transfer sees
  every kernel call before it. This also closes an ordering gap the C
  kernel's async mode left open: back-to-back submissions had no memory
  dependency between them.
- **Recording-cache key.** For ndim > 1 the C signature omitted the per-dim
  coefficient and table source tensors. Swapping in a different basis with
  the same shapes replayed stale copies (reproduced: 0.75 relative error).
  gsvk keys on per-allocation tensor ids instead of `VkBuffer` handles, which
  the driver can recycle, and includes the sources.
  `RecordingCache.test_swapped_basis_tensors_rerecord` covers this.
- **Aligned table sub-range.** For ndim > 1, the table region of the
  concat buffer starts at a multiple of `minStorageBufferOffsetAlignment`.
  The C kernel bound it at the raw end of the coefs, which violates the
  spec. NVIDIA and llvmpipe tolerate it today.
- **Pooled tensor memory.** Tensors are carved from a caching allocator
  (`gsvk/_pool.py`) instead of one `vkAllocateMemory` each, which cost
  0.4–1 ms of host time per allocation or free on NVIDIA. Up to 1 MiB they
  are sub-allocated from 32 MiB blocks; above that, freed allocations are
  cached by size class, up to 256 MiB. Memory is reused once the GPU is done
  with the old tensor, so `dev.empty()` can hold stale data from earlier
  tensors in the same process. `dev.trim()` returns cached memory to the
  driver, and `GS_VK_TUNED_POOL=0` allocates per tensor as before.
- **Dispatch-size check.** Encode-family dispatches that would exceed
  `maxComputeWorkGroupCount[0]` raise instead of submitting.
- **`GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR`** is new. It behaves as a device
  without push descriptors, which the gather, the scatter and the encode
  family need.
- Device/extension setup (ntm's `platform_vulkan.c`) lives in
  `gsvk/device.py`. The probed extensions and features are the same:
  timeline semaphores, std430 UBOs, atomic float, push descriptors (the
  performance query went with apply's profiler).

## Layout

```
gsvk/__init__.py   public API
gsvk/device.py     instance and device registry, Device (queue, timeline, transfers,
                   locks, graveyard), Tensor
gsvk/kernel.py     public encode / histogram / permute / flush / wait_idle / release
gsvk/_kernel.py    Kernel: recording and concat caches, order statistics, the scatter's build
gsvk/_pipeline.py  shader modules (chosen by declared subgroup ops), PipelineSlot,
                   pipeline disk cache and statistics
gsvk/_ring.py      RingSlot, kernel-wide scratch, prebound commands, barriers
gsvk/_abi.py       meta layouts, bindings, spec-constant order (checked by tests/test_abi.py)
gsvk/_pool.py      caching tensor allocator
gsvk/sortplan.py   sort_plan / SortPlan
gsvk/gather.py     Gather / Scatter: programmable gather and scatter through tpbs (docs/GATHER.md)
gsvk/ad.py         vjp, jvp, Derivatives: differentiation of programs
gsvk/_trace.py     programs: the graph, tapes, the float64 evaluator
gsvk/_progkernel.py gather / scatter pipelines and recordings per device
gsvk/_identity.py  the identity programs (one tpb, K = 1), as SortPlan runs them
gsvk/map.py        Map: traced programs over aligned tensors, with reductions (docs/MAP.md)
gsvk/_mapkernel.py map pipelines, partials and recordings per device
gsvk/_spirv.py     programs written into the gather, scatter and map modules as straight-line SPIR-V
gsvk/ops.py        the program language's functions
gsvk/capture.py    Capture: calls recorded into one command buffer and replayed (docs/CAPTURE.md)
gsvk/knobs.py      GS_VK_TUNED_* env knobs and the default pickers
gsvk/validate.py   gs_validate port
gsvk/basis.py      Axis, Basis1D, identity tables, bucket_count
gsvk/reference.py  float64 oracles: A(x) (apply, cpu_naive), gather, scatter; the builder oracles
gsvk/_reference_builders.py  scalar builder oracles: bspline, ispline, dx, integral
gsvk/knot_vector.py KnotVector: knots and boundaries; encode is the oracle of gsvk.encode
gsvk/space.py      Space1D, Space: the contract, per-device uploads, dx, integral (docs/SPACES.md)
gsvk/builders.py   bspline, ispline: vectorized builders
gsvk/spline.py     SpaceMatrix, Spline: the x @ A @ c notation
gsvk/transfers.py  AxisMatrix, prolongation, projection, Kron (docs/TRANSFERS.md)
gsvk/_vk.py        volkano glue (result checks, pNext, raw entry points)
gsvk/shaders/      GLSL sources: the gather and scatter, their shared includes, the encode family, map
gsvk/shaders/spirv/  committed SPIR-V builds (scatter: plain, _af, _nosg, _grp); scripts/build_shaders.py writes them
scripts/build_shaders.py   GLSL → SPIR-V (glslangValidator 16.5 from $GLSLANG or PATH)
scripts/pipeline_stats.py  per-variant registers / shared memory / spill, compile-only
bench/bench_apply.py       the identity programs, steady state: wall, GPU time, overhead (--mode, --json)
bench/bench_host.py        per-call host cost with the GPU stubbed out
bench/bench_map.py         gsvk.Map against vkCmdCopyBuffer (docs/MAP.md §4)
bench/bench_capture.py     a CG solve issued call by call against replayed (docs/CAPTURE.md §4)
tests/                     unittest suite; GSVK_TEST_DEVICE picks the device
```

## Development

```sh
python -m unittest discover tests                      # device $GSVK_TEST_DEVICE (default 0)
GSVK_TEST_DEVICE=3 python -m unittest discover tests   # e.g. llvmpipe
GLSLANG=/path/to/glslangValidator python scripts/build_shaders.py   # after editing GLSL
python bench/bench_apply.py --device 0 --ndim 4 --mode sync async   # wall + GPU columns
python bench/bench_host.py --device 0                              # host cost only
```

Shaders compile with `-V --target-env vulkan1.2`. The gather and the
scatter share their walk through `#include`. The gather needs no subgroup or
atomic capability and has one build; the scatter also builds with
`-DUSE_ATOMIC_FLOAT` (`_af`), `-DNO_SUBGROUP` (`_nosg`) and `-DSG_GROUP`
(`_grp`), and in their combinations; `scripts/build_shaders.py` lists them. glslang 16.5 (conda-forge `glslang=16.5.0`) reproduces the
committed SPIR-V byte for byte, which `tests/test_shaders.py` checks; 15.1
builds `kernel_scan_add` differently. CI (`.github/workflows/ci.yml`) runs
ruff and the suite on lavapipe with Python 3.10 and 3.14.
