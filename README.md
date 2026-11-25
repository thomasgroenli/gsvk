# gsvk

Programmable gather and scatter through tensor-product B-spline bases
(tpbs) on Vulkan, driven from Python. A program is a Python function,
traced once and compiled into the kernels as straight-line SPIR-V; the
kernels walk each sample's stencil, evaluate the bases, and gather from
or scatter into a coefficient grid. Around them: positions (encode,
sort), elementwise programs (`Map`), capture and replay, differentiation
of programs, and a host-side spline layer (knot vectors, spaces,
`x @ A @ c`, transfers between spaces).

The host side runs on [volkano](https://pypi.org/project/volkano/), a
pure-ctypes Vulkan binding. Nothing is compiled at install time: the
wheel ships prebuilt SPIR-V. The kernels began as genspline's tuned
Vulkan kernel and its C host (`gs/src/kernel_vulkan_tuned.c`).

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
# (stride 1, the identity table: table=None) unless you pass stride= / table=.
tpb = [gsvk.upload_basis(dev, pieces_x), gsvk.upload_basis(dev, pieces_y)]

x_enc  = dev.tensor(gsvk.pack_encoded(x))             # (n_samples, ndim) gsvk.ENCODED
primal = dev.tensor(grid)                              # (*extents, n_channels)
dual   = dev.zeros((n_samples, n_channels))

gsvk.evaluate(tpb, x_enc, primal, dual)            # dual    = A(x) primal
gsvk.spread(tpb, x_enc, primal, dual)                 # primal += Aᵀ(x) dual
values = dual.numpy()
```

`evaluate` and `spread` are the identity programs: a gsvk.Gather and a
gsvk.Scatter with one tpb, one component and every channel on its own.
Programs of your own run through the same kernels (below, and
docs/GATHER.md):

```python
A = gsvk.Gather(lambda E, k: [E[0][0]], components=1)   # the same as evaluate
A([tpb], x_enc, primal, [dual])
```

Encoded coordinates are `gsvk.ENCODED`: per sample and dim, the interval
index (int32) and the fraction across it (float32), kept apart so the
fraction has full float32 precision at any interval index (genspline's C
ABI stores one float32 `interval + frac`, which keeps 24 − log2(interval)
bits of the fraction). `gsvk.pack_encoded(x)` splits `interval + frac`
coordinates, in float64 if you have them; `gsvk.unpack_encoded` joins them.
A NaN fraction masks a sample: `evaluate` leaves its dual row as it
was, a gather writes zeros for its rows (`masked='keep'` leaves them), and a
scatter adds nothing for it. `encode` gives one to NaN world coordinates.

A gather writes its outputs (`evaluate(..., accumulate=True)` adds);
in a program of your own, read the output as an input too:
`gsvk.Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)` called with
`ins=[dual]`, `[dual]` as the output and `masked='keep'`. A scatter
**accumulates** into its output; `accumulate=False` overwrites it, the
clearing folded into the same submission. docs/GATHER.md has the rest.

Kernel calls return as soon as their work is queued. Reading a result
(`numpy()`) waits for exactly the work queued before it, so no explicit
synchronization is needed; `gsvk.wait_idle()` is for timing and teardown.
While the GPU is busy, up to four calls are handed to the driver in one
submission; `gsvk.flush()` submits queued work early (before long host-side
work, say) without waiting for it.

Sorting composes from three primitives:

```python
axes = [gsvk.upload_axis(dev, kv) for kv in knot_vectors]
gsvk.encode(axes, x_world, x_enc)                      # world → (interval, frac)
si = dev.zeros((n,), np.int32)
bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
gsvk.histogram(axes, x_enc, si, bo)                    # counting sort, composite key
gsvk.permute(x_enc, x_sorted, si)                      # x into sort order
gsvk.permute(dual, dual_sorted, si)                    # per-sample tensors too
gsvk.spread(tpb, x_sorted, grad, dual_sorted)          # grad += Aᵀ(x) dual
gsvk.evaluate(tpb, x_sorted, primal, dual_sorted)
gsvk.permute(dual_sorted, dual, si, inverse=True)      # back to the caller's order
```

`gsvk.sort_plan` keeps the sort: `plan.x_sorted`, `plan.sample_indices`
(the `si` above), and `update`, which re-sorts new positions into the same
tensors, so every recording cache stays warm:

```python
plan = gsvk.sort_plan(axes, x_world)                   # encode + histogram + permute
gsvk.permute(dual, dual_sorted, plan.sample_indices)
gsvk.spread(tpb, plan.x_sorted, grad, dual_sorted)     # grad += Aᵀ(x) dual
x_world.write(new_positions); plan.update(x_world)     # same shapes, new positions
```

### When sorting pays

A sort (encode, histogram, permute) cost 0.25–0.34 ms for 1e6 samples on
an RTX 3090. Per call, with 4 channels; "permuted" is a call on sorted
positions with the dual permuted in and out (measured with the former
gsvk.apply, which the identity programs match within ±10%, CORE.md §7.4):

| ms per call | unsorted | permuted | in sorted space |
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
  permutes cost; see the 1D, 1000-cell row.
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
gsvk.spread(tpb, plan.x_sorted, grad, r, accumulate=False)  # grad = Aᵀ r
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
Ms = M.sorted()                                       # the same matrix, positions sorted by cell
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
  reads NaN.
- **Sorting is explicit.** `M.sorted()` gives the same results, rows in the
  caller's order, with each call's rows permuted into and out of cell
  order. The adjoint then takes the grouped scatter; the forward gains only
  on large grids. Keep both matrices to choose per direction (`Ms.update`
  re-sorts; `Ms.plan` is the sort, for working in sorted space). RTX 3090,
  ms per call, 1e6 uniform random positions, 4 channels, cubic B-splines
  (`M.apply` / `M.T.apply`, overwriting):

  | | forward `M` | forward `Ms` | adjoint `M` | adjoint `Ms` | sort |
  |---|---:|---:|---:|---:|---:|
  | 1D, 1000 cells | 0.10 | 0.29 | 0.72 | 0.16 | 0.24 |
  | 1D, 1e5 cells | 0.61 | 0.30 | 0.99 | 0.19 | 0.30 |
  | 2D, 64² cells | 0.23 | 0.32 | 1.35 | 0.20 | 0.28 |
  | 3D, 16³ cells | 0.76 | 0.44 | 5.38 | 0.40 | 0.34 |
  | 3D, 64³ cells | 4.37 | 0.47 | 16.2 | 1.11 | 0.38 |

  "sort" is `Ms.update` (encode, histogram, permute).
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
- **`Kron`** runs one gather per axis, from axis 0 up; `K.tune(src)` times
  the other order too and keeps the faster (it pays on some restrictions).
  The first apply uploads, so it must come before any capture. At 48³×80
  with 3 channels a level transfers in 0.5–0.8 ms, about the time of a
  CSR axis-matrix implementation.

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

**Oracles.** Every kernel has a float64 oracle in `gsvk.reference` that
takes the call's own arguments, tensors or numpy arrays (a `Basis1D` may
hold arrays, a `Space`'s dims are bases), and returns what the call writes:

```python
want = gsvk.reference.gather(pde, tpbs, x_col, primal, [r], ins=[f])[0]
want = gsvk.reference.evaluate(tpb, x_enc, primal, dual)
```

**Differentiation** stays with the op set: `gsvk.vjp` and `gsvk.jvp` in any
program, and `gsvk.Derivatives(fn)` for a gather program's derivatives in a
later scatter that sees only what the gather stored (`D.saved`, the minimal
state). Least squares with per-residual losses, Gauss–Newton and BPX are
built on these by clients (docs/GATHER.md §3 lists a least-squares client's
calls).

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
acts as re-issuing the calls: it refreshes bases that changed, and a
client's own state follows through `before_replay` / `after_replay` hooks
(docs/CAPTURE.md):

```python
with dev.capture() as cg:                             # one CG solve
    for _ in range(24):
        tangent(tpbs, x, p, [y], ins=[saved])         # a gsvk.Gather
        product(tpbs, x, Ap, ins=[saved, y], accumulate=False)   # a gsvk.Scatter
        update([x, r, z], [x, r, p, Ap, d], k=S, at=slots)       # a gsvk.Map
        ...
cg.replay()                                           # the same calls, one submit
```

The `GSVK_*` environment variables override the tuning defaults
and a few runtime behaviours (async dispatch, the tensor pool, the
transfer queue). [docs/TUNING.md](docs/TUNING.md) §5 has the table, and
the rest of it the measurements behind each default and the driver-quirk
notes.

## Devices, tensors and errors

- **Devices.** `gsvk.devices()` lists `(index, name, type)`; `gsvk.device(i)`
  opens one (`$GSVK_DEVICE` without an argument). A `Device` has `index`,
  `name`, `type`, `props` (its `VkPhysicalDeviceProperties`), `sm_count`,
  `max_ssbo_bytes`, the features `has_atomic_float`, `has_push_descriptor`
  and `nan_preserve32`, `driver_info()`, and for interop its Vulkan handles
  `instance`, `phys`, `device`, `queue` and `queue_family` (gsvk owns them).
- **Tensors.** `dev.tensor(array)`, `dev.empty(shape, dtype)` and
  `dev.zeros(shape, dtype)` make device-local, row-major tensors of float32,
  int32 or `gsvk.ENCODED`. A `Tensor` has `shape`, `dtype`, `ndim`,
  `nbytes`, `strides`, `device`, `uid` (never reused) and `version` (counts
  the writes to it), and:
  - `numpy()` and `write(array)`: host transfers;
  - `zero()`, `fill(value)` and `copy_from(src)`: on the device, and
    recorded inside a capture;
  - `view(shape)`: the same allocation with another shape;
  - `free()`, `alive`, `aliases(other)`;
  - `read_only`: set it, and every kernel and transfer refuses to write it;
  - `buffer`: its `VkBuffer`, for interop.
- **Execution.** `dev.capture()`, `dev.capturing`, `dev.current_capture`;
  `dev.flush()` and `dev.wait_idle()`, or `gsvk.flush()` and
  `gsvk.wait_idle()` for every device; `dev.trim()` returns pooled memory,
  `gsvk.release()` the kernel caches, `dev.close()` and `gsvk.shutdown()`
  the devices.
- **Errors.** Everything gsvk raises on purpose is a `gsvk.GsError`:
  `InvalidError` (an argument, also a `ValueError`), `ShapeError` (shapes,
  ranks and layouts), `DeviceMismatchError`, `UnsupportedError` (a feature
  the device lacks) and `VulkanError`.

## Threads and multiple GPUs

- **One device, several threads.** Calls from any thread are safe. Each
  device serializes its host-side work under one lock, and the GPU runs
  everything in submission order on one timeline.
- **Waits and the device lock.** Transfers (`Tensor.numpy`, `write`, `zero`, `fill`,
  `copy_from`) and `wait_idle` wait outside the device lock, so a large
  `numpy()` in one thread does not stall another thread's kernel calls. On
  an RTX 3090, an async loop of forward calls (then `gsvk.apply`)
  went from 25–28k to 56–60k calls/s next to a thread reading 16 MB in a
  loop.
- **Sync mode.** With `GSVK_ASYNC=0`, kernel calls wait under the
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

## Runtime behaviour

- **Asynchronous by default, no `stream` argument.** Kernel calls return once
  their work is submitted. `GSVK_ASYNC=0` waits for the GPU after
  every call. Reads need no `wait_idle()` in either mode (next bullet). A
  GPU error such as device loss surfaces at the next call that waits rather
  than at the call that caused it.
- **Submissions are ordered.** Each submission on a device, including tensor
  transfers, waits on the previous one's timeline value, so a transfer sees
  every kernel call before it, with a full memory dependency.
- **Recording cache.** A call's recording is replayed while its tensors and
  arguments are the same. The key is per-allocation tensor ids (never
  reused), not `VkBuffer` handles, which the driver can recycle, and
  includes every basis tensor: swapping in a different basis with the same
  shapes re-records (`RecordingCache.test_swapped_basis_tensors_rerecord`).
- **Aligned table sub-range.** For ndim > 1, the table region of the
  concat buffer starts at a multiple of `minStorageBufferOffsetAlignment`,
  as the spec requires.
- **Pooled tensor memory.** Tensors are carved from a caching allocator
  (`gsvk/_pool.py`) instead of one `vkAllocateMemory` each, which cost
  0.4–1 ms of host time per allocation or free on NVIDIA. Up to 1 MiB they
  are sub-allocated from 32 MiB blocks; above that, freed allocations are
  cached by size class, up to 256 MiB. Memory is reused once the GPU is done
  with the old tensor, so `dev.empty()` can hold stale data from earlier
  tensors in the same process. `dev.trim()` returns cached memory to the
  driver, and `GSVK_POOL=0` allocates per tensor as before.
- **Dispatch-size check.** Encode-family dispatches that would exceed
  `maxComputeWorkGroupCount[0]` raise instead of submitting.
- **Device requirements.** Vulkan 1.2 with timeline semaphores, std430
  uniform buffers and `VK_KHR_push_descriptor`, which every kernel needs
  (without it they raise `UnsupportedError`;
  `GSVK_FORCE_NO_PUSH_DESCRIPTOR` behaves as such a device). Float
  atomics and subgroup operations are used where present (TUNING §4).

## Layout

```
gsvk/__init__.py   public API
gsvk/device.py     instance and device registry, Device (queue, timeline, transfers,
                   locks, graveyard), Tensor
gsvk/errors.py     the exception types
gsvk/encoded.py    ENCODED, pack_encoded, unpack_encoded
gsvk/kernel.py     public encode / histogram / permute / flush / wait_idle / release
gsvk/_kernel.py    Kernel: what every kernel shares (command pool, pipeline cache, recording
                   claim / commit and Kernel.run, concat cache, captures)
gsvk/_encode.py    the encode family's device side (pipelines, histogram scratch, rings)
gsvk/order.py      order_stats / OrderStats: sample-order statistics (docs/ORDER.md)
gsvk/_orderkernel.py order statistics' device side
gsvk/_pipeline.py  shader modules (chosen by declared subgroup ops), PipelineSlot,
                   pipeline disk cache and statistics
gsvk/_ring.py      RingSlot, kernel-wide scratch, prebound commands, barriers
gsvk/_abi.py       meta layouts, bindings, spec-constant order (checked by tests/test_abi.py)
gsvk/_pool.py      caching tensor allocator
gsvk/sortplan.py   sort_plan / SortPlan
gsvk/gather.py     Gather / Scatter: programmable gather and scatter through tpbs (docs/GATHER.md)
gsvk/_launch.py    a Gather / Scatter call: validation, call caches, launch planning, recording
gsvk/_progkernel.py gather / scatter device side: modules, limits, ring, timestamps, order cache
gsvk/_args.py      call arguments every program kernel validates alike (tensors, scalars)
gsvk/ad.py         vjp, jvp, Derivatives: differentiation of programs
gsvk/_program.py   tracing a program: the proxies its function sees, its leaves by name
gsvk/_trace.py     programs: the graph, tapes, the float64 evaluator
gsvk/identity.py   evaluate, spread: the identity programs (one tpb, K = 1)
gsvk/map.py        Map: traced programs over aligned tensors, with reductions (docs/MAP.md)
gsvk/_mapkernel.py map pipelines, partials and recordings per device
gsvk/_spirv.py     programs written into the gather, scatter and map modules as straight-line SPIR-V,
                   with the spec constants a program fixes made constants
gsvk/ops.py        the program language's functions
gsvk/capture.py    Capture: calls recorded into one command buffer and replayed (docs/CAPTURE.md)
gsvk/knobs.py      GSVK_* env knobs and the default pickers
gsvk/validate.py   input validation of the encode family and of tpbs
gsvk/basis.py      Axis, Basis1D, the identity tables the kernels bind, bucket_count
gsvk/reference.py  float64 oracles, one per kernel, on the kernel's own arguments; the builder oracles
gsvk/_reference_builders.py  scalar builder oracles: bspline, ispline, dx, integral
gsvk/knot_vector.py KnotVector: knots and boundaries; encode is the oracle of gsvk.encode
gsvk/space.py      Space1D, Space: the contract, per-device uploads, dx, integral (docs/SPACES.md)
gsvk/builders.py   bspline, ispline: vectorized builders
gsvk/spline.py     SpaceMatrix, Spline: the x @ A @ c notation
gsvk/transfers.py  AxisMatrix, prolongation, projection, Kron (docs/TRANSFERS.md)
gsvk/_vk.py        volkano glue (result checks, pNext, raw entry points)
gsvk/shaders/      GLSL sources: the gather and scatter, their shared includes, the encode family, map
gsvk/shaders/spirv/  committed SPIR-V builds (scatter: _grp and _nosg, each also _af); scripts/build_shaders.py writes them
scripts/build_shaders.py   GLSL → SPIR-V (glslangValidator 16.5 from $GLSLANG or PATH)
scripts/pipeline_stats.py  per-variant registers / shared memory / spill, compile-only
bench/bench_evaluate.py      evaluate / spread, steady state: wall, GPU time, overhead (--mode, --json)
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
python bench/bench_evaluate.py --device 0 --ndim 4 --mode sync async  # wall + GPU columns
python bench/bench_host.py --device 0                              # host cost only
```

Shaders compile with `-V --target-env vulkan1.2`. The gather and the
scatter share their walk through `#include`. The gather needs no subgroup or
atomic capability and has one build; the scatter has two, the grouped
`_grp` and `-DNO_SUBGROUP` (`_nosg`), each also with `-DUSE_ATOMIC_FLOAT`
(`_af`); `scripts/build_shaders.py` lists them. glslang 16.5 (conda-forge `glslang=16.5.0`) reproduces the
committed SPIR-V byte for byte, which `tests/test_shaders.py` checks; 15.1
builds `scan_add` differently. CI (`.github/workflows/ci.yml`) runs
ruff and the suite on lavapipe with Python 3.14 (`requires-python` is
3.10, which the code parses on but CI no longer runs).
