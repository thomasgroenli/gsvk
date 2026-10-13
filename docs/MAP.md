# gsvk.Map — traced programs over aligned tensors

`gsvk.Map` runs a program element by element over float32 tensors of one
length, with an optional reduction in the same pass. It is the vector layer
a solver needs around gsvk's operators: CG's updates and dot products, a
preconditioner's diagonal scaling, line-search candidates, norms. Scalars
such as a step length are read from a GPU tensor when the call runs, so a
solver's scalars stay on the device.

## 1. Usage

```python
import gsvk
from gsvk import ops

S = dev.zeros((8,))                                   # the scalars, in a float32 tensor

axpy = gsvk.Map(lambda x, y, k: [y + k.alpha * x], k=('alpha',))
axpy([y], [x, y], k=S, at={'alpha': 2})               # y = y + S[2] x

dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
dot([], [p, ap], k=S, at={'out': 3})                  # S[3] = sum p * ap

def cg_update(r, ap, d, k):                           # one pass of preconditioned CG
    alpha = ops.where(k.pap > 0, k.rz / k.pap, 0.0)   # the step length, computed per element
    r1 = r - alpha * ap
    z = r1 / (d + k.mu)
    return [r1, z], r1 * z                            # outputs, then the value summed
step = gsvk.Map(cg_update, k=('rz', 'pap', 'mu', 'rzn'), sum='rzn')
step([r, z], [r, ap, d], k=S, at={'rz': 0, 'pap': 3, 'mu': 5, 'rzn': 1})
```

- **`Map(fn, k=(), sum=None, max=None, min=None)`** traces `fn` once and
  compiles it.
  - `fn(x_0, ..., x_{n-1}, k)` takes one traced value per input (its
    element i), then `k`. It returns a list of the outputs' values at
    element i.
  - `k` names the scalars the program may read as `k.name` (at most 16).
  - With `sum=`, `max=` or `min=` naming one of those scalars, `fn` returns
    `(outputs, value)`. The call writes the reduction of `value` over every
    element to that scalar. The outputs list may be empty.
  - `sum=('hi', 'lo')` names two scalars and writes the sum's double-float
    pair: `hi` the float32 sum (what `sum='hi'` writes), `lo` the rest, so
    `hi + lo` in float64 is the sum to about float64's accuracy over the
    float32 values. A loss compared across steps needs it: the decrease
    near convergence is below float32's resolution of the loss.
- **`m(outs, ins, k=None, at=None)`** runs the program.
  - `outs` and `ins` are lists of tensors.
  - `k` is a float32 tensor of any shape. `at` maps every scalar name to an
    element of `k` (flat index).
  - The call returns once the work is queued, like `apply`. Reading a
    tensor (`numpy()`) waits.

The program language is the gather's (GATHER.md §2): `+ - * /`, `**`, unary minus,
`abs`, `round`, comparisons for `ops.where`, and the functions of `gsvk.ops`.
The semantics are the same too: IEEE NaN, hardware `sin`, `cos` and `log`.
Python numbers are compiled in. Scalars are not, so one compiled program
serves every value and every slot assignment.

## 2. Semantics

- **Elements pair up in memory order.** Every input and output is float32
  with the same number of elements, whatever their shapes: an `(n, 3)`
  tensor pairs with a `(3n,)` one.
- **An output may also be an input.** Each distinct tensor of a call gets
  one binding, so `y` in `axpy([y], [x, y])` is one variable, and element i
  is read before it is written. Swaps (`lambda a, b, k: [b, a]` on
  `([a, b], [a, b])`) work. Outputs must be distinct.
- **Scalars are read when the call runs.** A recorded call replayed after
  `S` changed sees the new values. The program may read the scalar its
  reduction writes: it reads the old value.
- **`k` is not an output.** Every element reads the scalars, so writing `k`
  element by element would race. A reduction writes its scalar after every
  element has been read.
- **The sum is double-float.** It adds (hi, lo) float pairs with TwoSum,
  for about float64's accuracy over the float32 values, and writes hi + lo
  rounded to float32, or with `sum=('hi', 'lo')` the pair. One large value next to many small ones, or ±1e8 pairs
  around small values, keeps the small ones.
- **Reductions are deterministic.** The order of every addition is fixed by
  the element count alone: each lane folds its elements in order, each
  workgroup its lanes in a fixed tree, and the last workgroup to finish
  folds the partials in order. There are no float atomics, and the grid cap
  is the same on every device. The same values give the same bits on every
  run.
- **max and min propagate NaN**, as `ops.max` / `ops.min`: one NaN element
  gives NaN.
- **Over no elements** a sum is 0, a max −inf and a min +inf. A call with
  no elements and no reduction does nothing.
- **Versions.** Outputs' versions are bumped, and `k`'s with a reduction.
  A client tracking versions (rowsolve's Fit, say) sees a Map's write, as
  any gsvk write.

## 3. How a call runs

`kernel_map.comp.glsl` is one module with a stub, `map_prog(i, K, red)`.
gsvk/_spirv.py replaces the stub's body with the program's tape as
straight-line SPIR-V, as for a gather (TUNING §9.2), for one assignment of
the call's tensors to bindings (T0–T15). Modules are cached by content, so
Maps with the same program share a pipeline. The reduction kind is a spec
constant.

- Each invocation loads its K[j] = S[kmap[j]] once, then walks its elements
  with a grid stride.
- Without a reduction the grid is one invocation per element, up to
  `max_workgroups`.
- With a reduction the grid is capped at 1024 workgroups of 256 lanes.
  Each workgroup folds its lanes in shared memory and writes a (hi, lo)
  partial. A counter picks the last workgroup to finish, which folds the
  partials and writes `S[slot]`, then resets the counter. Partials and
  counter live in one gsvk-owned buffer per device; submissions are ordered
  by the timeline, so calls never share it.
- Recordings are cached per (Map, tensors, `k`, `at`) in a 16-slot LRU per
  device. A repeated call resubmits its recording.

## 4. Measured

`bench/bench_map.py`, RTX 3090 (peak 936 GB/s) and RTX A6000 (768 GB/s), warm, async. Each value is the wall
time per call over many calls (`vkCmdCopyBuffer` is `dev.copy`). GB/s counts
each tensor read or written once.

| n | | copy | axpy | dot | max\|x\| | CG update + dot (5 tensors) | `vkCmdCopyBuffer` |
|---|---|---|---|---|---|---|---|
| 2²⁰ | 3090 | 19 µs | 22 µs | 24 µs | 16 µs | 38 µs | 26 µs |
| 2²⁴ | 3090 | 166 µs, 808 GB/s | 244 µs, 826 | 177 µs, 758 | 105 µs | 429 µs, 782 | 184 µs |
| 2²⁶ | 3090 | 628 µs, 854 GB/s | 938 µs, 859 | 662 µs, 811 | 373 µs | 1720 µs, 780 | 681 µs |
| 2²⁶ | A6000 | 797 µs, 673 GB/s | 1190 µs, 677 | 845 µs, 636 | 466 µs | 2100 µs, 639 | 812 µs |

- **Large vectors run at 83–91% of peak bandwidth.** The copy beats
  `vkCmdCopyBuffer`. The reduction costs 5–8% over a pass without one.
- **The reduction's grid cap barely matters.** Caps of 256 to 4096
  workgroups measured within noise of each other (2¹⁸ to 2²⁴). The cap is
  1024 on every device, which keeps sums device-independent.
- **Small calls are bound by the host,** at about 9–12 µs per call. Half of
  that is Python (validation, the recording lookup). The other half is the
  `vkQueueSubmit` that `Device.enqueue` issues when the GPU is idle.
  Recording a solver's whole iteration once and replaying it
  (`dev.capture()`, docs/CAPTURE.md) removes both.

## 5. Limits of this version

| Limit | Value |
|---|---|
| Tensors | float32, ≤ 16 distinct per call, each ≤ `maxStorageBufferRange` |
| Scalars | ≤ 16 names per Map |
| Reductions | one per Map: sum, max or min |
| Tape | as a gather's: ≤ 512 instructions, ≤ 32 distinct literals, ≤ 256 registers |
| Device | needs `VK_KHR_push_descriptor` and 18 storage buffers per stage |

## 6. Design decisions

- **A compiled object, `gsvk.Map(fn)`,** with positional inputs, then `k`,
  as a gather's programs take `(E, *ins, k)`.
- **Scalars as named slots of one tensor, chosen per call (`at=`)**, not a
  tensor per scalar and not values compiled in. The solver keeps all its
  scalars in one small tensor and rotates slots between iterations (rz and
  rz_new swap names, not data). That makes vkjet's one-thread scalar
  kernels unnecessary: a step length is a ratio of slots computed per
  element.
- **Reductions fused into the map's pass and written to a slot.** CG on
  large vectors is memory-bound. With the update, the preconditioner and
  the dot product in one pass, three passes over r become one.
- **One reduction per pass,** sum (double-float) or max / min. Several sums
  in one pass were not taken.
- **NaN propagates through max and min reductions**, consistent with the
  IEEE semantics of `ops.max` / `ops.min`.
- **Equal element counts, flat.** gsvk tensors have no reshape views, so
  requiring equal shapes would force copies. Broadcasting was not taken: it
  would need more kernel variants and has no user yet.
- **One binding per distinct tensor.** An output that is also an input
  shares its binding, so the compiler sees one variable read before it is
  written. No aliasing assumption is involved. Each aliasing pattern
  compiles its own module, cached.
- **Scalar slots and the reduction slot go in the meta UBO, not into the
  module.** A new `at=` costs a recording, not a pipeline.

## 7. Files

| File | What |
|---|---|
| `gsvk/map.py` | `Map`: tracing, validation, recordings |
| `gsvk/_mapkernel.py` | per-device pipelines, partials, the recording ring |
| `gsvk/shaders/kernel_map.comp.glsl` | the kernel and its stub |
| `gsvk/_spirv.py` | `splice_map`: the tape as straight-line SPIR-V |
| `gsvk/_abi.py` | bindings, meta layout, the reduction's grid cap |
| `tests/test_map.py` | tracer, every op, NaN, aliasing, slots, reductions, validation |
| `bench/bench_map.py` | the §4 table |
