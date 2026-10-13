# Capture and replay

A solver's inner loop is many small gsvk calls: a CG iteration is an `hvp`
and a few `gsvk.Map` passes. Issued one by one, each call costs host time and
a submission. `dev.capture()` records a block of calls into one command
buffer, and `replay()` runs that block again in one submission.

## 1. Usage

```python
with dev.capture() as cg:                  # one CG solve, recorded and run
    init([r, z, p], [g, d], k=S, at=...)
    for it in range(24):
        fit.hvp(p, Ap, accumulate=False)
        pap([], [p, Ap], k=S, at=...)
        update([x, r, z], [x, r, p, Ap, d], k=S, at=...)
        direction([p], [z, p], k=S, at=...)

for _ in range(steps):                     # Gauss-Newton steps
    fit.gradient(g, accumulate=False)
    fit.diagonal(d, accumulate=False)
    S.write(...)                           # the damping, say
    cg.replay()                            # the same calls, one submission
    ...
```

- **`dev.capture()`** returns a `gsvk.Capture`, used once as a `with`
  block. The calls in the block run when it exits, and the block is
  recorded.
- **`cg.replay()`** issues the recorded calls again. It returns once they
  are queued, like the calls themselves.
- **Anything that should differ between replays goes in tensors:** scalars
  in a Map's `k` tensor, payloads, coefficients. Commands read every tensor
  when they run. Python values (`at=` slots, a step's `omega`, `accumulate`)
  are fixed when recorded.
- **What can be captured:** `Map`; the GPU-only `Fit` calls (`gradient`,
  `hvp`, `diagonal`, `scaling`, `step`, `loss(out)`); `apply`; `encode`,
  `histogram`, `permute` and `SortPlan`; `Tensor.zero` and `copy_`.

## 2. Semantics

**The block runs as issued.** Every call in it is validated and updates
host state as usual: versions, and the fit's linearisation point. Its
commands go into the capture's command buffer instead of a submission of
their own, with a full barrier between calls, and the buffer is submitted
when the block exits. gsvk calls already return once queued, so code in the
block cannot tell the difference, with one exception: a host transfer
there would run before the block's calls. So these raise inside a block:

- `Tensor.write` and `numpy`;
- `Fit.set_consts`, `Fit.residuals`, and `Fit.loss()` returning a float
  (`loss(out)` is captured);
- `order_stats`.

If the block raises, the calls before the exception were issued, so they
still run. Such a capture cannot be replayed.

**A replay acts as issuing the same calls again**, with the same arguments.
It redoes their host-side work and runs the recorded commands:

- **Basis concats.** A basis whose pieces changed since is copied into its
  concat buffer before the replay, as the next apply or fit call would
  copy it.
- **Stale fits.** Take a Fit whose first captured call skipped the forwards
  because the saved state was current (an `hvp`, `diagonal` or `loss`). If
  its primal, positions, bases, payload or constants have moved since, the
  replay submits its forwards first, as that call would have. Decisions
  later in the block follow from the block's own calls, so they replay as
  recorded. A step outside and then a replayed CG solve linearises at the
  new primal.
- **Effects.** Every write is counted again (versions), and each fit's
  linearisation point follows, so caches keyed on versions stay right.
- **A client's own state.** Two hooks let a library on top keep its state
  as re-issuing its calls would: `cg.before_replay(fn)` runs `fn()` before
  each replay is queued, under the device lock (it may issue gsvk calls,
  which run ahead of the replay), and `cg.after_replay(fn)` runs after.
  Neither runs for the block's own run.
- **First-run-only work.** Lazy setup belongs to the block's own run: a
  `step` on a fit with no `D` yet runs `scaling()` first. Re-issuing would
  not do it again, so it is recorded in a segment that replays skip.

A replay raises only where re-issuing the calls would record something
else:
- a tensor the commands bind has been freed;
- the kernel was released (`gsvk.release`, `Device.close`);
- a table changed which taps of a sample can share a coefficient, which
  selects another diagonal pipeline.

**Threads.** A capture belongs to the thread that records it: other
threads' calls on the device run as usual while the block is open.
Captures do not nest, and a replay inside a block raises.

## 3. How it works

| Piece | Where |
|---|---|
| The thread's capture: `dev._tls.capture`, set by the block | `gsvk/capture.py` |
| Ops ask for a recording slot (`Kernel._claim`). Inside a capture they get a stand-in with the ring's descriptor layout: its meta lives in the capture's arena (host-visible, never rewritten), and its `begin` records a barrier into the capture instead of starting a command buffer. Fit records through `Fit._submit`, and its step's (n, ω) gets its own arena meta. | `_kernel.py`, `capture.py`, `fit.py` |
| Writes go through `device._bump`, which logs them in the capture. The fit's linearisation goes through `Fit._set_lin`. | `device.py`, `fit.py` |
| Resources the commands bind are kept alive. Concat entries are pinned against LRU eviction. Kernel scratch outgrown while pinned is parked, not retired. Fits are referenced. Command buffers go back to the kernel when the capture is dropped. | `_kernel.py`, `_ring.py`, `capture.py` |
| A concat refill made necessary by the block's own writes is recorded in place, so it follows that write on every replay. | `_kernel.py` `_concat_for` |
| Push descriptors are required: their contents are copied when recorded, so stand-in slots can be thrown away. | `capture.py` |

## 4. Measured

`bench/bench_capture.py`, RTX 3090: one nonlinear 2D fit term and 24 CG
iterations of `hvp` plus three Map passes. That is 97 commands, the CG step
lengths computed on the GPU from scalar slots.

| Problem | Issued call by call | Replayed | Ratio | `replay()` host |
|---|---|---|---|---|
| 9×7 coefficients, 900 samples | 1.69 ms | 0.89 ms | 1.88× | 28 µs |
| 64×64, 100k samples | 2.05 ms | 1.19 ms | 1.73× | 26 µs |
| 256×256, 2M samples | 13.7 ms | 13.2 ms | 1.04× | 58 µs |

- **Small problems:** a replay halves the solve. What remains, about 7 µs
  per dispatch, is the GPU's dispatch and barrier latency.
- **Large problems:** the GPU's work dominates, and capture saves only the
  host time that async dispatch was already hiding.
- **Barriers between independent calls** could be dropped by tracking
  which tensors each call reads and writes. CG is a dependency chain, so
  that was not built.

## 5. Files

| File | What |
|---|---|
| `gsvk/capture.py` | `Capture`, the stand-in slot, the meta arena, segments |
| `gsvk/device.py` | `Device.capture`, `_bump`, captured fill / copy, refused transfers |
| `gsvk/_kernel.py` | capture-aware `_claim`, concat pinning and in-place refill, scratch pins |
| `gsvk/fit.py` | `_captured`, `_set_lin`, `_replay_relinearise`, the diagonal's replay check |
| `tests/test_capture.py` | replay against re-issue, staleness, concats, pins, refusals, threads, lock order |
| `bench/bench_capture.py` | the §4 table |
