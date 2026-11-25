# Capture and replay

A solver's inner loop is many small gsvk calls: a CG iteration is a
Gauss–Newton product (a `gsvk.Gather` and a `gsvk.Scatter`) and a few
`gsvk.Map` passes. Issued one by one, each call costs host time and
a submission. `dev.capture()` records a block of calls into one command
buffer, and `replay()` runs that block again in one submission.

## 1. Usage

```python
with dev.capture() as cg:                  # one CG solve, recorded and run
    init([r, z, p], [g, d], k=S, at=...)
    for it in range(24):
        tangent(tpbs, x, p, [y], ins=[saved, pay])              # y = J p
        gn(tpbs, x, Ap, ins=[saved, y, pay], accumulate=False)  # Ap = J^T y
        pap([], [p, Ap], k=S, at=...)
        update([x, r, z], [x, r, p, Ap, d], k=S, at=...)
        direction([p], [z, p], k=S, at=...)

for _ in range(steps):                     # Gauss-Newton steps
    ...                                    # relinearise: forward gather, gradient
    S.write(...)                           # the damping, say
    cg.replay()                            # the same calls, one submission
```

- **`dev.capture()`** returns a `gsvk.Capture`, used once as a `with`
  block. The calls in the block run when it exits, and the block is
  recorded.
- **`cg.replay()`** issues the recorded calls again. It returns once they
  are queued, like the calls themselves.
- **Anything that should differ between replays goes in tensors:** scalars
  in a call's `k` tensor, payloads, coefficients. Commands read every
  tensor when they run. Python values (`at=` slots, `accumulate`) are fixed
  when recorded.
- **What can be captured:** `Map`, `Gather`, `Scatter`; `encode`,
  `histogram`, `permute` and `SortPlan`; `Tensor.zero` and `copy_from`.
- **A library's calls inside a block** keep their own state through the
  replay hooks (§2): `dev.current_capture` is the block's capture. A
  least-squares client relinearises that way.

## 2. Semantics

**The block runs as issued.** Every call in it is validated and updates
host state as usual: versions. Its
commands go into the capture's command buffer instead of a submission of
their own, with a full barrier between calls, and the buffer is submitted
when the block exits. gsvk calls already return once queued, so code in the
block cannot tell the difference, with one exception: a host transfer
there would run before the block's calls. So these raise inside a block:

- `Tensor.write` and `numpy`;
- `order_stats`.

If the block raises, the calls before the exception were issued, so they
still run. Such a capture cannot be replayed.

**A replay acts as issuing the same calls again**, with the same arguments.
It redoes their host-side work and runs the recorded commands:

- **Basis concats.** A basis whose pieces changed since is copied into its
  concat buffer before the replay, as the next gather or scatter call would
  copy it.
- **Effects.** Every write is counted again (versions), so caches keyed on
  versions stay right.
- **A client's own state.** Two hooks let a library on top keep its state
  as re-issuing its calls would: `cg.before_replay(fn)` runs `fn()` before
  each replay is queued, under the device lock (it may issue gsvk calls,
  which run ahead of the replay), and `cg.after_replay(fn)` runs after.
  Neither runs for the block's own run. A least-squares client's `Fit` uses
  them: if its first captured call took the saved state as current,
  `before_replay` runs the forwards when the primal or another input moved
  since, as that call would have; `after_replay` records the linearisation
  the block's forwards leave.

A replay raises only where re-issuing the calls would record something
else:
- a tensor the commands bind has been freed;
- the kernel was released (`gsvk.release`, `Device.close`);
- a table changed which taps of a sample can share a coefficient, which
  selects another pipeline for a scatter whose tap is not linear in w.

**Threads.** A capture belongs to the thread that records it: other
threads' calls on the device run as usual while the block is open.
Captures do not nest, and a replay inside a block raises.

## 3. How it works

| Piece | Where |
|---|---|
| The thread's capture: `dev._tls.capture`, set by the block | `gsvk/capture.py` |
| Ops ask for a recording slot (`Kernel._claim`, through `Kernel.run`). Inside a capture they get a stand-in with the ring's descriptor layout: its meta lives in the capture's arena (host-visible, never rewritten), and its `begin` records a barrier into the capture instead of starting a command buffer. | `_kernel.py`, `capture.py` |
| Writes go through `device._bump`, which logs them in the capture. | `device.py` |
| A client's hooks: `before_replay`, `after_replay`; a scatter's merge check through `Capture._check`. | `capture.py`, `_launch.py` |
| Resources the commands bind are kept alive. Concat entries are pinned against LRU eviction. Kernel scratch outgrown while pinned is parked, not retired. Command buffers go back to the kernel when the capture is dropped. | `_kernel.py`, `_ring.py`, `capture.py` |
| A concat refill made necessary by the block's own writes is recorded in place, so it follows that write on every replay. | `_kernel.py` `_concat_for` |
| Push descriptors are required: their contents are copied when recorded, so stand-in slots can be thrown away. | `capture.py` |

## 4. Measured

`bench/bench_capture.py`, RTX 3090 (2026-10-13): one nonlinear 2D
least-squares term and 24 CG iterations, each a Gauss–Newton product (a
tangent gather and a scatter) plus three Map passes. That is 121 commands,
the CG step lengths computed on the GPU from scalar slots.

| Problem | Issued call by call | Replayed | Ratio | `replay()` host |
|---|---|---|---|---|
| 9×7 coefficients, 900 samples | 3.02 ms | 0.97 ms | 3.13× | 45 µs |
| 64×64, 100k samples | 3.05 ms | 1.27 ms | 2.40× | 45 µs |
| 256×256, 2M samples | 14.1 ms | 13.3 ms | 1.06× | 87 µs |

The product was one `Fit.hvp` call before the core split (97 commands:
1.69 / 2.05 / 13.7 ms issued, 0.89 / 1.19 / 13.2 ms replayed). As two
calls, each validated in Python, issuing costs about 25 µs a call against
17; replayed, the solve is within 9% of before.

- **Small problems:** a replay runs the solve in a third of the issued
  time. What remains, about 7 µs per dispatch, is the GPU's dispatch and
  barrier latency.
- **Large problems:** the GPU's work dominates, and capture saves only the
  host time that async dispatch was already hiding.
- **Barriers between independent calls** could be dropped by tracking
  which tensors each call reads and writes. CG is a dependency chain, so
  that was not built.

## 5. Files

| File | What |
|---|---|
| `gsvk/capture.py` | `Capture`, the stand-in slot, the meta arena, the replay hooks |
| `gsvk/device.py` | `Device.capture`, `_bump`, captured fill / copy, refused transfers |
| `gsvk/_kernel.py` | capture-aware `_claim`, concat pinning and in-place refill, scratch pins |
| `gsvk/_launch.py` | a nonlinear tap's replay check |
| `tests/test_capture.py` | replay against re-issue, hooks, concats, pins, merge check, refusals, threads, lock order |
| `bench/bench_capture.py` | the §4 table |
