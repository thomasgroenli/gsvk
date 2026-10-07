"""Public kernel entry points: apply, encode, histogram, permute, flush,
wait_idle and release. A port of gs/src/kernel_vulkan_tuned.c with the
same numerical contract (``gsvk.reference`` is the oracle). The shaders
started as the C kernel's GLSL and have since diverged (docs/TUNING.md).

Each call validates its inputs under the device lock and hands off to the
device's :class:`~gsvk._kernel.Kernel`. The rest of the host side lives in:

  - ``_kernel``: Kernel (the C ``device_cache``), the recording and concat
    caches, and the validated-call preps;
  - ``_pipeline``: shader modules, PipelineSlot, the pipeline disk cache,
    pipeline statistics;
  - ``_ring``: RingSlot, kernel-wide scratch, prebound commands and barriers;
  - ``_perf``: VK_KHR_performance_query (GS_VK_TUNED_PERF);
  - ``_abi``: the constants the shaders' interface fixes.

Tuning defaults, driver quirks, env knobs and the extension matrix are in
docs/TUNING.md; comments point at its section numbers.
"""

from __future__ import annotations

from ._kernel import PREP_CACHE_MAX, kernel_for
from .device import Device, Tensor, _devices
from .errors import InvalidError
from .validate import (
    validate_apply_inputs,
    validate_encode_inputs,
    validate_histogram_inputs,
    validate_permute_inputs,
)

# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _lock_of(t, what: str):
    """The device lock to validate and dispatch under, taken from one input
    tensor. Validating under it keeps another thread's free() from
    destroying a buffer between the liveness check and the recording."""
    if not isinstance(t, Tensor):
        raise InvalidError(f'{what}: expected gsvk.Tensor, got {type(t).__name__}')
    return t.device._lock


def apply(tpb, x_encoded: Tensor, primal: Tensor, dual: Tensor, adjoint: bool = False,
          accumulate: bool = True) -> None:
    """Forward (``dual += A(x) primal``) or adjoint (``primal += Aᵀ(x) dual``).

    Accumulates into the output, like every genspline kernel;
    ``accumulate=False`` overwrites it instead (``dual = A(x) primal``),
    with the clearing folded into the same submission. A sample with a NaN
    fraction is masked: nothing is written for it, so in the forward its
    dual row keeps what it held, in either mode.
    ``x_encoded`` rows are walked in the order given; see :func:`permute`
    for the sort-layout fast path. Returns once the work is submitted;
    reading an output (``Tensor.numpy``) waits for everything before it.
    With ``GS_VK_TUNED_ASYNC=0`` it returns once the GPU is done.
    """
    adjoint, accumulate = bool(adjoint), bool(accumulate)
    with _lock_of(x_encoded, 'x_encoded'):
        dev = x_encoded.device
        # Validated-call cache: an identical call (same tensors, strides and
        # direction) reuses what the last one derived. Tensor shapes are
        # immutable per uid; liveness is rechecked after any free on the
        # device. Everything happens under the device lock (see _lock_of).
        try:
            key = (adjoint, accumulate, x_encoded.uid, primal.uid, dual.uid,
                   tuple([(b.coefficients.uid, b.table.uid, b.stride) for b in tpb]))
        except (AttributeError, TypeError):
            key = None  # not tensors / bases: let validation report it
        k = dev.kernel
        prep = k.preps.get(key) if (k is not None and key is not None) else None
        if prep is not None:
            epoch = dev.free_epoch
            if prep.epoch != epoch and _all_alive(tpb, x_encoded, primal, dual):
                prep.epoch = epoch
            if prep.epoch != epoch:
                prep = None
            else:
                k.run(prep, tpb, x_encoded, primal, dual)
        if prep is None:
            epoch = dev.free_epoch  # snapshot before the liveness checks
            dev = validate_apply_inputs(tpb, x_encoded, primal, dual)
            k = kernel_for(dev)
            prep = k.prepare(tpb, x_encoded, primal, dual, adjoint, accumulate)
            if prep is not None:
                if key is not None:
                    if len(k.preps) >= PREP_CACHE_MAX:
                        k.preps.clear()
                    prep.epoch = epoch
                    k.preps[key] = prep
                k.run(prep, tpb, x_encoded, primal, dual)


def _all_alive(tpb, x_encoded, primal, dual) -> bool:
    if not (x_encoded._finalizer.alive and primal._finalizer.alive and dual._finalizer.alive):
        return False
    for b in tpb:
        if not (b.coefficients._finalizer.alive and b.table._finalizer.alive):
            return False
    return True


def encode(axes, x_world: Tensor, x_encoded: Tensor) -> None:
    """World coordinates → (interval, frac) per sample and dim, as
    :data:`gsvk.ENCODED` (caller order), as :meth:`gsvk.KnotVector.encode` (the
    oracle; this matches it to float32 rounding):
    finite knots are periodic; ±∞ ghost knots make the period infinite, the
    seam in the unbounded interval. NaN, and ±∞ on a periodic axis, mask the
    sample (a NaN fraction). With ghosts, ±∞ is asymptotic: it addresses the
    coefficients that x approaching it does."""
    with _lock_of(x_world, 'x_world'):
        dev = validate_encode_inputs(axes, x_world, x_encoded)
        kernel_for(dev).encode(axes, x_world, x_encoded)



def histogram(axes, x_encoded: Tensor, sample_indices: Tensor, bucket_offsets: Tensor) -> None:
    """Counting-sort metadata over the composite (row-major) bucket key.

    ``sample_indices[k]`` is the original sample in sorted slot ``k``;
    ``bucket_offsets`` (length ``bucket_count(axes) + 1``) is the exclusive
    prefix sum of bucket counts. Order within a bucket is unspecified.
    """
    with _lock_of(x_encoded, 'x_encoded'):
        dev = validate_histogram_inputs(axes, x_encoded, sample_indices, bucket_offsets)
        kernel_for(dev).histogram(axes, x_encoded, sample_indices, bucket_offsets)



def permute(src: Tensor, dst: Tensor, sample_indices: Tensor, inverse: bool = False) -> None:
    """Gather (``dst[i] = src[si[i]]``) or, with ``inverse``, scatter
    (``dst[si[i]] = src[i]``) whole rows. ``src`` and ``dst`` must not alias."""
    with _lock_of(src, 'permute: src'):
        dev, lanes = validate_permute_inputs(src, dst, sample_indices)
        kernel_for(dev).permute(src, dst, sample_indices, lanes, inverse)



def flush(dev: Device | None = None) -> None:
    """Hand deferred submissions to the driver now (every device, or just
    ``dev``). Never needed for correctness: any wait flushes what it waits
    on. Useful before long host-side work, so the GPU is not left idle."""
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        with d._lock:
            d.flush()


def wait_idle(dev: Device | None = None) -> None:
    """Drain in-flight kernel work (every device, or just ``dev``)."""
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        d.wait_idle()  # outside the device lock
        with d._lock:
            if not d.closed and d.kernel is not None:
                d.kernel.collect_timestamps()


def release(dev: Device | None = None) -> None:
    """Free the kernel caches (pipelines, rings, pools); rebuilt on next use."""
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        with d._lock:
            if d.kernel is not None:
                d.kernel.release()
                d.kernel = None
