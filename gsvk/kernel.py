"""Public kernel entry points: encode, histogram, permute, flush, wait_idle
and release (the walks through tpbs are gsvk.Gather / gsvk.Scatter,
gsvk/gather.py). ``gsvk.KnotVector.encode`` and ``gsvk.reference`` are
the oracles.

Each call validates its inputs under the device lock and hands off to the
device's :class:`~gsvk._kernel.Kernel`. The rest of the host side lives in:

  - ``_kernel``: Kernel, the recording and concat caches, order
    statistics;
  - ``_pipeline``: shader modules, PipelineSlot, the pipeline disk cache,
    pipeline statistics;
  - ``_ring``: RingSlot, kernel-wide scratch, prebound commands and barriers;
  - ``_abi``: the constants the shaders' interface fixes.

Tuning defaults, driver quirks, env knobs and the extension matrix are in
docs/TUNING.md; comments point at its section numbers.
"""

from __future__ import annotations

from ._encode import encode_kernel_for
from ._kernel import kernel_for
from .device import Device, Tensor, _devices
from .errors import InvalidError
from .validate import (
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
        encode_kernel_for(kernel_for(dev)).encode(axes, x_world, x_encoded)



def histogram(axes, x_encoded: Tensor, sample_indices: Tensor, bucket_offsets: Tensor) -> None:
    """Counting-sort metadata over the composite (row-major) bucket key.

    ``sample_indices[k]`` is the original sample in sorted slot ``k``;
    ``bucket_offsets`` (length ``bucket_count(axes) + 1``) is the exclusive
    prefix sum of bucket counts. Order within a bucket is unspecified.
    """
    with _lock_of(x_encoded, 'x_encoded'):
        dev = validate_histogram_inputs(axes, x_encoded, sample_indices, bucket_offsets)
        encode_kernel_for(kernel_for(dev)).histogram(axes, x_encoded, sample_indices,
                                                     bucket_offsets)



def permute(src: Tensor, dst: Tensor, sample_indices: Tensor, inverse: bool = False) -> None:
    """Gather (``dst[i] = src[si[i]]``) or, with ``inverse``, scatter
    (``dst[si[i]] = src[i]``) whole rows. ``src`` and ``dst`` must not alias."""
    with _lock_of(src, 'permute: src'):
        dev, lanes = validate_permute_inputs(src, dst, sample_indices)
        encode_kernel_for(kernel_for(dev)).permute(src, dst, sample_indices, lanes, inverse)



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
            if not d.closed and d._kernel is not None and d._kernel.prog is not None:
                d._kernel.prog.collect_timestamps()


def release(dev: Device | None = None) -> None:
    """Free the kernel caches (pipelines, rings, pools); rebuilt on next use."""
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        with d._lock:
            if d._kernel is not None:
                d._kernel.release()
                d._kernel = None
