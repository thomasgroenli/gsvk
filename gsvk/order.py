"""Sample order statistics: how much consecutive samples share primal cells
and which primal cells a window of them touches (docs/ORDER.md).

The adjoint's launch defaults depend on the order of the samples, not only
on their density: TILE_K and the runs class on how many cells consecutive
samples span, the residency cap on the primal cells the samples in flight
touch. :func:`order_stats` measures both on the device, for the samples in
the order ``x`` stores them:

- the change rate ``p``: the share of consecutive valid samples in
  different cells;
- for windows of ``L`` consecutive samples at a few starts, the distinct
  cells ``D(L)`` and the primal cells ``WS(L)`` their stencils touch.

``WS`` comes from the window's set of cells and the basis: a cell's stencil
is the product of each dim's primal indices (order, stride, table, wrap), so
the union over the window is computed one dim at a time. The count ``D``
alone does not determine it (docs/ORDER.md §3).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ._abi import ORDER_MAX_LEVELS
from .device import Tensor
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, ShapeError
from .validate import validate_tpb

__all__ = ['OrderStats', 'order_stats', 'window_starts']

#: Most window lengths per call.
MAX_WINDOWS = ORDER_MAX_LEVELS


@dataclass(frozen=True)
class OrderStats:
    """What :func:`order_stats` measured.

    ``distinct`` and ``working_set`` are ``(len(starts), len(windows))``
    counts: distinct cells and touched primal cells in the window of
    ``windows[j]`` samples from ``starts[i]`` (fewer where the samples run
    out; NaN rows don't count). Multiply ``working_set`` by the bytes per
    primal cell for the working set in bytes.
    """
    n_samples: int
    pairs: int              # consecutive pairs of valid samples
    changes: int            # ... in different cells
    windows: tuple
    starts: tuple
    distinct: np.ndarray
    working_set: np.ndarray

    @property
    def change_rate(self) -> float:
        """``p``: the share of consecutive valid samples in different cells."""
        return self.changes / self.pairs if self.pairs else float('nan')

    @property
    def mean_distinct(self) -> np.ndarray:
        """``D(L)`` per window length, averaged over the starts."""
        return self.distinct.mean(axis=0)

    @property
    def mean_working_set(self) -> np.ndarray:
        """``WS(L)`` in primal cells per window length, averaged over the starts."""
        return self.working_set.mean(axis=0)


def window_starts(n_samples: int, longest: int, starts: int) -> tuple:
    """First samples of the measured windows: ``starts`` evenly spaced over
    the samples, each with room for the longest window; one at 0 when the
    samples are no longer than it."""
    if n_samples <= longest or starts <= 1:
        return (0,) if n_samples <= longest else ((n_samples - longest) // 2,)
    span = n_samples - longest
    return tuple(int((k + 0.5) * span / starts) for k in range(starts))


def _check(tpb, x_encoded, primal_shape, windows, starts):
    device = validate_tpb(tpb)
    if not isinstance(x_encoded, Tensor):
        raise InvalidError(f'x_encoded: expected gsvk.Tensor, got {type(x_encoded).__name__}')
    if x_encoded.dtype != ENCODED:
        raise InvalidError(f'x_encoded: dtype {x_encoded.dtype}, expected gsvk.ENCODED')
    if x_encoded.ndim != 2 or x_encoded.shape[1] != len(tpb):
        raise ShapeError(f'x_encoded: shape {x_encoded.shape}, expected (n_samples, {len(tpb)})')
    if x_encoded.device is not device:
        raise DeviceMismatchError('x_encoded: not on the basis tables\' device')
    shape = tuple(int(e) for e in primal_shape)
    if len(shape) < len(tpb) or any(e < 1 for e in shape[:len(tpb)]):
        raise ShapeError(f'primal_shape {shape}: needs {len(tpb)} extents >= 1')
    w = tuple(int(v) for v in windows)
    if not 1 <= len(w) <= MAX_WINDOWS or w[0] < 1 or any(b <= a for a, b in pairwise(w)):
        raise InvalidError(f'windows {w}: 1 to {MAX_WINDOWS} increasing lengths >= 1')
    if int(starts) < 1:
        raise InvalidError(f'starts {starts}: must be >= 1')
    return device, shape, w


def order_stats(tpb, x_encoded: Tensor, primal_shape, windows, starts: int = 4) -> OrderStats:
    """Order statistics of ``x_encoded``'s samples, in their stored order,
    against the basis ``tpb`` and a primal of ``primal_shape`` (its leading
    ``len(tpb)`` extents; channels may follow). ``windows``: up to 16
    increasing window lengths in samples; ``starts``: how many windows of
    each length to measure, spread over the samples. See
    :class:`OrderStats` and docs/ORDER.md."""
    from .device import _no_capture
    from ._orderkernel import order_kernel_for
    from .kernel import _lock_of, kernel_for
    with _lock_of(x_encoded, 'x_encoded'):
        dev, shape, w = _check(tpb, x_encoded, primal_shape, windows, starts)
        _no_capture(dev, 'order_stats')         # its counts are read back
        n = x_encoded.shape[0]
        st = window_starts(n, w[-1], int(starts))
        pairs, changes, distinct, ws = order_kernel_for(kernel_for(dev)).order_stats(
            tpb, x_encoded, shape, w, st)
    return OrderStats(n, pairs, changes, w, st, distinct, ws)
