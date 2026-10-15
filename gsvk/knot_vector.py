"""KnotVector: knot positions and their encoding, the oracle of gsvk.encode.

Ported from genspline's ``KnotVector`` (its boundary semantics, verified
against plots), with ``encode`` returning an ``(interval, frac)`` pair, the
layout of :data:`gsvk.ENCODED`. This is the definition: pure Python, float64,
for plotting and verification. The encode shader (``gsvk.encode``) computes
the same mapping in float32 and matches it to float32 rounding (tests/
common.py ``assert_encodes_like``).

A knot vector is always periodic, with period ``extent = base[-1] -
base[0]``. Boundaries are the knot vector's:

- **Padding.** ``left_pad(n)`` / ``right_pad(n)`` repeat an end knot (knot
  multiplicity), which shapes clamped B-spline pieces.
- **Ghost knots.** ``left_pad_inf(n)`` / ``right_pad_inf(n)`` add ±∞ knots: the
  period becomes infinite and the seam lies inside the unbounded interval.
  - With a ``+∞`` ghost only, ``x`` below ``base[0]`` lands in that unbounded
    interval: both sides past the finite knots share one saturation
    coefficient. With a ``-∞`` ghost only, ``x >= base[-1]`` lands in the left
    one.
  - With ghosts on both sides, each side has its own unbounded interval.
- **Reflection** is not a knot-vector property: it needs a dense lookup table.
"""

from __future__ import annotations

import bisect
import math
from numbers import Number

import numpy as np

from .errors import InvalidError

__all__ = ['KnotVector']

_NAN = math.nan


class KnotVector:
    """Ordered knot positions with periodic semantics (module docstring).

    ``encode(x)`` gives ``(interval, frac)``: the interval whose coefficients
    the sample addresses, in ``[0, n_intervals)``, and the fraction across it,
    in ``[0, 1]``.
    """

    def __init__(self, base):
        a = np.asarray(base, np.float64).reshape(-1)
        if len(a) < 2:
            raise InvalidError('KnotVector: at least 2 knots')
        if np.isnan(a).any():
            raise InvalidError('KnotVector: NaN knot')
        if not (a[:-1] <= a[1:]).all():
            raise InvalidError('KnotVector: knots must be ordered')
        base = a.tolist()
        if not base[-1] - base[0] > 0:
            raise InvalidError('KnotVector: the extent base[-1] - base[0] must be positive '
                               '(all-equal knots, or only ±∞ knots)')
        self.base = base

    def __array__(self, dtype=None, copy=None):
        """The knots as an array (float64 unless ``dtype``): what
        :func:`gsvk.upload_axis` uploads."""
        return np.asarray(self.base, np.float64 if dtype is None else dtype)

    @property
    def n_knots(self) -> int:
        return len(self.base)

    @property
    def n_intervals(self) -> int:
        return len(self.base) - 1

    @property
    def interval(self) -> tuple:
        return self.base[0], self.base[-1]

    @property
    def extent(self) -> float:
        return self.base[-1] - self.base[0]

    @property
    def periodic(self) -> bool:
        """Finite extent: a wrap with period ``extent`` (no ghost knots)."""
        return math.isfinite(self.extent)

    def locate(self, x: float) -> tuple:
        """``(interval, frac)`` for ``x`` in the principal interval.

        The interval is the last knot ``<= x`` (bisect_right), clamped to
        ``[0, n_intervals - 1]``, so ``base[-1]`` is ``(n_intervals - 1,
        1.0)``. A zero-width interval (repeated knots) gives fraction 0, and
        so does an indeterminate ``∞/∞`` in a ghost interval: ``x`` in
        ``[b, +∞)`` gives ``finite/∞ = 0`` natively, ``x`` in ``[-∞, a)``
        ``NaN``, taken as 0. Out-of-range finite ``x`` extrapolates; ``encode``
        handles it first."""
        n = max(0, min(self.n_intervals - 1, bisect.bisect_right(self.base, x) - 1))
        lo, hi = self.base[n], self.base[n + 1]
        width = hi - lo
        if width == 0:
            return n, 0.0
        f = (x - lo) / width
        if math.isnan(f):
            return n, 0.0
        return n, f

    def encode(self, x: float) -> tuple:
        """World ``x`` -> ``(interval, frac)``.

        - **Masked:** ``(0, nan)`` for NaN, and for ``±∞`` on a periodic knot
          vector, which has no position on the period. Kernels write nothing
          for a masked sample.
        - **Periodic** (finite extent): whole periods are taken off until
          ``x`` is in ``[base[0], base[-1])``, then it is located.
        - **Ghost knots** (infinite extent), as genspline's encode:
          - ``x < base[0]`` with ``base[0]`` finite (a ``+∞`` ghost only) wraps
            to the unbounded interval ``n_intervals - 1`` at fraction 0;
          - ``x >= base[-1]`` with ``base[-1]`` finite (a ``-∞`` ghost only)
            wraps to the unbounded interval 0 at fraction 0;
          - otherwise ``x`` is located; with ghosts on both sides each side
            lands in its own unbounded interval.
        - **±∞ with ghosts is asymptotic:** it addresses the coefficients that
          ``x`` approaching it addresses. ``+∞`` with ``+∞`` ghosts is the end
          (fraction 1) of ``[last finite knot, +∞)``, where large ``x`` lands,
          not a zero-width ``[+∞, +∞)`` past it. ``-∞`` with ``-∞`` ghosts
          lands in ``[-∞, first finite knot)`` (bisect_right steps over the
          ``-∞`` knots). One-sided knot vectors send ``-∞`` (``+∞`` ghosts)
          and ``+∞`` (``-∞`` ghosts) where ``x < base[0]`` and
          ``x >= base[-1]`` go.
        """
        x = float(x)
        if math.isnan(x):
            return 0, _NAN
        if self.periodic:
            if not math.isfinite(x):
                return 0, _NAN
            a = self.base[0]
            if x < a:
                x += math.ceil((a - x) / self.extent) * self.extent
            r = math.fmod(x - a, self.extent)
            return self.locate(r + a)
        if x == math.inf and self.base[-1] == math.inf:
            return bisect.bisect_left(self.base, math.inf) - 1, 1.0
        if x < self.base[0]:
            return self.n_intervals - 1, 0.0
        if x >= self.base[-1]:
            return 0, 0.0
        return self.locate(x)

    def get(self, i: int) -> float:
        """``base[r]`` shifted by ``q`` whole periods in index space (``i = q *
        n_intervals + r``); with an infinite extent the shift is ``±∞`` (its
        limit)."""
        if 0 <= i < self.n_knots:
            return self.base[i]
        q, r = divmod(i, self.n_intervals)
        shift = q * self.extent
        if not math.isfinite(shift):
            return shift
        return shift + self.base[r]

    def __getitem__(self, item):
        """The world position of an index: an int, a float index (linear
        between knots), or an encoded ``(interval, frac)`` pair."""
        if isinstance(item, tuple):
            if len(item) != 2:
                raise TypeError(f'expected an (interval, frac) pair, got {item!r}')
            i, f = item
            if math.isnan(f):
                return _NAN
            if not 0 <= f <= 1:
                raise ValueError(f'fraction {f!r} outside [0, 1]')
            if f == 0:
                return self.get(i)
            if f == 1:
                return self.get(i + 1)
            return (1 - f) * self.get(i) + f * self.get(i + 1)
        if isinstance(item, Number):
            i = math.floor(item)
            f = item - i
            if f == 0:
                return self.get(i)
            return (1 - f) * self.get(i) + f * self.get(i + 1)
        raise TypeError(f'KnotVector index {item!r}')

    def refine(self, times: int = 1) -> 'KnotVector':
        """The midpoint of every finite interval of non-zero width inserted,
        ``times`` times: each refinement doubles those intervals. Padding
        (repeated knots) and ±∞ ghosts are kept as they are, and so is a
        periodic knot vector's period, so the B-splines on ``refine(k)``
        contain those on this knot vector (:func:`gsvk.prolongation`)."""
        if isinstance(times, bool) or not isinstance(times, (int, np.integer)) or times < 0:
            raise InvalidError(f'KnotVector.refine: times must be an integer >= 0, got {times!r}')
        base = self.base
        for _ in range(int(times)):
            out = []
            for a, b in zip(base[:-1], base[1:]):
                out.append(a)
                if math.isfinite(a) and math.isfinite(b) and b > a:
                    out.append((a + b) / 2)
            out.append(base[-1])
            base = out
        return KnotVector(base)

    def left_pad(self, n: int) -> 'KnotVector':
        """``n`` more copies of ``base[0]`` in front (knot multiplicity)."""
        return KnotVector([self.base[0]] * n + self.base)

    def right_pad(self, n: int) -> 'KnotVector':
        """``n`` more copies of ``base[-1]`` at the end (knot multiplicity)."""
        return KnotVector(self.base + [self.base[-1]] * n)

    def left_pad_inf(self, n: int) -> 'KnotVector':
        """``n`` ``-∞`` ghost knots in front: a left unbounded interval."""
        return KnotVector([-math.inf] * n + self.base)

    def right_pad_inf(self, n: int) -> 'KnotVector':
        """``n`` ``+∞`` ghost knots at the end: a right unbounded interval."""
        return KnotVector(self.base + [math.inf] * n)

    def __len__(self) -> int:
        return self.n_knots

    def __repr__(self):
        return f'KnotVector(n_knots={self.n_knots}, interval={self.interval})'


def unreached(kv: KnotVector) -> np.ndarray:
    """Per interval: no x is ever encoded into it (its knots are equal,
    finite or the same infinity)."""
    b = np.asarray(kv.base)
    return b[:-1] == b[1:]
