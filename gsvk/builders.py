"""Space builders: B-splines and I-splines on a knot vector, as
:class:`~gsvk.Space1D` (docs/SPACES.md §4.4).

Vectorized over intervals in numpy: genspline's math with its limit
branches, checked against the scalar ports in ``gsvk.reference``
(:func:`gsvk.reference.bspline`, :func:`gsvk.reference.ispline`). Every
interval of the knot vector gets pieces, zero-width and ghost ones
included, with identity addressing: stride 1, extent ``n_intervals``, and
``coef_period = n_intervals`` whatever the knot spacing. An interval no
sample reaches carries zeros.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import InvalidError
from .knot_vector import KnotVector, unreached
from .space import Space1D

__all__ = ['bspline', 'ispline']


def _order(order, lo: int) -> int:
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < lo:
        raise InvalidError(f'order must be an integer >= {lo}, got {order!r}')
    return int(order)


def poly_matrix(continuity: int) -> np.ndarray:
    """Hermite evaluation matrix for degree ``2*continuity - 1``: row
    ``2*dx`` is the dx-th derivative at f = 0, row ``2*dx + 1`` at f = 1;
    columns are the coefficients, low to high."""
    m = 2 * continuity
    a = np.zeros((m, m))
    for dx in range(continuity):
        a[2 * dx, dx] = math.factorial(dx)
        for i in range(dx, m):
            a[2 * dx + 1, i] = math.perm(i, dx)
    return a


def _kv(kv) -> KnotVector:
    return kv if isinstance(kv, KnotVector) else KnotVector(kv)


def _knots(kv: KnotVector, i) -> np.ndarray:
    """``kv[i]`` for integer arrays ``i``: :meth:`KnotVector.get`, the
    periodic extension, with ``±∞`` shifts across an infinite period."""
    base = np.asarray(kv.base)
    nk, n = len(base), len(base) - 1
    i = np.asarray(i, np.int64)
    q, r = np.divmod(i, n)
    with np.errstate(invalid='ignore'):
        shift = q * kv.extent           # q = 0 only where i is in range
        out = np.where(np.isfinite(shift), shift + base[r], shift)
    inside = (i >= 0) & (i < nk)
    return np.where(inside, base[np.clip(i, 0, nk - 1)], out)


def _knots_at(kv: KnotVector, x) -> np.ndarray:
    """``kv[x]`` for float index arrays: linear between knots, as
    :meth:`KnotVector.__getitem__`."""
    x = np.asarray(x, np.float64)
    i = np.floor(x)
    f = x - i
    i = i.astype(np.int64)
    a, b = _knots(kv, i), _knots(kv, i + 1)
    with np.errstate(invalid='ignore'):
        mix = (1 - f) * a + f * b
    return np.where(f == 0, a, mix)


def bspline(kv, order) -> Space1D:
    """B-spline pieces of ``order`` (degree ``order - 1``) over ``kv``, by
    Cox–de Boor with genspline's limit branches, each piece computed in its
    interval's local coordinate (``gsvk.reference.bspline`` documents why).

    The boundaries are the knot vector's: plain is periodic;
    ``left_pad(p).right_pad(p)`` gives clamped pieces at both ends, and a
    repeated interior knot lowers the continuity there; ``±∞`` ghosts add
    saturation coefficients (docs/SPACES.md §4.2). Needs ``order <=
    kv.n_intervals``: pad the knot vector for more.
    """
    kv = _kv(kv)
    order = _order(order, 1)
    n = kv.n_intervals
    if order > n:
        raise InvalidError(f'bspline: order {order} > {n} intervals; pad the knot vector '
                           '(e.g. kv.right_pad(order - 1))')
    k = order - 1
    i = np.arange(n)
    # Function i's knots, kv[i + m], as rows: every array below runs over the
    # functions along its last axis.
    T = np.stack([_knots(kv, i + m) for m in range(order + 1)])
    # Functions that are identically 0: support starting at +∞ (the
    # look-back wrap through a right ghost), and the phantoms of a −∞ ghost
    # only (virtual +∞ knots of the periodic extension).
    empty = T[0] == math.inf
    if kv.extent == math.inf and math.isfinite(kv.base[-1]):
        empty |= i + order > kv.n_knots - 1
    with np.errstate(all='ignore'):
        # The factors' knot-only parts per recurrence step (r, j), shared by
        # every target interval.
        steps = [(r, j, _mul_parts(T[j + k - r], T[j]), _add_parts(T[j + 1 + k - r], T[j + 1]))
                 for r in range(k) for j in reversed(range(r + 1))]
        pieces = np.zeros((order, order, n))            # [slot, power, interval]
        for jt in range(order):
            # Function i's piece on interval i + jt, in its f: x = x0 + w f.
            # Where x0 or w is not finite, every factor that reaches the
            # piece is a limit (a constant), so 0 stands in for them.
            x0, w = T[jt], T[jt + 1] - T[jt]
            x0 = np.where(np.isfinite(x0), x0, 0.0)
            w = np.where(np.isfinite(w), w, 0.0)
            # P[j, d]: coefficient of f^d of the coefficient of N_{i+j, .},
            # level by level; only nodes whose support covers interval
            # i + jt are expanded (the others never feed it).
            P = np.zeros((order, order, n))
            P[0, 0] = 1.0
            for r, j, (moff, minv, mone), (aoff, ainv, aone) in steps:
                if not j <= jt <= j + k - r:
                    continue
                pj = P[j].copy()
                P[j + 1] += _times_linear(pj, (aoff - x0) * ainv + aone, -w * ainv)
                P[j] = _times_linear(pj, (x0 - moff) * minv + mone, w * minv)
            local = P[jt]
            local[:, empty] = 0.0
            pieces[k - jt] = np.roll(local, jt, axis=1)  # function i -> interval i + jt
    pieces = pieces.transpose(2, 0, 1)
    pieces[unreached(kv)] = 0.0
    return Space1D(kv, pieces)


def _mul_parts(rhs, lhs):
    """``(x - lhs) / (rhs - lhs)`` as ``(x - off) * inv + one``: 0 for equal
    knots, 1 for ``lhs = ±∞``, 0 for ``rhs = ±∞`` (the limits at finite x)."""
    eq = rhs == lhs
    one = ~eq & ~np.isfinite(lhs)
    regular = ~eq & ~one & np.isfinite(rhs)
    return np.where(regular, lhs, 0.0), np.where(regular, 1 / (rhs - lhs), 0.0), one * 1.0


def _add_parts(rhs_p, lhs_p):
    """``(rhs_p - x) / (rhs_p - lhs_p)`` as ``(off - x) * inv + one``: 0 for
    equal knots, 1 for ``rhs_p = ±∞``, 0 for ``lhs_p = ±∞``."""
    eq = lhs_p == rhs_p
    one = ~eq & ~np.isfinite(rhs_p)
    regular = ~eq & ~one & np.isfinite(lhs_p)
    return np.where(regular, rhs_p, 0.0), np.where(regular, 1 / (rhs_p - lhs_p), 0.0), one * 1.0


def _times_linear(p, c0, c1):
    """``p(f) * (c0 + c1 f)``, p ``(powers, n)``, keeping p's powers: the top
    one is 0 wherever the product is read (the recurrence's degree)."""
    out = p * c0
    out[1:] += p[:-1] * c1
    return out


def ispline(kv, order, bias: float = 0.0, continuity=None) -> Space1D:
    """FD-matching I-spline pieces (genspline's ``compute_ispline``),
    ``degp1 = 2 * continuity``.

    On each interval the pieces' values and derivatives up to ``continuity
    - 1`` (default ``order - 1``) at both ends match FD stencils on the
    knots around that end. The stencil abscissae are ``[m - (order-2)/2 +
    bias for m < order-1]`` in knot-index units, linear between knots at
    half-integers: ``bias = (order-2)/2`` is the forward stencil, with
    ``c[j] = f(kv[j])``. ``±∞`` ghosts drop out of the stencils, and an
    unbounded interval carries constant (saturation) pieces. Repeated finite
    knots are rejected: they make the stencils singular.
    """
    kv = _kv(kv)
    order = _order(order, 2)
    if continuity is None:
        continuity = order - 1
    if isinstance(continuity, bool) or not isinstance(continuity, (int, np.integer)) \
            or not 1 <= continuity < order:
        raise InvalidError(f'ispline: continuity must satisfy 1 <= continuity < order = '
                           f'{order}, got {continuity!r}')
    c = int(continuity)
    bias = float(bias)
    base = np.asarray(kv.base)
    n = kv.n_intervals
    rep = (base[:-1] == base[1:]) & np.isfinite(base[:-1])
    if rep.any():
        I = int(np.flatnonzero(rep)[0])
        raise InvalidError(f'ispline: repeated knot {base[I]} (interval {I}); padding '
                           'makes the FD stencils singular, use ±∞ ghosts')

    lo, hi = base[:-1], base[1:]
    with np.errstate(invalid='ignore'):
        width = hi - lo
    skip = (lo == hi) | (np.isinf(lo) & np.isinf(hi))
    inner = ~skip & np.isfinite(width)
    right = ~skip & ~inner & np.isfinite(lo)        # [lo, +∞)
    left = ~skip & ~inner & ~np.isfinite(lo)        # [−∞, hi)

    # FD weights at every end point with a finite knot: W[a, dx, m].
    half = (order - 2) / 2
    offsets = np.array([m - half + bias for m in range(order - 1)])
    ends = np.arange(n + 1)
    W = _fd_weights(kv, ends, offsets, c, np.isfinite(base))

    a_inv_t = np.linalg.inv(poly_matrix(c)).T
    b = np.zeros((n, order, c, 2))
    ii = np.flatnonzero(inner)
    with np.errstate(over='ignore'):
        for dx in range(c):
            scale = (width[ii] ** dx)[:, None]
            b[ii, :-1, dx, 0] = W[ii, dx] * scale
            b[ii, 1:, dx, 1] = W[ii + 1, dx] * scale
    pieces = np.zeros((n, order, 2 * c))
    pieces[ii] = b[ii].reshape(len(ii), order, 2 * c) @ a_inv_t
    ir, il = np.flatnonzero(right), np.flatnonzero(left)
    pieces[ir, :-1, 0] = W[ir, 0]
    pieces[il, 1:, 0] = W[il + 1, 0]
    return Space1D(kv, pieces)


def _fd_weights(kv, ends, offsets, c, finite_end):
    """``W[a, dx]``: genspline's FD weights for the dx-th derivative at
    ``kv[a]``, on the abscissae ``kv[a + offsets] - kv[a]``, for dx <
    ``c``. ±∞ abscissae drop out (weight 0); end points whose knot is not
    finite are left 0 (no interval uses them). Solved in batches, one per
    pattern of dropped abscissae."""
    m = len(offsets)
    W = np.zeros((len(ends), c, m))
    ends = ends[finite_end]
    with np.errstate(invalid='ignore'):
        t = _knots_at(kv, ends[:, None] + offsets[None, :]) - _knots(kv, ends)[:, None]
    fin = np.isfinite(t)
    code = fin @ (1 << np.arange(m))                             # the pattern as bits
    for pattern in np.unique(code):
        rows = np.flatnonzero(code == pattern)
        cols = np.flatnonzero(fin[rows[0]])
        k = len(cols)
        nd = min(c, k)
        if nd == 0:
            continue
        tt = t[np.ix_(rows, cols)]                               # (r, k)
        A = tt[:, None, :] ** np.arange(k)[None, :, None]        # Vandermonde, transposed
        rhs = np.zeros((k, nd))
        rhs[np.arange(nd), np.arange(nd)] = [math.factorial(dx) for dx in range(nd)]
        w = np.linalg.solve(A, np.broadcast_to(rhs, (len(rows), k, nd)))     # (r, k, nd)
        W[ends[rows][:, None, None], np.arange(nd)[None, :, None],
          cols[None, None, :]] = w.transpose(0, 2, 1)
    return W
