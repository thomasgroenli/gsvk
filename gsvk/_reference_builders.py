"""The builder oracle, as ``gsvk.reference.bspline`` / ``ispline``.

genspline's scalar builders (genspline/bspline.py, ispline.py,
polynomial.py and util.FD), ported with their limit branches: Cox–de Boor
one basis function at a time and FD-matching one interval at a time, on
sparse polynomials. Pure Python and slow; :func:`gsvk.bspline` and
:func:`gsvk.ispline` are the vectorized builders checked against these.

Both return dense pieces in genspline's look-back layout,
``(n_intervals, order, degp1)`` float64: ``[I, idx]`` is the piece on
interval ``I`` of basis function ``(I + idx) mod n_intervals``, in local
``f ∈ [0, 1]``. An interval no sample reaches (zero width: repeated
knots, or the same infinity at both ends) carries zeros.

Changes from genspline:

- **Each piece in its interval's coordinate.** genspline runs a basis
  function's recurrence in ``u = x - kv[i]`` (its first knot) and then
  substitutes ``u = (kv[i+j] - kv[i]) + width * f`` for each interval. On an
  interval much narrower than the support that substitution cancels: the
  error grows as ``eps * (support / width) ** degree``. An order-7 basis on
  an interval 2353 wide among knots ~1e7 apart summed to -1.3e5 instead of 1
  (2026-10-08). Here the same recurrence, with the same limit branches,
  runs once per supporting interval in that interval's ``f``: each factor is
  ``α + β f`` with ``|α|, |β| <= 1`` where it matters, and nothing cancels.
- **Exact zeros only.** ``_Poly`` drops a coefficient only when it is
  exactly 0, which is all the limit branches need: a missing power never
  multiplies an infinite one. genspline's ``Polynomial`` drops ``|c| <
  machine epsilon``, an absolute threshold. In its ``u`` coordinates, whose
  coefficients scale as ``width**-k``, that lost real coefficients when the
  knot spacing was far from 1: a cubic came out wrong by up to 25 at spacing
  1e5 or 1e-6, order 5 already at 1e4 (measured 2026-10-08). In local
  coordinates the coefficients are O(1) and no threshold is needed.
- **Unbounded I-spline intervals** get their constant pieces (the ``dx = 0``
  stencil weights) directly. genspline solves the Hermite system there too
  and relies on that epsilon to drop the round-off in the non-constant terms.
- **Unreached intervals are zeroed.** genspline leaves whatever the
  recurrence gives on a zero-width interval: 1 at order 1, and at the seam of
  a padded knot vector (where the periodic extension's ``a + (b - a)`` can
  miss ``b`` by an ulp, so the knots there are not exactly equal) pieces of
  an almost zero-width interval. No sample reaches them.
- **Validation** raises :class:`InvalidError` instead of asserting.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import InvalidError
from .knot_vector import KnotVector

__all__ = ['bspline', 'dx', 'fd', 'integral', 'integral_transform', 'ispline', 'poly_matrix',
           'unreached']


class _Poly(dict):
    """Sparse polynomial ``{power: coefficient}`` (genspline's Polynomial).
    An exact 0 is not stored."""

    def __missing__(self, k):
        return 0.0

    def __setitem__(self, k, v):
        if v == 0:
            self.pop(k, None)
        else:
            super().__setitem__(k, v)

    @classmethod
    def of(cls, coefs: dict) -> '_Poly':
        p = cls()
        for k, v in coefs.items():
            p[k] = v
        return p

    def __add__(self, other: '_Poly') -> '_Poly':
        p = _Poly()
        for k, v in list(self.items()) + list(other.items()):
            p[k] += v
        return p

    def __mul__(self, other) -> '_Poly':
        if not isinstance(other, _Poly):
            other = _Poly.of({0: other})
        p = _Poly()
        for i, a in self.items():
            for j, b in other.items():
                p[i + j] += a * b
        return p

    def __pow__(self, e: int) -> '_Poly':
        p = _Poly.of({0: 1.0})
        for _ in range(e):
            p = p * self
        return p

    def subs(self, q: '_Poly') -> '_Poly':
        """``self(q)``."""
        out = _Poly()
        for i, c in self.items():
            out = out + (q ** i) * c
        return out

    def dense(self, length: int) -> list:
        out = [0.0] * length
        for k, v in self.items():
            out[k] = v
        return out


def _kv(kv) -> KnotVector:
    return kv if isinstance(kv, KnotVector) else KnotVector(kv)


def unreached(kv: KnotVector) -> np.ndarray:
    """Per interval: no x is ever encoded into it (its knots are equal,
    finite or the same infinity)."""
    b = np.asarray(kv.base)
    return b[:-1] == b[1:]


def _order(order, lo: int) -> int:
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < lo:
        raise InvalidError(f'order must be an integer >= {lo}, got {order!r}')
    return int(order)


def bspline(kv, order) -> np.ndarray:
    """genspline's ``compute_bspline``: Cox–de Boor B-spline pieces of
    ``order`` (degree ``order - 1``) over ``kv``, ``(n, order, order)``.

    Boundaries are the knot vector's: plain (periodic); ``left_pad(p)``
    and ``right_pad(p)`` (clamped pieces); ``±∞`` ghosts (saturation).
    """
    kv = _kv(kv)
    order = _order(order, 1)
    n = kv.n_intervals
    if order > n:
        raise InvalidError(f'bspline: order {order} > {n} intervals; pad the knot vector '
                           '(e.g. kv.right_pad(order - 1))')
    k = order - 1

    # The recurrence's linear factors as polynomials in the target
    # interval's f, x = x0 + w f, with genspline's limits: 0 for equal knots,
    # and for ±∞ knots the limit at finite x.
    def mul_factor(rhs, lhs, x0, w):
        """``(x - lhs) / (rhs - lhs)``."""
        if rhs == lhs:
            return _Poly()
        if not math.isfinite(lhs):
            return _Poly.of({0: 1.0})
        if not math.isfinite(rhs):
            return _Poly()
        q = 1 / (rhs - lhs)
        return _Poly.of({0: (x0 - lhs) * q, 1: w * q})

    def add_factor(rhs_p, lhs_p, x0, w):
        """``(rhs_p - x) / (rhs_p - lhs_p)``."""
        if lhs_p == rhs_p:
            return _Poly()
        if not math.isfinite(rhs_p):
            return _Poly.of({0: 1.0})
        if not math.isfinite(lhs_p):
            return _Poly()
        q = 1 / (rhs_p - lhs_p)
        return _Poly.of({0: (rhs_p - x0) * q, 1: -w * q})

    def B(i):
        """Basis function i (support from kv[i]): its piece on each
        supporting interval j, the interval (i + j) mod n, in that
        interval's f."""
        # Support starting at +∞ (the look-back wrap through a right ghost):
        # identically 0.
        if kv[i] == math.inf:
            return {}
        # A −∞ ghost only: the periodic extension past the last knot has
        # virtual +∞ knots that no ghost stands for. Suppress the phantom
        # step functions they would make.
        if i + order > kv.n_knots - 1 and kv.extent == math.inf and math.isfinite(kv.base[-1]):
            return {}
        out = {}
        for jt in range(order):
            x0 = kv[i + jt]
            w = kv[i + jt + 1] - x0 if math.isfinite(x0) else math.nan
            # polys[j]: the coefficient of N_{i+j, d}, level by level down to
            # d = 0, where polys[jt] is the piece on interval i + jt. Only the
            # nodes whose support covers that interval are expanded: the
            # others never feed it.
            polys = {0: _Poly.of({0: 1.0})}
            for r in range(k):
                for j in reversed(range(r + 1)):
                    if not j <= jt <= j + k - r:
                        continue
                    lhs, rhs = kv[i + j], kv[i + j + k - r]
                    lhs_p, rhs_p = kv[i + j + 1], kv[i + j + 1 + k - r]
                    polys[j + 1] = (polys.get(j + 1, _Poly())
                                    + polys[j] * add_factor(rhs_p, lhs_p, x0, w))
                    polys[j] = polys[j] * mul_factor(rhs, lhs, x0, w)
            p = polys.get(jt, _Poly())
            if p:
                out[jt] = p
        return out

    pieces = np.zeros((n, order, order))
    for i in range(n):
        for j, p in B(i).items():
            pieces[(i + j) % n, k - j] = p.dense(order)
    pieces[unreached(kv)] = 0.0
    return pieces


def fd(t, dx: int) -> np.ndarray:
    """genspline's ``util.FD``: weights ``w`` with ``Σ w[j] f(t[j]) ≈
    f^(dx)(0)`` for abscissae ``t``. ±∞ abscissae get weight 0 (their limit)
    and drop out of the Vandermonde; with ``dx`` >= the number of finite
    abscissae, all weights are 0."""
    t = np.asarray(t, np.float64)
    finite = np.isfinite(t)
    m = int(finite.sum())
    w = np.zeros_like(t)
    if dx >= m:
        return w
    a = np.vander(t[finite], m, increasing=True).T
    b = np.zeros(m)
    b[dx] = math.factorial(dx)
    w[finite] = np.linalg.solve(a, b)
    return w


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


def ispline(kv, order, bias: float = 0.0, continuity=None) -> np.ndarray:
    """genspline's ``compute_ispline``: FD-matching pieces, ``(n, order,
    2*continuity)``. On each interval the pieces' values and derivatives up
    to ``continuity - 1`` at both ends match FD stencils on the knots around
    that end (look-back: piece ``idx`` is basis function ``(I + idx) mod n``).

    The stencil abscissae are ``[m - (order-2)/2 + bias for m < order-1]``
    in knot-index units around each end, linear between knots at
    half-integers. ``bias = (order-2)/2`` is the forward stencil, with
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
    continuity = int(continuity)
    bias = float(bias)
    n = kv.n_intervals
    for i in range(n):
        if kv.base[i] == kv.base[i + 1] and math.isfinite(kv.base[i]):
            raise InvalidError(f'ispline: repeated knot {kv.base[i]} (interval {i}); padding '
                               'makes the FD stencils singular, use ±∞ ghosts')

    a_inv_t = np.linalg.inv(poly_matrix(continuity)).T
    half = (order - 2) / 2
    offsets = [m - half + bias for m in range(order - 1)]

    def stencil(at):
        return [kv[at + off] - kv[at] for off in offsets]

    pieces = np.zeros((n, order, 2 * continuity))
    for i in range(n):
        lhs, rhs = kv[i], kv[i + 1]
        if lhs == rhs or (math.isinf(lhs) and math.isinf(rhs)):
            continue                                    # never reached
        width = rhs - lhs
        if math.isfinite(width):
            b = np.zeros((order, continuity, 2))
            for dx in range(continuity):
                b[:-1, dx, 0] = fd(stencil(i), dx) * width ** dx
                b[1:, dx, 1] = fd(stencil(i + 1), dx) * width ** dx
            pieces[i] = b.reshape(order, -1) @ a_inv_t
        elif math.isfinite(lhs):
            pieces[i, :-1, 0] = fd(stencil(i), 0)       # [lhs, +∞): saturation
        else:
            pieces[i, 1:, 0] = fd(stencil(i + 1), 0)    # [−∞, rhs)
    return pieces


def _derivative_order(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise InvalidError(f'dx: the derivative order must be an integer >= 0, got {k!r}')
    return int(k)


def _local(pieces, I):
    """Interval I's pieces as _Poly, per slot."""
    return [_Poly.of(dict(enumerate(row))) for row in pieces[I % pieces.shape[0]]]


def dx(kv, pieces, k: int = 1) -> np.ndarray:
    """genspline's ``Basis.dx[k]``: the k-th world derivative of each piece,
    ``d^k/df^k`` times ``width ** -k``, ``(n, order, max(degp1 - k, 1))``.
    Full period: each interval's pieces scale by its own width. An unbounded
    interval scales by 0; an unreached one carries zeros."""
    kv = _kv(kv)
    k = _derivative_order(k)
    n = kv.n_intervals
    pieces = np.asarray(pieces, np.float64)
    order, degp1 = pieces.shape[1:]
    out = np.zeros((n, order, max(degp1 - k, 1)))
    skip = unreached(kv)
    for I in range(n):
        if skip[I]:
            continue
        scale = (kv[I + 1] - kv[I]) ** (-k)
        for idx, p in enumerate(_local(pieces, I)):
            d = p
            for _ in range(k):
                d = _Poly.of({e - 1: e * c for e, c in d.items() if e > 0})
            if d:
                out[I, idx] = (d * scale).dense(out.shape[2])
    return out


def integral(kv, pieces):
    """genspline's ``Basis.integral``: the order ``p + 1`` antiderivative
    pieces, ``(n, order + 1, degp1 + 1)``, and ``K``, each basis function's
    full integral (``inf`` for one that saturates on an unbounded interval).

    New basis function ``i`` is ``A_{i-1}/K_{i-1} - A_i/K_i``, with ``A_c(x)``
    the integral of function ``c`` up to x; with the coefficients from
    :func:`integral_transform`, the new spline is the antiderivative of the
    old one. Needs genspline's layout: identity addressing, extent ``n``.
    """
    kv = _kv(kv)
    pieces = np.asarray(pieces, np.float64)
    n = kv.n_intervals
    p = pieces.shape[1]
    degp1 = pieces.shape[2]
    polys = [_local(pieces, I) for I in range(n)]
    width = [kv[I + 1] - kv[I] for I in range(n)]
    skip = unreached(kv)

    def anti(poly):
        return _Poly.of({e + 1: c / (e + 1) for e, c in poly.items()})

    # R[j, idx]: the integral of function (j + idx) mod n up to kv[j]; K[c]:
    # its full integral (an I-spline's can be negative). A non-zero piece on
    # an unbounded interval makes it ∞; a function with K = 0 or ∞ has no
    # A/K term.
    R = np.zeros((n, p))
    K = np.zeros(n)
    for c in range(n):
        running = 0.0
        for o in range(p):
            j = (c - p + 1 + o) % n
            idx = p - 1 - o
            R[j, idx] = running
            poly = polys[j][idx]
            if poly:
                if not math.isfinite(width[j]):
                    running = math.inf
                else:
                    running += sum((anti(poly) * width[j]).values())
        K[c] = running

    def ratio(I, idx, Kc):
        """A_c / K_c on interval I for function c in slot idx."""
        local = anti(polys[I][idx]) * width[I] if math.isfinite(width[I]) else _Poly()
        return (_Poly.of({0: R[I, idx]}) + local) * (1.0 / Kc)

    out = np.zeros((n, p + 1, degp1 + 1))
    for I in range(n):
        if skip[I]:
            continue
        for idx in range(p + 1):
            c_new, c_prev = (I + idx) % n, (I + idx - 1) % n
            new = _Poly()
            if idx < p and K[c_new] != 0 and math.isfinite(K[c_new]):
                new = ratio(I, idx, K[c_new])
            prev = _Poly()
            if K[c_prev] != 0 and math.isfinite(K[c_prev]):
                prev = _Poly.of({0: 1.0}) if idx == 0 else ratio(I, idx - 1, K[c_prev])
            out[I, idx] = (prev + new * -1.0).dense(degp1 + 1)
    return out, K


def integral_transform(c, K, c0: float = 0.0) -> np.ndarray:
    """The integral's coefficient transform: ``c'[i+1] = c'[i] + c[i] K[i]``
    around the cycle of coefficients, ``c0`` where the walk starts.

    The new spline's derivative telescopes to the old spline only where
    every link holds, and a cycle has one link too many. genspline always
    starts at 0 and leaves the link from ``n - 1`` back to 0 open: unless
    ``Σ c K = 0``, its antiderivative was wrong over function ``n - 1``'s
    whole support. Here the walk starts just after a break, a function with
    ``K = 0`` (identically 0) or ``K = ∞`` (saturating): there the open link
    multiplies nothing. Padded and ghost knot vectors have breaks. A plainly
    periodic space has none, and has a (periodic) antiderivative only if
    ``Σ c K = 0``; otherwise this raises. A saturating function's ``c`` must
    be 0: its antiderivative grows without bound.
    """
    c = np.asarray(c, np.float64)
    n = len(K)
    for i in range(n):
        if not math.isfinite(K[i]) and c[i] != 0:
            raise InvalidError(f'integral: coefficient {i} saturates (infinite integral) and '
                               'must be 0')
    breaks = [i for i in range(n) if K[i] == 0 or not math.isfinite(K[i])]
    if breaks:
        start = (breaks[-1] + 1) % n
    else:
        start = 0
        total = sum(c[i] * K[i] for i in range(n))
        bound = 1e-9 * (sum(abs(c[i] * K[i]) for i in range(n)) + abs(c0))
        if abs(total) > bound:
            raise InvalidError(f'integral: a periodic spline has a periodic antiderivative only '
                               f'if its integral over the period, Σ c K = {total!r}, is 0')
    out = np.empty(n)
    out[start] = c0
    for m in range(n - 1):
        i = (start + m) % n
        out[(i + 1) % n] = out[i] if not math.isfinite(K[i]) else out[i] + c[i] * K[i]
    return out
