"""Axis operators and transfers between spaces (docs/TRANSFERS.md).

- :class:`AxisMatrix`: a sparse ``(n_out, n_in)`` operator along one axis,
  on the host, in row form.
- :func:`prolongation`: the exact transfer from a coarse space into a fine
  one that contains it; :func:`projection`: the L2 projection between any
  two spaces.
"""

from __future__ import annotations

import bisect
import collections
import math

import numpy as np

from ._reference_builders import unreached
from .errors import InvalidError, ShapeError
from .space import Space1D

__all__ = ['AxisMatrix', 'prolongation', 'projection']


class AxisMatrix:
    """A sparse ``(n_out, n_in)`` matrix acting along one axis, float64, on
    the host and immutable.

    Row form: ``cols`` and ``vals``, both ``(n_out, width)``, hold each
    row's entries; unused slots have weight 0 (and column 0). This is the
    layout apply takes as a table and constant pieces.
    """

    __slots__ = ('cols', 'vals', 'n_in', '_t', '__weakref__')

    def __init__(self, cols, vals, n_in: int):
        cols = np.array(cols, np.int64)
        vals = np.array(vals, np.float64)
        n_in = int(n_in)
        if cols.ndim != 2 or cols.shape != vals.shape or cols.shape[1] < 1 or n_in < 1:
            raise ShapeError(f'AxisMatrix: cols and vals must be (n_out, width >= 1) alike '
                             f'and n_in >= 1, got {cols.shape}, {vals.shape}, {n_in}')
        if ((cols < 0) | (cols >= n_in)).any():
            raise InvalidError(f'AxisMatrix: a column outside [0, {n_in})')
        if not np.isfinite(vals).all():
            raise InvalidError('AxisMatrix: entries must be finite')
        cols.flags.writeable = False
        vals.flags.writeable = False
        self.cols, self.vals, self.n_in, self._t = cols, vals, n_in, None

    @classmethod
    def from_triplets(cls, rows, cols, vals, shape) -> 'AxisMatrix':
        """From ``(row, col, value)`` triplets; duplicates add up, and exact
        zeros are dropped."""
        n_out, n_in = (int(n) for n in shape)
        rows, cols = np.asarray(rows, np.int64).ravel(), np.asarray(cols, np.int64).ravel()
        vals = np.asarray(vals, np.float64).ravel()
        key, inv = np.unique(rows * n_in + cols, return_inverse=True)
        v = np.bincount(inv.ravel(), vals, minlength=len(key))
        keep = v != 0
        key, v = key[keep], v[keep]
        r, c = key // n_in, key % n_in
        counts = np.bincount(r, minlength=n_out)
        width = max(int(counts.max(initial=0)), 1)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        slot = np.arange(len(key)) - start[r]
        C = np.zeros((n_out, width), np.int64)
        V = np.zeros((n_out, width))
        C[r, slot], V[r, slot] = c, v
        return cls(C, V, n_in)

    @classmethod
    def from_dense(cls, D) -> 'AxisMatrix':
        D = np.asarray(D, np.float64)
        if D.ndim != 2:
            raise ShapeError(f'AxisMatrix.from_dense: a 2D array, got shape {D.shape}')
        r, c = np.nonzero(D)
        return cls.from_triplets(r, c, D[r, c], D.shape)

    @classmethod
    def identity(cls, n: int) -> 'AxisMatrix':
        return cls(np.arange(n)[:, None], np.ones((n, 1)), n)

    @property
    def shape(self) -> tuple:
        return (self.cols.shape[0], self.n_in)

    @property
    def width(self) -> int:
        return self.cols.shape[1]

    def _triplets(self):
        r, k = np.nonzero(self.vals)
        return r, self.cols[r, k], self.vals[r, k]

    def dense(self) -> np.ndarray:
        D = np.zeros(self.shape)
        r, c, v = self._triplets()
        np.add.at(D, (r, c), v)
        return D

    @property
    def T(self) -> 'AxisMatrix':
        """The transpose, in its own row form."""
        if self._t is None:
            r, c, v = self._triplets()
            t = AxisMatrix.from_triplets(c, r, v, (self.n_in, self.shape[0]))
            t._t = self
            self._t = t
        return self._t

    def __matmul__(self, other: 'AxisMatrix') -> 'AxisMatrix':
        """Composition: ``(self @ other)[i, j] = Σ_k self[i, k] other[k, j]``."""
        if not isinstance(other, AxisMatrix):
            return NotImplemented
        if self.n_in != other.shape[0]:
            raise ShapeError(f'AxisMatrix: {self.shape} @ {other.shape}')
        r, k, a = self._triplets()
        cols = other.cols[k]                                   # (nnz, width_other)
        vals = a[:, None] * other.vals[k]
        rows = np.repeat(r, other.width)
        return AxisMatrix.from_triplets(rows, cols.ravel(), vals.ravel(),
                                        (self.shape[0], other.n_in))

    def prune(self, rtol: float) -> 'AxisMatrix':
        """Entries below ``rtol`` times their row's largest (in magnitude)
        dropped."""
        if not 0 <= rtol < 1:
            raise InvalidError(f'AxisMatrix.prune: rtol in [0, 1), got {rtol!r}')
        a = np.abs(self.vals)
        keep = (a >= rtol * a.max(axis=1, keepdims=True)) & (a > 0)
        r, k = np.nonzero(keep)
        return AxisMatrix.from_triplets(r, self.cols[r, k], self.vals[r, k], self.shape)

    def __repr__(self):
        return f'AxisMatrix(shape={self.shape}, width={self.width})'


# ---- spaces as polynomials on intervals ------------------------------------

def _compose(p, a, b):
    """``p(a + b f)``, coefficients low to high in the last axis."""
    out = np.zeros_like(p)
    for e in range(p.shape[-1]):
        for m in range(e + 1):
            out[..., m] += math.comb(e, m) * a ** (e - m) * b ** m * p[..., e]
    return out


def _pad(p, D):
    return np.pad(p, [(0, 0)] * (p.ndim - 1) + [(0, D - p.shape[-1])])


def _active(s: Space1D, I: int, D: int) -> dict:
    """Coefficient address -> its (summed) piece on interval I, padded to D,
    for the slots whose piece is not 0."""
    out = {}
    row = s.pieces[I % s.coef_period]
    for k in range(s.order):
        if row[k].any():
            a = int((I * s.stride + s.table[I % s.period, k]) % s.extent)
            out[a] = out.get(a, 0.0) + _pad(row[k], D)
    return out


def _check_refines(kc, kf):
    """Every coarse knot is a fine knot, with at least its multiplicity, and
    the end knots (the period, the ghosts) agree."""
    if kc.base[0] != kf.base[0] or kc.base[-1] != kf.base[-1]:
        raise InvalidError(f'prolongation: the knot vectors end differently '
                           f'({kc.base[0]}, {kc.base[-1]}) vs ({kf.base[0]}, {kf.base[-1]})')
    mc, mf = collections.Counter(kc.base), collections.Counter(kf.base)
    for v, m in mc.items():
        if mf[v] < m:
            raise InvalidError(f'prolongation: the fine knot vector does not refine the coarse '
                               f'one: knot {v} has multiplicity {mf[v]} < {m}')


def _coarse_interval(kc_base, lo, hi) -> int:
    """The coarse interval that holds the fine interval [lo, hi): by its
    midpoint if finite, else by its finite end (an unbounded fine interval
    lies in the coarse one of the same ghost)."""
    if math.isfinite(lo) and math.isfinite(hi):
        x = (lo + hi) / 2
    else:
        x = lo                      # [b, +∞) by b; [-∞, a) by -∞
    return max(0, min(bisect.bisect_right(kc_base, x) - 1, len(kc_base) - 2))


def prolongation(coarse: Space1D, fine: Space1D) -> AxisMatrix:
    """The exact transfer ``P`` with ``f_fine(P c) = f_coarse(c)`` for every
    ``c`` (``(fine.extent, coarse.extent)``), built from the pieces for any
    layout. It exists when the coarse space lies in the fine one; otherwise
    this raises :class:`InvalidError`.

    The fine knot vector must refine the coarse one: every coarse knot a fine
    knot with at least its multiplicity, the same end knots. Each coarse
    coefficient's column is the least-squares solution over the fine
    intervals its fine coefficients touch (its own pieces, rewritten in each
    fine interval's coordinate, where it is active; 0 elsewhere); the
    residual decides whether the spaces are nested.
    """
    if not isinstance(coarse, Space1D) or not isinstance(fine, Space1D):
        raise TypeError('prolongation: two Space1D (or two Space, for a Kron)')
    kc, kf = coarse.kv, fine.kv
    _check_refines(kc, kf)
    bc, bf = np.asarray(kc.base), np.asarray(kf.base)
    D = max(coarse.degp1, fine.degp1)
    skip_f = unreached(kf)
    fine_on, coarse_on = {}, {}                 # J -> {address: piece (D,)}
    by_fine = collections.defaultdict(list)     # fine address -> intervals J
    by_coarse = collections.defaultdict(list)   # coarse address -> intervals J
    for J in range(fine.n):
        if skip_f[J]:
            continue
        lo, hi = float(bf[J]), float(bf[J + 1])
        I = _coarse_interval(kc.base, lo, hi)
        wc = bc[I + 1] - bc[I]
        if math.isfinite(wc) and math.isfinite(lo) and math.isfinite(hi):
            a, b = (lo - bc[I]) / wc, (hi - lo) / wc
        else:
            a, b = 0.0, 0.0                     # constants on unbounded intervals
        fine_on[J] = _active(fine, J, D)
        coarse_on[J] = {k: _compose(v, a, b) for k, v in _active(coarse, I, D).items()}
        for k in fine_on[J]:
            by_fine[k].append(J)
        for k in coarse_on[J]:
            by_coarse[k].append(J)

    rows, cols, vals = [], [], []
    for c in range(coarse.extent):
        support = by_coarse.get(c)
        if not support:
            continue                            # identically 0 (dead)
        U = sorted({u for J in support for u in fine_on[J]})
        E = sorted({J for u in U for J in by_fine[u]})
        col = {u: i for i, u in enumerate(U)}
        A = np.zeros((len(E) * D, len(U)))
        rhs = np.zeros(len(E) * D)
        for e, J in enumerate(E):
            for u, piece in fine_on[J].items():
                if u in col:
                    A[e * D:(e + 1) * D, col[u]] += piece
            if c in coarse_on[J]:
                rhs[e * D:(e + 1) * D] = coarse_on[J][c]
        x, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        resid = np.abs(A @ x - rhs).max(initial=0.0)
        if resid > 1e-9 * (1.0 + np.abs(rhs).max(initial=0.0)):
            raise InvalidError(f'prolongation: the coarse space is not in the fine one: coarse '
                               f'coefficient {c} is reproduced only to {resid:.3g}')
        keep = np.abs(x) > 1e-12 * np.abs(x).max(initial=0.0)
        rows += [U[i] for i in np.flatnonzero(keep)]
        cols += [c] * int(keep.sum())
        vals += list(x[keep])
    return AxisMatrix.from_triplets(rows, cols, vals, (fine.extent, coarse.extent))


def _values(s: Space1D, xs, intervals) -> np.ndarray:
    """``(len(xs), extent)``: the basis at points ``xs``, each inside the
    given (finite) interval of ``s``."""
    xs, I = np.asarray(xs, np.float64), np.asarray(intervals, np.int64)
    base = np.asarray(s.kv.base)
    f = (xs - base[I]) / (base[I + 1] - base[I])
    pieces = s.pieces[I % s.coef_period]                 # (n, order, degp1)
    vals = pieces[..., -1]
    for e in range(s.degp1 - 2, -1, -1):
        vals = vals * f[:, None] + pieces[..., e]
    addr = (I[:, None] * s.stride + s.table[I % s.period]) % s.extent
    out = np.zeros((len(xs), s.extent))
    np.add.at(out, (np.repeat(np.arange(len(xs)), s.order), addr.ravel()), vals.ravel())
    return out


def projection(src: Space1D, dst: Space1D) -> AxisMatrix:
    """The L2 projection of ``src`` onto ``dst``, ``(dst.extent,
    src.extent)``, for any pair of spaces on knot vectors with the same end
    knots. Equal to :func:`prolongation`, to rounding, where that exists.

    - **Finite knots:** the Gram matrices ``G_dst``, ``G_dst,src`` are
      integrated exactly (Gauss–Legendre) on the common refinement of both
      knot vectors.
    - **Unbounded intervals:** a mismatch there has infinite L2 error, so on
      each ghost interval the projection matches the source's constant
      exactly (a constraint), and minimizes the L2 error on the finite
      knots over what is left. A saturation coefficient takes the source's
      saturation value.
    - **Dead coefficients** (no interval sees them) stay 0.
    - The rows are dense, decaying away from the diagonal: :meth:`prune`.
    """
    if not isinstance(src, Space1D) or not isinstance(dst, Space1D):
        raise TypeError('projection: two Space1D (or two Space, for a Kron)')
    ks, kd = src.kv, dst.kv
    if ks.base[0] != kd.base[0] or ks.base[-1] != kd.base[-1]:
        raise InvalidError(f'projection: the knot vectors end differently '
                           f'({ks.base[0]}, {ks.base[-1]}) vs ({kd.base[0]}, {kd.base[-1]})')
    bs, bd = np.asarray(ks.base), np.asarray(kd.base)
    fin = np.unique(np.concatenate([bs[np.isfinite(bs)], bd[np.isfinite(bd)]]))
    # exact for G_dst (degree 2 degp1_dst - 2) and G_dst,src
    ng = max(src.degp1, dst.degp1)
    t, w = np.polynomial.legendre.leggauss(ng)
    lo, hi = fin[:-1, None], fin[1:, None]
    xs = ((lo + hi) / 2 + (hi - lo) / 2 * t).ravel()
    ws = ((hi - lo) / 2 * w).ravel()
    Bs = _values(src, xs, np.searchsorted(bs, xs, side='right') - 1)
    Bd = _values(dst, xs, np.searchsorted(bd, xs, side='right') - 1)
    G = Bd.T @ (ws[:, None] * Bd)
    Gs = Bd.T @ (ws[:, None] * Bs)
    # One constraint per unbounded interval of dst that x reaches: its
    # constant equals src's on the same ghost.
    C, Cs = [], []
    skip = unreached(kd)
    for U in range(dst.n):
        if skip[U] or np.isfinite(bd[U + 1] - bd[U]):
            continue
        if math.isfinite(bd[U]):                        # [b, +∞): src's starts at its
            V = int(np.flatnonzero(np.isfinite(bs)).max())     # last finite knot
        else:                                           # [-∞, a): after src's last -∞
            V = int(np.flatnonzero(bs == -math.inf).max())
        row = np.zeros(dst.extent)
        for k, p in _active(dst, U, dst.degp1).items():
            row[k] += p[0]
        srow = np.zeros(src.extent)
        for k, p in _active(src, V, src.degp1).items():
            srow[k] += p[0]
        C.append(row)
        Cs.append(srow)
    n = dst.extent
    if C:
        C, Cs = np.array(C), np.array(Cs)
        K = np.block([[G, C.T], [C, np.zeros((len(C), len(C)))]])
        P = np.linalg.lstsq(K, np.vstack([Gs, Cs]), rcond=None)[0][:n]
    else:
        P = np.linalg.lstsq(G, Gs, rcond=None)[0]
    P[np.abs(P) <= 1e-14 * np.abs(P).max(initial=0.0)] = 0.0
    return AxisMatrix.from_dense(P)
