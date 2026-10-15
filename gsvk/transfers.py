"""Axis operators and transfers between spaces (docs/TRANSFERS.md).

- :class:`AxisMatrix`: a sparse ``(n_out, n_in)`` operator along one axis,
  on the host, in row form.
- :func:`prolongation`: the exact transfer from a coarse space into a fine
  one that contains it; :func:`projection`: the L2 projection between any
  two spaces. Given two :class:`~gsvk.Space`, both return a :class:`Kron`.
- :class:`Kron`: the tensor product of axis matrices, applied to coefficient
  tensors on the GPU, one gather per axis.
"""

from __future__ import annotations

import bisect
import collections
import math
import threading
import time
import weakref

import numpy as np

from ._reference_builders import unreached
from .basis import Basis1D
from .device import Device, Tensor
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, ShapeError
from .kernel import wait_idle
from .identity import interpolate
from .space import Space, Space1D
from .validate import MAX_NDIM

__all__ = ['AxisMatrix', 'Kron', 'prolongation', 'projection']


class AxisMatrix:
    """A sparse ``(n_out, n_in)`` matrix acting along one axis, float64, on
    the host and immutable.

    Row form: ``cols`` and ``vals``, both ``(n_out, width)``, hold each
    row's entries; unused slots have weight 0 (and column 0). This is the
    layout a gather takes as a table and constant pieces.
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

    @property
    def is_identity(self) -> bool:
        n = self.shape[0]
        return (n == self.n_in and self.width == 1 and (self.vals[:, 0] == 1).all()
                and (self.cols[:, 0] == np.arange(n)).all())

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
    if isinstance(coarse, Space) and isinstance(fine, Space):
        return Kron([prolongation(c, f) for c, f in _pairs(coarse, fine, 'prolongation')])
    if not isinstance(coarse, Space1D) or not isinstance(fine, Space1D):
        raise InvalidError('prolongation: two Space1D (or two Space, for a Kron)')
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
    if isinstance(src, Space) and isinstance(dst, Space):
        return Kron([projection(a, b) for a, b in _pairs(src, dst, 'projection')])
    if not isinstance(src, Space1D) or not isinstance(dst, Space1D):
        raise InvalidError('projection: two Space1D (or two Space, for a Kron)')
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


def _pairs(a: Space, b: Space, what: str):
    if a.ndim != b.ndim:
        raise ShapeError(f'{what}: {a.ndim} dims and {b.ndim}')
    return zip(a.dims, b.dims)


# ---- Kron: the tensor product on the GPU ----------------------------------

_lock = threading.Lock()
# Per device (weak on it): AxisMatrix -> Basis1D, weak on the matrix; the
# identity pieces and dense position grids by shape, weak on the tensor.
_uploads: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _caches(dev: Device) -> tuple:
    c = _uploads.get(dev)
    if c is None:
        c = _uploads[dev] = (weakref.WeakKeyDictionary(), weakref.WeakValueDictionary())
    return c


def _ident(dev: Device) -> Basis1D:
    """The order-1 identity basis: address I (stride 1, table [[0]])."""
    with _lock:
        _, grids = _caches(dev)
        b = grids.get(('ident',))
        if b is None or not b.alive:
            b = grids[('ident',)] = dev.tensor(np.ones((1, 1, 1), np.float32))
            b.read_only = True
    return Basis1D(b, 1, None)


def _axis_basis(dev: Device, M: AxisMatrix) -> Basis1D:
    """M as a basis: row j's weights as constant pieces, its columns as the
    table (absolute, stride 0)."""
    with _lock:
        mats, _ = _caches(dev)
        e = mats.get(M)
        if e is None or not (e.pieces.alive and e.table.alive):
            pieces = dev.tensor(M.vals.astype(np.float32)[:, :, None])
            table = dev.tensor(M.cols.astype(np.int32))
            pieces.read_only = table.read_only = True
            e = mats[M] = Basis1D(pieces, 0, table)
    return e


def _grid(dev: Device, shape: tuple) -> Tensor:
    """Every point of a grid as encoded positions: interval = index, frac 0."""
    with _lock:
        _, grids = _caches(dev)
        t = grids.get(shape)
        if t is None or not t.alive:
            idx = np.indices(shape).reshape(len(shape), -1).T
            e = np.zeros(idx.shape, ENCODED)
            e['interval'] = idx
            t = grids[shape] = dev.tensor(e)
            t.read_only = True
    return t


class _Plan:
    """A Kron's passes for one device, channel count and input shape: per
    pass order, (axis, the input's view shape, the sample grid, the bases)
    and an exactly sized buffer for each intermediate result."""

    def __init__(self, kron: 'Kron', dev: Device, shape_in: tuple, n_ch: int):
        self.dev, self.n_ch, self.shape_in = dev, n_ch, shape_in
        mats = [m if m is not None else AxisMatrix.identity(n) for m, n in zip(kron.mats, shape_in)]
        active = [d for d, m in enumerate(kron.mats) if m is not None and not m.is_identity] or [0]
        self.mats = mats
        self.shape_out = tuple(m.shape[0] for m in mats)
        self.ident = _ident(dev)
        self.bases = {d: _axis_basis(dev, mats[d]) for d in active}
        orders = {'ascending': active} if len(active) == 1 else \
            {'ascending': active, 'descending': active[::-1]}
        self.passes = {k: self._passes(o) for k, o in orders.items()}
        self.order = 'ascending'
        self.measured = len(orders) == 1

    def _passes(self, order):
        out, shape = [], list(self.shape_in)
        for k, d in enumerate(order):
            s_in = tuple(shape)
            shape[d] = self.mats[d].shape[0]
            s_out = tuple(shape)
            outer, rest = math.prod(s_in[:d]), s_in[d + 1:]
            lead = (outer,) if outer > 1 else ()
            primal = lead + (s_in[d],) + rest + (self.n_ch,)
            grid = _grid(self.dev, lead + (s_out[d],) + rest)
            bases = ([self.ident] if lead else []) + [self.bases[d]] + [self.ident] * len(rest)
            n = math.prod(s_out)
            buf = None if k == len(order) - 1 else self.dev.empty((n, self.n_ch))
            out.append((primal, grid, bases, n, buf))
        return out

    def run(self, src: Tensor, dst: Tensor, accumulate: bool, order: str) -> None:
        passes = self.passes[order]
        cur = src
        for k, (primal, grid, bases, n, buf) in enumerate(passes):
            last = buf is None
            out = dst.view((n, self.n_ch)) if last else buf
            interpolate(bases, grid, cur.view(primal), out, accumulate and last)
            cur = out

    def choose_order(self, src: Tensor) -> None:
        """Both orders, interleaved, the fastest of three runs each, into a
        scratch output; then the slower order's buffers are let go."""
        trial = self.dev.empty(self.shape_out + (self.n_ch,))
        best = {}
        for _ in range(3):
            for name in self.passes:
                wait_idle(self.dev)
                t0 = time.perf_counter()
                self.run(src, trial, False, name)
                wait_idle(self.dev)
                dt = time.perf_counter() - t0
                best[name] = min(best.get(name, dt), dt)
        trial.free()
        self.order = min(best, key=best.get)
        self.passes = {self.order: self.passes[self.order]}
        self.measured = True


class Kron:
    """``⊗_d M_d``: one :class:`AxisMatrix` per axis (``None`` for an
    identity axis), applied to coefficient tensors ``(*shape_in, n_ch)`` ->
    ``(*shape_out, n_ch)`` on the GPU (docs/TRANSFERS.md §4).

    - ``K.apply(src, dst, accumulate=True)``; ``K @ src`` (a new tensor).
    - ``K.T``: the transposes, in their own row form, so restriction gathers.
    - One gather per non-identity axis (``None``, or an identity
      matrix, takes none): the axes before it merged into
      one identity dimension, those after it identity dimensions, the
      samples every point of the pass's output grid (positions cached per
      device and shape). The passes chain through two scratch tensors.
    - The passes run from axis 0 up, prolongation's best order. The other
      order wins on some restrictions (docs/TRANSFERS.md §4.1):
      ``K.tune(src)`` measures both for ``src``'s device, input shape and
      channel count and keeps the faster.
    - The first apply for a device, shape and channel count uploads, so it
      must not be inside a capture.
    """

    __array_ufunc__ = None

    def __init__(self, mats):
        mats = list(mats)
        if not 1 <= len(mats) <= MAX_NDIM:
            raise ShapeError(f'Kron: 1 to MAX_NDIM={MAX_NDIM} axes, got {len(mats)}')
        for m in mats:
            if m is not None and not isinstance(m, AxisMatrix):
                raise InvalidError(f'Kron: AxisMatrix or None per axis, got {type(m).__name__}')
        self.mats = tuple(mats)
        self._t = None
        self._plans = {}

    @property
    def ndim(self) -> int:
        return len(self.mats)

    @property
    def T(self) -> 'Kron':
        if self._t is None:
            self._t = Kron([m.T if m is not None else None for m in self.mats])
            self._t._t = self
        return self._t

    def _plan(self, src: Tensor) -> _Plan:
        if not isinstance(src, Tensor):
            raise InvalidError(f'Kron: src must be a gsvk.Tensor, got {type(src).__name__}')
        if src.dtype != np.float32 or src.ndim != self.ndim + 1:
            raise ShapeError(f'Kron: src must be float32 (*shape_in, n_ch) with '
                             f'{self.ndim} axes, got {src.dtype} {src.shape}')
        shape_in, n_ch = src.shape[:-1], src.shape[-1]
        for d, (m, n) in enumerate(zip(self.mats, shape_in)):
            if m is not None and m.n_in != n:
                raise ShapeError(f'Kron: axis {d} takes {m.n_in}, src has {n}')
        key = (src.device, shape_in, n_ch)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = _Plan(self, src.device, shape_in, n_ch)
        return plan

    def apply(self, src: Tensor, dst: Tensor, accumulate: bool = True) -> None:
        """``dst += (⊗ M_d) src`` (``dst = …`` with ``accumulate=False``)."""
        plan = self._plan(src)
        if not isinstance(dst, Tensor) or dst.shape != plan.shape_out + (plan.n_ch,) \
                or dst.dtype != np.float32:
            raise ShapeError(f'Kron: dst must be float32 {plan.shape_out + (plan.n_ch,)}, got '
                             f'{getattr(dst, "dtype", None)} {getattr(dst, "shape", None)}')
        if dst.device is not src.device:
            raise DeviceMismatchError('Kron: src and dst are on different devices')
        if dst.aliases(src):
            raise InvalidError('Kron: dst is src (or a view of it); the passes would overwrite '
                               'what they read')
        plan.run(src, dst, accumulate, plan.order)

    def tune(self, src: Tensor) -> str:
        """Time both pass orders (from axis 0 up, and down) on ``src``'s
        device, input shape and channel count, and keep the faster for every
        later apply with them; returns it, ``'ascending'`` or
        ``'descending'``. It waits for the device between timed calls, so it
        must not run inside a capture. Measured once: later calls return the
        choice."""
        plan = self._plan(src)
        if not plan.measured:
            if src.device.capturing:
                raise InvalidError('Kron.tune: it times calls, so not inside a capture')
            plan.choose_order(src)
        return plan.order

    def __matmul__(self, src) -> Tensor:
        """``(⊗ M_d) src``: a new tensor."""
        plan = self._plan(src)
        out = src.device.empty(plan.shape_out + (plan.n_ch,))
        self.apply(src, out, accumulate=False)
        return out

    def __repr__(self):
        return 'Kron([' + ', '.join(repr(m) if m is not None else 'None' for m in self.mats) + '])'
