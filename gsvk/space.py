"""Spaces: a knot vector plus polynomial pieces and their addressing
(docs/SPACES.md).

A :class:`Space1D` is the host-side contract: numpy arrays and a
:class:`~gsvk.KnotVector`, immutable and not tied to a device. A
:class:`Space` is a tuple of them, one per dim. ``space.on(dev)`` gives the
``(axes, tpb)`` lists that :func:`gsvk.encode` and gsvk.Gather / Scatter take,
uploaded once per device.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import operator
import threading
import weakref

import numpy as np

from .basis import Axis, Basis1D
from .device import Device, Tensor
from .errors import InvalidError, ShapeError
from .knot_vector import KnotVector, unreached
from .validate import MAX_NDIM

__all__ = ['Space', 'Space1D']

_I32 = np.iinfo(np.int32)
_DIM_KEYS = ('kv', 'pieces', 'table', 'stride', 'extent')
#: The version of Space.arrays' layout.
SPACE_VERSION = 1


def _derivative_order(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise InvalidError(f'dx: the derivative order must be an integer >= 0, got {k!r}')
    return int(k)


def _int32(v, what: str) -> int:
    v = operator.index(v)
    if not _I32.min <= v <= _I32.max:
        raise InvalidError(f'Space1D: {what} {v} does not fit int32')
    return v


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.array(a)                   # a copy: the caller's array stays theirs
    a.flags.writeable = False
    return a


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Space1D:
    """One dim of a space (docs/SPACES.md §3.1).

    kv     : the knot vector (a :class:`~gsvk.KnotVector`, or its knots):
             what encode locates x in, and the boundaries.
             ``n = kv.n_intervals``.
    pieces : ``(coef_period, order, degp1)``; ``[I mod coef_period, idx, k]``
             is the k-th coefficient (low to high) of slot ``idx`` on
             interval ``I``, in local ``f ∈ [0, 1]``. Kept as float64.
    table  : ``(period, order)`` ints; the default is the identity
             ``[[0 .. order-1]]`` (LOOKBACK).
    stride : primal index ``= I*stride + table[I mod period, idx]``, wrapped
             mod ``extent``.
    extent : the number of coefficients along this dim; the default is ``n``.

    Invariants, checked here (:class:`InvalidError` / :class:`ShapeError`):

    1. Shapes: ``order``, ``degp1``, ``coef_period``, ``period`` and
       ``extent`` are at least 1; the table is ``order`` wide; table values
       and stride fit int32.
    2. Periodic over the knot vector: ``coef_period`` and ``period`` divide
       ``n``, and ``extent`` divides ``n * stride``. An address that wraps
       past ``extent`` at the seam continues the pattern from the start.
    3. Pieces are finite in float32 (as uploaded). On an interval of
       infinite width only the constant term may be non-zero: encode puts x
       there at fraction 0, and ±∞ at 1.

    Table values may be negative, stride 0 or negative, and ``coef_period``
    need not equal ``period`` (BASIS_LAYOUTS §6).
    """
    kv: KnotVector
    pieces: np.ndarray
    table: np.ndarray | None = None
    stride: int = 1
    extent: int | None = None

    def __post_init__(self):
        put = lambda k, v: object.__setattr__(self, k, v)
        # KnotVector is not frozen: keep a copy of its knots.
        kv = KnotVector(self.kv.base if isinstance(self.kv, KnotVector) else self.kv)
        n = kv.n_intervals

        p = np.asarray(self.pieces, np.float64)
        if p.ndim != 3 or min(p.shape) < 1:
            raise ShapeError(f'Space1D: pieces must be (coef_period, order, degp1) with every '
                             f'extent at least 1, got shape {p.shape}')
        coef_period, order, degp1 = p.shape

        if self.table is None:
            t = np.arange(order, dtype=np.int32)[None]
        else:
            t = np.asarray(self.table)
            if not np.issubdtype(t.dtype, np.integer):
                raise InvalidError(f'Space1D: table must be integers, got {t.dtype}')
            if t.ndim != 2 or t.shape[0] < 1 or t.shape[1] != order:
                raise ShapeError(f'Space1D: table must be (period, order={order}), '
                                 f'got shape {t.shape}')
            if t.min() < _I32.min or t.max() > _I32.max:
                raise InvalidError('Space1D: table values must fit int32')
            t = t.astype(np.int32)
        period = t.shape[0]

        stride = _int32(self.stride, 'stride')
        extent = n if self.extent is None else _int32(self.extent, 'extent')
        if extent < 1:
            raise InvalidError(f'Space1D: extent must be at least 1, got {extent}')

        if n % coef_period:
            raise InvalidError(f'Space1D: coef_period {coef_period} does not divide the knot '
                               f"vector's {n} intervals")
        if n % period:
            raise InvalidError(f"Space1D: table period {period} does not divide the knot "
                               f"vector's {n} intervals")
        if (n * stride) % extent:
            raise InvalidError(f'Space1D: extent {extent} does not divide n * stride = '
                               f'{n} * {stride}: addresses past the seam would alias '
                               'coefficients instead of repeating')

        with np.errstate(over='ignore'):
            finite = np.isfinite(p.astype(np.float32)).all()
        if not finite:
            raise InvalidError('Space1D: pieces must be finite in float32 (as uploaded)')
        base = np.asarray(kv.base)
        with np.errstate(invalid='ignore'):
            unbounded = np.flatnonzero(base[1:] - base[:-1] == np.inf)
        for I in unbounded:
            if p[I % coef_period, :, 1:].any():
                raise InvalidError(f'Space1D: interval {I} is unbounded '
                                   f'[{base[I]}, {base[I + 1]}); its pieces may only have '
                                   'constant terms (encode puts x there at fraction 0, and '
                                   '±∞ at 1)')

        put('kv', kv)
        put('pieces', _frozen(p))
        put('table', _frozen(t))
        put('stride', stride)
        put('extent', extent)

    @property
    def n(self) -> int:
        """The knot vector's interval count."""
        return self.kv.n_intervals

    @property
    def coef_period(self) -> int:
        return self.pieces.shape[0]

    @property
    def order(self) -> int:
        return self.pieces.shape[1]

    @property
    def degp1(self) -> int:
        return self.pieces.shape[2]

    @property
    def period(self) -> int:
        return self.table.shape[0]

    @property
    def identity(self) -> bool:
        """The table is the LOOKBACK identity ``[[0 .. order-1]]``."""
        return self.period == 1 and np.array_equal(self.table[0], np.arange(self.order))

    def _full(self) -> np.ndarray:
        """The pieces of every interval, ``(n, order, degp1)``."""
        return self.pieces[np.arange(self.n) % self.coef_period]

    def _widths(self) -> np.ndarray:
        b = np.asarray(self.kv.base)
        with np.errstate(invalid='ignore'):
            return b[1:] - b[:-1]

    def dx(self, k: int = 1) -> 'Space1D':
        """The k-th world derivative (genspline's ``Basis.dx``): each piece
        differentiated k times in f and scaled by its interval's
        ``width ** -k``. The pieces become full period (each interval has its
        own width); ``degp1`` drops by k, to no less than 1. The knot vector,
        table, stride and extent are unchanged, so a derivative shares the
        encoded positions. An unbounded interval's derivative is 0."""
        k = _derivative_order(k)
        if k == 0:
            return self
        P = self._full()
        g = self.degp1
        out = np.zeros((self.n, self.order, max(g - k, 1)))
        if k < g:
            out[:, :, :g - k] = P[:, :, k:] * np.array([math.perm(q, k) for q in range(k, g)])
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            out *= (self._widths() ** -k)[:, None, None]
        out[unreached(self.kv)] = 0.0
        return Space1D(self.kv, out, self.table, self.stride, self.extent)

    def integral(self):
        """The antiderivative space and its coefficient transform
        (genspline's ``Basis.integral``): ``(space, transform)``.

        The space has order ``order + 1`` and ``degp1 + 1`` on the same knot
        vector; its basis function ``i`` is ``A_{i-1}/K_{i-1} - A_i/K_i``,
        with ``A_c(x)`` function c's integral up to x and ``K_c`` its full
        integral. ``transform(c, c0=0.0, axis=0)`` maps coefficients along
        ``axis`` to the new space's; with them, the new spline is the old
        one's antiderivative, ``c0`` setting the integration constant where
        the space has one. A function with ``K = ∞`` (one that saturates on
        an unbounded interval) must have ``c = 0``. The transform raises
        :class:`InvalidError` when the spline has no antiderivative in the
        new space (see :class:`_IntegralTransform`).

        Needs the builders' layout: identity table, stride 1, extent ``n``.
        ``transform.K`` holds K.
        """
        n, p, g = self.n, self.order, self.degp1
        if not (self.identity and self.stride == 1 and self.extent == n):
            raise InvalidError('Space1D.integral: needs identity addressing, stride 1 and '
                               f'extent = n (the builders\' layout), got {self!r}')
        P = self._full()
        width = self._widths()
        finite = np.isfinite(width)
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            # A_loc[I, idx]: the piece's antiderivative from f = 0, in world
            # units (0 on an unbounded interval, where only R counts).
            A_loc = np.zeros((n, p, g + 1))
            A_loc[:, :, 1:] = P / np.arange(1, g + 1)
            A_loc[finite] *= width[finite][:, None, None]
            A_loc[~finite] = 0.0
            # Q[I, idx]: the piece's integral over interval I; ∞ for a non-zero
            # piece on an unbounded interval.
            Q = np.where(P.any(axis=2),
                         np.where(finite[:, None], A_loc.sum(axis=2), np.inf), 0.0)
            # Walk each function c over its support, intervals c - p + 1 + o at
            # slot p - 1 - o: R[I, idx] is function (I + idx)'s integral up to
            # the start of I, and K its full integral.
            R = np.zeros((n, p))
            running = np.zeros(n)
            for o in range(p):
                s, idx = o - p + 1, p - 1 - o
                R[:, idx] = np.roll(running, s)
                running = running + np.roll(Q[:, idx], -s)
            K = running
            out = np.zeros((n, p + 1, g + 1))

            def ratio(idx, Kc):
                """A_c / K_c on each interval, for the function in slot idx."""
                a = A_loc[:, idx].copy()
                a[:, 0] += R[:, idx]
                ok = (Kc != 0) & np.isfinite(Kc)
                return np.where(ok[:, None], a * (1.0 / Kc)[:, None], 0.0)

            for idx in range(p + 1):
                k_new, k_prev = np.roll(K, -idx), np.roll(K, 1 - idx)
                new = ratio(idx, k_new) if idx < p else 0.0
                if idx == 0:
                    prev = np.zeros((n, g + 1))
                    prev[:, 0] = ((k_prev != 0) & np.isfinite(k_prev)) * 1.0
                else:
                    prev = ratio(idx - 1, k_prev)
                out[:, idx] = prev - new
        out[unreached(self.kv)] = 0.0
        space = Space1D(self.kv, out)
        return space, _IntegralTransform(K, space)

    def arrays(self) -> dict:
        """This dim as data (docs/SPACES.md §3.5): its five fields as numpy
        arrays, the knot vector as its knots (pads and ±∞ ghosts included)."""
        return {'kv': np.array(self.kv.base, np.float64), 'pieces': np.array(self.pieces),
                'table': np.array(self.table), 'stride': np.array(self.stride, np.int64),
                'extent': np.array(self.extent, np.int64)}

    @classmethod
    def from_arrays(cls, arrays) -> 'Space1D':
        """The Space1D of :meth:`arrays`' dict, through the constructor's checks."""
        keys = set(arrays.keys())
        if keys != set(_DIM_KEYS):
            raise InvalidError(f'Space1D.from_arrays: keys {sorted(keys)}, expected '
                               f'{sorted(_DIM_KEYS)}')
        a = {k: np.asarray(arrays[k]) for k in _DIM_KEYS}
        for k in ('stride', 'extent'):
            if a[k].shape != () or not np.issubdtype(a[k].dtype, np.integer):
                raise InvalidError(f'Space1D.from_arrays: {k} must be an integer scalar')
        return cls(KnotVector(a['kv'].astype(np.float64)), a['pieces'].astype(np.float64),
                   a['table'], int(a['stride']), int(a['extent']))

    def __repr__(self):
        return (f'Space1D(n={self.n}, order={self.order}, degp1={self.degp1}, '
                f'coef_period={self.coef_period}, period={self.period}, '
                f'stride={self.stride}, extent={self.extent})')


class _IntegralTransform:
    """``transform(c, c0=0.0, axis=0)`` of :meth:`Space1D.integral`.

    The walk ``c'[i+1] = c'[i] + c[i] K[i]`` goes around the cycle of
    coefficients from just after a break (a function with ``K = 0`` or
    ``∞``), ``c'`` there being ``c0`` (gsvk.reference.integral_transform).
    The result is then checked: the cycle's closing link, and the new
    spline's continuity at every knot x reaches. Whether the old spline has
    an antiderivative in the new space depends on the space: a periodic one
    needs ``Σ c K = 0``; padding and ghosts pin the constant (``c0 = 0``),
    and some of them also need ``Σ c K = 0`` (the table in docs/SPACES.md
    §3.2). Where it has none, this raises :class:`InvalidError` rather than
    return a spline that is not one.
    """

    def __init__(self, K: np.ndarray, space: Space1D):
        self.K = K
        K.flags.writeable = False
        self.space = space
        # Boundaries between consecutive intervals x reaches, in cyclic
        # order; the new spline's value just before (f = 1) and just after
        # (f = 0) each one, as weights on c'. Two ghosts meet at infinity,
        # where nothing is checked.
        n, P = space.n, space.pieces
        base = np.asarray(space.kv.base)
        R = np.flatnonzero(~unreached(space.kv))
        nxt = np.roll(R, -1)
        meet = ~((base[R + 1] == np.inf) & (base[nxt] == -np.inf))
        I1, I2 = R[meet], nxt[meet]
        slots = np.arange(P.shape[1])
        self._left = ((I1[:, None] + slots) % n, P[I1].sum(axis=2))
        self._right = ((I2[:, None] + slots) % n, P[I2, :, 0])
        self._where = np.where(np.isfinite(base[I1 + 1]), base[I1 + 1], base[I2])

    def __call__(self, c, c0=0.0, axis: int = 0) -> np.ndarray:
        K = self.K
        n = len(K)
        c = np.moveaxis(np.asarray(c, np.float64), axis, 0)
        if c.shape[0] != n:
            raise ShapeError(f'integral transform: {c.shape[0]} coefficients along axis {axis}, '
                             f'expected {n}')
        Kb = K.reshape((-1,) + (1,) * (c.ndim - 1))
        sat = ~np.isfinite(Kb)
        if (np.broadcast_to(sat, c.shape) & (c != 0)).any():
            raise InvalidError('integral transform: a coefficient whose function saturates '
                               '(infinite integral) must be 0')
        with np.errstate(invalid='ignore'):
            step = np.where(sat, 0.0, c * Kb)
        breaks = np.flatnonzero((K == 0) | ~np.isfinite(K))
        start = (int(breaks[-1]) + 1) % n if len(breaks) else 0
        rolled = np.roll(step, -start, axis=0)
        # c'[start] = c0, then one sequential cumsum around the cycle.
        out = np.cumsum(np.concatenate([np.broadcast_to(c0, (1,) + c.shape[1:]), rolled[:-1]]),
                        axis=0)
        scale = np.abs(rolled).sum(axis=0) + np.abs(c0)
        if not len(breaks):
            # The closing link, from n - 1 back to 0: Σ c K.
            if (np.abs(out[-1] + rolled[-1] - out[0]) > 1e-9 * scale).any():
                raise InvalidError('integral transform: a periodic spline has a periodic '
                                   'antiderivative only if its integral over the period, '
                                   'Σ c K, is 0')
        out = np.roll(out, start, axis=0)
        self._check_continuous(out, scale)
        return np.moveaxis(out, 0, axis)

    def _check_continuous(self, cc, scale):
        """The jump at each boundary against the terms there, and against
        the fibre's size (|c0| + Σ|c K|) where those are all about 0."""
        flat = cc.reshape(len(cc), -1)
        scale = np.broadcast_to(scale, cc.shape[1:]).reshape(-1)
        (il, wl), (ir, wr) = self._left, self._right
        jump = np.zeros((len(il), flat.shape[1]))
        size = np.zeros_like(jump)
        for k in range(il.shape[1]):
            a, b = wl[:, k, None] * flat[il[:, k]], wr[:, k, None] * flat[ir[:, k]]
            jump += a - b
            size += np.abs(a) + np.abs(b)
        bad = np.abs(jump) > 1e-9 * (size + scale) + 1e-300
        if bad.any():
            b = int(np.flatnonzero(bad.any(axis=1))[0])
            raise InvalidError(
                f'integral transform: no antiderivative of this spline in the integral space: '
                f'it would jump by {float(jump[b][bad[b]][0])!r} at x = {float(self._where[b])!r}. '
                'Depending on its knot vector and basis, the space pins the constant (c0 = 0) '
                'or needs Σ c K = 0 (docs/SPACES.md §3.2)')


class Space:
    """A tensor-product space: one :class:`Space1D` per dim, with
    ``1 ≤ ndim ≤ MAX_NDIM``. Coefficient tensors are ``(*shape, n_ch)``.

    ``x @ A`` is the :class:`~gsvk.SpaceMatrix` at world positions ``x``
    (a float32 Tensor ``(n, ndim)``); ``A @ c`` the :class:`~gsvk.Spline`
    with coefficients ``c`` (docs/SPACES.md §2)."""

    __slots__ = ('dims',)
    __array_ufunc__ = None      # numpy on the left defers to __rmatmul__

    def __init__(self, dims):
        dims = tuple(dims)
        for s in dims:
            if not isinstance(s, Space1D):
                raise InvalidError(f'Space: dims must be Space1D, got {type(s).__name__}')
        if not 1 <= len(dims) <= MAX_NDIM:
            raise ShapeError(f'Space: {len(dims)} dims, expected 1 to MAX_NDIM={MAX_NDIM}')
        object.__setattr__(self, 'dims', dims)

    def __setattr__(self, name, value):
        raise AttributeError('Space is immutable')

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def shape(self) -> tuple:
        return tuple(s.extent for s in self.dims)

    def __len__(self) -> int:
        return len(self.dims)

    def __getitem__(self, d) -> Space1D:
        return self.dims[d]

    def __iter__(self):
        return iter(self.dims)

    def __repr__(self):
        return f'Space(shape={self.shape}, dims={list(self.dims)})'

    def arrays(self) -> dict:
        """The space as data (docs/SPACES.md §3.5): ``version`` and ``ndim``,
        then each dim's :meth:`Space1D.arrays` under ``'{d}/'``."""
        out = {'version': np.array(SPACE_VERSION, np.int64), 'ndim': np.array(self.ndim, np.int64)}
        for d, s in enumerate(self.dims):
            out.update({f'{d}/{k}': v for k, v in s.arrays().items()})
        return out

    @classmethod
    def from_arrays(cls, arrays) -> 'Space':
        """The Space of :meth:`arrays`' dict (or an npz file's)."""
        what = 'Space.from_arrays'
        keys = set(arrays.keys())
        for k in ('version', 'ndim'):
            if k not in keys:
                raise InvalidError(f'{what}: no {k!r}')
        version, ndim = int(np.asarray(arrays['version'])), int(np.asarray(arrays['ndim']))
        if not 1 <= version <= SPACE_VERSION:
            raise InvalidError(f'{what}: version {version}; this gsvk reads 1 to {SPACE_VERSION}')
        want = {'version', 'ndim'} | {f'{d}/{k}' for d in range(ndim) for k in _DIM_KEYS}
        if keys != want:
            raise InvalidError(f'{what}: keys {sorted(keys - want)} unexpected, '
                               f'{sorted(want - keys)} missing')
        return cls([Space1D.from_arrays({k: arrays[f'{d}/{k}'] for k in _DIM_KEYS})
                    for d in range(ndim)])

    def __rmatmul__(self, x):
        from .spline import SpaceMatrix
        if not isinstance(x, Tensor):
            raise InvalidError('x @ A: x must be a gsvk.Tensor of world positions (a space has no '
                            f'device), got {type(x).__name__}; or evaluate once with '
                            'x @ (A @ c)')
        return SpaceMatrix(self, x)

    def __matmul__(self, c):
        from .spline import Spline
        return Spline(self, c)

    def _dim(self, d) -> int:
        d = operator.index(d)
        if not 0 <= d < self.ndim:
            raise InvalidError(f'Space: dim {d} out of range for {self.ndim} dims')
        return d

    def dx(self, d: int, k: int = 1) -> 'Space':
        """The space with dim d differentiated k times (:meth:`Space1D.dx`):
        same shape and knot vectors, so the same encoded positions."""
        d = self._dim(d)
        dims = list(self.dims)
        dims[d] = dims[d].dx(k)
        return Space(dims)

    def integral(self, d: int):
        """``(space, transform)``: dim d integrated (:meth:`Space1D.integral`),
        and ``transform(c, c0=0.0)`` for coefficient arrays ``(*shape, n_ch)``,
        along axis d."""
        d = self._dim(d)
        dims = list(self.dims)
        dims[d], t = dims[d].integral()
        return Space(dims), lambda c, c0=0.0: t(c, c0, axis=d)

    def on(self, dev: Device) -> tuple[list[Axis], list[Basis1D]]:
        """``(axes, tpb)`` on ``dev``, for :func:`gsvk.encode` and
        gsvk.Gather / Scatter (a tpb list is one entry of their ``tpbs``).

        Uploads are kept per device, weakly on each :class:`Space1D`, so
        repeated calls give the same tensors and the recording caches stay
        warm. Dims with byte-identical knots, pieces or tables share one
        tensor; a dim with the identity table has none (``table=None``).
        The tensors are read-only. The first call for a dim uploads, which
        is a host transfer: not inside a capture."""
        with _lock:
            pairs = [_on(dev, s) for s in self.dims]
        return [a for a, _ in pairs], [b for _, b in pairs]


# One lock for every device's caches. on() uploads under it, which takes the
# device's transfer lock: nothing takes this lock under a device lock.
_lock = threading.Lock()


# Per device (weak on it): Space1D -> (Axis, Basis1D), weak on the Space1D;
# and the read-only tensors those share by content, weak on the tensor. The
# spline layer's own: the core knows nothing of spaces (docs/CORE.md §2).
_uploads: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _caches(dev: Device) -> tuple:
    c = _uploads.get(dev)
    if c is None:
        c = _uploads[dev] = (weakref.WeakKeyDictionary(), weakref.WeakValueDictionary())
    return c


def _alive(*tensors) -> bool:
    return all(t.alive for t in tensors)


def _on(dev: Device, s: Space1D) -> tuple[Axis, Basis1D]:
    spaces, _ = _caches(dev)
    e = spaces.get(s)
    if e is not None and _alive(e[0].kv, e[1].pieces) and (e[1].table is None
                                                           or e[1].table.alive):
        return e
    axis = Axis(_shared(dev, 'kv', np.asarray(s.kv.base, np.float32)))
    coefs = _shared(dev, 'pieces', s.pieces.astype(np.float32))
    table = None if s.identity else _shared(dev, 'table', s.table)
    e = spaces[s] = (axis, Basis1D(coefs, s.stride, table))
    return e


def _shared(dev: Device, kind: str, a: np.ndarray):
    """One read-only tensor per content: kept while some space's upload
    holds it (the cache is weak on the tensor)."""
    _, tensors = _caches(dev)
    a = np.ascontiguousarray(a)
    key = (kind, a.dtype.str, a.shape, hashlib.blake2b(a.tobytes(), digest_size=32).digest())
    t = tensors.get(key)
    if t is None or not t.alive:
        t = dev.tensor(a)
        t.read_only = True
        tensors[key] = t
    return t
