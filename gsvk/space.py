"""Spaces: a knot vector plus polynomial pieces and their addressing
(docs/SPACES.md).

A :class:`Space1D` is the host-side contract: numpy arrays and a
:class:`~gsvk.KnotVector`, immutable and not tied to a device. A
:class:`Space` is a tuple of them, one per dim. ``space.on(dev)`` gives the
``(axes, tpb)`` lists that :func:`gsvk.encode` and :func:`gsvk.apply` take,
uploaded once per device.
"""

from __future__ import annotations

import dataclasses
import hashlib
import operator
import threading

import numpy as np

from .basis import Axis, Basis1D, identity_table
from .device import Device
from .errors import InvalidError, NdimError, ShapeError
from .knot_vector import KnotVector
from .validate import MAX_NDIM

__all__ = ['Space', 'Space1D']

_I32 = np.iinfo(np.int32)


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

    def __repr__(self):
        return (f'Space1D(n={self.n}, order={self.order}, degp1={self.degp1}, '
                f'coef_period={self.coef_period}, period={self.period}, '
                f'stride={self.stride}, extent={self.extent})')


class Space:
    """A tensor-product space: one :class:`Space1D` per dim, with
    ``1 ≤ ndim ≤ MAX_NDIM``. Coefficient tensors are ``(*shape, n_ch)``."""

    __slots__ = ('dims',)

    def __init__(self, dims):
        dims = tuple(dims)
        for s in dims:
            if not isinstance(s, Space1D):
                raise TypeError(f'Space: dims must be Space1D, got {type(s).__name__}')
        if not 1 <= len(dims) <= MAX_NDIM:
            raise NdimError(f'Space: {len(dims)} dims, expected 1 to MAX_NDIM={MAX_NDIM}')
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

    def on(self, dev: Device) -> tuple[list[Axis], list[Basis1D]]:
        """``(axes, tpb)`` on ``dev``, for :func:`gsvk.encode` and
        :func:`gsvk.apply`.

        Uploads are kept per device, weakly on each :class:`Space1D`, so
        repeated calls give the same tensors and the recording caches stay
        warm. Dims with byte-identical knots, pieces or tables share one
        tensor, and an identity table is :func:`gsvk.identity_table`'s.
        The tensors are read-only. The first call for a dim uploads, which
        is a host transfer: not inside a capture."""
        with _lock:
            pairs = [_on(dev, s) for s in self.dims]
        return [a for a, _ in pairs], [b for _, b in pairs]


# One lock for every device's caches. on() uploads under it, which takes the
# device's transfer lock: nothing takes this lock under a device lock.
_lock = threading.Lock()


def _alive(*tensors) -> bool:
    return all(t._finalizer.alive for t in tensors)


def _on(dev: Device, s: Space1D) -> tuple[Axis, Basis1D]:
    e = dev._space_uploads.get(s)
    if e is not None and _alive(e[0].kv, e[1].coefficients, e[1].table):
        return e
    axis = Axis(_shared(dev, 'kv', np.asarray(s.kv.base, np.float32)))
    coefs = _shared(dev, 'pieces', s.pieces.astype(np.float32))
    table = (identity_table(dev, s.order) if s.identity
             else _shared(dev, 'table', s.table))
    e = dev._space_uploads[s] = (axis, Basis1D(coefs, s.stride, table))
    return e


def _shared(dev: Device, kind: str, a: np.ndarray):
    """One read-only tensor per content: kept while some space's upload
    holds it (the cache is weak on the tensor)."""
    a = np.ascontiguousarray(a)
    key = (kind, a.dtype.str, a.shape, hashlib.blake2b(a.tobytes(), digest_size=32).digest())
    t = dev._space_tensors.get(key)
    if t is None or not t._finalizer.alive:
        t = dev.tensor(a)
        t.read_only = True
        dev._space_tensors[key] = t
    return t
