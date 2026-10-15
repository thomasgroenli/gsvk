"""Basis-side types: an encode axis and a 1D basis.

``axes`` (encode side) and ``tpb`` (gather / scatter side) are plain sequences of
:class:`Axis` / :class:`Basis1D`; the three integers an axis's interval
count, a basis's ``coef_period`` and the primal extent are independent,
and the kernels wrap each modulo its own period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .device import Device, Tensor


@dataclass
class Axis:
    """Knot positions ``kv`` of shape ``(intervals + 1,)``, possibly ±∞-padded."""
    kv: Tensor

    @property
    def intervals(self) -> int:
        return self.kv.shape[0] - 1


@dataclass
class Basis1D:
    """One dim of a tpb: polynomial pieces plus their addressing.

    pieces : float32 ``(coef_period, order, degp1)``; ``[I, idx, k]`` is the
             k-th (low-to-high) coefficient of slot ``idx`` on interval
             ``I mod coef_period``, in local coords f ∈ [0, 1).
    stride : signed multiplier in ``I * stride + table[I mod period][idx]``,
             the coefficient slot ``idx`` of interval ``I`` addresses (wrapped
             mod the primal's extent).
    table  : int32 ``(period, order)``, or None for the identity
             ``[[0 .. order-1]]`` (LOOKBACK addressing), which the walk
             addresses without a table load.

    The kernels take tensors; the oracles (gsvk.reference) take the same
    Basis1D over numpy arrays too.
    """
    pieces: Tensor
    stride: int = 1
    table: Tensor | None = None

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
    def identity(self) -> bool:
        """Identity (LOOKBACK) addressing: no table."""
        return self.table is None


def _identity_table(device: Device, order: int) -> Tensor:
    """The device's ``(1, order)`` table ``[[0 .. order-1]]``, which the
    kernels bind for a basis without a table (the walk never loads it). One
    tensor per ``(device, order)``, read-only, kept until the device closes."""
    tables = device._identity_tables
    t = tables.get(order)
    if t is None or not t.alive:
        t = tables[order] = device.tensor(np.arange(order, dtype=np.int32)[None, :])
        t.read_only = True
    return t


def table_of(b: Basis1D, device: Device) -> Tensor:
    """``b``'s table tensor: its own, or the identity table of its order."""
    return b.table if b.table is not None else _identity_table(device, b.order)


def bucket_count(axes) -> int:
    """Composite histogram bucket count, Π_d intervals[d] (0 if any is degenerate)."""
    if not axes:
        return 0
    b = 1
    for a in axes:
        n = a.kv.shape[0] - 1
        if n <= 0:
            return 0
        b *= n
    return b


def upload_basis(device: Device, pieces, stride: int = 1, table=None) -> Basis1D:
    """Numpy ``(coef_period, order, degp1)`` pieces (and a table, None for
    the identity) → a :class:`Basis1D` on ``device``."""
    c = device.tensor(np.asarray(pieces, np.float32))
    t = None if table is None else device.tensor(np.asarray(table, np.int32))
    return Basis1D(c, stride, t)


def upload_axis(device: Device, kv) -> Axis:
    """Knots (any array-like: a :class:`gsvk.KnotVector`, a sequence) →
    :class:`Axis`, as float32: the encode shader matches ``KnotVector.encode``
    on these knots."""
    return Axis(device.tensor(np.asarray(kv, np.float32)))
