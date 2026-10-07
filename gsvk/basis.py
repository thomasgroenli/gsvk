"""Basis-side types: the Python forms of gs_axis, gs_basis_1d, gs_axes, gs_tpb.

``axes`` (encode side) and ``tpb`` (apply side) are plain sequences of
:class:`Axis` / :class:`Basis1D`; the three integers an axis's interval
count, a basis's ``coef_period`` and the primal extent are independent
(ABI v9) and the kernel wraps each modulo its own period.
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
    """Polynomial pieces plus v5 addressing.

    coefficients : float32 ``(coef_period, order, degp1)``; ``[I, idx, k]`` is
                   the k-th (low-to-high) coefficient of slot ``idx`` on
                   interval ``I mod coef_period``, in local coords f ∈ [0, 1).
    stride       : signed multiplier in ``sum = I * stride + table[I mod period][idx]``.
    table        : int32 ``(period, order)``; identity ``[[0..order-1]]`` is
                   LOOKBACK addressing (see :func:`identity_table`).
    """
    coefficients: Tensor
    stride: int = 1
    table: Tensor | None = None

    def __post_init__(self):
        if self.table is None and self.coefficients.ndim == 3:
            self.table = identity_table(self.coefficients.device, self.coefficients.shape[1])

    @property
    def coef_period(self) -> int:
        return self.coefficients.shape[0]

    @property
    def order(self) -> int:
        return self.coefficients.shape[1]

    @property
    def degp1(self) -> int:
        return self.coefficients.shape[2]


def identity_table(device: Device, order: int) -> Tensor:
    """The shared ``(1, order)`` LOOKBACK table ``[0..order-1]`` on ``device``.

    One tensor per ``(device, order)``, aliased by every basis that asks and
    kept by the device until it closes. It is read-only; to release a basis
    early, free its ``coefficients``, not its table.
    """
    tables = device._identity_tables
    t = tables.get(order)
    if t is None or not t._finalizer.alive:
        t = tables[order] = device.tensor(np.arange(order, dtype=np.int32)[None, :])
        # Shared by every basis that asks, and the apply kernel skips the
        # table load for it (identity mask), so its contents are fixed.
        t.identity = True
        t.read_only = True
    return t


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


def upload_basis(device: Device, coefficients, stride: int = 1, table=None) -> Basis1D:
    """Convenience: numpy ``(coef_period, order, degp1)`` → :class:`Basis1D`."""
    c = device.tensor(np.asarray(coefficients, np.float32))
    t = None if table is None else device.tensor(np.asarray(table, np.int32))
    return Basis1D(c, stride, t)


def upload_axis(device: Device, kv) -> Axis:
    """Knots (a :class:`gsvk.KnotVector` or a sequence) → :class:`Axis`, as
    float32: the encode shader matches ``KnotVector.encode`` on these knots."""
    from .knot_vector import KnotVector
    base = kv.base if isinstance(kv, KnotVector) else kv
    return Axis(device.tensor(np.asarray(base, np.float32)))
