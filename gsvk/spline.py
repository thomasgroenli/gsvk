"""The ``x @ A @ c`` notation: :class:`SpaceMatrix` and :class:`Spline`
(docs/SPACES.md §2, §3.4).

- ``M = x @ A`` encodes world positions ``x`` (a float32 Tensor ``(n,
  ndim)``) once and keeps them: ``M[i, j] = φ_j(x_i)``.
- ``f = A @ c`` holds a space and its coefficient tensor ``(*A.shape,
  n_ch)``.
- ``M @ c``, ``x @ f``: ``f(x)``, a new ``(n, n_ch)`` tensor.
- ``M.T @ r``: ``Aᵀ(x) r``, a new ``(*A.shape, n_ch)`` tensor.

``@`` allocates and overwrites, as numpy does; a sample whose position is
masked (NaN, or ±∞ on a periodic axis) reads NaN and adds nothing to
``Aᵀ(x) r``. In loops, ``M.apply`` / ``M.T.apply`` write into a given
tensor, accumulating unless ``accumulate=False``. Both run
gsvk.evaluate and gsvk.spread.

``M.sorted()`` is the same matrix on its positions in cell order
(gsvk.sort_plan): the same results, rows in the caller's order, with each
call's rows permuted in and out around the kernel. The adjoint then takes
the grouped scatter, which repays the permutes; the forward does on large
grids only (README "When sorting pays"). Sorting is the caller's choice,
per matrix: keep both to choose per direction.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .device import Tensor
from .encoded import ENCODED
from .errors import InvalidError, ShapeError
from .identity import evaluate, spread
from .kernel import encode, permute
from .sortplan import SortPlan, sort_plan
from .space import Space

__all__ = ['SpaceMatrix', 'Spline']


def _positions(space: Space, x, what: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise InvalidError(f'{what}: x must be a gsvk.Tensor of world positions, got '
                        f'{type(x).__name__}')
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != space.ndim:
        raise ShapeError(f'{what}: x must be float32 (n, {space.ndim}), got {x.dtype} '
                         f'{x.shape}')
    return x


def _coefficients(space: Space, c, what: str) -> Tensor:
    if not isinstance(c, Tensor):
        raise InvalidError(f'{what}: coefficients must be a gsvk.Tensor, got {type(c).__name__}')
    if c.dtype != np.float32 or c.ndim != space.ndim + 1 or c.shape[:-1] != space.shape:
        raise ShapeError(f'{what}: coefficients must be float32 (*{space.shape}, n_ch), got '
                         f'{c.dtype} {c.shape}')
    return c


def _rows(m: 'SpaceMatrix', t, what: str) -> Tensor:
    """A per-sample tensor of a sorted matrix's call: ``(n_samples, n_ch)``."""
    if not isinstance(t, Tensor):
        raise InvalidError(f'{what}: expected a gsvk.Tensor, got {type(t).__name__}')
    if t.dtype != np.float32 or t.ndim != 2 or t.shape[0] != m.n_samples:
        raise ShapeError(f'{what}: rows must be float32 ({m.n_samples}, n_ch), got '
                         f'{t.dtype} {t.shape}')
    return t


class _Sorted:
    """A sorted matrix's state, shared with its derivatives: the sort, and
    scratch rows per channel count (a call permutes its rows into them), one
    call at a time."""

    def __init__(self, plan: SortPlan):
        self.plan = plan
        self.lock = threading.Lock()
        self._scratch: dict = {}

    def rows(self, n_ch: int) -> Tensor:
        t = self._scratch.get(n_ch)
        if t is None or not t.alive:
            t = self._scratch[n_ch] = self.plan.device.empty((self.plan.n_samples, n_ch))
        return t


def _new_values(tpb, x_encoded: Tensor, c: Tensor) -> Tensor:
    """f(x) into a new tensor; NaN where the position is masked."""
    out = c.device.empty((x_encoded.shape[0], c.shape[-1]))
    out.fill(math.nan)
    evaluate(tpb, x_encoded, c, out)
    return out


class SpaceMatrix:
    """``M = x @ A``: a space bound to sample positions, ``M[i, j] =
    φ_j(x_i)``, the positions encoded once (``M.x_encoded``, in the
    caller's order).

    ``M @ c`` is ``f(x)``; ``M.T @ r`` is ``Aᵀ(x) r``; ``M.apply`` /
    ``M.T.apply`` write into a given tensor. ``M.dx(d, k)`` is the
    derivative's matrix on the same encoded positions, so an
    :meth:`update` moves the whole bundle. :meth:`sorted` is the matrix on
    its positions in cell order.
    """

    __array_ufunc__ = None

    def __init__(self, space: Space, x):
        x = _positions(space, x, 'x @ A')
        axes, tpb = space.on(x.device)
        enc = x.device.empty(x.shape, ENCODED)
        encode(axes, x, enc)
        self._bind(space, enc, axes, tpb, None)

    def _bind(self, space, enc, axes, tpb, srt: _Sorted | None):
        self.space = space
        self.x_encoded = enc
        self._axes, self._tpb = axes, tpb
        self._sorted = srt

    @property
    def plan(self) -> SortPlan | None:
        """The sort of a :meth:`sorted` matrix (``x_sorted``,
        ``sample_indices``), for callers that keep their own per-sample
        tensors in sorted order; None unsorted."""
        return None if self._sorted is None else self._sorted.plan

    @property
    def device(self):
        return self.x_encoded.device

    @property
    def n_samples(self) -> int:
        return self.x_encoded.shape[0]

    @property
    def T(self) -> '_Adjoint':
        return _Adjoint(self)

    def __matmul__(self, c) -> Tensor:
        """``f(x)``: a new ``(n, n_ch)`` tensor, NaN where a position is masked."""
        c = _coefficients(self.space, c, 'M @ c')
        s = self._sorted
        if s is None:
            return _new_values(self._tpb, self.x_encoded, c)
        out = self.device.empty((self.n_samples, c.shape[-1]))
        with s.lock:
            rows = s.rows(c.shape[-1]).fill(math.nan)
            evaluate(self._tpb, s.plan.x_sorted, c, rows)
            permute(rows, out, s.plan.sample_indices, inverse=True)
        return out

    def apply(self, c: Tensor, out: Tensor, accumulate: bool = True) -> None:
        """``out += A(x) c`` (``out = A(x) c`` with ``accumulate=False``): a
        masked sample's row keeps what it held."""
        c = _coefficients(self.space, c, 'M.apply')
        s = self._sorted
        if s is None:
            evaluate(self._tpb, self.x_encoded, c, out, accumulate)
            return
        out = _rows(self, out, 'M.apply: out')
        with s.lock:
            rows = s.rows(out.shape[-1])
            permute(out, rows, s.plan.sample_indices)        # a masked row keeps its value
            evaluate(self._tpb, s.plan.x_sorted, c, rows, accumulate)
            permute(rows, out, s.plan.sample_indices, inverse=True)

    def update(self, x) -> None:
        """Re-encode new positions in place (same shape), and re-sort a
        :meth:`sorted` matrix; matrices made by :meth:`dx` share them."""
        x = _positions(self.space, x, 'M.update')
        if x.shape != self.x_encoded.shape:
            raise ShapeError(f'M.update: x {x.shape}, the matrix holds {self.x_encoded.shape}')
        if self._sorted is None:
            encode(self._axes, x, self.x_encoded)
        else:
            self._sorted.plan.update(x)

    def dx(self, d: int, k: int = 1) -> 'SpaceMatrix':
        """The matrix of ``A.dx(d, k)`` on the same encoded (and, for a
        :meth:`sorted` matrix, sorted) positions."""
        space = self.space.dx(d, k)
        axes, tpb = space.on(self.device)
        m = SpaceMatrix.__new__(SpaceMatrix)
        m._bind(space, self.x_encoded, axes, tpb, self._sorted)
        return m

    def sorted(self) -> 'SpaceMatrix':
        """This matrix on its positions in cell order (gsvk.sort_plan): the
        same results, rows in the caller's order and a masked row as before,
        each call's rows permuted in and out. The adjoint takes the grouped
        scatter, which repays the permutes; the forward does on large grids
        only. The positions are copied, so an update of either matrix leaves
        the other as it was. A sorted matrix is its own :meth:`sorted`."""
        if self._sorted is not None:
            return self
        m = SpaceMatrix.__new__(SpaceMatrix)
        plan = sort_plan(self._axes, self.x_encoded)
        m._bind(self.space, plan.x_encoded, self._axes, self._tpb, _Sorted(plan))
        return m

    def __repr__(self):
        tail = ', sorted' if self._sorted is not None else ''
        return f'SpaceMatrix(n_samples={self.n_samples}, space={self.space!r}{tail})'


class _Adjoint:
    """``M.T``: ``Aᵀ(x)``."""

    __array_ufunc__ = None

    def __init__(self, m: SpaceMatrix):
        self._m = m

    @property
    def T(self) -> SpaceMatrix:
        return self._m

    def __matmul__(self, r) -> Tensor:
        """``Aᵀ(x) r``: a new ``(*A.shape, n_ch)`` tensor."""
        m = self._m
        out = m.device.empty((*m.space.shape, r.shape[-1]))
        self.apply(r, out, accumulate=False)
        return out

    def apply(self, r: Tensor, out: Tensor, accumulate: bool = True) -> None:
        """``out += Aᵀ(x) r`` (``out = Aᵀ(x) r`` with ``accumulate=False``)."""
        m = self._m
        out = _coefficients(m.space, out, 'M.T.apply')
        s = m._sorted
        if s is None:
            spread(m._tpb, m.x_encoded, out, r, accumulate)
            return
        r = _rows(m, r, 'M.T.apply: r')
        with s.lock:
            rows = s.rows(r.shape[-1])
            permute(r, rows, s.plan.sample_indices)
            spread(m._tpb, s.plan.x_sorted, out, rows, accumulate)

    def __repr__(self):
        return f'{self._m!r}.T'


class Spline:
    """``f = A @ c``: a space and its coefficient tensor ``(*A.shape,
    n_ch)``. ``x @ f`` evaluates it: one encode and one gather, with
    no plan kept (hoist ``x @ A`` for repeated positions)."""

    __array_ufunc__ = None

    def __init__(self, space: Space, coefficients):
        self.space = space
        self.coefficients = _coefficients(space, coefficients, 'A @ c')

    @property
    def device(self):
        return self.coefficients.device

    def dx(self, d: int, k: int = 1) -> 'Spline':
        """``∂^k f / ∂x_d^k``: the same coefficients on ``A.dx(d, k)``."""
        return Spline(self.space.dx(d, k), self.coefficients)

    def __rmatmul__(self, x) -> Tensor:
        """``f(x)``. x is world positions ``(n, ndim)``: a float32 Tensor on
        the coefficients' device, or a numpy array, uploaded to it."""
        dev = self.device
        if not isinstance(x, Tensor):
            x = dev.tensor(np.asarray(x, np.float32))
        x = _positions(self.space, x, 'x @ f')
        axes, tpb = self.space.on(dev)
        enc = dev.empty(x.shape, ENCODED)
        encode(axes, x, enc)
        return _new_values(tpb, enc, self.coefficients)

    def __repr__(self):
        return f'Spline(space={self.space!r}, coefficients={self.coefficients!r})'
