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
tensor, accumulating unless ``accumulate=False``. Both run the identity
programs: gsvk.Gather and gsvk.Scatter with one tpb and K = 1. The first version does not sort: both directions
run over the positions in the caller's order.
"""

from __future__ import annotations

import math

import numpy as np

from .device import Tensor
from .encoded import ENCODED
from .errors import ShapeError
from .gather import Gather, Scatter
from .kernel import encode
from .space import Space

__all__ = ['SpaceMatrix', 'Spline']


def _positions(space: Space, x, what: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise TypeError(f'{what}: x must be a gsvk.Tensor of world positions, got '
                        f'{type(x).__name__}')
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != space.ndim:
        raise ShapeError(f'{what}: x must be float32 (n, {space.ndim}), got {x.dtype} '
                         f'{x.shape}')
    return x


def _coefficients(space: Space, c, what: str) -> Tensor:
    if not isinstance(c, Tensor):
        raise TypeError(f'{what}: coefficients must be a gsvk.Tensor, got {type(c).__name__}')
    if c.dtype != np.float32 or c.ndim != space.ndim + 1 or c.shape[:-1] != space.shape:
        raise ShapeError(f'{what}: coefficients must be float32 (*{space.shape}, n_ch), got '
                         f'{c.dtype} {c.shape}')
    return c


# The identity programs on the core's public API (the core keeps its own
# for SortPlan, gsvk/_identity.py): A(x) c into a sample row, added to it or
# not (a masked sample's row keeps what it held), and the transpose.
_ADD = Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)
_PUT = Gather(lambda E, k: [E[0][0]], components=1)
_T = Scatter(lambda d, k: {(0, 0): d[0]}, components=1)


def _forward(tpb, x_encoded: Tensor, c: Tensor, out: Tensor, accumulate: bool) -> None:
    """out[s] (+)= (A_tpb c)(x_s), every channel."""
    if accumulate:
        _ADD([tpb], x_encoded, c, [out], ins=[out], masked='keep')
    else:
        _PUT([tpb], x_encoded, c, [out], masked='keep')


def _transpose(tpb, x_encoded: Tensor, out: Tensor, r: Tensor, accumulate: bool) -> None:
    """out (+)= A_tpb(x)^T r."""
    _T([tpb], x_encoded, out, ins=[r], accumulate=accumulate)


def _evaluate(tpb, x_encoded: Tensor, c: Tensor) -> Tensor:
    """f(x) into a new tensor; NaN where the position is masked."""
    out = c.device.empty((x_encoded.shape[0], c.shape[-1]))
    out.fill_(math.nan)
    _forward(tpb, x_encoded, c, out, accumulate=False)
    return out


class SpaceMatrix:
    """``M = x @ A``: a space bound to sample positions, ``M[i, j] =
    φ_j(x_i)``, the positions encoded once (``M.x_encoded``, in the
    caller's order).

    ``M @ c`` is ``f(x)``; ``M.T @ r`` is ``Aᵀ(x) r``; ``M.apply`` /
    ``M.T.apply`` write into a given tensor. ``M.dx(d, k)`` is the
    derivative's matrix on the same encoded positions, so an
    :meth:`update` moves the whole bundle.
    """

    __array_ufunc__ = None

    def __init__(self, space: Space, x):
        x = _positions(space, x, 'x @ A')
        axes, tpb = space.on(x.device)
        enc = x.device.empty(x.shape, ENCODED)
        encode(axes, x, enc)
        self._bind(space, enc, axes, tpb)

    def _bind(self, space, enc, axes, tpb):
        self.space = space
        self.x_encoded = enc
        self._axes, self._tpb = axes, tpb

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
        return _evaluate(self._tpb, self.x_encoded, _coefficients(self.space, c, 'M @ c'))

    def apply(self, c: Tensor, out: Tensor, accumulate: bool = True) -> None:
        """``out += A(x) c`` (``out = A(x) c`` with ``accumulate=False``): a
        masked sample's row keeps what it held."""
        _forward(self._tpb, self.x_encoded, _coefficients(self.space, c, 'M.apply'), out,
                 accumulate)

    def update(self, x) -> None:
        """Re-encode new positions in place (same shape); matrices made by
        :meth:`dx` share them."""
        x = _positions(self.space, x, 'M.update')
        if x.shape != self.x_encoded.shape:
            raise ShapeError(f'M.update: x {x.shape}, the matrix holds {self.x_encoded.shape}')
        encode(self._axes, x, self.x_encoded)

    def dx(self, d: int, k: int = 1) -> 'SpaceMatrix':
        """The matrix of ``A.dx(d, k)`` on the same encoded positions."""
        space = self.space.dx(d, k)
        axes, tpb = space.on(self.device)
        m = SpaceMatrix.__new__(SpaceMatrix)
        m._bind(space, self.x_encoded, axes, tpb)
        return m

    def __repr__(self):
        return f'SpaceMatrix(n_samples={self.n_samples}, space={self.space!r})'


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
        _transpose(m._tpb, m.x_encoded, _coefficients(m.space, out, 'M.T.apply'), r,
                   accumulate)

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
        return _evaluate(tpb, enc, self.coefficients)

    def __repr__(self):
        return f'Spline(space={self.space!r}, coefficients={self.coefficients!r})'
