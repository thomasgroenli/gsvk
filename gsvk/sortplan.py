"""Sort once, apply many times: the sort-layout fast path as one object.

``encode → histogram → permute`` puts samples in cell order, which the
adjoint needs for its grouped scatter (see docs/TUNING.md §1.11) and which
also keeps the forward's primal reads local. A sort costs one encode, one
histogram and one permute; it pays off when many applies reuse it.
:class:`SortPlan` keeps the sorted positions and the permutation, and does
the dual permutes around each apply, so callers keep their samples in their
own order. ``update`` re-sorts new positions into the same tensors, which
keeps every recording cache hot.
"""

from __future__ import annotations

import numpy as np

from .basis import bucket_count
from .device import Tensor
from .encoded import ENCODED
from .errors import InvalidError
from .kernel import apply, encode, histogram, permute


class SortPlan:
    """Sorted sample positions plus the permutation that produced them.

    ``x_sorted`` (encoded, in cell order) and ``sample_indices``
    (``sample_indices[k]`` = the caller's sample in sorted slot ``k``) are
    public: a caller that keeps its duals in sorted order can pass
    ``x_sorted`` to :func:`gsvk.apply` directly and skip the permutes.
    """

    def __init__(self, axes, x_world: Tensor):
        if not isinstance(x_world, Tensor) or len(x_world.shape) != 2:
            raise InvalidError('sort_plan: x_world must be an (n_samples, ndim) gsvk.Tensor')
        dev = x_world.device
        n, ndim = x_world.shape
        if ndim != len(axes):
            raise InvalidError(f'sort_plan: {len(axes)} axes for {ndim}-dimensional samples')
        self.axes = list(axes)
        self.device = dev
        self.x_encoded = dev.zeros((n, ndim), ENCODED)
        self.x_sorted = dev.zeros((n, ndim), ENCODED)
        # Samples in cell order form runs the adjoint scatters one atomic
        # per run of; the host then keeps CLUSTER_ADD on for large primals.
        self.x_sorted.cell_sorted = True
        self.sample_indices = dev.zeros((n,), np.int32)
        self.bucket_offsets = dev.zeros((bucket_count(self.axes) + 1,), np.int32)
        self._sorted_duals: dict[tuple, Tensor] = {}
        self.update(x_world)

    @property
    def n_samples(self) -> int:
        return self.x_sorted.shape[0]

    def update(self, x_world: Tensor) -> None:
        """Re-sort for new positions (same sample count and ndim)."""
        if x_world.shape != self.x_encoded.shape:
            raise InvalidError(f'sort_plan.update: positions {x_world.shape}, '
                               f'plan {self.x_encoded.shape}')
        encode(self.axes, x_world, self.x_encoded)
        histogram(self.axes, self.x_encoded, self.sample_indices, self.bucket_offsets)
        permute(self.x_encoded, self.x_sorted, self.sample_indices)

    def _sorted_dual(self, dual: Tensor) -> Tensor:
        """A reused sorted-order buffer shaped like ``dual``."""
        key = (dual.shape, dual.dtype.str)
        t = self._sorted_duals.get(key)
        if t is None:
            t = self._sorted_duals[key] = self.device.empty(dual.shape, dual.dtype)
        return t

    def apply(self, tpb, primal: Tensor, dual: Tensor, adjoint: bool = False,
              accumulate: bool = True) -> None:
        """:func:`gsvk.apply` on the sorted positions, with ``dual`` in the
        caller's sample order: forward ``dual (+)= A(x) primal``, adjoint
        ``primal (+)= Aᵀ(x) dual``."""
        if dual.shape[:1] != (self.n_samples,):
            raise InvalidError(f'sort_plan.apply: dual has {dual.shape[0]} rows, '
                               f'plan has {self.n_samples} samples')
        s = self._sorted_dual(dual)
        si = self.sample_indices
        if adjoint:
            permute(dual, s, si)                          # to sorted order
            apply(tpb, self.x_sorted, primal, s, adjoint=True, accumulate=accumulate)
            return
        if accumulate:
            permute(dual, s, si)                          # existing values, sorted
        apply(tpb, self.x_sorted, primal, s, accumulate=accumulate)
        permute(s, dual, si, inverse=True)                # back to the caller's order


def sort_plan(axes, x_world: Tensor) -> SortPlan:
    """Encode and sort ``x_world`` (world coordinates, (n_samples, ndim)) by
    cell for repeated :meth:`SortPlan.apply` calls. See :class:`SortPlan`."""
    return SortPlan(axes, x_world)
