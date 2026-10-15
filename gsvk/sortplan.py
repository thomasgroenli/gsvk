"""Sorted positions: encode, histogram and permute as one object.

``encode → histogram → permute`` puts samples in cell order (row-major over
the dims, the primal's own layout). The scatter takes its grouped paths on
sorted samples (docs/TUNING.md §1.11), and the gather reads the primal
locally; a sort costs one encode, one histogram and one permute, and pays
off when many calls reuse it. :class:`SortPlan` keeps the sorted positions
and the permutation. A caller runs its gathers and scatters on
``x_sorted``, with its per-sample tensors permuted into sorted order (or
kept there) by :func:`gsvk.permute` and ``sample_indices``. ``update``
re-sorts new positions into the same tensors, which keeps every recording
cache hot.
"""

from __future__ import annotations

import numpy as np

from .basis import bucket_count
from .device import Tensor
from .encoded import ENCODED
from .errors import InvalidError
from .kernel import encode, histogram, permute


class SortPlan:
    """Sorted sample positions plus the permutation that produced them.

    - ``x_encoded``: the positions encoded, in the caller's order;
    - ``x_sorted``: the same, in cell order;
    - ``sample_indices``: ``sample_indices[k]`` is the caller's sample in
      sorted slot ``k``, so ``gsvk.permute(t, t_sorted, plan.sample_indices)``
      sorts a per-sample tensor and ``inverse=True`` puts it back;
    - ``bucket_offsets``: the histogram's exclusive prefix sum of cell counts.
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
        self.sample_indices = dev.zeros((n,), np.int32)
        self.bucket_offsets = dev.zeros((bucket_count(self.axes) + 1,), np.int32)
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


def sort_plan(axes, x_world: Tensor) -> SortPlan:
    """Encode and sort ``x_world`` (world coordinates, (n_samples, ndim)) by
    cell. See :class:`SortPlan`."""
    return SortPlan(axes, x_world)
