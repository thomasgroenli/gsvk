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
cache hot. Positions may come encoded already (gsvk.ENCODED): the plan
copies them and sorts, as gsvk.SpaceMatrix.sorted does.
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

    def __init__(self, axes, x: Tensor):
        if not isinstance(x, Tensor) or len(x.shape) != 2:
            raise InvalidError('sort_plan: x must be an (n_samples, ndim) gsvk.Tensor')
        dev = x.device
        n, ndim = x.shape
        if ndim != len(axes):
            raise InvalidError(f'sort_plan: {len(axes)} axes for {ndim}-dimensional samples')
        self.axes = list(axes)
        self.device = dev
        self.x_encoded = dev.zeros((n, ndim), ENCODED)
        self.x_sorted = dev.zeros((n, ndim), ENCODED)
        self.sample_indices = dev.zeros((n,), np.int32)
        self.bucket_offsets = dev.zeros((bucket_count(self.axes) + 1,), np.int32)
        self.update(x)

    @property
    def n_samples(self) -> int:
        return self.x_sorted.shape[0]

    def update(self, x: Tensor) -> None:
        """Re-sort for new positions (same sample count and ndim): world
        coordinates, encoded here, or positions already encoded with these
        axes (gsvk.ENCODED), copied."""
        if not isinstance(x, Tensor) or x.shape != self.x_encoded.shape:
            raise InvalidError(f'sort_plan.update: positions {getattr(x, "shape", x)}, '
                               f'plan {self.x_encoded.shape}')
        if x.dtype == ENCODED:
            self.x_encoded.copy_from(x)
        else:
            encode(self.axes, x, self.x_encoded)
        histogram(self.axes, self.x_encoded, self.sample_indices, self.bucket_offsets)
        permute(self.x_encoded, self.x_sorted, self.sample_indices)


def sort_plan(axes, x: Tensor) -> SortPlan:
    """Sort positions ``x`` ``(n_samples, ndim)`` by cell: world coordinates
    (float32), encoded here, or positions already encoded with ``axes``
    (gsvk.ENCODED), copied. See :class:`SortPlan`."""
    return SortPlan(axes, x)
