"""gsvk — the genspline tuned Vulkan kernel, dispatched from Python via volkano.

    import numpy as np, gsvk

    dev = gsvk.device(0)
    basis = gsvk.upload_basis(dev, coefficients)          # (period, order, degp1)
    x = dev.tensor(gsvk.pack_encoded(x_interval_units))  # (n_samples, ndim) ENCODED
    primal = dev.tensor(grid)                             # (*extents, n_channels)
    dual = dev.zeros((n_samples, n_channels))
    interp = gsvk.Gather(lambda E, k: [E[0][0]], components=1)
    interp([[basis]], x, primal, [dual])                  # dual = A(x) primal
    values = dual.numpy()

The spline layer (gsvk.Space, gsvk.bspline, ``x @ A @ c``) does this for a
knot vector and its space; gsvk.Gather and gsvk.Scatter (docs/GATHER.md)
are the kernels.
"""

from .basis import Axis, Basis1D, bucket_count, identity_table, upload_axis, upload_basis
from .device import Device, Tensor, device, devices, shutdown
from .encoded import ENCODED, pack_encoded, unpack_encoded
from .knot_vector import KnotVector
from . import ops, reference
from .errors import (DeviceMismatchError, GsError, InvalidError, NdimError, ShapeError,
                     UnsupportedError, VulkanError)
from .kernel import encode, flush, histogram, permute, release, wait_idle
from .ad import Derivatives, jvp, vjp
from .gather import Gather, Scatter
from .map import Map
from .capture import Capture
from .order import OrderStats, order_stats
from .sortplan import SortPlan, sort_plan
from .space import Space, Space1D
from .builders import bspline, ispline
from .spline import SpaceMatrix, Spline
from .transfers import AxisMatrix, Kron, prolongation, projection
from .validate import MAX_NDIM

__version__ = '0.1.0'

__all__ = [
    'Axis', 'Basis1D', 'Capture', 'Derivatives', 'Device', 'ENCODED', 'Gather', 'Map',
    'Scatter', 'Tensor', 'jvp', 'vjp',
    'bucket_count', 'device', 'devices', 'encode', 'flush', 'histogram',
    'identity_table', 'KnotVector', 'order_stats', 'OrderStats', 'pack_encoded', 'permute', 'release',
    'shutdown', 'SortPlan', 'Space', 'Space1D', 'SpaceMatrix', 'Spline', 'bspline',
    'ispline', 'AxisMatrix', 'Kron', 'prolongation', 'projection',
    'sort_plan', 'unpack_encoded', 'upload_axis', 'upload_basis', 'wait_idle',
    'DeviceMismatchError', 'GsError', 'InvalidError', 'NdimError', 'ShapeError',
    'UnsupportedError', 'VulkanError', 'MAX_NDIM', 'ops', 'reference',
]
