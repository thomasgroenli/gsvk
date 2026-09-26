"""gsvk — the genspline tuned Vulkan kernel, dispatched from Python via volkano.

    import numpy as np, gsvk

    dev = gsvk.device(0)
    basis = gsvk.upload_basis(dev, coefficients)          # (period, order, degp1)
    x = dev.tensor(x_encoded)                             # (n_samples, ndim)
    primal = dev.tensor(grid)                             # (*extents, n_channels)
    dual = dev.zeros((n_samples, n_channels))
    gsvk.apply([basis], x, primal, dual)                  # dual += A(x) primal
    values = dual.numpy()
"""

from .basis import Axis, Basis1D, bucket_count, identity_table, upload_axis, upload_basis
from .device import Device, Tensor, device, devices, shutdown
from . import reference
from .errors import (DeviceMismatchError, GsError, InvalidError, NdimError, ShapeError,
                     UnsupportedError, VulkanError)
from .kernel import apply, encode, flush, histogram, permute, release, wait_idle
from .sortplan import SortPlan, sort_plan
from .validate import MAX_NDIM

__version__ = '0.1.0'

__all__ = [
    'Axis', 'Basis1D', 'Device', 'Tensor',
    'apply', 'bucket_count', 'device', 'devices', 'encode', 'flush', 'histogram',
    'identity_table', 'permute', 'release', 'shutdown', 'SortPlan', 'sort_plan',
    'upload_axis', 'upload_basis', 'wait_idle',
    'DeviceMismatchError', 'GsError', 'InvalidError', 'NdimError', 'ShapeError',
    'UnsupportedError', 'VulkanError', 'MAX_NDIM', 'reference',
]
