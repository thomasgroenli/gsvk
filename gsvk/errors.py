"""Exception types.

These replace the C ABI's ``NTM_ERR_*`` status codes: validators raise
the subclass matching the status the C validator would have returned,
so the failure class is still checkable.
"""

from __future__ import annotations


class GsError(Exception):
    """Base class for every error gsvk raises on purpose."""


class InvalidError(GsError, ValueError):
    """NTM_ERR_INVALID — an argument is out of range."""


class NdimError(GsError, ValueError):
    """NTM_ERR_NDIM — a tensor has the wrong rank."""


class ShapeError(GsError, ValueError):
    """NTM_ERR_SHAPE — tensor shapes don't agree."""


class DeviceMismatchError(GsError, ValueError):
    """NTM_ERR_DEVICE_MISMATCH — tensors live on different devices."""


class UnsupportedError(GsError, NotImplementedError):
    """The device lacks a feature an operation needs (e.g. push descriptors
    for encode / histogram / permute); gsvk.reference has host fallbacks."""


class VulkanError(GsError, RuntimeError):
    """A Vulkan call returned something other than VK_SUCCESS."""

    def __init__(self, result, message: str):
        super().__init__(message)
        self.result = result
