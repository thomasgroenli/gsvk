"""Exception types. Every error gsvk raises on purpose is a GsError; the
argument errors are also ValueErrors, as Python's own."""

from __future__ import annotations


class GsError(Exception):
    """Base class for every error gsvk raises on purpose."""


class InvalidError(GsError, ValueError):
    """An argument is invalid: of the wrong type, out of range, or in a
    state the call cannot use (freed, read-only, inside a capture)."""


class ShapeError(GsError, ValueError):
    """A tensor's shape, rank or dtype layout does not fit the call, or
    tensors' shapes do not agree."""


class DeviceMismatchError(GsError, ValueError):
    """Tensors of one call live on different devices."""


class UnsupportedError(GsError, NotImplementedError):
    """The device lacks a feature an operation needs (e.g. push descriptors,
    which every kernel needs); gsvk.reference has host versions."""


class VulkanError(GsError, RuntimeError):
    """A Vulkan call returned something other than VK_SUCCESS."""

    def __init__(self, result, message: str):
        super().__init__(message)
        self.result = result
