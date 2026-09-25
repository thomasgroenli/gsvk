"""volkano glue: result checking, pointer/array helpers, extension commands.

Everything that touches ctypes plumbing directly lives here so the
kernel reads like the C it was ported from: build a struct, pass
``.ref``, check the result.
"""

from __future__ import annotations

import ctypes

import volkano as vk
from volkano.cbase import Pointer, char, decoder, friendly

from .errors import VulkanError

VOID_P = Pointer[None]
_VK_SUCCESS = vk.VK_SUCCESS
UINT64_MAX = (1 << 64) - 1

_DESCRIPTIONS = {
    'VK_ERROR_DEVICE_LOST': (
        'DEVICE_LOST — a prior GPU command exceeded the OS watchdog timeout '
        'and the driver reset the device; the VkDevice is unrecoverable for '
        'this process. Re-running may help; reproducible failure means a '
        'dispatch is genuinely too slow for the watchdog. See TUNING.md §3.1 '
        'for driver-specific patterns that historically triggered silent '
        'device loss.'),
}


def check(result, op: str) -> None:
    """Raise :class:`VulkanError` naming ``op`` unless ``result`` is VK_SUCCESS."""
    if result is _VK_SUCCESS or result == 0:
        return
    name = getattr(result, 'name', str(result))
    raise VulkanError(result, f'{op} -> {name}: {_DESCRIPTIONS.get(name, name)}')


def void_ptr(struct) -> VOID_P:
    """Type-erased pointer to ``struct`` for a ``pNext`` slot.

    The caller keeps ``struct`` alive for as long as the chain is used.
    """
    return struct.ptr.cast(VOID_P)


def ptr_to(array, elem_type, index: int = 0):
    """``&array[index]`` typed as ``Pointer[elem_type]``."""
    return ctypes.cast(ctypes.byref(array, index * ctypes.sizeof(elem_type)),
                       Pointer[elem_type])


def array_of(elem_type, items):
    items = list(items)
    return (elem_type * len(items))(*items)


def string_array(names):
    """``const char * const *`` for a list of bytes; returns (array, keepalive)."""
    bufs = [ctypes.create_string_buffer(n) for n in names]
    arr = (Pointer[char] * len(bufs))(*[ctypes.cast(b, Pointer[char]) for b in bufs])
    return arr, bufs


def cstr(buf) -> str:
    """Decode a fixed-size ``char[N]`` field."""
    raw = bytes(buf) if not isinstance(buf, bytes) else buf
    return raw.split(b'\0', 1)[0].decode(errors='replace')


def _bind(addr, name: str, raw: bool = False):
    """Wrap a raw entry point with the signature volkano parsed for ``name``.

    VkResult-returning commands get volkano's enum decoder applied, so
    they return members exactly like the loader-exported commands; with
    ``raw`` they return the plain int (hot paths compare against
    RAW_SUCCESS / RAW_TIMEOUT and report errors with check_raw).
    """
    addr = addr.value
    if not addr:
        return None
    sig = getattr(vk, name)
    decode = None if sig.rettype is None else decoder(sig.rettype)
    # A plain c_int32 restype hands the decoder a Python int; the cbase
    # scalar subclass would come back boxed.
    restype = (None if sig.rettype is None
               else ctypes.c_int32 if decode is not None
               else friendly(sig.rettype))
    fn = ctypes.CFUNCTYPE(restype, *[friendly(p[1]) for p in sig.params])(addr)
    if decode is None or raw:
        return fn

    def call(*args):
        return decode(fn(*args))
    return call


def device_command(device, name: str, raw: bool = False):
    """Resolve a device-level entry point via vkGetDeviceProcAddr, or None.
    Calls through it skip volkano's wrapper (~1 µs per call); ``raw``
    also skips decoding the VkResult."""
    addr = vk.vkGetDeviceProcAddr(device, name.encode())
    return _bind(ctypes.cast(addr, ctypes.c_void_p), name, raw)


RAW_SUCCESS = int(vk.VK_SUCCESS)
RAW_TIMEOUT = int(vk.VK_TIMEOUT)


def check_raw(result: int, op: str) -> None:
    """check() for an int VkResult from a ``raw`` entry point."""
    if result != RAW_SUCCESS:
        check(vk.VkResult(result), op)


def instance_command(instance, name: str):
    """Resolve an extension entry point via vkGetInstanceProcAddr, or None."""
    addr = vk.vkGetInstanceProcAddr(instance, name.encode())
    return _bind(ctypes.cast(addr, ctypes.c_void_p), name)


def handle_value(h) -> int:
    """Integer value of a handle (0 for VK_NULL_HANDLE)."""
    return h.value or 0
