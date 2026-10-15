"""Devices and tensors: the Vulkan instance, devices, queues and memory.

A :class:`Device` owns one logical VkDevice, its compute queue, and a
timeline semaphore shared by every submission on that queue (tensor
transfers and kernel dispatches alike). Every submission waits on the
previous one's signal value, so work on a device runs in submission
order with full memory dependencies between submissions, in both the
synchronous and ``GSVK_ASYNC`` modes.

A :class:`Tensor` is a contiguous, row-major, device-local buffer with
a shape and a dtype: float32, int32 (the shaders alias int32 index
buffers through the same SSBO bindings) or :data:`gsvk.ENCODED`, the
8-byte encoded coordinate.
"""

from __future__ import annotations

import atexit
import collections
import ctypes
import itertools
import math
import os
import threading
import time
import weakref
from typing import TYPE_CHECKING

import numpy as np
import volkano as vk
from volkano.cbase import Pointer, char

from . import _vk, knobs
from ._pool import DevicePool, PoolAlloc
from ._vk import (RAW_SUCCESS, RAW_TIMEOUT, UINT64_MAX, VOID_P, check, check_raw, cstr,
                  device_command, ptr_to, void_ptr)
from .encoded import ENCODED
from .errors import InvalidError, ShapeError, VulkanError

if TYPE_CHECKING:
    from .capture import Capture

#: Default spin before a host wait blocks, by how the device is waited on
#: (overridden by GSVK_SPIN_US). TUNING.md §1.5.
SPIN_TIMED_NS = 500_000   # one timed vkWaitSemaphores: the driver spins, GIL released
SPIN_POLL_NS = 64_000     # Python poll loop (drivers that sleep in a timed wait)
#: A wait expected to take this much longer than the spin sleeps first.
_SLEEP_MARGIN_NS = 150_000
#: Deferred submissions: up to this many go to the driver in one vkQueueSubmit.
#: Each vkQueueSubmit boundary costs the GPU ~11-16 µs of idle on NVIDIA.
BATCH_MAX = 4
#: Async: submissions allowed ahead of the GPU before enqueue waits. Cached
#: recordings are resubmitted without waiting for their previous run, so
#: nothing else bounds the queue; without a cap a burst of tiny calls queued
#: thousands of submissions and the next read waited 100 ms for them.
MAX_INFLIGHT = 256

# Hot-path bindings: each `vk.<name>` goes through volkano's module
# facade (~µs), so the per-call submit / wait path uses these instead.
_vkResetCommandBuffer = vk.vkResetCommandBuffer
_vkBeginCommandBuffer = vk.vkBeginCommandBuffer
_vkEndCommandBuffer = vk.vkEndCommandBuffer
_vkCmdCopyBuffer = vk.vkCmdCopyBuffer
_vkCmdFillBuffer = vk.vkCmdFillBuffer
_vkCmdPipelineBarrier = vk.vkCmdPipelineBarrier
_VK_SUCCESS = vk.VK_SUCCESS
_perf_ns = time.perf_counter_ns

_DTYPES = (np.dtype(np.float32), np.dtype(np.int32), ENCODED)

_HV = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
_HC = vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
_DL = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
_HCACHED = vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT
#: Readback staging, preferred first: cached reads run ~70x faster than
#: write-combined ones; a non-coherent cached type needs an invalidate.
_READBACK_FLAGS = (_HV | _HC | _HCACHED, _HV | _HCACHED, _HV | _HC)
#: Staging buffers grow to at most this; larger tensors move in chunks of it.
STAGING_CAP = 64 << 20

_instance_lock = threading.Lock()
_instance: vk.VkInstance | None = None
_physical: list = []
_devices: dict[int, 'Device'] = {}


def _writable(t: 'Tensor', op: str) -> None:
    if t.read_only:
        raise InvalidError(f'{op}: the tensor is read-only (Tensor.read_only; gsvk.Space '
                           'uploads and Kron tables are)')


def _bump(t: 'Tensor') -> None:
    """A gsvk operation wrote ``t``: bump its version, and log the write in
    this thread's capture, if any, for each replay to repeat
    (gsvk/capture.py)."""
    t._ver[0] += 1
    cap = getattr(t.device._tls, 'capture', None)
    if cap is not None:
        cap._wrote(t)


def _no_capture(dev: 'Device', op: str) -> None:
    if getattr(dev._tls, 'capture', None) is not None:
        raise InvalidError(f'{op}: a host transfer inside a capture would run out of order '
                           'with the captured calls (they run when the block exits); do it '
                           'before or after the block')


def _live(t: 'Tensor', op: str) -> None:
    """Refuse a freed tensor. The driver recycles VkBuffer handles, so a
    stale Tensor would otherwise hit whichever live tensor now owns its
    handle. Call under ``dev._lock``: a free() racing in from another thread
    after the check keeps the buffer alive until the submission this
    thread is preparing has completed (see Device._retire)."""
    if not t._finalizer.alive:
        raise InvalidError(f'{op}: tensor has been freed')


def _ensure_instance():
    global _instance
    with _instance_lock:
        if _instance is not None:
            return _instance
        app = vk.VkApplicationInfo(
            sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=b'gsvk', applicationVersion=1,
            pEngineName=b'gsvk', engineVersion=1,
            apiVersion=vk.VK_API_VERSION_1_2)  # core timeline semaphores need 1.2
        ci = vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                     pApplicationInfo=app.ptr)
        inst = vk.VkInstance()
        check(vk.vkCreateInstance(ci.ref, None, inst.ref), 'vkCreateInstance')
        n = vk.uint32()
        check(vk.vkEnumeratePhysicalDevices(inst, n.ref, None), 'vkEnumeratePhysicalDevices')
        arr = (vk.VkPhysicalDevice * n.value)()
        if n.value:
            check(vk.vkEnumeratePhysicalDevices(inst, n.ref, arr), 'vkEnumeratePhysicalDevices')
        _physical[:] = list(arr)
        _instance = inst
        return inst


_DEVICE_TYPES = {
    vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: 'integrated',
    vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: 'discrete',
    vk.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: 'virtual',
    vk.VK_PHYSICAL_DEVICE_TYPE_CPU: 'cpu',
}


def devices() -> list[tuple[int, str, str]]:
    """``(index, name, type)`` for every physical device, in Vulkan order."""
    _ensure_instance()
    out = []
    for i, phys in enumerate(_physical):
        props = vk.VkPhysicalDeviceProperties()
        vk.vkGetPhysicalDeviceProperties(phys, props.ref)
        out.append((i, cstr(props.deviceName), _DEVICE_TYPES.get(props.deviceType, '?')))
    return out


def device(index: int | None = None) -> 'Device':
    """The process-wide :class:`Device` for physical device ``index``.

    ``index=None`` reads ``$GSVK_DEVICE`` (default 0).
    """
    if index is None:
        index = int(os.environ.get('GSVK_DEVICE', '0'))
    _ensure_instance()
    with _instance_lock:
        dev = _devices.get(index)
        if dev is None or dev.closed:
            if not 0 <= index < len(_physical):
                raise InvalidError(f'no Vulkan device {index} ({len(_physical)} present)')
            dev = _devices[index] = Device(index, _instance, _physical[index])
        return dev


def _extension_names(phys) -> set[str]:
    n = vk.uint32()
    vk.vkEnumerateDeviceExtensionProperties(phys, None, n.ref, None)
    if not n.value:
        return set()
    arr = (vk.VkExtensionProperties * n.value)()
    vk.vkEnumerateDeviceExtensionProperties(phys, None, n.ref, arr)
    return {cstr(e.extensionName) for e in arr}


def _sm_count(phys, exts: set[str]) -> int:
    """Streaming multiprocessors, from VK_NV_shader_sm_builtins; 0 where the
    device does not report them (the adjoint then keeps the natural grid)."""
    if 'VK_NV_shader_sm_builtins' not in exts:
        return 0
    sm = vk.VkPhysicalDeviceShaderSMBuiltinsPropertiesNV(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV)
    p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                        pNext=void_ptr(sm))
    vk.vkGetPhysicalDeviceProperties2(phys, p2.ref)
    return int(sm.shaderSMCount)


def _nan_preserve32(phys) -> bool:
    """shaderSignedZeroInfNanPreserveFloat32 (float controls, core in 1.2): the
    programmable modules' IEEE-exact mode (prog_common.glsl) is allowed."""
    props = vk.VkPhysicalDeviceProperties()
    vk.vkGetPhysicalDeviceProperties(phys, props.ref)
    if int(props.apiVersion) < vk.VK_API_VERSION_1_2:
        return False
    fc = vk.VkPhysicalDeviceFloatControlsProperties(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES)
    p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                        pNext=void_ptr(fc))
    vk.vkGetPhysicalDeviceProperties2(phys, p2.ref)
    return bool(fc.shaderSignedZeroInfNanPreserveFloat32)


def _pick_queue_family(phys) -> int:
    """First compute-or-transfer family, preferring compute+graphics."""
    n = vk.uint32()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, n.ref, None)
    props = (vk.VkQueueFamilyProperties * n.value)()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, n.ref, props)
    best = -1
    for i, p in enumerate(props):
        f = int(p.queueFlags)
        if not f & vk.VK_QUEUE_TRANSFER_BIT and not f & vk.VK_QUEUE_COMPUTE_BIT:
            continue
        if best < 0:
            best = i
        if f & vk.VK_QUEUE_COMPUTE_BIT and f & vk.VK_QUEUE_GRAPHICS_BIT:
            best = i
            break
    if best < 0:
        raise InvalidError('no compute/transfer queue family')
    return best


def _pick_transfer_family(phys, exclude: int) -> int | None:
    """A transfer-only family (the copy engines), or None."""
    n = vk.uint32()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, n.ref, None)
    props = (vk.VkQueueFamilyProperties * n.value)()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, n.ref, props)
    for i, p in enumerate(props):
        f = int(p.queueFlags)
        if (i != exclude and f & vk.VK_QUEUE_TRANSFER_BIT
                and not f & (vk.VK_QUEUE_COMPUTE_BIT | vk.VK_QUEUE_GRAPHICS_BIT)):
            return i
    return None


class Device:
    """One logical Vulkan device plus its queue and shared timeline."""

    def __init__(self, index: int, instance, phys):
        self.index = index
        self.instance = instance
        self.phys = phys
        self.closed = False
        # _lock guards submission state (timeline values, the deferred batch,
        # recordings); _xfer_lock serializes transfers (staging buffers and
        # the transfer command rings) and is always taken first. Transfer
        # waits and wait_idle happen outside _lock, so another thread's calls
        # are not stalled behind them; close() drains those waiters before
        # tearing down.
        self._lock = threading.RLock()
        self._xfer_lock = threading.RLock()
        self._outside = 0                                  # threads waiting outside _lock
        self._outside_cv = threading.Condition(threading.Lock())
        self._tls = threading.local()                      # per-thread VkSemaphoreWaitInfo

        self.props = vk.VkPhysicalDeviceProperties()
        vk.vkGetPhysicalDeviceProperties(phys, self.props.ref)
        self.name = cstr(self.props.deviceName)
        #: Largest buffer (bytes) a shader may bind as one SSBO; < 4 GiB, so it
        #: also bounds every uint32 element index. See validate._fits.
        self.max_ssbo_bytes = int(self.props.limits.maxStorageBufferRange)
        self.type = _DEVICE_TYPES.get(self.props.deviceType, '?')
        self._mem_props = vk.VkPhysicalDeviceMemoryProperties()
        vk.vkGetPhysicalDeviceMemoryProperties(phys, self._mem_props.ref)
        self.queue_family = _pick_queue_family(phys)
        # Optional second queue on the copy engines for write / read
        # (GSVK_TRANSFER_QUEUE): tensors are then shared CONCURRENT.
        self._xfer_family = (_pick_transfer_family(phys, self.queue_family)
                            if knobs.transfer_queue() else None)
        self._families = ((vk.uint32 * 2)(self.queue_family, self._xfer_family)
                          if self._xfer_family is not None else None)

        # Optional extensions worth opting into: atomic-float scatter, push
        # descriptors.
        exts = _extension_names(phys)
        self.sm_count = _sm_count(phys, exts)
        af = vk.VkPhysicalDeviceShaderAtomicFloatFeaturesEXT(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT)
        self.has_atomic_float = self._probe_feature(
            'VK_EXT_shader_atomic_float' in exts, af, 'shaderBufferFloat32AtomicAdd')
        self.has_push_descriptor = 'VK_KHR_push_descriptor' in exts
        # Compile-time register / shared-memory / spill counts per pipeline
        # (GSVK_DEBUG, scripts/pipeline_stats.py). Costs nothing unless
        # a pipeline is created with CAPTURE_STATISTICS.
        pe = vk.VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR)
        self._has_pipeline_stats = self._probe_feature(
            'VK_KHR_pipeline_executable_properties' in exts, pe, 'pipelineExecutableInfo')
        self.nan_preserve32 = _nan_preserve32(phys)

        # Feature chain: timeline → std430 UBO → (atomic float) → (pipeline
        # executable properties).
        tail = None
        for enabled, feat in ((self._has_pipeline_stats, pe), (self.has_atomic_float, af)):
            if enabled:
                feat.pNext = tail
                tail = void_ptr(feat)
        ubsl = vk.VkPhysicalDeviceUniformBufferStandardLayoutFeatures(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES,
            uniformBufferStandardLayout=1, pNext=tail)
        ts = vk.VkPhysicalDeviceTimelineSemaphoreFeatures(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            timelineSemaphore=1, pNext=void_ptr(ubsl))

        names = [n for n, on in ((b'VK_EXT_shader_atomic_float', self.has_atomic_float),
                                 (b'VK_KHR_push_descriptor', self.has_push_descriptor),
                                 (b'VK_KHR_pipeline_executable_properties',
                                  self._has_pipeline_stats)) if on]
        name_arr, _keep = _vk.string_array(names)
        prio = vk.float32(1.0)
        fams = [self.queue_family] + ([self._xfer_family] if self._xfer_family is not None else [])
        qci = (vk.VkDeviceQueueCreateInfo * len(fams))()
        for i, fam in enumerate(fams):
            qci[i].sType = vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
            qci[i].queueFamilyIndex, qci[i].queueCount, qci[i].pQueuePriorities = fam, 1, prio.ptr
        dci = vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext=void_ptr(ts),
            queueCreateInfoCount=len(fams), pQueueCreateInfos=qci,
            enabledExtensionCount=len(names),
            ppEnabledExtensionNames=ctypes.cast(name_arr, Pointer[Pointer[char]])
            if names else None)
        self.device = vk.VkDevice()
        check(vk.vkCreateDevice(phys, dci.ref, None, self.device.ref), 'vkCreateDevice')
        # Per-call entry points bound through vkGetDeviceProcAddr: no volkano
        # wrapper, int results (~1 µs less per call than vk.<name>).
        self._raw_submit = device_command(self.device, 'vkQueueSubmit', raw=True)
        self._raw_wait = device_command(self.device, 'vkWaitSemaphores', raw=True)
        self._raw_counter = device_command(self.device, 'vkGetSemaphoreCounterValue', raw=True)
        self.queue = vk.VkQueue()
        vk.vkGetDeviceQueue(self.device, self.queue_family, 0, self.queue.ref)
        self._xfer_queue = None
        if self._xfer_family is not None:
            self._xfer_queue = vk.VkQueue()
            vk.vkGetDeviceQueue(self.device, self._xfer_family, 0, self._xfer_queue.ref)

        # Shared timeline semaphore; `last_signal` is the most recent value
        # any submission on this device will signal.
        stci = vk.VkSemaphoreTypeCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            semaphoreType=vk.VK_SEMAPHORE_TYPE_TIMELINE, initialValue=0)
        sci = vk.VkSemaphoreCreateInfo(sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                                       pNext=void_ptr(stci))
        self._timeline = vk.VkSemaphore()
        check(vk.vkCreateSemaphore(self.device, sci.ref, None, self._timeline.ref),
              'vkCreateSemaphore(timeline)')
        self._last_signal = 0

        self._counter = vk.uint64(0)
        # How to wait: one timed vkWaitSemaphores where the driver spins inside
        # it (NVIDIA: timeouts up to ~500 µs busy-wait in C with the GIL
        # released), else a Python poll loop.
        self._timed_wait = self._probe_timed_wait()
        spin_us = knobs.spin_us()
        if spin_us is not None:
            self._spin_ns = spin_us * 1000
        else:
            self._spin_ns = SPIN_TIMED_NS if self._timed_wait else SPIN_POLL_NS
        self._wait_ema = 0.0  # recent wait duration (ns), for long waits

        self._all_commands_stage = vk.uint32(vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)

        # Deferred submissions (see enqueue): pre-built SubmitInfos, each with
        # its own command-buffer handle and (wait, signal) timeline values.
        n = BATCH_MAX
        self._b_cmds = (ctypes.c_void_p * n)()      # raw VkCommandBuffer handles
        self._b_vals = (ctypes.c_uint64 * (2 * n))()
        self._b_tssi = (vk.VkTimelineSemaphoreSubmitInfo * n)()
        self._b_si = (vk.VkSubmitInfo * n)()
        for i in range(n):
            t = self._b_tssi[i]
            t.sType = vk.VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO
            t.waitSemaphoreValueCount = t.signalSemaphoreValueCount = 1
            t.pWaitSemaphoreValues = ptr_to(self._b_vals, vk.uint64, 2 * i)
            t.pSignalSemaphoreValues = ptr_to(self._b_vals, vk.uint64, 2 * i + 1)
            # (ptr_to only uses the element type for size and pointer type)
            si = self._b_si[i]
            si.sType = vk.VK_STRUCTURE_TYPE_SUBMIT_INFO
            si.pNext = ptr_to(self._b_tssi, vk.VkTimelineSemaphoreSubmitInfo, i).cast(VOID_P)
            si.waitSemaphoreCount = si.commandBufferCount = si.signalSemaphoreCount = 1
            si.pWaitSemaphores = si.pSignalSemaphores = self._timeline.ptr
            si.pWaitDstStageMask = self._all_commands_stage.ptr
            si.pCommandBuffers = ptr_to(self._b_cmds, vk.VkCommandBuffer, i)
        self._b_n = 0
        self._b_undo = [None] * n   # (ring slot, previous signal_value) to restore on failure
        self._flushed = 0           # highest timeline value handed to the driver
        self._completed = 0          # highest timeline value known to have completed
        self._counter_ref = self._counter.ref

        # Transfer plumbing: one resettable cmd buffer + a growable staging buffer.
        cpci = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            flags=vk.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT
            | vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex=self.queue_family)
        self._xfer_pool = vk.VkCommandPool()
        check(vk.vkCreateCommandPool(self.device, cpci.ref, None, self._xfer_pool.ref),
              'vkCreateCommandPool(transfer)')
        # Two transfer cmd buffers used in turn, so a zero() / copy_() that
        # does not wait (async) never blocks the next transfer's recording.
        self._xfer_cmds = [self._allocate_command_buffer(self._xfer_pool) for _ in range(2)]
        self._xfer_handles = [c.value for c in self._xfer_cmds]
        self._xfer_sig = [0, 0]   # last timeline value each one signals
        self._xfer_i = 0
        # write / read on the copy-engine queue: its own pool and ring.
        self._xq_pool = None
        if self._xfer_queue is not None:
            cpci.queueFamilyIndex = self._xfer_family
            self._xq_pool = vk.VkCommandPool()
            check(vk.vkCreateCommandPool(self.device, cpci.ref, None, self._xq_pool.ref),
                  'vkCreateCommandPool(transfer queue)')
            self._xq_cmds = [self._allocate_command_buffer(self._xq_pool) for _ in range(2)]
            self._xq_sig = [0, 0]
            self._xq_i = 0
        # Pre-built transfer structs: only the region and the recorded
        # buffers change per call.
        self._x_cbi = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
        self._x_cbi_ref = self._x_cbi.ref
        self._x_region = vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=0)
        self._x_region_ref = self._x_region.ref
        self._x_host_barrier = vk.VkMemoryBarrier(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT, dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT)
        self._x_host_barrier_ref = self._x_host_barrier.ref
        self._xfer_pending = 0   # transfer whose wait was interrupted (e.g. Ctrl-C)
        self._staging = None   # upload: (buffer, memory, capacity, np.uint8 view)
        self._readback = None  # (buffer, memory, capacity, np.uint8 view, memory flags)

        # Tensor lifetime. _owned maps every live allocation (tensor uid ->
        # (VkBuffer, VkDeviceMemory)) so close() can destroy what is left even
        # while a finalizer runs elsewhere. A retired allocation waits in the
        # graveyard as (stamp, buf, mem) until the timeline reaches stamp.
        # _gy_lock guards both and is never held across a GPU wait, so a
        # tensor drop never waits for another thread's work; it is re-entrant
        # because GC can run a finalizer inside a reap on the same thread.
        self._tensors: weakref.WeakSet = weakref.WeakSet()
        self._owned: dict[int, tuple] = {}
        self._graveyard: collections.deque = collections.deque()
        self._gy_lock = threading.RLock()
        #: Bumped (under _gy_lock) whenever a tensor on this device is freed;
        #: cached validations recheck liveness only after it changes.
        self._free_epoch = 0
        self._kernel = None  # set lazily by gsvk.kernel
        self._identity_tables: dict[int, 'Tensor'] = {}   # order -> basis._identity_table
        # Tensor memory: a caching sub-allocator (GSVK_POOL=0 gives
        # every tensor its own allocation, as before). Ranges return to it
        # when the graveyard reaps a tensor.
        # GSVK_UMA: tensors mapped and written / read in place, where
        # device-local memory is host-visible and coherent (CPU drivers).
        self._uma = knobs.memory_pool() and knobs.uma_direct() and self._uma_capable()
        self._pool = (DevicePool(self, _TENSOR_USAGE, mapped=self._uma)
                      if knobs.memory_pool() else None)

    def __repr__(self):
        return f'<gsvk.Device {self.index}: {self.name} ({self.type})>'

    @property
    def driver_info(self) -> str:
        """``'<driverName> <driverInfo>'``, e.g. ``'NVIDIA 595.91.07'``."""
        dp = vk.VkPhysicalDeviceDriverProperties(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES)
        p2 = vk.VkPhysicalDeviceProperties2(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, pNext=void_ptr(dp))
        vk.vkGetPhysicalDeviceProperties2(self.phys, p2.ref)
        return f'{cstr(dp.driverName)} {cstr(dp.driverInfo)}'

    def _probe_feature(self, have_ext: bool, feat, field: str) -> bool:
        if not have_ext:
            return False
        f2 = vk.VkPhysicalDeviceFeatures2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                          pNext=void_ptr(feat))
        vk.vkGetPhysicalDeviceFeatures2(self.phys, f2.ref)
        feat.pNext = None  # reuse the struct as the enable
        return bool(int(getattr(feat, field)))

    # ---- memory ---------------------------------------------------------

    def _uma_capable(self) -> bool:
        """The first device-local memory type is also host-visible and coherent."""
        mp = self._mem_props
        for i in range(mp.memoryTypeCount):
            f = int(mp.memoryTypes[i].propertyFlags)
            if f & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT:
                return (f & (_HV | _HC)) == (_HV | _HC)
        return False

    def _find_memory_type(self, type_bits: int, *wants: int) -> int:
        """First memory type in ``type_bits`` having every flag of ``wants[0]``,
        else of ``wants[1]``, and so on (preferred choices first)."""
        mp = self._mem_props
        for want in wants:
            for i in range(mp.memoryTypeCount):
                if type_bits & (1 << i) and (int(mp.memoryTypes[i].propertyFlags) & want) == want:
                    return i
        raise InvalidError(f'no memory type with flags {wants[-1]:#x} in mask {type_bits:#x}')

    def _buffer_info(self, size: int, usage: int, shared: bool = False):
        """VkBufferCreateInfo; ``shared`` = usable from both queues (tensors,
        with the transfer queue on)."""
        bci = vk.VkBufferCreateInfo(sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                    size=max(int(size), 4), usage=usage,
                                    sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE)
        if shared and self._families is not None:
            bci.sharingMode = vk.VK_SHARING_MODE_CONCURRENT
            bci.queueFamilyIndexCount = 2
            bci.pQueueFamilyIndices = self._families
        return bci

    def _create_buffer(self, size: int, usage: int, *flags: int, shared: bool = False):
        """Create and bind a buffer on the first memory type matching ``flags``
        (see find_memory_type); returns ``(VkBuffer, VkDeviceMemory, the chosen
        memory type's property flags)``."""
        bci = self._buffer_info(size, usage, shared)
        buf = vk.VkBuffer()
        check(vk.vkCreateBuffer(self.device, bci.ref, None, buf.ref), 'vkCreateBuffer')
        mr = vk.VkMemoryRequirements()
        vk.vkGetBufferMemoryRequirements(self.device, buf, mr.ref)
        try:
            type_index = self._find_memory_type(int(mr.memoryTypeBits), *flags)
            mai = vk.VkMemoryAllocateInfo(
                sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=mr.size,
                memoryTypeIndex=type_index)
            mem = vk.VkDeviceMemory()
            check(vk.vkAllocateMemory(self.device, mai.ref, None, mem.ref), 'vkAllocateMemory')
        except Exception:
            vk.vkDestroyBuffer(self.device, buf, None)
            raise
        r = vk.vkBindBufferMemory(self.device, buf, mem, 0)
        if r != vk.VK_SUCCESS:
            vk.vkFreeMemory(self.device, mem, None)
            vk.vkDestroyBuffer(self.device, buf, None)
            check(r, 'vkBindBufferMemory')
        return buf, mem, int(self._mem_props.memoryTypes[type_index].propertyFlags)

    def _create_device_local(self, size: int, usage: int, shared: bool = False):
        buf, mem, _ = self._create_buffer(size, usage, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          shared=shared)
        return buf, mem

    def _create_host_visible(self, size: int, usage: int, *flags: int):
        """Persistently-mapped host-visible buffer, HOST_COHERENT unless
        ``flags`` says otherwise (see find_memory_type). Returns
        ``(VkBuffer, VkDeviceMemory, np.uint8 view of the mapping, flags)``.

        The default suits host writes: on discrete GPUs the first coherent
        type is uncached write-combined memory, fast to write and very
        slow to read (~0.25 GB/s); host reads want _READBACK_FLAGS.
        """
        buf, mem, got = self._create_buffer(size, usage, *(flags or (_HV | _HC,)))
        p = VOID_P()
        r = vk.vkMapMemory(self.device, mem, 0, vk.VK_WHOLE_SIZE, 0, p.ref)
        if r != vk.VK_SUCCESS:
            self._destroy_buffer(buf, mem)
            check(r, 'vkMapMemory')
        view = np.ctypeslib.as_array((ctypes.c_uint8 * max(int(size), 4)).from_address(p.value))
        return buf, mem, view, got

    def _create_meta(self, size: int):
        """A kernel's meta UBO, as _create_host_visible: in device-local
        host-visible memory where the device has it (a discrete GPU's BAR),
        which a dispatch reads without crossing the bus (its floor about 0.6
        µs lower on an RTX 3090, TUNING §9.9), else in system memory (also
        when that heap is full)."""
        usage = vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
        try:
            return self._create_host_visible(size, usage, _DL | _HV | _HC, _HV | _HC)
        except VulkanError:
            return self._create_host_visible(size, usage)

    def _destroy_buffer(self, buf, mem) -> None:
        if buf:
            vk.vkDestroyBuffer(self.device, buf, None)
        if mem:
            vk.vkFreeMemory(self.device, mem, None)

    def _allocate_command_buffer(self, pool):
        cbai = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1)
        cmd = vk.VkCommandBuffer()
        check(vk.vkAllocateCommandBuffers(self.device, cbai.ref, cmd.ref),
              'vkAllocateCommandBuffers')
        return cmd

    # ---- submission ------------------------------------------------------

    def _next_signal(self) -> tuple[int, int]:
        """Claim ``(wait_value, signal_value)`` for a new submission."""
        wait = self._last_signal
        self._last_signal += 1
        return wait, self._last_signal

    def _enqueue(self, cmd_handle: int, op: str, undo=None, check_idle: bool = True) -> int:
        """Queue a command buffer (raw handle) behind every earlier submission;
        returns the timeline value it will signal. The driver gets it at the
        next flush: a wait on a value not yet flushed, a direct submit, a full
        batch, or, when it starts a new batch, right away if the GPU has
        finished everything flushed so far (batching only helps while the GPU
        is busy; one counter read). ``check_idle=False`` skips that check for
        callers about to wait anyway. ``undo`` = (slot, previous
        signal_value), restored if the flush fails."""
        n = self._b_n
        if n == BATCH_MAX:
            self._flush(op)
            n = 0
        w = self._last_signal
        if w - self._completed >= MAX_INFLIGHT:
            self._throttle(w, op)
            n = self._b_n
        s = self._last_signal = w + 1
        self._b_cmds[n] = cmd_handle
        v = self._b_vals
        v[2 * n] = w
        v[2 * n + 1] = s
        self._b_undo[n] = undo
        self._b_n = n + 1
        if n + 1 == BATCH_MAX:
            self._flush(op)
        elif n == 0 and check_idle:
            self._raw_counter(self.device, self._timeline, self._counter_ref)
            done = self._counter.value
            if done > self._completed:
                self._completed = done
            if done >= self._flushed:
                self._flush(op)
        return s

    def _throttle(self, w: int, op: str) -> None:
        """Keep at most MAX_INFLIGHT submissions ahead of the GPU."""
        if w - self._completed_value() >= MAX_INFLIGHT:
            self._wait_value(w - MAX_INFLIGHT + 1, f'{op}: in-flight cap')

    def flush(self) -> None:
        """Hand every deferred submission to the driver now, without waiting
        for it (gsvk.flush)."""
        with self._lock:
            self._flush()

    def _flush(self, op: str = 'flush') -> None:
        """Hand every deferred submission to the driver in one vkQueueSubmit
        (the device lock held). If the driver refuses, their timeline values
        are given back."""
        n = self._b_n
        if not n:
            return
        self._b_n = 0
        r = self._raw_submit(self.queue, n, self._b_si, None)
        if r != RAW_SUCCESS:
            self._last_signal = self._b_vals[0]
            for i in reversed(range(n)):
                u = self._b_undo[i]
                if u is not None:
                    u[0].signal_value = u[1]
            check_raw(r, op)
        self._flushed = self._b_vals[2 * n - 1]

    def _submit(self, cmd, op: str, wait: bool = True, queue=None) -> int:
        """Submit ``cmd`` directly behind every earlier submission (flushing
        deferred ones first) on ``queue`` (default: the compute queue);
        optionally wait. Returns the signalled value. Kernel calls and
        compute-queue transfers use enqueue() instead."""
        self._flush(op)
        wait_v, signal_v = self._next_signal()
        wv, sv = vk.uint64(wait_v), vk.uint64(signal_v)
        tssi = vk.VkTimelineSemaphoreSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            waitSemaphoreValueCount=1, pWaitSemaphoreValues=wv.ptr,
            signalSemaphoreValueCount=1, pSignalSemaphoreValues=sv.ptr)
        si = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, pNext=void_ptr(tssi),
            waitSemaphoreCount=1, pWaitSemaphores=self._timeline.ptr,
            pWaitDstStageMask=self._all_commands_stage.ptr,
            commandBufferCount=1, pCommandBuffers=cmd.ptr,
            signalSemaphoreCount=1, pSignalSemaphores=self._timeline.ptr)
        r = self._raw_submit(queue or self.queue, 1, si.ref, None)
        if r != RAW_SUCCESS:
            # Not submitted: give the value back, or every later wait on the
            # timeline would block forever on a value nothing will signal.
            self._last_signal = wait_v
            check_raw(r, op)
        self._flushed = signal_v
        if wait:
            self._wait_value(signal_v, op)
        return signal_v

    def _completed_value(self) -> int:
        """Read the timeline counter (also refreshes ``completed``)."""
        r = self._raw_counter(self.device, self._timeline, self._counter_ref)
        if r != RAW_SUCCESS:
            check_raw(r, 'vkGetSemaphoreCounterValue')
        done = self._counter.value
        if done > self._completed:
            self._completed = done
        return done

    def _probe_timed_wait(self) -> bool:
        """Does a short timed wait return on time (the driver spins) or late
        (it sleeps)? Waits 20 µs on value 1, which nothing has signalled yet;
        best of three to ride out a preemption. GSVK_WAIT_MODE overrides."""
        mode = knobs.wait_mode()
        if mode != 'auto':
            return mode == 'timed'
        if self.type == 'cpu':
            return False
        wv, wi = self._wait_ref()
        wv.value = 1
        best = None
        for _ in range(3):
            t0 = _perf_ns()
            r = self._raw_wait(self.device, wi, 20_000)
            dt = _perf_ns() - t0
            if r != RAW_TIMEOUT:
                return False
            best = dt if best is None else min(best, dt)
        return best < 30_000

    def _wait_ref(self):
        """This thread's (value holder, VkSemaphoreWaitInfo byref): waits
        run concurrently outside the device lock."""
        tl = self._tls
        try:
            return tl.wv, tl.wi
        except AttributeError:
            tl.wv = vk.uint64(0)
            tl.info = vk.VkSemaphoreWaitInfo(
                sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, semaphoreCount=1,
                pSemaphores=self._timeline.ptr, pValues=tl.wv.ptr)
            tl.wi = tl.info.ref
            return tl.wv, tl.wi

    def _begin_outside(self) -> None:
        """Under ``_lock``: this thread is about to wait outside it (close()
        drains such waiters before destroying the semaphore)."""
        with self._outside_cv:
            self._outside += 1

    def _wait_outside(self, value: int, op: str) -> None:
        """After begin_outside() and releasing ``_lock``: wait for a value
        already handed to the driver."""
        try:
            self._wait_value(value, op, flushed=True)
        finally:
            with self._outside_cv:
                self._outside -= 1
                if not self._outside:
                    self._outside_cv.notify_all()

    def _wait_value(self, value: int, op: str, flushed: bool = False) -> None:
        """Wait for the timeline to reach ``value``: spin up to the budget,
        then block. §1.5. ``value == 0`` is the "never submitted" sentinel.

        Timed mode spins inside one vkWaitSemaphores call (GIL released). A
        wait expected to outlast the spin by more than _SLEEP_MARGIN_NS (from
        recent waits) first sleeps until shortly before the expected end, so
        long kernels are neither spun through nor woken late.
        """
        if value == 0:
            return
        if not flushed and value > self._flushed:
            self._flush(op)
        wv, wi = self._wait_ref()
        wv.value = value
        d = self.device
        spin = self._spin_ns
        wait = self._raw_wait
        if self._timed_wait:
            t0 = _perf_ns()
            ema = self._wait_ema
            r = RAW_TIMEOUT
            if ema > spin + _SLEEP_MARGIN_NS:
                r = wait(d, wi, int(ema) - _SLEEP_MARGIN_NS)
            if r == RAW_TIMEOUT and spin:
                r = wait(d, wi, spin)
            if r == RAW_TIMEOUT:
                r = wait(d, wi, UINT64_MAX)
            if r != RAW_SUCCESS:
                check_raw(r, op)
            dt = _perf_ns() - t0
            if value > self._completed:
                self._completed = value
            if dt > 20_000:  # a real wait, not an already-signalled value
                self._wait_ema = dt if ema == 0.0 else 0.75 * ema + 0.25 * dt
        else:
            spin_end = _perf_ns() + spin
            while _perf_ns() < spin_end:
                r = wait(d, wi, 0)
                if r == RAW_SUCCESS:
                    break
                if r != RAW_TIMEOUT:
                    check_raw(r, op)
            else:
                check_raw(wait(d, wi, UINT64_MAX), op)
            if value > self._completed:
                self._completed = value
        g = self._graveyard
        if g and g[0][0] <= value:
            self._reap(value)

    @property
    def capturing(self) -> bool:
        """Whether the calling thread is recording a capture on this device
        (inside a ``with dev.capture()`` block)."""
        return getattr(self._tls, 'capture', None) is not None

    @property
    def current_capture(self) -> 'Capture | None':
        """The capture the calling thread is recording on this device, or
        None: a library called inside a block registers its replay hooks on
        it (Capture.before_replay, after_replay)."""
        return getattr(self._tls, 'capture', None)

    def capture(self) -> 'Capture':
        """Record the gsvk calls this thread makes in a ``with`` block into
        one command buffer, which runs when the block exits; ``replay()``
        runs them again in one submission (gsvk/capture.py, docs/CAPTURE.md)."""
        from .capture import Capture
        return Capture(self)

    def wait_idle(self) -> None:
        """Block until every submission made before the call has retired
        (waiting outside the device lock, so other threads keep going)."""
        op = 'Device.wait_idle'
        with self._lock:
            if self.closed:
                return
            self._flush(op)
            v = self._last_signal
            self._begin_outside()
        self._wait_outside(v, op)
        with self._lock:
            if self._last_signal == v:
                # Nothing submitted since, and nobody is between validation
                # and submit: every retired buffer can go.
                self._reap(v + 1)

    # ---- deferred destruction ---------------------------------------------

    def _register(self, uid: int, buf, mem) -> None:
        with self._gy_lock:
            self._owned[uid] = (buf, mem)

    def _retire(self, uid: int) -> None:
        """Tensor finalizer: queue the allocation for destruction once no
        submission can still use it, and destroy whatever is already safe.

        Never takes ``dev._lock``, so dropping a tensor does not wait for
        another thread's GPU work. The stamp is the last timeline value
        that may still reference the buffer: ``last_signal`` if the device
        lock is free (nobody is between validation and submit), else one
        more, for the submission the lock holder may still make with it.
        """
        if self._lock.acquire(blocking=False):
            try:
                stamp = self._last_signal
            finally:
                self._lock.release()
        else:
            stamp = self._last_signal + 1
        with self._gy_lock:
            pair = self._owned.pop(uid, None)
            if pair is None:  # already destroyed by close()
                return
            self._free_epoch += 1
            self._graveyard.append((stamp, *pair))
            if stamp <= self._last_signal:  # possibly done already: one counter read
                self._reap(self._completed_value())

    def _retire_buffer(self, buf, mem) -> None:
        """Destroy an internal buffer once every submission made so far has
        completed. Call under ``dev._lock`` (no submission is being prepared)."""
        with self._gy_lock:
            self._graveyard.append((self._last_signal, buf, mem))

    def _reap(self, upto: int) -> None:
        """Destroy graveyard entries, in order, while their stamp <= upto."""
        with self._gy_lock:
            g = self._graveyard
            while g and g[0][0] <= upto:
                _, buf, mem = g.popleft()
                self._release(buf, mem)

    def _release(self, buf, mem) -> None:
        """A buffer nothing can use any more: back to the pool, or destroyed."""
        if isinstance(mem, PoolAlloc):
            self._pool.release(buf, mem)
        else:
            self._destroy_buffer(buf, mem)

    def trim(self) -> None:
        """Return the memory pool's cached, unused memory to the driver
        (after reaping whatever the GPU has finished with)."""
        with self._lock:
            self._reap(self._completed_value())
            if self._pool is not None:
                self._pool.trim()

    # ---- transfers ---------------------------------------------------------

    def _staging_view(self, nbytes: int) -> tuple:
        """Upload staging (write-combined): ``(buffer, memory, capacity, view)``.
        Sized to min(nbytes, STAGING_CAP) rounded up to a power of two."""
        st = self._staging
        if st is None or st[2] < min(nbytes, STAGING_CAP):
            if st is not None:
                self._destroy_buffer(st[0], st[1])
            cap = min(1 << max(12, (nbytes - 1).bit_length()), STAGING_CAP)
            buf, mem, view, _ = self._create_host_visible(cap, vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
            st = self._staging = (buf, mem, cap, view)
        return st

    def _readback_view(self, nbytes: int) -> tuple:
        """Readback staging (host-cached where available):
        ``(buffer, memory, capacity, view, memory flags)``, sized like uploads."""
        st = self._readback
        if st is None or st[2] < min(nbytes, STAGING_CAP):
            if st is not None:
                self._destroy_buffer(st[0], st[1])
            cap = min(1 << max(12, (nbytes - 1).bit_length()), STAGING_CAP)
            buf, mem, view, flags = self._create_host_visible(
                cap, vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, *_READBACK_FLAGS)
            st = self._readback = (buf, mem, cap, view, flags)
        return st

    def _xfer_ready(self, op: str) -> None:
        """Before touching staging or the transfer cmd buffer: finish a
        transfer whose wait was interrupted, which may still be using both."""
        if self._xfer_pending:
            self._wait_value(self._xfer_pending, op)
            self._xfer_pending = 0

    def _xfer_begin(self, op: str):
        i = self._xfer_i
        if self._xfer_sig[i] > self._completed:  # still pending: may not be reset yet
            self._wait_value(self._xfer_sig[i], f'{op}: transfer reuse')
        cmd = self._xfer_cmds[i]
        r = _vkResetCommandBuffer(cmd, 0)
        if r is not _VK_SUCCESS:
            check(r, f'{op}: reset')
        r = _vkBeginCommandBuffer(cmd, self._x_cbi_ref)
        if r is not _VK_SUCCESS:
            check(r, f'{op}: begin')
        return cmd

    def _xfer_finish(self, cmd, op: str, wait: bool = True) -> int:
        """End and queue behind every earlier submission; returns its value.
        With ``wait`` it is also flushed and recorded as the pending transfer
        (see _xfer_ready): the caller waits for it outside ``_lock``. The
        value is claimed before the call and given back if the driver
        refuses the submit."""
        if self._uma:  # tensors are read in place: make the writes host-visible
            _vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                  self._x_host_barrier_ref, 0, None, 0, None)
        r = _vkEndCommandBuffer(cmd)
        if r is not _VK_SUCCESS:
            check(r, f'{op}: end')
        i = self._xfer_i
        s = self._enqueue(self._xfer_handles[i], op, check_idle=not wait)
        self._xfer_sig[i] = s
        self._xfer_i = i ^ 1
        if wait:
            self._flush(op)  # joins any deferred kernel work; gives the value back on failure
            self._xfer_pending = s
        return s

    def _copy(self, src, dst, size: int, op: str, src_off: int = 0, dst_off: int = 0,
              to_host: bool = False, wait: bool = True, xq: bool = False) -> int:
        """Record and queue one buffer copy (see _xfer_finish); returns its value."""
        if xq and self._xfer_queue is not None:
            return self._xq_copy(src, dst, size, op, src_off, dst_off, to_host)
        cmd = self._xfer_begin(op)
        rg = self._x_region
        rg.srcOffset, rg.dstOffset, rg.size = src_off, dst_off, size
        _vkCmdCopyBuffer(cmd, src, dst, 1, self._x_region_ref)
        if to_host:  # make the write visible to host reads (memory domain operation)
            _vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                  self._x_host_barrier_ref, 0, None, 0, None)
        return self._xfer_finish(cmd, op, wait)

    def _xq_copy(self, src, dst, size: int, op: str, src_off: int, dst_off: int,
                 to_host: bool) -> int:
        """A copy on the copy-engine queue, in timeline order with everything
        else (write / read only: zero and copy_ run 10-20x faster on the
        compute queue). Submitted and recorded as pending; the caller waits."""
        i = self._xq_i
        if self._xq_sig[i] > self._completed:
            self._wait_value(self._xq_sig[i], f'{op}: transfer reuse')
        cmd = self._xq_cmds[i]
        check(vk.vkResetCommandBuffer(cmd, 0), f'{op}: reset')
        check(vk.vkBeginCommandBuffer(cmd, self._x_cbi_ref), f'{op}: begin')
        rg = self._x_region
        rg.srcOffset, rg.dstOffset, rg.size = src_off, dst_off, size
        _vkCmdCopyBuffer(cmd, src, dst, 1, self._x_region_ref)
        if to_host:
            _vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                  self._x_host_barrier_ref, 0, None, 0, None)
        check(vk.vkEndCommandBuffer(cmd), f'{op}: end')
        s = self._submit(cmd, op, wait=False, queue=self._xfer_queue)
        self._xq_sig[i] = s
        self._xq_i = i ^ 1
        self._xfer_pending = s
        return s

    def _xfer_wait(self, s: int, op: str) -> None:
        """Wait (outside ``_lock``, after begin_outside) for a transfer that
        uses staging or a transfer ring; clears the pending mark."""
        self._wait_outside(s, op)
        self._xfer_pending = 0

    def _write(self, tensor: 'Tensor', array) -> None:
        a = array if isinstance(array, np.ndarray) else np.asarray(array, dtype=tensor.dtype)
        if a.ndim == 0:
            a = a.reshape(1)  # np.ascontiguousarray promoted 0-d to (1,); keep that
        if a.shape != tensor.shape:
            raise InvalidError(f'write: array shape {a.shape} != tensor shape {tensor.shape}')
        if (a.dtype == ENCODED) != (tensor.dtype == ENCODED):
            # numpy's unsafe cast would fill both fields from a float
            raise InvalidError(f'write: {a.dtype} array into a {tensor.dtype} tensor '
                               '(gsvk.pack_encoded makes an ENCODED array)')
        op = 'Tensor.write'
        _no_capture(self, op)
        with self._xfer_lock:
            with self._lock:
                _live(tensor, op)
                _writable(tensor, op)
                n = tensor.nbytes
                if n == 0:
                    return
                self._xfer_ready(op)
                if tensor._host is not None:  # UMA: in place, once queued work is done
                    self._flush(op)
                    v = self._last_signal
                    self._begin_outside()
                else:
                    buf, _, cap, view = self._staging_view(n)
                    cap = min(cap, STAGING_CAP)  # chunk size
            if tensor._host is not None:
                self._wait_outside(v, op)
                with self._lock:
                    _live(tensor, op)
                    np.copyto(tensor._host.view(tensor.dtype).reshape(tensor.shape), a,
                              casting='unsafe')
                    tensor._ver[0] += 1
                return
            # Staging is ours (_xfer_lock): fill it without the device lock.
            if a.dtype == tensor.dtype and a.flags.c_contiguous:
                src = a.reshape(-1).view(np.uint8)
            elif n <= cap:  # cast / reorder straight into staging: one pass, no temporary
                np.copyto(view[:n].view(tensor.dtype).reshape(tensor.shape), a, casting='unsafe')
                src = None
            else:
                src = np.ascontiguousarray(a, dtype=tensor.dtype).reshape(-1).view(np.uint8)
            for off in range(0, n, cap):
                k = min(cap, n - off)
                if src is not None:
                    view[:k] = src[off:off + k]
                with self._lock:
                    _live(tensor, op)  # freed by another thread mid-transfer
                    if not off:
                        tensor._ver[0] += 1
                    s = self._copy(buf, tensor.buffer, k, op, dst_off=off, xq=True)
                    self._begin_outside()
                self._xfer_wait(s, op)

    def _read(self, tensor: 'Tensor', _capture_ok: bool = False) -> np.ndarray:
        """``_capture_ok``: gsvk's own read of contents a capture leaves alone
        (a table the diagonal inspects), allowed inside a capture when the
        capture has not written the tensor."""
        op = 'Tensor.numpy'
        cap = getattr(self._tls, 'capture', None)
        if cap is not None and not (_capture_ok and tensor.uid not in cap._written):
            _no_capture(self, op)
        with self._xfer_lock:
            with self._lock:
                _live(tensor, op)
                n = tensor.nbytes
                if n == 0:
                    return np.zeros(tensor.shape, tensor.dtype)
                self._xfer_ready(op)
                if tensor._host is not None:  # UMA: every recording ends with a host barrier
                    self._flush(op)
                    v = self._last_signal
                    self._begin_outside()
                else:
                    buf, mem, cap, view, flags = self._readback_view(n)
                    cap = min(cap, STAGING_CAP)  # chunk size
            if tensor._host is not None:
                self._wait_outside(v, op)
                with self._lock:
                    _live(tensor, op)
                    return tensor._host.view(tensor.dtype).reshape(tensor.shape).copy()
            out = np.empty(n, np.uint8)
            for off in range(0, n, cap):
                k = min(cap, n - off)
                with self._lock:
                    _live(tensor, op)  # freed by another thread mid-transfer
                    s = self._copy(tensor.buffer, buf, k, op, src_off=off, to_host=True, xq=True)
                    self._begin_outside()
                self._xfer_wait(s, op)
                if not flags & _HC:
                    rng = vk.VkMappedMemoryRange(sType=vk.VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                                 memory=mem, offset=0, size=vk.VK_WHOLE_SIZE)
                    check(vk.vkInvalidateMappedMemoryRanges(self.device, 1, rng.ref),
                          f'{op}: invalidate')
                out[off:off + k] = view[:k]
            return out.view(tensor.dtype).reshape(tensor.shape)

    def _fill_zero(self, tensor: 'Tensor') -> None:
        self._fill(tensor, 0, 'Tensor.zero')

    def _fill(self, tensor: 'Tensor', word: int, op: str = 'Tensor.fill') -> None:
        """Every 32-bit word of ``tensor`` set to ``word`` (vkCmdFillBuffer)."""
        cap = getattr(self._tls, 'capture', None)
        if cap is not None:                     # recorded into the capture
            with self._lock:
                _live(tensor, op)
                _writable(tensor, op)
                if tensor.nbytes:
                    cap._fill(tensor, word)
                    _bump(tensor)
            return
        sync = not knobs.async_dispatch()
        with self._xfer_lock:
            with self._lock:
                _live(tensor, op)
                _writable(tensor, op)
                if tensor.nbytes == 0:
                    return
                self._xfer_ready(op)
                tensor._ver[0] += 1
                cmd = self._xfer_begin(op)
                _vkCmdFillBuffer(cmd, tensor.buffer, 0, tensor.nbytes, word)
                # No host-visible result: under async it just queues (the
                # timeline orders it before everything submitted later).
                s = self._xfer_finish(cmd, op, wait=sync)
                if sync:
                    self._begin_outside()
            if sync:
                self._xfer_wait(s, op)

    def _copy_tensor(self, src: 'Tensor', dst: 'Tensor') -> None:
        if src.nbytes != dst.nbytes:
            raise InvalidError(f'copy: {src.nbytes} bytes into {dst.nbytes}')
        op = 'Tensor.copy_from'
        cap = getattr(self._tls, 'capture', None)
        if cap is not None:                     # recorded into the capture
            with self._lock:
                _live(src, f'{op} src')
                _live(dst, f'{op} dst')
                _writable(dst, op)
                if src.nbytes:
                    cap._copy(src, dst)
                    _bump(dst)
            return
        sync = not knobs.async_dispatch()
        with self._xfer_lock:
            with self._lock:
                _live(src, f'{op} src')
                _live(dst, f'{op} dst')
                _writable(dst, op)
                if src.nbytes == 0:
                    return
                self._xfer_ready(op)
                dst._ver[0] += 1
                s = self._copy(src.buffer, dst.buffer, src.nbytes, op, wait=sync)
                if sync:
                    self._begin_outside()
            if sync:
                self._xfer_wait(s, op)

    # ---- tensor constructors ------------------------------------------------

    def empty(self, shape, dtype=np.float32) -> 'Tensor':
        return Tensor(self, shape, dtype)

    def zeros(self, shape, dtype=np.float32) -> 'Tensor':
        t = Tensor(self, shape, dtype)
        t.zero()
        return t

    def tensor(self, array, dtype=None) -> 'Tensor':
        """Upload ``array`` into a new tensor. The dtype defaults to the
        array's: ENCODED stays ENCODED, other integers become int32 and
        everything else float32."""
        a = np.asarray(array)
        if dtype is None:
            if a.dtype == ENCODED:
                dtype = ENCODED
            else:
                dtype = np.int32 if np.issubdtype(a.dtype, np.integer) else np.float32
        t = Tensor(self, a.shape, dtype)
        t.write(a)
        return t

    # ---- teardown -------------------------------------------------------------

    def close(self) -> None:
        """Release the kernel cache, every live tensor, then the device.

        Order matters: kernel objects and buffers must be gone before
        vkDestroyDevice (some drivers crash otherwise).
        """
        with self._xfer_lock, self._lock:
            if self.closed:
                return
            self._flush('Device.close')
            # Threads waiting outside the lock hold no resources but the
            # timeline semaphore: let them finish before it goes.
            with self._outside_cv:
                while self._outside:
                    self._outside_cv.wait()
            vk.vkDeviceWaitIdle(self.device)
            if self._kernel is not None:
                self._kernel.release()
                self._kernel = None
            self._identity_tables.clear()
            for t in list(self._tensors):
                t.free()
            with self._gy_lock:  # including allocations a finalizer is retiring elsewhere
                for buf, mem in self._owned.values():
                    self._release(buf, mem)
                self._owned.clear()
                self._reap(self._last_signal + 1)
                if self._pool is not None:
                    self._pool.destroy()
            for st in (self._staging, self._readback):
                if st is not None:
                    self._destroy_buffer(st[0], st[1])
            self._staging = self._readback = None
            vk.vkDestroyCommandPool(self.device, self._xfer_pool, None)
            if self._xq_pool is not None:
                vk.vkDestroyCommandPool(self.device, self._xq_pool, None)
            vk.vkDestroySemaphore(self.device, self._timeline, None)
            vk.vkDestroyDevice(self.device, None)
            self.closed = True


_uids = itertools.count(1)
_TENSOR_USAGE = (vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                 | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)


class Tensor:
    """A contiguous device-local float32 / int32 / ENCODED buffer with a shape."""

    def __init__(self, device: Device, shape, dtype=np.float32):
        dtype = np.dtype(dtype)
        if dtype not in _DTYPES:
            raise InvalidError(f'unsupported dtype {dtype} (float32, int32 or gsvk.ENCODED)')
        dtype = _DTYPES[_DTYPES.index(dtype)]   # the canonical object: validators test `is`
        shape = tuple(int(s) for s in (shape if np.iterable(shape) else (shape,)))
        if any(s < 0 for s in shape):
            raise InvalidError(f'negative extent in shape {shape}')
        self.device = device
        self.shape = shape
        self.dtype = dtype
        self.nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        # Row-major element strides.
        strides, acc = [], 1
        for s in reversed(shape):
            strides.append(acc)
            acc *= s
        self.strides = tuple(reversed(strides))
        #: Unique per allocation — the kernel's recording cache keys on this
        #: rather than on the VkBuffer handle, which the driver may recycle.
        self.uid = next(_uids)
        #: Bumped by every gsvk operation that writes this tensor; caches of
        #: derived contents (the concat buffers) key on (uid, version). One
        #: cell shared with every view of the allocation (see view).
        self._ver = [0]
        self._base = None   # the tensor this is a view of
        self.read_only = False
        if device.closed:
            raise InvalidError(f'device {device.index} is closed')
        self._host = None   # np.uint8 view of the mapped range (UMA), else None
        if device._pool is not None:
            self.buffer, alloc = device._pool.create(self.nbytes)
            self._memory = alloc.mem
            if alloc.ptr and self.nbytes:
                self._host = np.ctypeslib.as_array(
                    (ctypes.c_uint8 * self.nbytes).from_address(alloc.ptr))
            device._register(self.uid, self.buffer, alloc)
        else:
            self.buffer, self._memory = device._create_device_local(self.nbytes, _TENSOR_USAGE,
                                                                  shared=True)
            device._register(self.uid, self.buffer, self._memory)
        device._tensors.add(self)
        self._finalizer = weakref.finalize(self, device._retire, self.uid)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def alive(self) -> bool:
        """False once the tensor (or the allocation it views) is freed."""
        return self._finalizer.alive

    def aliases(self, other: 'Tensor') -> bool:
        """Whether ``other`` is this allocation: the tensor itself or a view
        of the same memory."""
        return isinstance(other, Tensor) and other._ver is self._ver

    @property
    def version(self) -> int:
        return self._ver[0]

    def view(self, shape) -> 'Tensor':
        """The same allocation with another shape (same element count and
        dtype), row-major as every tensor.

        A view and its tensor are one allocation: a write through either is a
        write to both (they share the version the caches key on), freeing
        either frees it for both, and it lives while either does. A view has
        its own uid; it is read-only if the tensor is."""
        shape = tuple(int(n) for n in (shape if np.iterable(shape) else (shape,)))
        if any(n < 0 for n in shape) or math.prod(shape) != math.prod(self.shape):
            raise ShapeError(f'Tensor.view: {shape} has a different element count from '
                             f'{self.shape}')
        if not self._finalizer.alive:
            raise InvalidError('Tensor.view: tensor has been freed')
        v = Tensor.__new__(Tensor)
        v.device, v.shape, v.dtype, v.nbytes = self.device, shape, self.dtype, self.nbytes
        strides, acc = [], 1
        for n in reversed(shape):
            strides.append(acc)
            acc *= n
        v.strides = tuple(reversed(strides))
        v.uid = next(_uids)
        v._ver = self._ver
        v._base = self._base or self
        v.read_only = self.read_only
        v._host = self._host
        v.buffer, v._memory = self.buffer, self._memory
        v._finalizer = self._finalizer
        return v

    def __repr__(self):
        state = '' if self._finalizer.alive else ', freed'
        view = ', view' if self._base is not None else ''
        return f'<gsvk.Tensor {self.shape} {self.dtype} on device {self.device.index}{view}{state}>'

    def write(self, array) -> 'Tensor':
        self.device._write(self, array)
        return self

    def numpy(self) -> np.ndarray:
        return self.device._read(self)

    def zero(self) -> 'Tensor':
        self.device._fill_zero(self)
        return self

    def fill(self, value) -> 'Tensor':
        """Set every element to ``value`` (a float for a float32 tensor, an
        integer for an int32 one), on the GPU."""
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.int32)):
            raise InvalidError(f'Tensor.fill: a {self.dtype} tensor (float32 or int32 only)')
        word = int(np.asarray(value, self.dtype).reshape(()).view(np.uint32))
        self.device._fill(self, word)
        return self

    def copy_from(self, src: 'Tensor') -> 'Tensor':
        self.device._copy_tensor(src, self)
        return self

    def free(self) -> None:
        """Release the buffer now (deferred until the GPU drains if busy).

        Drops the handle attributes too: the driver recycles VkBuffer
        handles, so a stale handle would address the next tensor allocated.
        """
        self._finalizer()
        self.__dict__.pop('buffer', None)
        self.__dict__.pop('memory', None)

    def __getattr__(self, name):
        # Reached only for attributes missing from __dict__: after free().
        if name in ('buffer', 'memory'):
            raise InvalidError('tensor has been freed')
        raise AttributeError(name)


@atexit.register
def shutdown() -> None:
    """Close every device, then the instance. Registered with atexit."""
    global _instance
    with _instance_lock:
        for dev in list(_devices.values()):
            dev.close()
        _devices.clear()
        if _instance is not None:
            vk.vkDestroyInstance(_instance, None)
            _instance = None
            _physical.clear()
