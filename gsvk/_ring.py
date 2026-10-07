"""Command recording plumbing shared by the kernel: prebound vkCmd* entry
points, prebuilt barriers and begin infos, kernel-wide scratch buffers,
and RingSlot (one cached recording with its meta UBO and descriptors)."""

from __future__ import annotations

import ctypes

import numpy as np
import volkano as vk
from volkano.cbase import Pointer

from . import knobs
from ._vk import UINT64_MAX, check
from .device import Device

_COMPUTE = vk.VK_PIPELINE_BIND_POINT_COMPUTE
_WHOLE = vk.VK_WHOLE_SIZE & UINT64_MAX

# Record-path bindings. Each `vk.<name>` resolves through volkano's module
# facade (~0.65 µs), and a recording makes 7-25 such calls, so everything
# used per recording is bound once and the structs that never change are
# built once.
_vkResetCommandBuffer = vk.vkResetCommandBuffer
_vkBeginCommandBuffer = vk.vkBeginCommandBuffer
_vkEndCommandBuffer = vk.vkEndCommandBuffer
_vkCmdPipelineBarrier = vk.vkCmdPipelineBarrier
_vkCmdBindPipeline = vk.vkCmdBindPipeline
_vkCmdBindDescriptorSets = vk.vkCmdBindDescriptorSets
_vkCmdDispatch = vk.vkCmdDispatch
_vkCmdCopyBuffer = vk.vkCmdCopyBuffer
_vkCmdFillBuffer = vk.vkCmdFillBuffer
_vkCmdResetQueryPool = vk.vkCmdResetQueryPool
_vkCmdWriteTimestamp = vk.vkCmdWriteTimestamp
_vkUpdateDescriptorSets = vk.vkUpdateDescriptorSets

_ST_TRANSFER = vk.VK_PIPELINE_STAGE_TRANSFER_BIT
_ST_COMPUTE = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
_ST_HOST = vk.VK_PIPELINE_STAGE_HOST_BIT
_ST_TOP = vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
_ST_BOTTOM = vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
_AC_TW = vk.VK_ACCESS_TRANSFER_WRITE_BIT
_AC_SR = vk.VK_ACCESS_SHADER_READ_BIT
_AC_SW = vk.VK_ACCESS_SHADER_WRITE_BIT


class _Static:
    """A struct built once, plus its byref (``.ref`` makes a new one per access)."""
    __slots__ = ('struct', 'ref')

    def __init__(self, struct):
        self.struct, self.ref = struct, struct.ref


def _memory_barrier(src_access, dst_access) -> _Static:
    return _Static(vk.VkMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                      srcAccessMask=src_access, dstAccessMask=dst_access))


def _begin_info(flags: int) -> _Static:
    return _Static(vk.VkCommandBufferBeginInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, flags=flags))


_MB_T2C_R = _memory_barrier(_AC_TW, _AC_SR)            # copy -> shader read
_MB_T2C_RW = _memory_barrier(_AC_TW, _AC_SR | _AC_SW)  # fill -> shader read/write
_MB_C2C = _memory_barrier(_AC_SW, _AC_SR)              # dispatch -> dispatch
_MB_C2TC = _memory_barrier(_AC_SW, _AC_TW | _AC_SR)    # dispatch -> fill / dispatch
_MB_TC2T = _memory_barrier(_AC_SW | _AC_TW, int(vk.VK_ACCESS_TRANSFER_READ_BIT))  # -> copy
_MB_TC2H = _memory_barrier(_AC_SW | _AC_TW, int(vk.VK_ACCESS_HOST_READ_BIT))  # -> host read (UMA)
_AC_TR = int(vk.VK_ACCESS_TRANSFER_READ_BIT)
_MB_FULL = _memory_barrier(_AC_SW | _AC_TW, _AC_SR | _AC_SW | _AC_TR | _AC_TW)  # op -> op (capture)
_ONE_TIME = int(vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
_SIMULTANEOUS = int(vk.VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
_BEGIN = {f: _begin_info(f) for f in (0, _ONE_TIME, _SIMULTANEOUS)}


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _grow_capacity(need: int) -> int:
    return 1 << max(0, (need - 1).bit_length())


# ---------------------------------------------------------------------------
# Ring slots
# ---------------------------------------------------------------------------

class _Scratch:
    """A kernel-wide device-local scratch buffer (histogram cursors, ranks,
    scan partials). Submissions run in timeline order, so one buffer serves
    every recording. A regrow retires the old buffer through the graveyard
    (queued work may still use it) and bumps ``generation``, which the
    recording keys include, so no recording of the old buffer hits again."""

    GRANULE = 64 * 1024

    def __init__(self, dev: Device):
        self.dev = dev
        self.buf = vk.VkBuffer()
        self.mem = vk.VkDeviceMemory()
        self.capacity = 0
        self.generation = 0
        self.pins = 0           # live captures that recorded this scratch (gsvk/capture.py)
        self.parked: list = []  # buffers outgrown while pinned: kept until unpinned

    def pin(self) -> None:
        self.pins += 1

    def unpin(self) -> None:
        """A capture that recorded this scratch is gone. Called from
        finalizers: no waiting (retire_buffer queues behind every submission)."""
        self.pins -= 1
        if not self.pins and self.parked and not self.dev.closed:
            for buf, mem in self.parked:
                self.dev.retire_buffer(buf, mem)
            self.parked.clear()

    def ensure(self, need: int) -> None:
        if need == 0 or need <= self.capacity:
            return
        if self.capacity:
            if self.pins:   # a capture replays commands that bind it
                self.parked.append((self.buf, self.mem))
            else:
                self.dev.retire_buffer(self.buf, self.mem)
        cap = _align_up(need, self.GRANULE)
        self.buf, self.mem = self.dev.create_device_local(
            cap, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        self.capacity = cap
        self.generation += 1

    def destroy(self) -> None:
        if self.capacity:
            self.dev.destroy_buffer(self.buf, self.mem)
        for buf, mem in self.parked:
            self.dev.destroy_buffer(buf, mem)
        self.parked.clear()
        self.buf, self.mem, self.capacity = vk.VkBuffer(), vk.VkDeviceMemory(), 0


class _Writes:
    """A recording's descriptor writes (push descriptors, or the
    non-push-descriptor apply path's set) and its meta UBO binding."""
    captured = False                            # a capture slot (gsvk/capture.py)

    def _init_writes(self, n_writes: int) -> None:
        self.ds = vk.VkDescriptorSet()          # non-push-descriptor apply path only
        self.meta_binding = None
        # Descriptor arrays reused across recordings.
        self.dbi = (vk.VkDescriptorBufferInfo * n_writes)()
        self.writes = (vk.VkWriteDescriptorSet * n_writes)()
        base = ctypes.addressof(self.dbi)
        for i in range(n_writes):
            w = self.writes[i]
            w.sType = vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
            w.dstBinding = i
            w.descriptorCount = 1
            w.pBufferInfo = ctypes.cast(base + i * ctypes.sizeof(vk.VkDescriptorBufferInfo),
                                        Pointer[vk.VkDescriptorBufferInfo])
        # Element views of self.dbi (sharing its memory): a recording only
        # rewrites buffer / offset / range through these; types, dstSet and
        # the meta binding are fixed by preset().
        self.dbi_items = [self.dbi[i] for i in range(n_writes)]

    def preset(self, types, meta_binding: int) -> None:
        """Fix each binding's descriptor type and dstSet, and point the meta
        binding at this slot's UBO (call after the descriptor set exists)."""
        for i, t in enumerate(types[:len(self.dbi_items)]):
            self.writes[i].descriptorType = t
            self.writes[i].dstSet = self.ds
            self.dbi_items[i].offset = 0
            self.dbi_items[i].range = _WHOLE
        m = self.dbi_items[meta_binding]
        m.buffer, m.offset, m.range = self.meta_ubo, self.meta_offset, self.meta_bytes
        self.meta_binding = meta_binding

    def write_meta(self, meta: np.ndarray) -> None:
        # HOST_COHERENT: the submission is the host-write → device-read sync point.
        self.meta_view[:len(meta)] = meta


class RingSlot(_Writes):
    """One cached recording and everything it owns. §1.6."""

    def __init__(self, dev: Device, pool, meta_ints: int, n_writes: int, index: int = 0):
        self.dev = dev
        self.index = index                      # timestamp queries 2*index, 2*index+1
        self.key = None                         # identity of the recording; None = empty
        self.last_use = 0                       # LRU tick
        self.simultaneous = False               # recorded with SIMULTANEOUS_USE
        self.cmd = dev.allocate_command_buffer(pool)
        self.cmd_handle = self.cmd.value   # raw handle for Device.enqueue
        self.signal_value = 0                   # 0 = never submitted
        self.ts_pending = None                  # (adjoint, ndim, n_samples, idx) awaiting readback
        self.meta_ubo, self.meta_mem, raw, _ = dev.create_host_visible(
            4 * meta_ints, vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
        self.meta_view = raw[:4 * meta_ints].view(np.int32)
        self.meta_bytes = 4 * meta_ints
        self.meta_offset = 0
        self._init_writes(n_writes)

    def begin(self, op: str) -> int:
        """Start (re)recording this slot's command buffer; returns its flags."""
        flags = _record_flags()
        _begin(self.cmd, op, flags)
        return flags

    def end(self, op: str, host: bool = False) -> None:
        _end(self.cmd, op, host)

    def submit(self, op: str, wait: bool) -> int:
        """Queue this slot's cmd buffer on the device (Device.enqueue) and
        return its timeline value; with ``wait`` (sync mode), block until it
        completes. The wait stays under the device lock: with two threads
        in sync mode, waiting outside it measured -0..-26% for 30-40 us calls
        and a bimodal -30..+20% for 95-420 us calls (RTX 3090). If the batch
        it joins is refused, the device restores this slot's previous
        signal value."""
        dev = self.dev
        s = dev.enqueue(self.cmd_handle, op, undo=(self, self.signal_value), check_idle=not wait)
        self.signal_value = s
        if wait:
            dev.wait_value(s, op)
        return s

    def wait(self, op: str) -> None:
        self.dev.wait_value(self.signal_value, op)

    def destroy(self) -> None:
        self.dev.destroy_buffer(self.meta_ubo, self.meta_mem)


def _last_use(s) -> int:
    return s.last_use


def _record_flags() -> int:
    """Recordings made under async may be resubmitted while still pending."""
    return _SIMULTANEOUS if knobs.async_dispatch() else 0


def _begin(cmd, op: str, flags: int = 0) -> None:
    """Reset and begin ``cmd`` (flags: 0 = re-submittable, _ONE_TIME,
    _SIMULTANEOUS = re-submittable while pending)."""
    r = _vkResetCommandBuffer(cmd, 0)
    if r:
        check(r, f'{op}: reset cmd buffer')
    r = _vkBeginCommandBuffer(cmd, _BEGIN[flags].ref)
    if r:
        check(r, f'{op}: begin')


def _end(cmd, op: str, host: bool = False) -> None:
    """End a recording; ``host``: first make its writes visible to host
    reads (UMA tensors are read in place)."""
    if host:
        _vkCmdPipelineBarrier(cmd, _ST_COMPUTE | _ST_TRANSFER, _ST_HOST, 0, 1,
                              _MB_TC2H.ref, 0, None, 0, None)
    r = _vkEndCommandBuffer(cmd)
    if r:
        check(r, f'{op}: end')


def _barrier(cmd, src_stage, dst_stage, mb: _Static) -> None:
    """One global memory barrier; ``mb`` is a prebuilt ``_MB_*``."""
    _vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, mb.ref, 0, None, 0, None)


def _transfer_to_compute(cmd) -> None:
    _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_R)


def _compute_to_compute(cmd) -> None:
    _barrier(cmd, _ST_COMPUTE, _ST_COMPUTE, _MB_C2C)
