"""The per-device kernel state every gsvk kernel shares: the command pool,
the pipeline cache, the recording rings' claim and commit (``Kernel.run``
queues a recorded call), the concat cache of per-dim source tensors, and
the captures. The kernel families hang off it, each made on first use:
the encode family (gsvk/_encode.py), order statistics
(gsvk/_orderkernel.py), the gather and scatter (gsvk/_progkernel.py) and
Map (gsvk/_mapkernel.py). Public entry points are in gsvk.kernel,
gsvk.gather, gsvk.map and gsvk.order."""

from __future__ import annotations

import collections
import itertools
import logging
import weakref

import volkano as vk

from . import knobs
from ._pipeline import _load_pipeline_cache, _save_pipeline_cache, pipeline_stats_fns
from ._ring import (
    _SIMULTANEOUS,
    RingSlot,
    _begin,
    _end,
    _last_use,
    _record_flags,
    _vkCmdCopyBuffer,
)
from ._vk import check, device_command
from .device import Device, _bump
from .errors import InvalidError

log = logging.getLogger('gsvk')

CONCAT_ENTRIES = 8   # concatenated source sets kept (LRU)


class _Concat:
    """Per-dim source tensors concatenated into one device buffer (the
    shaders take one coefficient, one table and one knot binding).

    Keyed by the sources' uids, so the fill copies never change: they are
    recorded once and resubmitted, ahead of the consumer, only when a
    source's version differs from what the buffer holds. The timeline
    orders the refill after every earlier reader.
    """
    __slots__ = ('id', 'buf', 'mem', 'cmd', 'cmd_handle', 'versions', 'signal',
                 'simultaneous', 'pins')


# ---------------------------------------------------------------------------
# Kernel (device cache)
# ---------------------------------------------------------------------------


class Kernel:
    """Per-device kernel state (module docstring)."""

    def __init__(self, dev: Device):
        self.dev = dev
        d = dev.device
        limits = dev.props.limits
        self.max_group_x = int(limits.maxComputeWorkGroupCount[0])
        self.max_smem_floats_per_wg = int(limits.maxComputeSharedMemorySize) // 4
        self.ssbo_align = max(4, int(limits.minStorageBufferOffsetAlignment))
        log.info('[gsvk] device %d: %s (%s, vendor=0x%04x, max_smem=%d bytes / %d floats per WG)',
                 dev.index, dev.name, dev.type, int(dev.props.vendorID),
                 int(limits.maxComputeSharedMemorySize), self.max_smem_floats_per_wg)
        # Every pipeline uses push descriptors; without the extension the
        # kernel families refuse to be made (UnsupportedError at the call;
        # the host oracles are in gsvk.reference). TUNING §4.
        self.push_descriptor = None
        if dev.has_push_descriptor and not knobs.force_no_push_descriptor():
            self.push_descriptor = device_command(d, 'vkCmdPushDescriptorSetKHR')

        cpci = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex=dev.queue_family)
        self.cmd_pool = vk.VkCommandPool()
        check(vk.vkCreateCommandPool(d, cpci.ref, None, self.cmd_pool.ref), 'vkCreateCommandPool')
        self.pipeline_cache = _load_pipeline_cache(dev)
        self.stats_fns = pipeline_stats_fns(dev) if knobs.debug_enabled() else None
        self._tick = 0

        self._concat: collections.OrderedDict = collections.OrderedDict()
        self._concat_cmds = [dev._allocate_command_buffer(self.cmd_pool)
                             for _ in range(CONCAT_ENTRIES)]
        self._concat_ids = itertools.count(1)
        self._region = vk.VkBufferCopy()

        #: The kernel families, made on first use: the encode family
        #: (_encode.encode_kernel_for), order statistics
        #: (_orderkernel.order_kernel_for), gsvk.Gather / Scatter
        #: (_progkernel.prog_kernel_for), gsvk.Map (_mapkernel.map_kernel_for).
        self.enc = None
        self.order = None
        self.prog = None
        self.map = None
        #: Live captures (gsvk/capture.py), told when the kernel goes, and the
        #: command buffers of dropped ones with their last signal, for reuse.
        self._captures = weakref.WeakSet()
        self._capture_spares: list = []
        self.released = False

    def _check_groups(self, groups: int, op: str) -> int:
        if groups > self.max_group_x:
            raise InvalidError(f'{op}: {groups} workgroups exceeds device '
                               f'maxComputeWorkGroupCount[0]={self.max_group_x}')
        return groups

    def _claim(self, ring, index: dict, key, op: str, uses=()):
        """The recording for ``key`` in ``ring`` (a key-indexed LRU); returns
        ``(slot, hit)``. Inside a capture (gsvk/capture.py): a stand-in slot
        with ring's layout that records into the capture (never a hit), and
        ``uses``, the tensors the commands bind, join the capture's.

        Hit: the slot already holds key's recording and is resubmitted as-is.
        A hit writes no meta or descriptors, so a recording made with
        SIMULTANEOUS_USE may be resubmitted while its previous run is still
        pending; the timeline orders the GPU side. Otherwise (sync
        recordings, or timestamps still to be read) it waits first.
        Miss: the least-recently-used slot that has retired is cleared for
        re-recording (known completed value first, then one counter read;
        only if every slot is in flight does it wait for the LRU one).
        """
        dev = self.dev
        cap = getattr(dev._tls, 'capture', None)
        if cap is not None:
            cap._uses(*uses)
            return cap._slot_like(ring[0]), False
        self._tick += 1
        slot = index.get(key)
        if slot is not None:
            if slot.signal_value > dev._completed and (
                    not slot.simultaneous or slot.ts_pending is not None):
                slot.wait(f'{op}: slot reuse')
            if slot.ts_pending is not None and slot.signal_value <= dev._completed:
                self.prog._read_ts(slot)
            slot.last_use = self._tick
            return slot, True
        victim = None
        for done in (dev._completed, None):
            if done is None:
                done = dev._completed_value()
            for s in ring:
                if s.signal_value <= done and (victim is None or s.last_use < victim.last_use):
                    victim = s
            if victim is not None:
                break
        if victim is None:
            victim = min(ring, key=_last_use)
            victim.wait(f'{op}: slot reuse')
        if victim.ts_pending is not None:
            self.prog._read_ts(victim)
        self._forget(victim, index)
        victim.last_use = self._tick
        return victim, False

    def _capture_cmd(self):
        """A command buffer for a new capture: a dropped capture's, once the
        GPU is past its last run, or a new one."""
        done = self.dev._completed
        for i, (cmd, signal) in enumerate(self._capture_spares):
            if signal <= done:
                del self._capture_spares[i]
                return cmd
        return self.dev._allocate_command_buffer(self.cmd_pool)

    @staticmethod
    def _forget(slot: RingSlot, index: dict) -> None:
        """Drop ``slot``'s recording from the cache (before any slot mutation)."""
        if slot.key is not None and index.get(slot.key) is slot:
            del index[slot.key]
        slot.key = None

    @staticmethod
    def _commit(slot: RingSlot, index: dict, key, flags: int) -> None:
        """``slot`` now holds a complete recording for ``key`` (a capture's
        stand-in is not cached)."""
        if slot.captured:
            return
        slot.key = key
        slot.simultaneous = flags == _SIMULTANEOUS
        index[key] = slot

    def run(self, ring, index: dict, key, op: str, uses, writes, record) -> RingSlot:
        """Queue one call through its recording: the recording for ``key`` in
        ``ring`` (made on a miss by ``record(slot)`` between the slot's begin
        and end), the writes of ``writes`` counted, the submission. Returns
        the slot. ``uses``: the tensors the commands bind (a capture keeps
        them)."""
        slot, hit = self._claim(ring, index, key, op, uses)
        if not hit:
            flags = slot.begin(op)
            record(slot)
            slot.end(op, self.dev._uma)
            self._commit(slot, index, key, flags)
        for t in writes:
            _bump(t)
        slot.submit(op, wait=not knobs.async_dispatch())
        return slot

    def _concat_for(self, key, parts, nbytes: int, op: str) -> _Concat:
        """The concat buffer holding ``parts`` ([(tensor, byte offset)]) at
        their current versions: a cached entry, refilled if a source changed,
        or a new one. A (re)fill is queued before the caller's submission."""
        c = self._concat.get(key)
        if c is None:
            c = self._new_concat(key, parts, nbytes, op)
        else:
            self._concat.move_to_end(key)
        versions = tuple([t.version for t, _ in parts])
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:
            cap._use_concat(c, self, key, parts, nbytes)
            if c.versions != versions and any(t.uid in cap._written for t, _ in parts):
                # The block wrote a source: the refill must follow that write.
                cap._concat_fill(c, parts)
                c.versions = versions
                return c
        if c.versions != versions:
            dev = self.dev
            if c.signal > dev._completed and not c.simultaneous:
                dev._wait_value(c.signal, f'{op}: concat refill')
            c.signal = dev._enqueue(c.cmd_handle, f'{op}: concat fill', check_idle=False)
            c.versions = versions
        return c

    def _new_concat(self, key, parts, nbytes: int, op: str) -> _Concat:
        dev = self.dev
        # Evict the least recently used entry no capture binds (pinned ones
        # stay, past the cap if need be).
        victim = next((k_ for k_, e in self._concat.items() if not e.pins), None) \
            if len(self._concat) >= CONCAT_ENTRIES else None
        if victim is not None:
            old = self._concat.pop(victim)
            if old.signal > dev._completed:  # its fill cmd buffer is reused below
                dev._wait_value(old.signal, f'{op}: concat evict')
            dev._retire_buffer(old.buf, old.mem)
            cmd = old.cmd
        elif self._concat_cmds:
            cmd = self._concat_cmds.pop()
        else:
            cmd = dev._allocate_command_buffer(self.cmd_pool)
        c = _Concat()
        c.id = next(self._concat_ids)
        c.buf, c.mem = dev._create_device_local(
            nbytes, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        c.cmd, c.cmd_handle = cmd, cmd.value
        flags = _record_flags()
        _begin(cmd, f'{op}: concat', flags)
        region = self._region
        rref = region.ref
        region.srcOffset = 0
        for t, off in parts:
            region.dstOffset, region.size = off, t.nbytes
            _vkCmdCopyBuffer(cmd, t.buffer, c.buf, 1, rref)
        _end(cmd, f'{op}: concat', self.dev._uma)
        c.versions, c.signal, c.simultaneous, c.pins = None, 0, flags == _SIMULTANEOUS, 0
        self._concat[key] = c
        return c

    # ---- lifecycle -------------------------------------------------------------

    def release(self) -> None:
        d = self.dev.device
        self.dev._flush('release')
        vk.vkDeviceWaitIdle(d)
        self.released = True
        for cap in list(self._captures):    # their command buffers go with the pool
            cap._kernel_released()
        self._capture_spares.clear()
        for c in self._concat.values():
            self.dev._destroy_buffer(c.buf, c.mem)
        self._concat.clear()
        for family in (self.prog, self.map, self.order, self.enc):
            if family is not None:
                family.release()
        _save_pipeline_cache(self.dev, self.pipeline_cache)
        if self.pipeline_cache:
            vk.vkDestroyPipelineCache(d, self.pipeline_cache, None)
        vk.vkDestroyCommandPool(d, self.cmd_pool, None)


# ---------------------------------------------------------------------------
# Kernel access
# ---------------------------------------------------------------------------

def kernel_for(dev: Device) -> Kernel:
    """The device's kernel cache, built on first use."""
    k = dev._kernel
    if k is None:
        with dev._lock:
            if dev._kernel is None:
                dev._kernel = Kernel(dev)
            k = dev._kernel
    return k
