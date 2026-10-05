"""VK_KHR_performance_query profiling of one apply per (ndim, direction)
(GS_VK_TUNED_PERF). §3.3, §4."""

from __future__ import annotations

import ctypes
import sys
from typing import TYPE_CHECKING

import volkano as vk
from volkano.cbase import Pointer

from ._ring import (
    _ONE_TIME,
    RingSlot,
    _begin,
    _end,
    _vkCmdResetQueryPool,
    _vkUpdateDescriptorSets,
)
from ._vk import UINT64_MAX, cstr, device_command, instance_command, void_ptr

if TYPE_CHECKING:
    from ._kernel import Kernel

# ---------------------------------------------------------------------------
# VK_KHR_performance_query (GS_VK_TUNED_PERF). §3.3, §4.
# ---------------------------------------------------------------------------

_PERF_UNITS = {
    'VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR': 'generic',
    'VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR': '%',
    'VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR': 'ns',
    'VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR': 'B',
    'VK_PERFORMANCE_COUNTER_UNIT_BYTES_PER_SECOND_KHR': 'B/s',
    'VK_PERFORMANCE_COUNTER_UNIT_KELVIN_KHR': 'K',
    'VK_PERFORMANCE_COUNTER_UNIT_WATTS_KHR': 'W',
    'VK_PERFORMANCE_COUNTER_UNIT_VOLTS_KHR': 'V',
    'VK_PERFORMANCE_COUNTER_UNIT_AMPS_KHR': 'A',
    'VK_PERFORMANCE_COUNTER_UNIT_HERTZ_KHR': 'Hz',
    'VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR': 'cycles',
}
_PERF_STORAGE = {
    'VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR': ('int32', '{:11d}'),
    'VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR': ('int64', '{:11d}'),
    'VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR': ('uint32', '{:11d}'),
    'VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR': ('uint64', '{:11d}'),
    'VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR': ('float32', '{:11.4f}'),
    'VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR': ('float64', '{:11.4f}'),
}


def _enum_name(enum_cls, value) -> str:
    try:
        return enum_cls(int(value)).name
    except ValueError:
        return str(int(value))


class _PerfQuery:
    """Vendor-agnostic HW counters around the first apply per (ndim, direction).

    Single pass only: the counter subset is the maximal one with
    ``passes == 1``, so the profiled dispatch runs exactly once. It stands
    in for the call's normal dispatch (see Kernel.apply), so primal/dual
    receive exactly one contribution.
    """

    @classmethod
    def create(cls, kernel: 'Kernel'):
        dev = kernel.dev
        if not dev.has_performance_query:
            print('[vk_perf] probe: VK_KHR_performance_query not available on this device/driver '
                  '(see TUNING.md §3.3 for driver-version requirements)', file=sys.stderr)
            return None
        fns = dict(
            enumerate=instance_command(
                dev.instance, 'vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR'),
            passes=instance_command(
                dev.instance, 'vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR'),
            acquire=device_command(dev.device, 'vkAcquireProfilingLockKHR'),
            release=device_command(dev.device, 'vkReleaseProfilingLockKHR'))
        if not all(fns.values()):
            return None
        return cls(kernel, **fns)

    def __init__(self, kernel, enumerate, passes, acquire, release):
        dev = kernel.dev
        self.acquire, self.release = acquire, release
        self.profiled: set[tuple[int, bool]] = set()
        n = vk.uint32()
        enumerate(dev.phys, dev.queue_family, n.ref, None, None)
        self.counters = (vk.VkPerformanceCounterKHR * n.value)()
        self.descs = (vk.VkPerformanceCounterDescriptionKHR * n.value)()
        for i in range(n.value):
            self.counters[i].sType = vk.VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR
            self.descs[i].sType = vk.VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR
        enumerate(dev.phys, dev.queue_family, n.ref, self.counters, self.descs)

        # Greedy single-pass subset: keep a counter iff the set still fits
        # in one pass.
        subset = (ctypes.c_uint32 * max(n.value, 1))()
        k = 0
        passes_out = vk.uint32()
        for i in range(n.value):
            subset[k] = i
            qpci = vk.VkQueryPoolPerformanceCreateInfoKHR(
                sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR,
                queueFamilyIndex=dev.queue_family, counterIndexCount=k + 1,
                pCounterIndices=ctypes.cast(subset, Pointer[vk.uint32]))
            passes(dev.phys, qpci.ref, passes_out.ref)
            if passes_out.value <= 1:
                k += 1
        self.subset = subset
        self.n_subset = k
        print(f'[vk_perf] device {dev.index}: {n.value} counters available, '
              f'{k} in maximal single-pass subset', file=sys.stderr)

    def maybe_profile(self, kernel: 'Kernel', slot: RingSlot, tpb, x_encoded, primal, dual,
                      adjoint: bool, meta, pipe, groups, lay, fill=None) -> bool:
        """Profile this apply on first use per (ndim, direction). Returns True
        once the profiled dispatch was submitted: it performed the call's
        accumulation, so the caller must not dispatch again."""
        key = (len(tpb), bool(adjoint))
        if key in self.profiled or self.n_subset == 0:
            return False
        self.profiled.add(key)
        dev = kernel.dev
        d = dev.device
        qppci = vk.VkQueryPoolPerformanceCreateInfoKHR(
            sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR,
            queueFamilyIndex=dev.queue_family, counterIndexCount=self.n_subset,
            pCounterIndices=ctypes.cast(self.subset, Pointer[vk.uint32]))
        qpci = vk.VkQueryPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, pNext=void_ptr(qppci),
            queryType=vk.VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR, queryCount=1)
        pool = vk.VkQueryPool()
        if vk.vkCreateQueryPool(d, qpci.ref, None, pool.ref) is not vk.VK_SUCCESS:
            print('[vk_perf] vkCreateQueryPool(PERFORMANCE_QUERY) failed; skipping',
                  file=sys.stderr)
            return False
        cmd = dev.allocate_command_buffer(kernel.cmd_pool)
        submitted = False
        try:
            ali = vk.VkAcquireProfilingLockInfoKHR(
                sType=vk.VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR, timeout=UINT64_MAX)
            if self.acquire(d, ali.ref) is not vk.VK_SUCCESS:
                print('[vk_perf] vkAcquireProfilingLockKHR failed; skipping', file=sys.stderr)
                return False
            try:
                # The profile writes this slot's meta and descriptors, so the
                # slot's recording (if any) no longer matches them.
                kernel._forget(slot, kernel._apply_index)
                slot.write_meta(meta)
                kernel._fill_apply_writes(slot, tpb, x_encoded, primal, dual, lay)
                if kernel.push_descriptor is None:
                    _vkUpdateDescriptorSets(d, 7, slot.writes, 0, None)
                # A performance query must not be reset in the command buffer
                # that begins it (VUID-vkCmdBeginQuery-None-02863).
                _begin(cmd, 'perf: reset', _ONE_TIME)
                _vkCmdResetQueryPool(cmd, pool, 0, 1)
                _end(cmd, 'perf: reset')
                dev.submit(cmd, 'perf: reset', wait=True)
                _begin(cmd, 'perf', _ONE_TIME)
                vk.vkCmdBeginQuery(cmd, pool, 0, 0)
                kernel._record_apply_body(cmd, slot, tpb, pipe, groups, lay, fill,
                                          bool(kernel.last_apply_variant.get('queue')))
                vk.vkCmdEndQuery(cmd, pool, 0)
                _end(cmd, 'perf', dev.uma)
                dev.submit(cmd, 'perf: submit/wait', wait=True)
                submitted = True
                results = (vk.VkPerformanceCounterResultKHR * self.n_subset)()
                size = ctypes.sizeof(results)
                vk.vkGetQueryPoolResults(d, pool, 0, 1, size, results, size,
                                         vk.VK_QUERY_RESULT_WAIT_BIT)
                print(f'[vk_perf] apply  ndim={len(tpb)}  n_channels={int(meta[1])}  '
                      f'adjoint={int(adjoint)}  ({self.n_subset}/{len(self.counters)} '
                      f'counters in pass)', file=sys.stderr)
                for i in range(self.n_subset):
                    c = self.counters[self.subset[i]]
                    desc = self.descs[self.subset[i]]
                    storage = _enum_name(vk.VkPerformanceCounterStorageKHR, c.storage)
                    field, fmt = _PERF_STORAGE.get(storage, (None, None))
                    if field:
                        raw = getattr(results[i], field)
                        val = fmt.format(getattr(raw, 'value', raw))
                    else:
                        val = f'(unknown storage {storage})'
                    unit = _PERF_UNITS.get(_enum_name(vk.VkPerformanceCounterUnitKHR, c.unit), '?')
                    print(f'[vk_perf]   {cstr(desc.name):60s} = {val} {unit}', file=sys.stderr)
            finally:
                self.release(d)
        finally:
            vk.vkFreeCommandBuffers(d, kernel.cmd_pool, 1, cmd.ptr)
            vk.vkDestroyQueryPool(d, pool, None)
        return submitted
