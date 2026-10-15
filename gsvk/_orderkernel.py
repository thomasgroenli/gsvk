"""Device side of gsvk.order_stats (docs/ORDER.md §5): the order
statistics' pipelines, maps and readback, one OrderKernel per device
(``Kernel.order``). The scatter's launch rules read them through
ProgKernel (gsvk/_progkernel.py); the public call is gsvk.order_stats."""

from __future__ import annotations

import math

import numpy as np
import volkano as vk

from ._abi import (
    _ENCODE_BINDINGS,
    _OM,
    _OM_BOUNDS,
    LOCAL_SIZE_X,
    ORDER_MAX_KEYS,
    ORDER_MAX_LEVELS,
    ORDER_META_INTS,
    ORDER_RESULT_INTS,
)
from ._encode import push5, require_push_descriptor
from ._pipeline import PipelineSlot
from ._ring import (
    _COMPUTE,
    _MB_T2C_RW,
    _MB_TC2T,
    _ST_COMPUTE,
    _ST_TRANSFER,
    RingSlot,
    _barrier,
    _begin,
    _compute_to_compute,
    _end,
    _Scratch,
    _vkCmdBindPipeline,
    _vkCmdCopyBuffer,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
)
from ._vk import check
from .basis import table_of
from .device import _READBACK_FLAGS, Tensor
from .errors import InvalidError


class OrderKernel:
    """Order statistics' pipelines and scratch (module docstring)."""

    def __init__(self, k):
        require_push_descriptor(k, 'order_stats')
        self.k, self.dev = k, k.dev
        first = None
        self.slots = {}
        for name in ('changes', 'mark', 'dilate', 'hist'):
            self.slots[name] = first = PipelineSlot(
                k.dev, f'order_{name}', _ENCODE_BINDINGS, True, k.pipeline_cache, k.stats_fns,
                layout_of=first)
        # The marked key map and the stencil image's ping-pong pair, the
        # packed tables, the counts and their host-mapped copy and the
        # recording slot; made on first use.
        self.order_maps = [_Scratch(k.dev) for _ in range(3)]
        self.order_tables = _Scratch(k.dev)
        self._order_slot = None
        self._order_result = None
        self._order_readback = None

    def order_stats(self, tpb, x_encoded: Tensor, primal_shape, windows, starts):
        """Device side of gsvk.order_stats (validated inputs): ``(pairs,
        changes, distinct, working_set)``, the last two ``(len(starts),
        len(windows))`` arrays of counts. docs/ORDER.md §5.

        No Device transfer: prepare runs this under the device lock, and a
        transfer takes ``_xfer_lock``, which comes first. The tables are
        copied and the counts read back by the recordings themselves."""
        op = 'order_stats'
        p_changes, p_mark, p_dilate, p_hist = (self.slots[n]
                                               for n in ('changes', 'mark', 'dilate', 'hist'))
        k = self.k
        dev = self.dev
        ndim, n = len(tpb), x_encoded.shape[0]
        pext = [int(e) for e in primal_shape[:ndim]]
        tables = [table_of(b, dev) for b in tpb]
        tper = [t.shape[0] for t in tables]
        keys = math.prod(tp * pe for tp, pe in zip(tper, pext))
        cells = math.prod(pext)
        if windows and keys > ORDER_MAX_KEYS:
            raise InvalidError(f'{op}: {keys} cell keys (Π table_period × primal_extent) '
                               f'> {ORDER_MAX_KEYS}')
        levels = len(windows)
        toff = np.cumsum([0] + [t.nbytes // 4 for t in tables])[:-1]
        starts = starts if levels else ()
        meta = np.zeros(ORDER_META_INTS, np.int32)
        # Without windows the key map is unused, and Π table_period × extent
        # can pass int32 (full-period tables).
        meta[0:6] = [n, ndim, 0, levels, keys if levels else 0, cells]
        meta[_OM_BOUNDS][:levels] = windows
        for name, vals in (('pext', pext), ('tper', tper), ('order', [t.shape[1] for t in tables]),
                           ('stride', [b.stride for b in tpb]), ('toff', toff)):
            meta[_OM[name]][:ndim] = vals
        slot, view = self._order_state()
        for m in self.order_maps:
            m.ensure(4 * keys if levels else 4)
        self.order_tables.ensure(4 * int(toff[-1]) + tables[-1].nbytes)
        key_map = self.order_maps[0].buf
        image = [self.order_maps[1].buf, self.order_maps[2].buf]
        xe, tb, rb = x_encoded.buffer, self.order_tables.buf, self._order_result[0]
        region = vk.VkBufferCopy()

        def bind(cmd, pll, b0, b2):
            push5(k, cmd, slot, pll, b0, tb, b2, tb)

        def hist_groups(total: int) -> int:
            return max(1, min(-(-total // (LOCAL_SIZE_X * 16)), 1024))

        def submit(record) -> np.ndarray:
            slot.write_meta(meta)
            cmd = slot.cmd
            _begin(cmd, op, 0)
            record(cmd)
            _barrier(cmd, _ST_COMPUTE | _ST_TRANSFER, _ST_TRANSFER, _MB_TC2T)
            region.srcOffset, region.dstOffset, region.size = 0, 0, 4 * ORDER_RESULT_INTS
            _vkCmdCopyBuffer(cmd, rb, self._order_readback[0], 1, region.ref)
            _end(cmd, op, True)
            slot.submit(op, wait=True)
            if not self._order_readback[3] & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:
                rng = vk.VkMappedMemoryRange(sType=vk.VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                             memory=self._order_readback[1], offset=0,
                                             size=vk.VK_WHOLE_SIZE)
                check(vk.vkInvalidateMappedMemoryRanges(dev.device, 1, rng.ref),
                      f'{op}: invalidate')
            return view.view(np.uint32).astype(np.int64)

        def changes(cmd):
            for t, off in zip(tables, toff):
                region.srcOffset, region.dstOffset, region.size = 0, 4 * int(off), t.nbytes
                _vkCmdCopyBuffer(cmd, t.buffer, tb, 1, region.ref)
            _vkCmdFillBuffer(cmd, rb, 0, 4 * ORDER_RESULT_INTS, 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
            if n > 1:
                _vkCmdBindPipeline(cmd, _COMPUTE, p_changes.get())
                bind(cmd, p_changes.pll, xe, rb)
                _vkCmdDispatch(cmd, k._check_groups(-(-(n - 1) // LOCAL_SIZE_X), op), 1, 1)

        def window(cmd, start):
            _vkCmdFillBuffer(cmd, key_map, 0, 4 * keys, 0xFFFFFFFF)
            _vkCmdFillBuffer(cmd, rb, 8, 8 * ORDER_MAX_LEVELS, 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
            marked = min(windows[-1], n - start)
            _vkCmdBindPipeline(cmd, _COMPUTE, p_mark.get())
            bind(cmd, p_mark.pll, xe, key_map)
            _vkCmdDispatch(cmd, k._check_groups(-(-marked // LOCAL_SIZE_X), op), 1, 1)
            _compute_to_compute(cmd)
            _vkCmdBindPipeline(cmd, _COMPUTE, p_hist.get((0, 0)))
            bind(cmd, p_hist.pll, key_map, rb)
            _vkCmdDispatch(cmd, hist_groups(keys), 1, 1)
            src = key_map
            for d in range(ndim):
                dst = image[d % 2]
                _vkCmdBindPipeline(cmd, _COMPUTE, p_dilate.get((d,)))
                bind(cmd, p_dilate.pll, src, dst)
                _vkCmdDispatch(cmd, min(-(-keys // LOCAL_SIZE_X), 65535), 1, 1)
                _compute_to_compute(cmd)
                src = dst
            _vkCmdBindPipeline(cmd, _COMPUTE, p_hist.get((1, 1)))
            bind(cmd, p_hist.pll, src, rb)
            _vkCmdDispatch(cmd, hist_groups(cells), 1, 1)

        counts = submit(changes)
        pairs, n_changes = int(counts[0]), int(counts[1])
        distinct = np.zeros((len(starts), levels), np.int64)
        working_set = np.zeros((len(starts), levels), np.int64)
        for i, start in enumerate(starts):
            meta[2] = start
            c = submit(lambda cmd, start=start: window(cmd, start))
            distinct[i] = np.cumsum(c[2:2 + levels])
            working_set[i] = np.cumsum(c[2 + ORDER_MAX_LEVELS:2 + ORDER_MAX_LEVELS + levels])
        return pairs, n_changes, distinct, working_set

    def _order_state(self):
        """The order statistics recording slot and the host view of its
        counts' readback buffer; made on first use with the counts' buffer."""
        if self._order_slot is None:
            dev = self.dev
            slot = RingSlot(dev, self.k.cmd_pool, ORDER_META_INTS, 5, 0)
            slot.preset(_ENCODE_BINDINGS, 4)
            nbytes = 4 * ORDER_RESULT_INTS
            self._order_result = dev._create_device_local(
                nbytes, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
            self._order_readback = dev._create_host_visible(
                nbytes, vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, *_READBACK_FLAGS)
            self._order_slot = slot
        return self._order_slot, self._order_readback[2][:4 * ORDER_RESULT_INTS].view(np.int32)


    def release(self) -> None:
        for sc in (*self.order_maps, self.order_tables):
            sc.destroy()
        if self._order_slot is not None:
            self._order_slot.destroy()
            self.dev._destroy_buffer(*self._order_result)
            self.dev._destroy_buffer(*self._order_readback[:2])
        for p in reversed(self.slots.values()):   # the first owns the layouts
            p.destroy()


def order_kernel_for(k) -> OrderKernel:
    ok = k.order
    if ok is None:
        ok = k.order = OrderKernel(k)
    return ok
