"""The per-device kernel (the C ``device_cache``): apply / encode /
histogram / permute recording, the recording and concat caches, and the
validated-call preps. Public entry points are in gsvk.kernel."""

from __future__ import annotations

import collections
import ctypes
import itertools
import logging
import math
import sys
import weakref

import numpy as np
import volkano as vk

from . import knobs
from ._abi import (
    _AM,
    _APPLY_BINDINGS,
    _EM_KV_OFFSET,
    _EM_N_KNOTS,
    _ENCODE_BINDINGS,
    _OM,
    _OM_BOUNDS,
    _SSBO,
    _UBO,
    ADJ_SPEC_FIELDS,
    ADJ_SPEC_IDS,
    APPLY_META_INTS,
    APPLY_QUEUE_ROWS,
    ENCODE_META_INTS,
    FWD_SPEC_FIELDS,
    FWD_SPEC_IDS,
    INT32_MAX,
    LOCAL_SIZE_X,
    ORDER_MAX_KEYS,
    ORDER_MAX_LEVELS,
    ORDER_META_INTS,
    ORDER_RESULT_INTS,
    SCAN_TILE,
    pack_degp1,
    pack_identity_mask,
    pack_x_col,
)
from ._perf import _PerfQuery
from ._pipeline import (
    PipelineSlot,
    _load_pipeline_cache,
    _load_spv,
    _save_pipeline_cache,
    pipeline_stats_fns,
    required_subgroup_ops,
)
from ._progkernel import PROG_RECORDINGS
from ._ring import (
    _COMPUTE,
    _MB_C2TC,
    _MB_T2C_RW,
    _MB_TC2T,
    _SIMULTANEOUS,
    _ST_BOTTOM,
    _ST_COMPUTE,
    _ST_TOP,
    _ST_TRANSFER,
    _WHOLE,
    RingSlot,
    _align_up,
    _barrier,
    _begin,
    _compute_to_compute,
    _end,
    _last_use,
    _record_flags,
    _Scratch,
    _vkCmdBindDescriptorSets,
    _vkCmdBindPipeline,
    _vkCmdCopyBuffer,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
    _vkCmdResetQueryPool,
    _vkCmdWriteTimestamp,
    _vkUpdateDescriptorSets,
)
from ._vk import check, device_command, handle_value, void_ptr
from .basis import bucket_count
from .device import _READBACK_FLAGS, Device, Tensor, _bump
from .errors import InvalidError, UnsupportedError
from .order import window_starts

log = logging.getLogger('gsvk')

RING_SIZE = 4        # recordings kept per encode-family op (encode, histogram, permute)
APPLY_RECORDINGS = 8  # apply recordings kept (key-indexed LRU)
CONCAT_ENTRIES = 8   # concatenated source sets kept (LRU)
HIST_SMEM_SAMPLES_PER_WG = 4096   # shared-memory count: samples per workgroup (grid stride)
# Descriptor sets an order statistics recording binds without push
# descriptors: one per distinct binding (mark, 2 histograms, 3 dilation
# ping-pongs), the change count's one less.
ORDER_SETS = 6


class _ApplyPrep:
    """An apply call's derived state (Kernel.prepare). No tensor references:
    run() takes the call's tensors, which the cache key identifies."""
    __slots__ = ('meta', 'lay', 'pipe', 'variant', 'groups', 'ndim', 'n_samples', 'adjoint',
                 'overwrite', 'rbase', 'concat_key', 'concat_offsets', 'concat_bytes', 'epoch')


#: Validated-call cache size per kernel (cleared when full).
PREP_CACHE_MAX = 256
ORDER_CACHE_MAX = 64   # order statistics kept for prepare (_order_stats)
ORDER_STARTS = 4       # window starts per measurement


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


class _ApplyLayout:
    """Where each dim's coefs / table live for one apply call.

    ndim == 1 binds the basis tensors directly. ndim > 1 binds a concat
    buffer (``concat``): coefs at 0, tables from ``table_base``, rounded up
    to minStorageBufferOffsetAlignment so the table descriptor sub-range is
    legal (offsets below are in elements).
    """
    __slots__ = ('coef_offsets', 'table_offsets', 'coef_floats', 'coefs_bytes',
                 'table_base', 'table_bytes', 'concat')

    def __init__(self, tpb, align: int):
        self.coef_offsets, self.table_offsets = [], []
        nc = nt = 0
        for b in tpb:
            self.coef_offsets.append(nc)
            self.table_offsets.append(nt)
            nc += b.coefficients.nbytes // 4
            nt += b.table.nbytes // 4
        self.coef_floats = nc
        self.coefs_bytes = 4 * nc
        self.table_base = _align_up(self.coefs_bytes, align)
        self.table_bytes = 4 * nt
        self.concat = None


# ---------------------------------------------------------------------------
# Kernel (device cache)
# ---------------------------------------------------------------------------

class Kernel:
    """Per-device kernel state — the C ``device_cache``."""

    def __init__(self, dev: Device):
        self.dev = dev
        d = dev.device
        props = dev.props
        self.max_smem_floats_per_wg = int(props.limits.maxComputeSharedMemorySize) // 4
        self.max_group_x = int(props.limits.maxComputeWorkGroupCount[0])
        self.max_group_y = int(props.limits.maxComputeWorkGroupCount[1])
        self.ssbo_align = max(4, int(props.limits.minStorageBufferOffsetAlignment))
        log.info('[vk_tuned] device %d: %s (%s, vendor=0x%04x, max_smem=%d bytes / %d floats per WG)',
                 dev.index, dev.name, dev.type, int(props.vendorID),
                 int(props.limits.maxComputeSharedMemorySize), self.max_smem_floats_per_wg)

        # Apply is one module per direction. The forward declares no subgroup
        # or atomic capability, so one build serves every device. Loading a
        # module whose capabilities the device lacks is invalid even if
        # CLUSTER_ADD=0 strips the code, so the adjoint build is chosen by the
        # subgroup ops it declares: _grp (grouped scatter, adds shuffle +
        # ballot), plain, or _nosg (none); _af where float atomics exist.
        self.use_atomic_float = dev.has_atomic_float and not knobs.force_cas()
        base = 'kernel_apply_adj_tuned_af' if self.use_atomic_float else 'kernel_apply_adj_tuned'
        self.subgroup_size, supported = self._subgroup_props()
        if knobs.force_no_subgroup():
            supported = 0
        names = [base, base + '_nosg']
        if knobs.group_reduce(dev.type):
            names.insert(0, base + '_grp')
        for name in names:
            need = required_subgroup_ops(_load_spv(name))
            if need & supported == need:
                break
        self.adj_spv_name = name
        self.group_reduce = name.endswith('_grp')
        self.subgroup_caps_ok = not name.endswith('_nosg')
        self.cluster_add_ok = (self.subgroup_caps_ok
                               and knobs.cluster_add_allowed(self.group_reduce, int(props.vendorID)))
        if not self.subgroup_caps_ok:
            log.warning('[vk_tuned] device %d: subgroup ops %#x not all supported on compute; '
                        'CLUSTER_ADD disabled, adjoint apply uses plain per-lane atomics.',
                        dev.index, required_subgroup_ops(_load_spv(base)))
        elif not self.cluster_add_ok:
            log.warning('[vk_tuned] device %d: CLUSTER_ADD off for %s: its subgroupMin / '
                        'subgroupMax address probe is miscompiled on NVIDIA (§1.11)',
                        dev.index, name)
        limits = props.limits
        self.max_wg_invocations = int(limits.maxComputeWorkGroupInvocations)
        self.max_wg_size_x = int(limits.maxComputeWorkGroupSize[0])
        self.max_smem_bytes = int(limits.maxComputeSharedMemorySize)
        self.push_descriptor = None
        if dev.has_push_descriptor and not knobs.force_no_push_descriptor():
            self.push_descriptor = device_command(d, 'vkCmdPushDescriptorSetKHR')
        use_push = self.push_descriptor is not None

        self.perf = _PerfQuery.create(self) if knobs.perf_enabled() else None

        cpci = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex=dev.queue_family)
        self.cmd_pool = vk.VkCommandPool()
        check(vk.vkCreateCommandPool(d, cpci.ref, None, self.cmd_pool.ref), 'vkCreateCommandPool')

        # Descriptor pool only for the non-push-descriptor apply and order
        # statistics paths.
        self.desc_pool = vk.VkDescriptorPool()
        if not use_push:
            sets = APPLY_RECORDINGS + ORDER_SETS
            sizes = (vk.VkDescriptorPoolSize * 2)()
            sizes[0].type, sizes[0].descriptorCount = _SSBO, APPLY_RECORDINGS * 6 + 4 + ORDER_SETS * 4
            sizes[1].type, sizes[1].descriptorCount = _UBO, sets
            dpci = vk.VkDescriptorPoolCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=sets,
                poolSizeCount=2, pPoolSizes=sizes)
            check(vk.vkCreateDescriptorPool(d, dpci.ref, None, self.desc_pool.ref),
                  'vkCreateDescriptorPool')

        self.pipeline_cache = _load_pipeline_cache(dev)
        stats_fns = pipeline_stats_fns(dev) if knobs.debug_enabled() else None

        # Both apply modules bind the same set, so they share one layout.
        self.fwd_slot = PipelineSlot(
            dev, 'kernel_apply_fwd_tuned', _APPLY_BINDINGS, use_push, self.pipeline_cache,
            stats_fns, spec_ids=FWD_SPEC_IDS)
        self.adj_slot = PipelineSlot(
            dev, self.adj_spv_name, _APPLY_BINDINGS, use_push, self.pipeline_cache, stats_fns,
            spec_ids=ADJ_SPEC_IDS, layout_of=self.fwd_slot)
        self.apply_pll = self.fwd_slot.pll

        # Encode/histogram/permute pipelines use push descriptors exclusively;
        # without the extension they stay unavailable (host fallback:
        # gsvk.KnotVector.encode). §4.
        self.encode_slots: dict[str, PipelineSlot] = {}
        if use_push:
            for name in ('encode', 'count', 'scan', 'scan_reduce', 'scan_add',
                         'indices', 'permute', 'unpermute'):
                self.encode_slots[name] = PipelineSlot(
                    dev, f'kernel_{name}_tuned', _ENCODE_BINDINGS, True, self.pipeline_cache,
                    stats_fns)
        # Order statistics run inside apply's prepare, so on every device:
        # push descriptors where available, else descriptor sets (_order_bind).
        first = None
        self.order_slots: dict[str, PipelineSlot] = {}
        for name in ('changes', 'mark', 'dilate', 'hist'):
            self.order_slots[name] = first = PipelineSlot(
                dev, f'kernel_order_{name}_tuned', _ENCODE_BINDINGS, use_push,
                self.pipeline_cache, stats_fns, layout_of=first)

        self.apply_ring = [RingSlot(dev, self.cmd_pool, APPLY_META_INTS, 7, i)
                           for i in range(APPLY_RECORDINGS)]
        self._apply_index: dict = {}   # recording key -> slot
        self.preps: dict = {}          # call identity -> _ApplyPrep (validated-call cache)
        self._tick = 0
        if not use_push:
            for s in self.apply_ring:
                dsai = vk.VkDescriptorSetAllocateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    descriptorPool=self.desc_pool, descriptorSetCount=1,
                    pSetLayouts=self.fwd_slot.dsl.ptr)
                check(vk.vkAllocateDescriptorSets(d, dsai.ref, s.ds.ref),
                      'vkAllocateDescriptorSets')
        for s in self.apply_ring:
            s.preset(_APPLY_BINDINGS, 5)
        # Histogram scratch, shared by every histogram recording (P4).
        self.hist_cursors = _Scratch(dev)    # per-bucket cursors (indices, atomic mode)
        self.hist_rank = _Scratch(dev)       # per-sample rank (rank mode)
        self.hist_partials = _Scratch(dev)   # per-tile sums of the 3-pass scan
        # Apply's chunk-queue counters (QUEUE), one per grid row, zeroed by
        # each recording that uses them.
        self.apply_queue = _Scratch(dev)
        self.apply_queue.ensure(4 * APPLY_QUEUE_ROWS)
        # Order statistics: the marked key map and the stencil image's ping-pong
        # pair, the packed tables, the counts and their host-mapped copy, the
        # recording slot and (no push descriptors) its sets; made on first use.
        self.order_maps = [_Scratch(dev) for _ in range(3)]
        self.order_tables = _Scratch(dev)
        self._order_slot = None
        self._order_result = None
        self._order_readback = None
        self._order_sets: list = []
        self._order_cache: collections.OrderedDict = collections.OrderedDict()
        self.l2_bytes = knobs.l2_bytes(dev.name)   # residency; 0 = unknown

        # One recording cache per encode-family op: a sort iteration runs 5
        # ops, so a shared ring of 4 would evict on every call.
        self.enc_rings: dict[str, list] = {}
        self._enc_index: dict[str, dict] = {}
        if self.encode_slots:
            for name in ('encode', 'histogram', 'permute'):
                ring = [RingSlot(dev, self.cmd_pool, ENCODE_META_INTS, 5, i)
                        for i in range(RING_SIZE)]
                for s in ring:
                    s.preset(_ENCODE_BINDINGS, 4)
                self.enc_rings[name] = ring
                self._enc_index[name] = {}

        # Timestamp query pool: 2 per apply slot, then 2 per gather / scatter
        # slot (ProgKernel's ring indices follow apply's). §5 (GS_VK_TUNED_DEBUG).
        self.ts_period_ns = float(props.limits.timestampPeriod)
        self.query_pool = vk.VkQueryPool()
        self.ts_supported = False
        n = vk.uint32()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, n.ref, None)
        qfp = (vk.VkQueueFamilyProperties * n.value)()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, n.ref, qfp)
        if int(qfp[dev.queue_family].timestampValidBits) > 0:
            qpci = vk.VkQueryPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                            queryType=vk.VK_QUERY_TYPE_TIMESTAMP,
                                            queryCount=2 * (APPLY_RECORDINGS + PROG_RECORDINGS))
            if vk.vkCreateQueryPool(d, qpci.ref, None, self.query_pool.ref) is vk.VK_SUCCESS:
                self.ts_supported = True
        self._ts = (ctypes.c_uint64 * 2)()
        # Timestamps on/off (re-records on change: do_ts is in the signature);
        # stderr print stays tied to the env knob. Bench reads gpu_times.
        self.timestamps = self.ts_supported and knobs.debug_enabled()
        self.gpu_times = collections.deque(maxlen=1 << 16)  # (adjoint, ndim, n, slot, gpu_ns)
        self.last_apply_variant: dict = {}  # spec constants of the latest apply, by name

        self._concat: collections.OrderedDict = collections.OrderedDict()
        self._concat_cmds = [dev.allocate_command_buffer(self.cmd_pool)
                             for _ in range(CONCAT_ENTRIES)]
        self._concat_ids = itertools.count(1)

        # Reusable scratch for apply metas and recorded copy regions.
        #: gsvk.Gather / Scatter's pipelines and recordings, made on first use
        #: (_progkernel.prog_kernel_for).
        self.prog = None
        #: gsvk.Map's pipelines and recordings, made on first use (_mapkernel.map_kernel_for).
        self.map = None
        #: Live captures (gsvk/capture.py), told when the kernel goes, and the
        #: command buffers of dropped ones with their last signal, for reuse.
        self._captures = weakref.WeakSet()
        self._capture_spares: list = []
        self.released = False
        self._meta = np.zeros(APPLY_META_INTS, np.int32)
        self._region = vk.VkBufferCopy()
        self._emeta = np.zeros(ENCODE_META_INTS, np.int32)

    def _subgroup_props(self) -> tuple[int, int]:
        """(subgroupSize, subgroup ops supported on compute; 0 if compute
        has none). §1.11."""
        sg = vk.VkPhysicalDeviceSubgroupProperties(
            sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
        p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                            pNext=void_ptr(sg))
        vk.vkGetPhysicalDeviceProperties2(self.dev.phys, p2.ref)
        compute = bool(int(sg.supportedStages) & vk.VK_SHADER_STAGE_COMPUTE_BIT)
        return int(sg.subgroupSize), int(sg.supportedOperations) if compute else 0

    def _check_apply_resources(self, v: dict) -> None:
        """A variant (spec constants by name) must fit the device's workgroup
        and shared-memory limits. Knob overrides can exceed them
        (MAX_CACHED_CH=64 with WG_SIZE=256 needs 120 KiB), and the driver then
        fails or hangs instead of refusing the pipeline."""
        max_cached_ch, tile_k, wg_size = v['max_cached_ch'], v['tile_k'], v['wg_size']
        smem_floats, max_register_ch = v['smem_floats'], v['max_register_ch']
        coalesce = v.get('coalesce_dual', 0)
        split = v.get('combo_split0', 1) * v.get('combo_split1', 1)
        if wg_size > min(self.max_wg_invocations, self.max_wg_size_x):
            raise InvalidError(f'apply: WG_SIZE={wg_size} exceeds the device limit '
                               f'{min(self.max_wg_invocations, self.max_wg_size_x)}')
        smem_ch = max_cached_ch - max_register_ch
        acc_floats = tile_k * smem_ch * wg_size if smem_ch > 0 else 1
        stage_floats = (tile_k * wg_size * (max_cached_ch + 1)
                        if (coalesce or split > 1) and smem_ch <= 0 else 1)
        need = 4 * (smem_floats + acc_floats + stage_floats)
        if need > self.max_smem_bytes:
            raise InvalidError(
                f'apply: variant needs {need} bytes of shared memory, device has '
                f'{self.max_smem_bytes} (TILE_K={tile_k}, WG_SIZE={wg_size}, '
                f'MAX_CACHED_CH={max_cached_ch}, MAX_REGISTER_CH={max_register_ch}, '
                f'SMEM_FLOATS={smem_floats}, COALESCE_DUAL={coalesce}); '
                f'lower the GS_VK_TUNED_* overrides')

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
            cap.uses(*uses)
            return cap.slot_like(ring[0]), False
        self._tick += 1
        slot = index.get(key)
        if slot is not None:
            if slot.signal_value > dev.completed and (
                    not slot.simultaneous or slot.ts_pending is not None):
                slot.wait(f'{op}: slot reuse')
            if slot.ts_pending is not None and slot.signal_value <= dev.completed:
                self._read_ts(slot)
            slot.last_use = self._tick
            return slot, True
        victim = None
        for done in (dev.completed, None):
            if done is None:
                done = dev.completed_value()
            for s in ring:
                if s.signal_value <= done and (victim is None or s.last_use < victim.last_use):
                    victim = s
            if victim is not None:
                break
        if victim is None:
            victim = min(ring, key=_last_use)
            victim.wait(f'{op}: slot reuse')
        if victim.ts_pending is not None:
            self._read_ts(victim)
        self._forget(victim, index)
        victim.last_use = self._tick
        return victim, False

    def _capture_cmd(self):
        """A command buffer for a new capture: a dropped capture's, once the
        GPU is past its last run, or a new one."""
        done = self.dev.completed
        for i, (cmd, signal) in enumerate(self._capture_spares):
            if signal <= done:
                del self._capture_spares[i]
                return cmd
        return self.dev.allocate_command_buffer(self.cmd_pool)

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

    def _read_ts(self, slot: RingSlot) -> None:
        """Read a retired apply submission's timestamps. Only valid once the
        slot's signal has been waited on: until the recorded vkCmdResetQueryPool
        executes, the queries still hold the previous submission's values."""
        adjoint, ndim, n_samples = slot.ts_pending
        idx = slot.index
        slot.ts_pending = None
        r = vk.vkGetQueryPoolResults(self.dev.device, self.query_pool, 2 * idx, 2,
                                     ctypes.sizeof(self._ts), self._ts, 8,
                                     vk.VK_QUERY_RESULT_64_BIT)
        if r is not vk.VK_SUCCESS:
            return
        gpu_ns = (self._ts[1] - self._ts[0]) * self.ts_period_ns
        self.gpu_times.append((adjoint, ndim, n_samples, idx, gpu_ns))
        if knobs.debug_enabled():
            what = 'apply' if idx < APPLY_RECORDINGS else 'prog '
            print(f'[vk_tuned] {what}  GPU={gpu_ns / 1000.0:7.2f} us  (adjoint={int(adjoint)} '
                  f'ndim={ndim} n={n_samples} slot={idx})', file=sys.stderr)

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
            cap.use_concat(c, self, key, parts, nbytes)
            if c.versions != versions and any(t.uid in cap.written for t, _ in parts):
                # The block wrote a source: the refill must follow that write.
                cap.concat_fill(c, parts)
                c.versions = versions
                return c
        if c.versions != versions:
            dev = self.dev
            if c.signal > dev.completed and not c.simultaneous:
                dev.wait_value(c.signal, f'{op}: concat refill')
            c.signal = dev.enqueue(c.cmd_handle, f'{op}: concat fill', check_idle=False)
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
            if old.signal > dev.completed:  # its fill cmd buffer is reused below
                dev.wait_value(old.signal, f'{op}: concat evict')
            dev.retire_buffer(old.buf, old.mem)
            cmd = old.cmd
        elif self._concat_cmds:
            cmd = self._concat_cmds.pop()
        else:
            cmd = dev.allocate_command_buffer(self.cmd_pool)
        c = _Concat()
        c.id = next(self._concat_ids)
        c.buf, c.mem = dev.create_device_local(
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
        _end(cmd, f'{op}: concat', self.dev.uma)
        c.versions, c.signal, c.simultaneous, c.pins = None, 0, flags == _SIMULTANEOUS, 0
        self._concat[key] = c
        return c

    def _bind_descriptors(self, cmd, slot: RingSlot, pll, count: int) -> None:
        if self.push_descriptor is not None:
            self.push_descriptor(cmd, _COMPUTE, pll, 0, count, slot.writes)
        else:
            _vkCmdBindDescriptorSets(cmd, _COMPUTE, pll, 0, 1, slot.ds.ptr, 0, None)

    # ---- apply ---------------------------------------------------------------

    def prepare(self, tpb, x_encoded: Tensor, primal: Tensor, dual: Tensor,
                adjoint: bool, accumulate: bool = True) -> _ApplyPrep | None:
        """Everything an apply derives from its (validated) inputs' immutable
        properties: meta, variant, dispatch size, recording-key base. None
        for an empty call. Cached per call identity by the module-level apply."""
        ndim = len(tpb)
        n_samples = x_encoded.shape[0]
        n_channels = dual.shape[1]
        if n_samples == 0:
            return None

        lay = _ApplyLayout(tpb, self.ssbo_align)
        # The shader runs the dims in descending order of basis order
        # (stable), so the dim-0 cache and the combo split go to the dims
        # with the most basis functions whatever order the caller's axes
        # come in. Shader dim i is the caller's dim perm[i]; x is read
        # through the column map in spec ids 18, 19, 24-27. TUNING §2.6.
        perm = sorted(range(ndim), key=lambda d: -tpb[d].coefficients.shape[1])
        ptpb = [tpb[d] for d in perm]
        meta = np.zeros(APPLY_META_INTS, np.int32)
        meta[0], meta[1], meta[3] = n_samples, n_channels, 1 if adjoint else 0
        num_combos = 1
        for i, d in enumerate(perm):
            b = tpb[d]
            cp, order, degp1 = b.coefficients.shape
            meta[_AM['coef_period']][i] = cp
            meta[_AM['order']][i] = order
            meta[_AM['degp1']][i] = degp1
            meta[_AM['stride']][i] = b.stride
            meta[_AM['table_period']][i] = b.table.shape[0]
            meta[_AM['primal_extent']][i] = primal.shape[d]
            meta[_AM['pstride']][i] = primal.strides[d]
            if ndim > 1:
                meta[_AM['coef_offset']][i] = lay.coef_offsets[d]
                meta[_AM['table_offset']][i] = lay.table_offsets[d]
            num_combos *= order
        meta[2] = num_combos

        smem_floats = knobs.smem_floats_for_call(0, lay.coef_floats, self.max_smem_floats_per_wg)
        max_cached_ch, max_register_ch = knobs.channel_tier(n_channels, ndim,
                                                            self.dev.type == 'cpu')
        wg_size = knobs.wg_size_value(ndim, adjoint, max_register_ch >= max_cached_ch)
        cluster_add = knobs.cluster_add_env_decision(n_channels)
        if cluster_add is None and adjoint:
            # From the samples' measured order (docs/ORDER.md §4.1).
            pairs, changes, _, _ = self._order_stats(tpb, x_encoded, primal, ())
            change_rate = changes / pairs if pairs else 1.0
            cluster_add = knobs.cluster_add_default(n_channels, change_rate, self.group_reduce,
                                                    self.subgroup_size)
        cluster_add = cluster_add or 0
        if not (adjoint and self.cluster_add_ok):
            cluster_add = 0
        # Average samples per primal cell: TILE_K 2 for the grouped scatter
        # needs a subgroup's 2 x subgroup-size adjacent samples to span at
        # most two cells (§1.1).
        samples_per_cell = n_samples / max(1, math.prod(primal.shape[:ndim]))
        tile_k = knobs.tile_k_value(ndim, bool(cluster_add) and self.group_reduce, n_channels,
                                    samples_per_cell, 2 * self.subgroup_size)
        # v5-addressing fold (spec ids 7, 8): bake a table_period / stride
        # shared by every dim; 0 / INT32_MAX select the general UBO path.
        periods = {b.table.shape[0] for b in tpb}
        strides = {b.stride for b in tpb}
        spec_table_period = periods.pop() if len(periods) == 1 else 0
        spec_stride = strides.pop() if len(strides) == 1 else INT32_MAX
        # Spec ids 9, 16, 22, 23: each dim's degp1 in a nibble unrolls its Horner.
        degp1_words = pack_degp1(b.coefficients.shape[2] for b in ptpb)
        # Spec id 10: dims whose table is the shared identity table (tagged
        # and read-only, so the mask cannot go stale) skip the table load.
        identity_mask = pack_identity_mask(b.table.identity for b in ptpb)
        x_col_words = pack_x_col(perm)
        # Spec id 20: dims with order > 1 come first after the sort; the
        # combo loop evaluates the order-1 dims after them once.
        nact = max(1, sum(1 for b in ptpb if b.coefficients.shape[1] > 1))

        coalesce = knobs.coalesce_dual(n_channels, ndim, adjoint, max_cached_ch,
                                       max_register_ch, self.dev.type == 'cpu')
        cs0, cs1 = knobs.combo_split(ndim, adjoint, n_samples, [b.coefficients.shape[1] for b in ptpb],
                                     tile_k, wg_size, max_cached_ch, max_register_ch,
                                     self.dev.type == 'cpu')
        dim0_cache = knobs.dim0_cache(ndim, ptpb[0].coefficients.shape[1], cs0, tile_k, adjoint,
                                      max_cached_ch)
        chunk = wg_size // (cs0 * cs1) * tile_k   # samples per workgroup per grid step
        n_chunks = -(-n_samples // chunk)
        group_x = min(n_chunks, knobs.max_workgroups(self.max_group_x))
        # The adjoint runs as many workgroups per SM as keep the primal cells
        # in flight within L2, from the samples' measured working set, x times
        # y (§1.4, docs/ORDER.md §4.2).
        if adjoint:
            cap = self._adjoint_cap(tpb, x_encoded, primal, wg_size, chunk, num_combos,
                                    n_channels, bool(cluster_add))
        else:
            cap = (knobs.residency_override() or 0) * max(0, self.dev.sm_count)
        if cap:
            group_x = min(group_x, cap)
        # Channel chunks across gl_WorkGroupID.y when the samples alone leave
        # the GPU underfilled (small n, many channels).
        group_y = min(knobs.chunk_split(n_channels, max_cached_ch, group_x, self.dev.type == 'cpu'),
                      self.max_group_y, APPLY_QUEUE_ROWS)
        if cap:
            group_x = max(1, min(group_x, cap // group_y))
        # A capped grid takes its chunks from the queue, in launch order,
        # instead of a grid apart (docs/ORDER.md §4.2). The natural grid runs
        # one chunk per workgroup up to the device's limit, and the grid
        # stride beyond it: on short dispatches the queue's atomic and
        # barriers per chunk cost 3-13%.
        queue = int(bool(cap) and group_x < n_chunks)

        v = dict(ndim=ndim, max_cached_ch=max_cached_ch, tile_k=tile_k, wg_size=wg_size,
                 smem_floats=smem_floats, max_register_ch=max_register_ch,
                 table_period=spec_table_period, stride=spec_stride,
                 identity_mask=identity_mask, dim0_cache=dim0_cache, nact=nact,
                 queue=queue, **degp1_words, **x_col_words)
        if adjoint:
            slot, v['cluster_add'] = self.adj_slot, cluster_add
            v['sg_full'] = knobs.full_subgroups(wg_size, self.subgroup_size, cluster_add,
                                                self.group_reduce)
            v['runs'] = knobs.runs_scatter(cluster_add, self.group_reduce, tile_k,
                                           samples_per_cell, self.subgroup_size)
            spec = tuple(v[f] for f in ADJ_SPEC_FIELDS)
        else:
            slot = self.fwd_slot
            v.update(overwrite=int(not accumulate), coalesce_dual=coalesce,
                     combo_split0=cs0, combo_split1=cs1)
            spec = tuple(v[f] for f in FWD_SPEC_FIELDS)
        if spec not in slot.variants:
            self._check_apply_resources(v)
        pipe = slot.get(spec)

        prep = _ApplyPrep()
        prep.meta, prep.lay, prep.pipe = meta, lay, pipe
        prep.variant = dict(v, adjoint=int(bool(adjoint)))
        prep.groups = (group_x, group_y)
        prep.ndim, prep.n_samples, prep.adjoint = ndim, n_samples, bool(adjoint)
        prep.overwrite = not accumulate
        # Recording-key base. Tensors are identified by uid (VkBuffer handles
        # can be recycled by the driver); the meta covers every shape and
        # offset. For ndim > 1, run() adds the concat entry holding the bases.
        prep.rbase = (meta.tobytes(), handle_value(pipe), prep.groups, prep.overwrite,
                      x_encoded.uid, primal.uid, dual.uid,
                      (tpb[0].coefficients.uid, tpb[0].table.uid) if ndim == 1 else None)
        if ndim > 1:
            prep.concat_key = ('apply', tuple([(b.coefficients.uid, b.table.uid) for b in tpb]))
            prep.concat_offsets = ([4 * o for o in lay.coef_offsets]
                                   + [lay.table_base + 4 * o for o in lay.table_offsets])
            prep.concat_bytes = lay.table_base + lay.table_bytes
        prep.epoch = 0
        return prep

    def apply(self, tpb, x_encoded: Tensor, primal: Tensor, dual: Tensor, adjoint: bool,
              accumulate: bool = True) -> None:
        """Validated inputs, no cached preparation (see the module-level apply)."""
        prep = self.prepare(tpb, x_encoded, primal, dual, adjoint, accumulate)
        if prep is not None:
            self.run(prep, tpb, x_encoded, primal, dual)

    def run(self, prep: _ApplyPrep, tpb, x_encoded: Tensor, primal: Tensor, dual: Tensor) -> None:
        """Submit a prepared apply: refresh the concat buffer (ndim > 1),
        replay or record the recording, submit."""
        op = 'apply'
        dev = self.dev
        lay = prep.lay
        cap = getattr(dev._tls, 'capture', None)
        do_ts = self.timestamps and cap is None
        if prep.ndim > 1:
            srcs = [b.coefficients for b in tpb] + [b.table for b in tpb]
            lay.concat = self._concat_for(prep.concat_key, list(zip(srcs, prep.concat_offsets)),
                                          prep.concat_bytes, op)
            key = (prep.rbase, lay.concat.id, do_ts)
        else:
            key = (prep.rbase, do_ts)
        self.last_apply_variant = prep.variant
        index = self._apply_index
        slot, hit = self._claim(self.apply_ring, index, key, op,
                                (x_encoded, primal, dual, tpb[0].coefficients, tpb[0].table))
        adjoint = prep.adjoint
        out = primal if adjoint else dual
        # Forward overwrite is spec constant 12 (no fill); the adjoint scatters
        # with atomics, so its output is cleared by a fill in the recording.
        fill = (out.buffer, out.nbytes) if (prep.overwrite and adjoint) else None

        # The profiled dispatch is this call's apply (it accumulates);
        # dispatching again would add the contribution twice.
        if cap is None and self.perf is not None and self.perf.maybe_profile(
                self, slot, tpb, x_encoded, primal, dual, adjoint, prep.meta, prep.pipe,
                prep.groups, lay, fill):
            _bump(out)
            return

        if not hit:
            slot.write_meta(prep.meta)
            self._fill_apply_writes(slot, tpb, x_encoded, primal, dual, lay)
            if self.push_descriptor is None:
                _vkUpdateDescriptorSets(dev.device, 7, slot.writes, 0, None)
            cmd = slot.cmd
            flags = slot.begin(op)  # re-submittable on cache hits
            ts_lo = 2 * slot.index
            if do_ts:
                _vkCmdResetQueryPool(cmd, self.query_pool, ts_lo, 2)
                _vkCmdWriteTimestamp(cmd, _ST_TOP, self.query_pool, ts_lo)
            self._record_apply_body(cmd, slot, tpb, prep.pipe, prep.groups, lay, fill,
                                    bool(prep.variant['queue']))
            if do_ts:
                _vkCmdWriteTimestamp(cmd, _ST_BOTTOM, self.query_pool, ts_lo + 1)
            slot.end(op, self.dev.uma)
            self._commit(slot, index, key, flags)

        sync = not knobs.async_dispatch()
        _bump(out)
        slot.submit(op, wait=sync)
        if do_ts:  # read when the slot is reclaimed, or by wait_idle
            slot.ts_pending = (adjoint, prep.ndim, prep.n_samples)

    def _fill_apply_writes(self, slot, tpb, x_encoded, primal, dual, lay) -> None:
        """Bindings 0..4 and the queue at 6 (types and the meta binding 5 are
        preset)."""
        d0, d1, d2, d3, d4, _, d6 = slot.dbi_items
        d6.buffer = self.apply_queue.buf
        d0.buffer = x_encoded.buffer
        d1.buffer = primal.buffer
        d2.buffer = dual.buffer
        if len(tpb) == 1:
            d3.buffer, d3.offset, d3.range = tpb[0].coefficients.buffer, 0, _WHOLE
            d4.buffer, d4.offset, d4.range = tpb[0].table.buffer, 0, _WHOLE
        else:
            cb = lay.concat.buf
            d3.buffer, d3.offset, d3.range = cb, 0, max(lay.coefs_bytes, 4)
            d4.buffer, d4.offset, d4.range = cb, lay.table_base, lay.table_bytes

    def _record_apply_body(self, cmd, slot, tpb, pipe, groups, lay, fill=None,
                           queue: bool = False) -> None:
        """Output fill (``fill`` = (buffer, bytes): accumulate=False), the
        chunk queue's counters (``queue``), bind, descriptors, dispatch. A
        concat fill is its own submission."""
        if queue:
            _barrier(cmd, _ST_COMPUTE, _ST_TRANSFER, _MB_C2TC)
            _vkCmdFillBuffer(cmd, self.apply_queue.buf, 0, 4 * groups[1], 0)
        if fill is not None:
            _vkCmdFillBuffer(cmd, fill[0], 0, fill[1], 0)
        if fill is not None or queue:
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        _vkCmdBindPipeline(cmd, _COMPUTE, pipe)
        self._bind_descriptors(cmd, slot, self.apply_pll, 7)
        _vkCmdDispatch(cmd, groups[0], groups[1], 1)

    # ---- encode family -----------------------------------------------------------

    def _require(self, name: str) -> PipelineSlot:
        slot = self.encode_slots.get(name)
        if slot is None:
            raise UnsupportedError(
                f'{name}: needs VK_KHR_push_descriptor on {self.dev.name}; '
                'use gsvk.reference for a host fallback')
        return slot

    def _push5(self, cmd, slot: RingSlot, pll, b0, b1, b2, b3, r2: int = _WHOLE) -> None:
        """Push 4 SSBOs (bindings 0..3, offset 0; binding 2's range is ``r2``)
        plus the slot's meta UBO (binding 4, preset)."""
        d0, d1, d2, d3, _ = slot.dbi_items
        d0.buffer = b0
        d1.buffer = b1
        d2.buffer, d2.range = b2, r2
        d3.buffer = b3
        self.push_descriptor(cmd, _COMPUTE, pll, 0, 5, slot.writes)

    def _encode_meta(self, n_samples: int, B: int = 0, stride: int = 0) -> np.ndarray:
        em = self._emeta
        em[:] = 0
        em[0], em[1], em[3] = n_samples, B, stride
        return em

    def _claim_enc(self, name: str, key, op: str, uses=()):
        return self._claim(self.enc_rings[name], self._enc_index[name], key, op, uses)

    def _finish(self, slot: RingSlot, name: str, key, flags: int, op: str) -> None:
        """End a new encode-family recording and cache it under ``key``."""
        slot.end(op, self.dev.uma)
        self._commit(slot, self._enc_index[name], key, flags)

    def encode(self, axes, x_world: Tensor, x_encoded: Tensor) -> None:
        """Per-sample world → encoded; no sort. One dispatch."""
        op = 'encode'
        pslot = self._require('encode')
        ndim = len(axes)
        n_samples = x_world.shape[0]
        if n_samples == 0:
            return
        kv_counts = [a.kv.shape[0] for a in axes]
        kv_offsets = [sum(kv_counts[:d]) for d in range(ndim)]
        kv_bytes = 4 * sum(kv_counts)
        groups = self._check_groups(-(-n_samples // LOCAL_SIZE_X), op)

        # The meta and every binding follow from these tensors' shapes.
        if ndim > 1:
            concat = self._concat_for(('encode', tuple([a.kv.uid for a in axes])),
                                      [(a.kv, 4 * kv_offsets[d]) for d, a in enumerate(axes)],
                                      kv_bytes, op)
            key = (x_world.uid, x_encoded.uid, concat.id)
        else:
            key = (x_world.uid, x_encoded.uid, axes[0].kv.uid)
        slot, hit = self._claim_enc('encode', key, op,
                                    (x_world, x_encoded) + tuple(a.kv for a in axes))
        _bump(x_encoded)
        if hit:
            slot.submit(op, wait=not knobs.async_dispatch())
            return
        em = self._encode_meta(n_samples, B=axes[0].kv.shape[0] - 1)
        em[_EM_N_KNOTS][:ndim] = kv_counts
        if ndim > 1:
            em[_EM_KV_OFFSET][:ndim] = kv_offsets
        slot.write_meta(em)
        pipe = pslot.get((ndim,))

        cmd = slot.cmd
        flags = slot.begin(op)
        if ndim > 1:
            kv, kv_range = concat.buf, kv_bytes
        else:
            kv, kv_range = axes[0].kv.buffer, _WHOLE
        _vkCmdBindPipeline(cmd, _COMPUTE, pipe)
        self._push5(cmd, slot, pslot.pll, x_world.buffer, x_encoded.buffer, kv, x_world.buffer,
                    kv_range)
        _vkCmdDispatch(cmd, groups, 1, 1)
        self._finish(slot, 'encode', key, flags, op)
        slot.submit(op, wait=not knobs.async_dispatch())

    def histogram(self, axes, x_encoded: Tensor, sample_indices: Tensor,
                  bucket_offsets: Tensor) -> None:
        """count → exclusive scan → indices, one command buffer.

        The count pass records each sample's rank in its bucket (the indices
        pass then needs no atomics), or for small dense B counts in a
        workgroup-shared histogram (the indices pass takes per-bucket
        cursors); knobs.histogram_mode. One scan tile skips the reduce and
        scan passes (their only output would be partials[0] = 0), and every
        fill is hoisted in front of one barrier."""
        op = 'histogram'
        p_count = self._require('count')
        p_reduce, p_scan, p_add = (self._require(n) for n in ('scan_reduce', 'scan', 'scan_add'))
        p_idx = self._require('indices')
        ndim = len(axes)
        n_samples = x_encoded.shape[0]
        if n_samples == 0:
            return
        B = bucket_count(axes)
        if B <= 0 or B > INT32_MAX:
            raise InvalidError(f'{op}: bucket count {B} out of range (ndim={ndim}); '
                               'composite-key counting sort needs Π(intervals) ≤ INT_MAX')
        scan_tiles = -(-B // SCAN_TILE)
        groups = self._check_groups(-(-n_samples // LOCAL_SIZE_X), op)
        self._check_groups(scan_tiles, op)
        mode = knobs.histogram_mode(B, n_samples, self.max_smem_floats_per_wg)
        one_tile = scan_tiles == 1

        partials = self.hist_partials
        partials.ensure(4 * scan_tiles)
        slots = self.hist_rank if mode == 'rank' else self.hist_cursors
        slots.ensure(4 * (n_samples if mode == 'rank' else B))

        key = (x_encoded.uid, sample_indices.uid, bucket_offsets.uid,
               tuple([a.kv.uid for a in axes]), mode, partials.generation, slots.generation)
        slot, hit = self._claim_enc('histogram', key, op,
                                    (x_encoded, sample_indices, bucket_offsets))
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:
            cap.use_scratch(partials, slots)
        _bump(sample_indices)
        _bump(bucket_offsets)
        if hit:
            slot.submit(op, wait=not knobs.async_dispatch())
            return
        em = self._encode_meta(n_samples, B=B)
        em[_EM_N_KNOTS][:ndim] = [a.kv.shape[0] for a in axes]
        slot.write_meta(em)

        cmd = slot.cmd
        flags = slot.begin(op)
        xe, bo, si = x_encoded.buffer, bucket_offsets.buffer, sample_indices.buffer
        dummy = xe

        # Every fill up front, one barrier: counts (bucket_offsets), the
        # cursors, and partials[0] when the scan is a single tile.
        _vkCmdFillBuffer(cmd, bo, 0, 4 * (B + 1), 0)
        if mode != 'rank':
            _vkCmdFillBuffer(cmd, slots.buf, 0, 4 * B, 0)
        if one_tile:
            _vkCmdFillBuffer(cmd, partials.buf, 0, 4, 0)
        _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)

        # Pass 1: count — x_encoded(1) → counts == bucket_offsets(3) [+ ranks(0)].
        if mode == 'smem':
            smem_b = _align_up(B, LOCAL_SIZE_X)
            _vkCmdBindPipeline(cmd, _COMPUTE, p_count.get((ndim, 2, smem_b)))
            self._push5(cmd, slot, p_count.pll, dummy, xe, dummy, bo)
            _vkCmdDispatch(cmd, min(groups, -(-n_samples // HIST_SMEM_SAMPLES_PER_WG)), 1, 1)
        else:
            rank_mode = 1 if mode == 'rank' else 0
            _vkCmdBindPipeline(cmd, _COMPUTE, p_count.get((ndim, rank_mode, 1)))
            self._push5(cmd, slot, p_count.pll, slots.buf if rank_mode else dummy, xe, dummy, bo)
            _vkCmdDispatch(cmd, groups, 1, 1)
        _compute_to_compute(cmd)

        if not one_tile:
            # Pass 2a: reduce — counts(0) → per-tile partials(2).
            _vkCmdBindPipeline(cmd, _COMPUTE, p_reduce.get())
            self._push5(cmd, slot, p_reduce.pll, bo, dummy, partials.buf, dummy)
            _vkCmdDispatch(cmd, scan_tiles, 1, 1)
            _compute_to_compute(cmd)
            # Pass 2b: scan partials in place, single WG.
            _vkCmdBindPipeline(cmd, _COMPUTE, p_scan.get())
            self._push5(cmd, slot, p_scan.pll, partials.buf, partials.buf, dummy, dummy)
            _vkCmdDispatch(cmd, 1, 1, 1)
            _compute_to_compute(cmd)

        # Pass 2c: scan-add — counts(0) + partials(2) → offsets(1), in place.
        _vkCmdBindPipeline(cmd, _COMPUTE, p_add.get())
        self._push5(cmd, slot, p_add.pll, bo, bo, partials.buf, dummy)
        _vkCmdDispatch(cmd, scan_tiles, 1, 1)
        _compute_to_compute(cmd)

        # Pass 3: indices — sample_indices[offsets[b] + slot] = sn, the slot
        # from the recorded rank or a per-bucket cursor.
        use_rank = 1 if mode == 'rank' else 0
        _vkCmdBindPipeline(cmd, _COMPUTE, p_idx.get((ndim, use_rank)))
        self._push5(cmd, slot, p_idx.pll, xe, bo, slots.buf, si,
                    4 * n_samples if use_rank else 4 * B)
        _vkCmdDispatch(cmd, groups, 1, 1)
        self._finish(slot, 'histogram', key, flags, op)
        slot.submit(op, wait=not knobs.async_dispatch())

    def _order_stats(self, tpb, x_encoded: Tensor, primal: Tensor, windows) -> tuple:
        """order_stats for prepare, cached per x contents (uid, version), basis
        addressing, primal shape and windows; ``windows`` () for the change
        counts alone."""
        ndim = len(tpb)
        key = (x_encoded.uid, x_encoded.version, tuple(primal.shape[:ndim]),
               tuple([(b.stride, b.table.uid, b.table.version) for b in tpb]), tuple(windows))
        cache = self._order_cache
        got = cache.get(key)
        if got is not None:
            cache.move_to_end(key)
            return got
        n = x_encoded.shape[0]
        starts = window_starts(n, windows[-1], ORDER_STARTS) if windows else ()
        got = self.order_stats(tpb, x_encoded, primal.shape, tuple(windows), starts)
        cache[key] = got
        if len(cache) > ORDER_CACHE_MAX:
            cache.popitem(last=False)
        return got

    def _adjoint_cap(self, tpb, x_encoded, primal, wg_size, chunk, combos, n_channels,
                     cluster_add) -> int:
        """Most adjoint workgroups (x times y), 0 for the natural grid: the
        residency knobs.adjoint_residency picks from the working set of
        k x SMs chunks per candidate k. Needs the SM count, the L2 size and
        a key space of at most ORDER_MAX_KEYS (the order maps)."""
        sm, l2 = self.dev.sm_count, self.l2_bytes
        env = knobs.residency_override()
        if env is not None:
            return env * max(0, sm)
        if sm <= 0 or l2 <= 0:
            return 0
        # The working set is at most the whole primal: when that fits, the
        # natural grid needs no measurement.
        cells = math.prod(int(e) for e in primal.shape[:len(tpb)])
        if cells * 4 * n_channels <= knobs.residency_limit(l2, combos):
            return 0
        keys = math.prod(b.table.shape[0] * int(e) for b, e in zip(tpb, primal.shape))
        if keys > ORDER_MAX_KEYS:
            return 0
        steps = knobs.residency_steps(wg_size)
        _, _, _, ws = self._order_stats(tpb, x_encoded, primal, [k * sm * chunk for k in steps])
        touched = ws.mean(axis=0)
        k = knobs.adjoint_residency({s: c * 4 * n_channels for s, c in zip(steps, touched)},
                                    combos, l2, per_lane=not cluster_add)
        return k * sm

    def order_stats(self, tpb, x_encoded: Tensor, primal_shape, windows, starts):
        """Device side of gsvk.order_stats (validated inputs): ``(pairs,
        changes, distinct, working_set)``, the last two ``(len(starts),
        len(windows))`` arrays of counts. docs/ORDER.md §5.

        No Device transfer: prepare runs this under the device lock, and a
        transfer takes ``_xfer_lock``, which comes first. The tables are
        copied and the counts read back by the recordings themselves."""
        op = 'order_stats'
        o = self.order_slots
        p_changes, p_mark, p_dilate, p_hist = o['changes'], o['mark'], o['dilate'], o['hist']
        dev = self.dev
        ndim, n = len(tpb), x_encoded.shape[0]
        pext = [int(e) for e in primal_shape[:ndim]]
        tables = [b.table for b in tpb]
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
        sets: dict = {}   # bindings -> descriptor set, per recording (no push descriptors)

        def bind(cmd, pll, b0, b2):
            if self.push_descriptor is not None:
                self._push5(cmd, slot, pll, b0, tb, b2, tb)
                return
            k = (handle_value(b0), handle_value(b2))
            ds = sets.get(k)
            if ds is None:
                ds = sets[k] = self._order_sets[len(sets)]
                d0, d1, d2, d3, _ = slot.dbi_items
                d0.buffer, d1.buffer, d2.buffer, d3.buffer = b0, tb, b2, tb
                for w in slot.writes:
                    w.dstSet = ds
                _vkUpdateDescriptorSets(dev.device, 5, slot.writes, 0, None)
            _vkCmdBindDescriptorSets(cmd, _COMPUTE, pll, 0, 1, ds.ptr, 0, None)

        def hist_groups(total: int) -> int:
            return max(1, min(-(-total // (LOCAL_SIZE_X * 16)), 1024))

        def submit(record) -> np.ndarray:
            slot.write_meta(meta)
            sets.clear()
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
                _vkCmdDispatch(cmd, self._check_groups(-(-(n - 1) // LOCAL_SIZE_X), op), 1, 1)

        def window(cmd, start):
            _vkCmdFillBuffer(cmd, key_map, 0, 4 * keys, 0xFFFFFFFF)
            _vkCmdFillBuffer(cmd, rb, 8, 8 * ORDER_MAX_LEVELS, 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
            marked = min(windows[-1], n - start)
            _vkCmdBindPipeline(cmd, _COMPUTE, p_mark.get())
            bind(cmd, p_mark.pll, xe, key_map)
            _vkCmdDispatch(cmd, self._check_groups(-(-marked // LOCAL_SIZE_X), op), 1, 1)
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
        counts' readback buffer; made on first use with the counts' buffer,
        and the descriptor sets when there are no push descriptors."""
        if self._order_slot is None:
            dev = self.dev
            slot = RingSlot(dev, self.cmd_pool, ORDER_META_INTS, 5, 0)
            slot.preset(_ENCODE_BINDINGS, 4)
            nbytes = 4 * ORDER_RESULT_INTS
            self._order_result = dev.create_device_local(
                nbytes, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
            self._order_readback = dev.create_host_visible(
                nbytes, vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, *_READBACK_FLAGS)
            if self.push_descriptor is None:
                dsai = vk.VkDescriptorSetAllocateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    descriptorPool=self.desc_pool, descriptorSetCount=1,
                    pSetLayouts=self.order_slots['changes'].dsl.ptr)
                for _ in range(ORDER_SETS):
                    ds = vk.VkDescriptorSet()
                    check(vk.vkAllocateDescriptorSets(dev.device, dsai.ref, ds.ref),
                          'vkAllocateDescriptorSets')
                    self._order_sets.append(ds)
            self._order_slot = slot
        return self._order_slot, self._order_readback[2][:4 * ORDER_RESULT_INTS].view(np.int32)

    def permute(self, src: Tensor, dst: Tensor, sample_indices: Tensor, lanes: int,
                inverse: bool) -> None:
        """inverse=False: dst[i] = src[si[i]] (gather); True: dst[si[i]] = src[i].
        ``lanes`` = 4-byte elements per row (validate_permute_inputs)."""
        op = 'unpermute' if inverse else 'permute'
        pslot = self._require(op)
        n_samples = src.shape[0]
        if n_samples == 0:
            return
        if lanes <= 0:
            raise InvalidError(f'{op}: zero-width rows')
        groups = self._check_groups(-(-(n_samples * lanes) // LOCAL_SIZE_X), op)

        key = (inverse, src.uid, dst.uid, sample_indices.uid)
        slot, hit = self._claim_enc('permute', key, op, (src, dst, sample_indices))
        _bump(dst)
        if not hit:
            slot.write_meta(self._encode_meta(n_samples, stride=lanes))
            pipe = pslot.get()
            cmd = slot.cmd
            flags = slot.begin(op)
            _vkCmdBindPipeline(cmd, _COMPUTE, pipe)
            self._push5(cmd, slot, pslot.pll, src.buffer, sample_indices.buffer, dst.buffer,
                        src.buffer)
            _vkCmdDispatch(cmd, groups, 1, 1)
            self._finish(slot, 'permute', key, flags, op)
        slot.submit(op, wait=not knobs.async_dispatch())

    # ---- lifecycle -------------------------------------------------------------

    def wait_idle(self) -> None:
        """Drain every submission on the device, keeping recordings.

        Every submission (kernel and transfer) waits on the previous timeline
        value and signals the next, so reaching ``last_signal`` means all of
        them retired; vkDeviceWaitIdle adds nothing. Recordings stay valid:
        signatures key on per-allocation tensor uids and freed tensors are
        rejected before recording, so none can replay against a freed tensor.
        """
        self.dev.wait_idle()
        self.collect_timestamps()

    def collect_timestamps(self) -> None:
        """Read the timestamps of every retired apply, gather or scatter still
        holding them."""
        done = self.dev.completed_value()
        ring = self.apply_ring + (self.prog.ring if self.prog is not None else [])
        for s in sorted(ring, key=lambda s: s.signal_value):
            if s.ts_pending is not None and s.signal_value <= done:
                self._read_ts(s)

    def release(self) -> None:
        d = self.dev.device
        self.dev.flush('release')
        vk.vkDeviceWaitIdle(d)
        self.released = True
        for cap in list(self._captures):    # their command buffers go with the pool
            cap._kernel_released()
        self._capture_spares.clear()
        for ring in (self.apply_ring, *self.enc_rings.values()):
            for s in ring:
                s.destroy()
        for c in self._concat.values():
            self.dev.destroy_buffer(c.buf, c.mem)
        self._concat.clear()
        for sc in (self.hist_cursors, self.hist_rank, self.hist_partials, *self.order_maps,
                   self.order_tables, self.apply_queue):
            sc.destroy()
        if self._order_slot is not None:
            self._order_slot.destroy()
            self.dev.destroy_buffer(*self._order_result)
            self.dev.destroy_buffer(*self._order_readback[:2])
        if self.prog is not None:
            self.prog.release()
        if self.map is not None:
            self.map.release()
        self.adj_slot.destroy()     # shares fwd_slot's layouts: destroy it first
        self.fwd_slot.destroy()
        for p in self.encode_slots.values():
            p.destroy()
        for p in reversed(self.order_slots.values()):   # the first owns the layouts
            p.destroy()
        _save_pipeline_cache(self.dev, self.pipeline_cache)
        if self.pipeline_cache:
            vk.vkDestroyPipelineCache(d, self.pipeline_cache, None)
        if self.ts_supported:
            vk.vkDestroyQueryPool(d, self.query_pool, None)
        if self.desc_pool:
            vk.vkDestroyDescriptorPool(d, self.desc_pool, None)
        vk.vkDestroyCommandPool(d, self.cmd_pool, None)


# ---------------------------------------------------------------------------
# Kernel access
# ---------------------------------------------------------------------------

def kernel_for(dev: Device) -> Kernel:
    """The device's kernel cache, built on first use."""
    k = dev.kernel
    if k is None:
        with dev._lock:
            if dev.kernel is None:
                dev.kernel = Kernel(dev)
            k = dev.kernel
    return k
