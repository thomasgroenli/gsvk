"""Device side of gsvk.Gather and gsvk.Scatter (gsvk/gather.py): one
ProgKernel per device (``Kernel.prog``), made on first use, with what only
the programmable kernels need:

- the modules: the gather's one build, and the scatter's build the device's
  subgroup support allows (_grp, plain or _nosg, with _af where float
  atomics exist), each program's pipelines spliced from them;
- the device limits their launch planning reads (gsvk/_launch.py);
- the recording ring, the chunk queue's counters and the GPU timestamps
  (GSVK_DEBUG, the benches);
- order statistics for the scatter's launch rules, cached (CLUSTER_ADD,
  residency: docs/ORDER.md §4).

The pipelines use push descriptors only, like every gsvk kernel.
"""

from __future__ import annotations

import collections
import ctypes
import hashlib
import logging
import math
import sys

import volkano as vk

from . import _spirv, knobs
from ._abi import (
    _PROG_BINDINGS,
    ORDER_MAX_KEYS,
    PROG_META_BINDING,
    PROG_CALL_SPEC_IDS,
    PROG_META_INTS,
    PROG_SPEC,
    PROG_SPEC_IDS,
    QUEUE_ROWS,
)
from ._encode import require_push_descriptor
from ._orderkernel import order_kernel_for
from ._pipeline import PipelineSlot, _load_spv, required_subgroup_ops, strip_nan_preserve
from ._ring import RingSlot, _Scratch
from ._vk import void_ptr
from .device import Tensor
from .order import window_starts

log = logging.getLogger('gsvk')

PROG_RECORDINGS = 16     # Gather / Scatter recordings kept (key-indexed LRU)
#: Validated-call and prepared-call cache sizes (cleared when full).
PREP_CACHE_MAX = 256
ORDER_CACHE_MAX = 64     # order statistics kept for the launch rules
ORDER_STARTS = 4         # window starts per measurement


def _subgroup_props(dev) -> tuple[int, int]:
    """(subgroupSize, subgroup ops supported on compute; 0 if compute has
    none). TUNING §1.11."""
    sg = vk.VkPhysicalDeviceSubgroupProperties(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES)
    p2 = vk.VkPhysicalDeviceProperties2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                        pNext=void_ptr(sg))
    vk.vkGetPhysicalDeviceProperties2(dev.phys, p2.ref)
    compute = bool(int(sg.supportedStages) & vk.VK_SHADER_STAGE_COMPUTE_BIT)
    return int(sg.subgroupSize), int(sg.supportedOperations) if compute else 0


class ProgKernel:
    """The programmable kernels' device state (module docstring)."""

    def __init__(self, k):
        require_push_descriptor(k, 'gsvk.Gather / Scatter')
        dev = k.dev
        self.k, self.dev = k, dev
        props = dev.props
        limits = props.limits

        # The gather declares no subgroup or atomic capability, so one build
        # serves every device. Loading a module whose capabilities the device
        # lacks is invalid even if CLUSTER_ADD=0 strips the code, so the
        # scatter's build is chosen by the subgroup ops it declares: _grp
        # (grouped scatter, adds shuffle + ballot), plain, or _nosg (none);
        # _af where float atomics exist.
        self.use_atomic_float = dev.has_atomic_float and not knobs.force_cas()
        base = 'scatter_af' if self.use_atomic_float else 'scatter'
        self.subgroup_size, supported = _subgroup_props(dev)
        if knobs.force_no_subgroup():
            supported = 0
        names = [base, base + '_nosg']
        if knobs.group_reduce(dev.type):
            names.insert(0, base + '_grp')
        for name in names:
            need = required_subgroup_ops(_load_spv(name))
            if need & supported == need:
                break
        self.scatter_spv_name = name
        self.group_reduce = name.endswith('_grp')
        self.subgroup_caps_ok = not name.endswith('_nosg')
        self.cluster_add_ok = (self.subgroup_caps_ok
                               and knobs.cluster_add_allowed(self.group_reduce, int(props.vendorID)))
        if not self.subgroup_caps_ok:
            log.warning('[gsvk] device %d: subgroup ops %#x not all supported on compute; '
                        'CLUSTER_ADD disabled, the scatter uses plain per-lane atomics.',
                        dev.index, required_subgroup_ops(_load_spv(base)))
        elif not self.cluster_add_ok:
            log.warning('[gsvk] device %d: CLUSTER_ADD off for %s: its subgroupMin / '
                        'subgroupMax address probe is miscompiled on NVIDIA (§1.11)',
                        dev.index, name)
        self.max_group_y = int(limits.maxComputeWorkGroupCount[1])
        self.max_wg_invocations = int(limits.maxComputeWorkGroupInvocations)
        self.max_wg_size_x = int(limits.maxComputeWorkGroupSize[0])
        self.max_smem_bytes = int(limits.maxComputeSharedMemorySize)
        self.l2_bytes = knobs.l2_bytes(dev.name)   # residency; 0 = unknown

        self.stats = stats = k.stats_fns
        # The modules run IEEE-exact where the device allows it
        # (prog_common.glsl); elsewhere the mode is stripped. A
        # module's program stubs are spliced per program (program()); this
        # slot only owns the layouts every program's slot shares.
        spv = lambda name: (_load_spv(name) if dev.nan_preserve32
                            else strip_nan_preserve(_load_spv(name)))
        self.base = {'gather': spv('gather'), 'scatter': spv(self.scatter_spv_name)}
        self.layout = PipelineSlot(dev, 'gather', _PROG_BINDINGS, True, k.pipeline_cache,
                                   stats, spv=self.base['gather'], spec_ids=PROG_SPEC_IDS)
        self.programs: dict[bytes, PipelineSlot] = {}
        # Recordings (a key-indexed LRU), each with its meta UBO. Slot i
        # owns timestamp queries 2i, 2i + 1 of query_pool.
        self.ring = [RingSlot(dev, k.cmd_pool, PROG_META_INTS, len(_PROG_BINDINGS), i)
                     for i in range(PROG_RECORDINGS)]
        for s in self.ring:
            s.preset(_PROG_BINDINGS, PROG_META_BINDING)
        self.index: dict = {}
        # The chunk queue's counters (QUEUE), one per grid row, zeroed by
        # each recording that uses them.
        self.chunk_queue = _Scratch(dev)
        self.chunk_queue.ensure(4 * QUEUE_ROWS)
        self._order_cache: collections.OrderedDict = collections.OrderedDict()

        # GPU timestamps around each recording (TUNING §5, GSVK_DEBUG): 2 per
        # ring slot. ``timestamps`` turns them on (a bench sets it), and a
        # retired call's time joins ``gpu_times``.
        self.ts_period_ns = float(limits.timestampPeriod)
        self.query_pool = vk.VkQueryPool()
        self.ts_supported = False
        n = vk.uint32()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, n.ref, None)
        qfp = (vk.VkQueueFamilyProperties * n.value)()
        vk.vkGetPhysicalDeviceQueueFamilyProperties(dev.phys, n.ref, qfp)
        if int(qfp[dev.queue_family].timestampValidBits) > 0:
            qpci = vk.VkQueryPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                            queryType=vk.VK_QUERY_TYPE_TIMESTAMP,
                                            queryCount=2 * PROG_RECORDINGS)
            if vk.vkCreateQueryPool(dev.device, qpci.ref, None,
                                    self.query_pool.ref) is vk.VK_SUCCESS:
                self.ts_supported = True
        self._ts = (ctypes.c_uint64 * 2)()
        self.timestamps = self.ts_supported and knobs.debug_enabled()
        self.gpu_times = collections.deque(maxlen=1 << 16)  # (adjoint, ndim, n, slot, gpu_ns)

        #: The latest call's prep (its variant, grid): benches and tests read it.
        self.last_prep = None
        #: Prepared calls of Gather / Scatter (validated call identity -> prep).
        self.preps: dict = {}
        #: The calls as passed (gsvk/_launch.py call_key) -> [prep, the
        #: device's free epoch when validated]: a repeated call skips validation.
        self.calls: dict = {}

    def program(self, kind: str, fixed: dict, **tapes) -> PipelineSlot:
        """The pipeline slot of a program: module ``kind`` ('gather' or
        'scatter') with its stubs replaced by the tapes and the spec
        constants it fixes (``fixed``, by field) made constants
        (gsvk/_spirv.py splice, bake), one slot per distinct module, sharing
        the layout slot's layouts; its pipelines take the call's spec
        constants (PROG_CALL_SPEC_IDS)."""
        ids = dict(PROG_SPEC)
        spv = _spirv.bake(_spirv.splice(self.base[kind], **tapes),
                          {ids[f]: v for f, v in fixed.items()})
        key = hashlib.sha1(spv).digest()
        slot = self.programs.get(key)
        if slot is None:
            name = 'gather' if kind == 'gather' else self.scatter_spv_name
            slot = self.programs[key] = PipelineSlot(
                self.dev, name, _PROG_BINDINGS, True, self.k.pipeline_cache, self.stats,
                spv=spv, spec_ids=PROG_CALL_SPEC_IDS, layout_of=self.layout)
        return slot

    # ---- order statistics for the launch rules -----------------------------------------

    def order_stats(self, tpb, x_encoded: Tensor, primal: Tensor, windows) -> tuple:
        """gsvk.order_stats for the launch rules, cached per x contents (uid,
        version), basis addressing, primal shape and windows; ``windows`` ()
        for the change counts alone."""
        ndim = len(tpb)
        key = (x_encoded.uid, x_encoded.version, tuple(primal.shape[:ndim]),
               tuple([(b.stride, b.order) if b.table is None else
                      (b.stride, b.table.uid, b.table.version) for b in tpb]), tuple(windows))
        cache = self._order_cache
        got = cache.get(key)
        if got is not None:
            cache.move_to_end(key)
            return got
        n = x_encoded.shape[0]
        starts = window_starts(n, windows[-1], ORDER_STARTS) if windows else ()
        got = order_kernel_for(self.k).order_stats(tpb, x_encoded, primal.shape, tuple(windows),
                                                   starts)
        cache[key] = got
        if len(cache) > ORDER_CACHE_MAX:
            cache.popitem(last=False)
        return got

    def adjoint_cap(self, tpb, x_encoded, primal, wg_size, chunk, combos, n_channels,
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
        keys = math.prod((1 if b.table is None else b.table.shape[0]) * int(e)
                         for b, e in zip(tpb, primal.shape))
        if keys > ORDER_MAX_KEYS:
            return 0
        steps = knobs.residency_steps(wg_size)
        _, _, _, ws = self.order_stats(tpb, x_encoded, primal, [k * sm * chunk for k in steps])
        touched = ws.mean(axis=0)
        k = knobs.adjoint_residency({s: c * 4 * n_channels for s, c in zip(steps, touched)},
                                    combos, l2, per_lane=not cluster_add)
        return k * sm

    # ---- timestamps ------------------------------------------------------------------

    def _read_ts(self, slot: RingSlot) -> None:
        """Read a retired gather or scatter submission's timestamps. Only
        valid once the slot's signal has been waited on: until the recorded
        vkCmdResetQueryPool executes, the queries still hold the previous
        submission's values."""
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
            what = 'scatter' if adjoint else 'gather '
            print(f'[gsvk] {what}  GPU={gpu_ns / 1000.0:7.2f} us  (adjoint={int(adjoint)} '
                  f'ndim={ndim} n={n_samples} slot={idx})', file=sys.stderr)

    def collect_timestamps(self) -> None:
        """Read the timestamps of every retired call still holding them."""
        done = self.dev._completed_value()
        for s in sorted(self.ring, key=lambda s: s.signal_value):
            if s.ts_pending is not None and s.signal_value <= done:
                self._read_ts(s)

    def release(self) -> None:
        for s in self.ring:
            s.destroy()
        self.index.clear()
        self.preps.clear()
        self.calls.clear()
        self.chunk_queue.destroy()
        for slot in self.programs.values():
            slot.destroy()          # share the layout slot's layouts: destroy them first
        self.programs.clear()
        self.layout.destroy()
        if self.ts_supported:
            vk.vkDestroyQueryPool(self.dev.device, self.query_pool, None)


def prog_kernel_for(k) -> ProgKernel:
    pk = k.prog
    if pk is None:
        pk = k.prog = ProgKernel(k)
    return pk
