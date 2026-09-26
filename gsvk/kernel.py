"""The tuned Vulkan spline kernel — port of gs/src/kernel_vulkan_tuned.c.

Same numerical contract as the C kernel (``gsvk.reference`` is the
oracle); the shaders are the C kernel's GLSL, unmodified. Host
structure mirrors the C file section by section:

  - One :class:`Kernel` per :class:`~gsvk.device.Device` (the C
    ``device_cache``), built on first use and torn down by ``release``.
  - Per-shader :class:`PipelineSlot`: descriptor-set layout, pipeline
    layout and shader module built once; variant pipelines compiled
    lazily per spec-constant tuple and kept for the slot's lifetime.
  - Recording caches: APPLY_RECORDINGS :class:`RingSlot` for apply and
    RING_SIZE per encode-family op, each a key-indexed LRU. A slot owns a
    cmd buffer, a persistently-mapped meta UBO and scratch for the
    histogram passes; a call whose key is cached resubmits that slot's cmd
    buffer as-is (Kernel._claim).
  - Concat cache: for ndim > 1 the per-dim coefficients / tables / knot
    vectors are concatenated into one buffer per source set (:class:`_Concat`),
    refilled only when a source tensor's version changes.

Tuning defaults, driver quirks, env knobs and the extension matrix are
in docs/TUNING.md; comments below point at its section numbers.
"""

from __future__ import annotations

import collections
import ctypes
import itertools
import logging
import os
import sys
from importlib.resources import files

import numpy as np
import volkano as vk
from volkano.cbase import Pointer

from . import knobs
from ._vk import (UINT64_MAX, check, cstr, device_command, handle_value,
                  instance_command, void_ptr)
from .basis import bucket_count
from .device import Device, Tensor
from .errors import InvalidError
from .validate import (MAX_NDIM, validate_apply_inputs, validate_encode_inputs,
                       validate_histogram_inputs, validate_permute_inputs)

log = logging.getLogger('gsvk')

LOCAL_SIZE_X = 256   # encode-family shaders' local_size_x
RING_SIZE = 4        # recordings kept per encode-family op (encode, histogram, permute)
APPLY_RECORDINGS = 8  # apply recordings kept (key-indexed LRU)
CONCAT_ENTRIES = 8   # concatenated source sets kept (LRU)
SCAN_TILE = 4096     # MUST equal SCAN_TILE in kernel_scan*_tuned.comp.glsl
HIST_SMEM_SAMPLES_PER_WG = 4096   # shared-memory count: samples per workgroup (grid stride)

INT32_MAX = 0x7FFFFFFF

#: kernel_apply_tuned spec-constant ids 0..12, in the order of Kernel.last_apply_spec.
APPLY_SPEC_FIELDS = ('ndim', 'max_cached_ch', 'tile_k', 'wg_size', 'smem_floats',
                     'max_register_ch', 'cluster_add', 'table_period', 'stride', 'degp1',
                     'identity_mask', 'adjoint', 'overwrite', 'coalesce_dual',
                     'combo_split0', 'combo_split1')

# Apply meta UBO (binding 5, std430): 4 scalars + 9 per-dim arrays. §1.7.
_APPLY_FIELDS = ('coef_period', 'order', 'degp1', 'stride', 'table_period',
                 'primal_extent', 'pstride', 'coef_offset', 'table_offset')
APPLY_META_INTS = 4 + len(_APPLY_FIELDS) * MAX_NDIM
_AM = {name: slice(4 + i * MAX_NDIM, 4 + (i + 1) * MAX_NDIM)
       for i, name in enumerate(_APPLY_FIELDS)}

# Encode-family meta UBO (binding 4): n_samples, B, n_channels, stride,
# n_knots[MAX_NDIM], kv_offset[MAX_NDIM].
ENCODE_META_INTS = 4 + 2 * MAX_NDIM
_EM_N_KNOTS = slice(4, 4 + MAX_NDIM)
_EM_KV_OFFSET = slice(4 + MAX_NDIM, 4 + 2 * MAX_NDIM)

_SSBO = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
_UBO = vk.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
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
_MB_TC2H = _memory_barrier(_AC_SW | _AC_TW, int(vk.VK_ACCESS_HOST_READ_BIT))  # -> host read (UMA)
_ONE_TIME = int(vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
_SIMULTANEOUS = int(vk.VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
_BEGIN = {f: _begin_info(f) for f in (0, _ONE_TIME, _SIMULTANEOUS)}


def _load_spv(name: str) -> bytes:
    return (files('gsvk') / 'shaders' / f'{name}.spv').read_bytes()


# OpCapability GroupNonUniform* (61..68) -> VkSubgroupFeatureFlagBits (bit i-61).
_SUBGROUP_CAPS = range(61, 69)


def required_subgroup_ops(spv: bytes) -> int:
    """VkSubgroupFeatureFlags a SPIR-V module needs: its GroupNonUniform*
    OpCapability words. Capabilities are module-wide, so a spec constant
    that dead-strips the subgroup code does not remove them."""
    words = memoryview(spv).cast('I')
    need, i = 0, 5
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xFFFF
        if op == 17:                       # OpCapability
            if words[i + 1] in _SUBGROUP_CAPS:
                need |= 1 << (words[i + 1] - 61)
        elif op not in (10, 11, 14):       # only extensions / imports / memory model precede
            break
        i += n
    return need


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _grow_capacity(need: int) -> int:
    return 1 << max(0, (need - 1).bit_length())


# ---------------------------------------------------------------------------
# Pipeline slots
# ---------------------------------------------------------------------------

def _create_dsl(dev: Device, types, push_descriptor: bool):
    b = (vk.VkDescriptorSetLayoutBinding * len(types))()
    for i, t in enumerate(types):
        b[i].binding = i
        b[i].descriptorType = t
        b[i].descriptorCount = 1
        b[i].stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT
    ci = vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        flags=vk.VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR if push_descriptor else 0,
        bindingCount=len(types), pBindings=b)
    dsl = vk.VkDescriptorSetLayout()
    check(vk.vkCreateDescriptorSetLayout(dev.device, ci.ref, None, dsl.ref),
          'vkCreateDescriptorSetLayout')
    return dsl


# Apply DSL: x, primal, dual, coefs, table (SSBO) + meta (UBO).
_APPLY_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _SSBO, _UBO)
# Encode-family DSL: 4 SSBO, meta UBO at 4, SSBO at 5 (unused slots dummy-bound).
_ENCODE_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _UBO, _SSBO)


class PipelineSlot:
    """Spec-const-independent resources plus a variant cache. §1.6."""

    def __init__(self, dev: Device, spv_name: str, bindings, push_descriptor: bool,
                 pipeline_cache, stats_fns=None, spv: bytes | None = None):
        self.dev = dev
        self.name = spv_name
        self.pipeline_cache = pipeline_cache
        # (vkGetPipelineExecutableProperties, ...Statistics) → capture and log
        # compile-time stats for every variant; see pipeline_stats_fns().
        self.stats_fns = stats_fns
        self.variants: dict[tuple, vk.VkPipeline] = {}
        self.dsl = _create_dsl(dev, bindings, push_descriptor)
        if spv is None:
            spv = _load_spv(spv_name)
        code = (ctypes.c_uint32 * (len(spv) // 4)).from_buffer_copy(spv)
        smci = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(spv),
            pCode=ctypes.cast(code, Pointer[vk.uint32]))
        self.sm = vk.VkShaderModule()
        check(vk.vkCreateShaderModule(dev.device, smci.ref, None, self.sm.ref),
              f'vkCreateShaderModule({spv_name})')
        plci = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=self.dsl.ptr)
        self.pll = vk.VkPipelineLayout()
        check(vk.vkCreatePipelineLayout(dev.device, plci.ref, None, self.pll.ref),
              f'vkCreatePipelineLayout({spv_name})')

    def get(self, spec: tuple = ()):
        """Pipeline for spec constants ``spec`` (constant_id order 0..n-1)."""
        pipe = self.variants.get(spec)
        if pipe is not None:
            return pipe
        si = None
        if spec:
            data = (ctypes.c_int32 * len(spec))(*spec)
            entries = (vk.VkSpecializationMapEntry * len(spec))()
            for i in range(len(spec)):
                entries[i].constantID = i
                entries[i].offset = 4 * i
                entries[i].size = 4
            si = vk.VkSpecializationInfo(mapEntryCount=len(spec), pMapEntries=entries,
                                         dataSize=4 * len(spec),
                                         pData=ctypes.cast(data, ctypes.c_void_p).value)
        stage = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=self.sm, pName=b'main',
            pSpecializationInfo=si.ptr if si is not None else None)
        cpci = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, stage=stage,
            layout=self.pll,
            flags=vk.VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR if self.stats_fns else 0)
        pipe = vk.VkPipeline()
        check(vk.vkCreateComputePipelines(self.dev.device, self.pipeline_cache, 1,
                                          cpci.ref, None, pipe.ref),
              f'vkCreateComputePipelines({self.name}, spec={spec})')
        self.variants[spec] = pipe
        if self.stats_fns and knobs.debug_enabled():
            for i, st in enumerate(self.stats(spec)):
                print(f'[vk_tuned] pipeline {self.name} spec={spec} exe={i}: '
                      + ', '.join(f'{k}={v}' for k, v in st.items()), file=sys.stderr)
        return pipe

    def stats(self, spec: tuple = ()) -> list[dict]:
        """Compile-time statistics of variant ``spec``, one dict per executable
        (NVIDIA: Register Count, Shared Memory Size incl. spill, Local Memory
        Size, Binary Size). Needs ``stats_fns``; no dispatch, no GPU time."""
        props, statistics = self.stats_fns
        pipe, d = self.get(spec), self.dev.device
        n = vk.uint32()
        pinfo = vk.VkPipelineInfoKHR(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, pipeline=pipe)
        props(d, pinfo.ref, n.ref, None)
        out = []
        for e in range(n.value):
            ei = vk.VkPipelineExecutableInfoKHR(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, pipeline=pipe,
                executableIndex=e)
            m = vk.uint32()
            statistics(d, ei.ref, m.ref, None)
            arr = (vk.VkPipelineExecutableStatisticKHR * m.value)()
            for i in range(m.value):
                arr[i].sType = vk.VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR
            statistics(d, ei.ref, m.ref, arr)
            st = {}
            for a in arr:
                v = a.value
                val = (bool(v.b32), int(v.i64), int(v.u64), float(v.f64))[int(a.format)]
                name = cstr(a.name)
                if name == 'Local Memory Size':
                    val &= 0xFFFFFFFF  # NVIDIA 595 puts a constant 16 in the high dword
                st[name] = val
            out.append(st)
        return out

    def destroy(self) -> None:
        d = self.dev.device
        for pipe in self.variants.values():
            vk.vkDestroyPipeline(d, pipe, None)
        self.variants.clear()
        vk.vkDestroyPipelineLayout(d, self.pll, None)
        vk.vkDestroyShaderModule(d, self.sm, None)
        vk.vkDestroyDescriptorSetLayout(d, self.dsl, None)


def pipeline_stats_fns(dev: Device):
    """The VK_KHR_pipeline_executable_properties entry points, or None."""
    if not dev.has_pipeline_stats:
        return None
    fns = (device_command(dev.device, 'vkGetPipelineExecutablePropertiesKHR'),
           device_command(dev.device, 'vkGetPipelineExecutableStatisticsKHR'))
    return fns if all(fns) else None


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

    def ensure(self, need: int) -> None:
        if need == 0 or need <= self.capacity:
            return
        if self.capacity:
            self.dev.retire_buffer(self.buf, self.mem)
        cap = _align_up(need, self.GRANULE)
        self.buf, self.mem = self.dev.create_device_local(
            cap, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        self.capacity = cap
        self.generation += 1

    def destroy(self) -> None:
        if self.capacity:
            self.dev.destroy_buffer(self.buf, self.mem)
        self.buf, self.mem, self.capacity = vk.VkBuffer(), vk.VkDeviceMemory(), 0


class RingSlot:
    """One cached recording and everything it owns. §1.6."""

    def __init__(self, dev: Device, pool, meta_ints: int, n_writes: int, index: int = 0):
        self.dev = dev
        self.index = index                      # timestamp queries 2*index, 2*index+1
        self.key = None                         # identity of the recording; None = empty
        self.last_use = 0                       # LRU tick
        self.simultaneous = False               # recorded with SIMULTANEOUS_USE
        self.cmd = dev.allocate_command_buffer(pool)
        self.cmd_handle = self.cmd.value   # raw handle for Device.enqueue
        self.ds = vk.VkDescriptorSet()          # non-push-descriptor apply path only
        self.signal_value = 0                   # 0 = never submitted
        self.ts_pending = None                  # (adjoint, ndim, n_samples, idx) awaiting readback
        self.meta_ubo, self.meta_mem, raw, _ = dev.create_host_visible(
            4 * meta_ints, vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
        self.meta_view = raw[:4 * meta_ints].view(np.int32)
        self.meta_bytes = 4 * meta_ints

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
        m.buffer, m.range = self.meta_ubo, self.meta_bytes

    def write_meta(self, meta: np.ndarray) -> None:
        # HOST_COHERENT: the submission is the host-write → device-read sync point.
        self.meta_view[:len(meta)] = meta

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


class _ApplyPrep:
    """An apply call's derived state (Kernel.prepare). No tensor references:
    run() takes the call's tensors, which the cache key identifies."""
    __slots__ = ('meta', 'lay', 'pipe', 'spec', 'groups', 'ndim', 'n_samples', 'adjoint',
                 'overwrite', 'rbase', 'concat_key', 'concat_offsets', 'concat_bytes', 'epoch')


#: Validated-call cache size per kernel (cleared when full).
PREP_CACHE_MAX = 256
_CA_REFUSED: set = set()  # (TILE_K, WG_SIZE) shapes already warned about


class _Concat:
    """Per-dim source tensors concatenated into one device buffer (the
    shaders take one coefficient, one table and one knot binding).

    Keyed by the sources' uids, so the fill copies never change: they are
    recorded once and resubmitted, ahead of the consumer, only when a
    source's version differs from what the buffer holds. The timeline
    orders the refill after every earlier reader.
    """
    __slots__ = ('id', 'buf', 'mem', 'cmd', 'cmd_handle', 'versions', 'signal',
                 'simultaneous')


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

        self.use_atomic_float = dev.has_atomic_float and not knobs.force_cas()
        base = 'kernel_apply_tuned_af' if self.use_atomic_float else 'kernel_apply_tuned'
        # Loading a module whose capabilities the device lacks is invalid even
        # if CLUSTER_ADD=0 strips the code, so the module is chosen by the
        # subgroup ops it declares: _grp (grouped adjoint scatter, adds
        # shuffle + ballot), plain, or _nosg (none).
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
        self.apply_spv_name = name
        self.group_reduce = name.endswith('_grp')
        self.subgroup_caps_ok = not name.endswith('_nosg')
        if not self.subgroup_caps_ok:
            log.warning('[vk_tuned] device %d: subgroup ops %#x not all supported on compute; '
                        'CLUSTER_ADD disabled, adjoint apply uses plain per-lane atomics.',
                        dev.index, required_subgroup_ops(_load_spv(base)))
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

        # Descriptor pool only for the non-push-descriptor apply path.
        self.desc_pool = vk.VkDescriptorPool()
        if not use_push:
            sizes = (vk.VkDescriptorPoolSize * 2)()
            sizes[0].type, sizes[0].descriptorCount = _SSBO, APPLY_RECORDINGS * 5 + 4
            sizes[1].type, sizes[1].descriptorCount = _UBO, APPLY_RECORDINGS
            dpci = vk.VkDescriptorPoolCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=APPLY_RECORDINGS,
                poolSizeCount=2, pPoolSizes=sizes)
            check(vk.vkCreateDescriptorPool(d, dpci.ref, None, self.desc_pool.ref),
                  'vkCreateDescriptorPool')

        self.pipeline_cache = _load_pipeline_cache(dev)
        stats_fns = pipeline_stats_fns(dev) if knobs.debug_enabled() else None

        self.apply_slot = PipelineSlot(
            dev, self.apply_spv_name, _APPLY_BINDINGS, use_push, self.pipeline_cache, stats_fns)

        # Encode/histogram/permute pipelines use push descriptors exclusively;
        # without the extension they stay unavailable (host fallback:
        # gsvk.reference.encode). §4.
        self.encode_slots: dict[str, PipelineSlot] = {}
        if use_push:
            for name in ('encode', 'count', 'scan', 'scan_reduce', 'scan_add',
                         'indices', 'permute', 'unpermute'):
                self.encode_slots[name] = PipelineSlot(
                    dev, f'kernel_{name}_tuned', _ENCODE_BINDINGS, True, self.pipeline_cache,
                    stats_fns)

        self.apply_ring = [RingSlot(dev, self.cmd_pool, APPLY_META_INTS, 6, i)
                           for i in range(APPLY_RECORDINGS)]
        self._apply_index: dict = {}   # recording key -> slot
        self.preps: dict = {}          # call identity -> _ApplyPrep (validated-call cache)
        self._tick = 0
        if not use_push:
            for s in self.apply_ring:
                dsai = vk.VkDescriptorSetAllocateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    descriptorPool=self.desc_pool, descriptorSetCount=1,
                    pSetLayouts=self.apply_slot.dsl.ptr)
                check(vk.vkAllocateDescriptorSets(d, dsai.ref, s.ds.ref),
                      'vkAllocateDescriptorSets')
        for s in self.apply_ring:
            s.preset(_APPLY_BINDINGS, 5)
        # Histogram scratch, shared by every histogram recording (P4).
        self.hist_cursors = _Scratch(dev)    # per-bucket cursors (indices, atomic mode)
        self.hist_rank = _Scratch(dev)       # per-sample rank (rank mode)
        self.hist_partials = _Scratch(dev)   # per-tile sums of the 3-pass scan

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

        # Timestamp query pool: 2 per apply slot. §5 (GS_VK_TUNED_DEBUG).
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
                                            queryCount=2 * APPLY_RECORDINGS)
            if vk.vkCreateQueryPool(d, qpci.ref, None, self.query_pool.ref) is vk.VK_SUCCESS:
                self.ts_supported = True
        self._ts = (ctypes.c_uint64 * 2)()
        # Timestamps on/off (re-records on change: do_ts is in the signature);
        # stderr print stays tied to the env knob. Bench reads gpu_times.
        self.timestamps = self.ts_supported and knobs.debug_enabled()
        self.gpu_times = collections.deque(maxlen=1 << 16)  # (adjoint, ndim, n, slot, gpu_ns)
        self.last_apply_spec: tuple = ()  # spec tuple of the latest apply (bench provenance)

        self._concat: collections.OrderedDict = collections.OrderedDict()
        self._concat_cmds = [dev.allocate_command_buffer(self.cmd_pool)
                             for _ in range(CONCAT_ENTRIES)]
        self._concat_ids = itertools.count(1)

        # Reusable scratch for apply metas and recorded copy regions.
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

    def _check_apply_resources(self, spec: tuple) -> None:
        """A variant must fit the device's workgroup and shared-memory limits.
        Knob overrides can exceed them (MAX_CACHED_CH=64 with WG_SIZE=256
        needs 120 KiB), and the driver then fails or hangs instead of
        refusing the pipeline."""
        _, max_cached_ch, tile_k, wg_size, smem_floats, max_register_ch = spec[:6]
        coalesce = spec[13] if len(spec) > 13 else 0
        split = spec[14] * spec[15] if len(spec) > 15 else 1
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

    def _claim(self, ring, index: dict, key, op: str):
        """The recording for ``key`` in ``ring`` (a key-indexed LRU); returns
        ``(slot, hit)``.

        Hit: the slot already holds key's recording and is resubmitted as-is.
        A hit writes no meta or descriptors, so a recording made with
        SIMULTANEOUS_USE may be resubmitted while its previous run is still
        pending; the timeline orders the GPU side. Otherwise (sync
        recordings, or timestamps still to be read) it waits first.
        Miss: the least-recently-used slot that has retired is cleared for
        re-recording (known completed value first, then one counter read;
        only if every slot is in flight does it wait for the LRU one).
        """
        self._tick += 1
        dev = self.dev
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

    @staticmethod
    def _forget(slot: RingSlot, index: dict) -> None:
        """Drop ``slot``'s recording from the cache (before any slot mutation)."""
        if slot.key is not None and index.get(slot.key) is slot:
            del index[slot.key]
        slot.key = None

    @staticmethod
    def _commit(slot: RingSlot, index: dict, key, flags: int) -> None:
        """``slot`` now holds a complete recording for ``key``."""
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
            print(f'[vk_tuned] apply  GPU={gpu_ns / 1000.0:7.2f} us  (adjoint={int(adjoint)} '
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
        if c.versions != versions:
            dev = self.dev
            if c.signal > dev.completed and not c.simultaneous:
                dev.wait_value(c.signal, f'{op}: concat refill')
            c.signal = dev.enqueue(c.cmd_handle, f'{op}: concat fill', check_idle=False)
            c.versions = versions
        return c

    def _new_concat(self, key, parts, nbytes: int, op: str) -> _Concat:
        dev = self.dev
        if len(self._concat) >= CONCAT_ENTRIES:
            _, old = self._concat.popitem(last=False)
            if old.signal > dev.completed:  # its fill cmd buffer is reused below
                dev.wait_value(old.signal, f'{op}: concat evict')
            dev.retire_buffer(old.buf, old.mem)
            cmd = old.cmd
        else:
            cmd = self._concat_cmds.pop()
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
        c.versions, c.signal, c.simultaneous = None, 0, flags == _SIMULTANEOUS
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
        meta = np.zeros(APPLY_META_INTS, np.int32)
        meta[0], meta[1], meta[3] = n_samples, n_channels, 1 if adjoint else 0
        num_combos = 1
        for d, b in enumerate(tpb):
            cp, order, degp1 = b.coefficients.shape
            meta[_AM['coef_period'].start + d] = cp
            meta[_AM['order'].start + d] = order
            meta[_AM['degp1'].start + d] = degp1
            meta[_AM['stride'].start + d] = b.stride
            meta[_AM['table_period'].start + d] = b.table.shape[0]
            meta[_AM['primal_extent'].start + d] = primal.shape[d]
            meta[_AM['pstride'].start + d] = primal.strides[d]
            if ndim > 1:
                meta[_AM['coef_offset'].start + d] = lay.coef_offsets[d]
                meta[_AM['table_offset'].start + d] = lay.table_offsets[d]
            num_combos *= order
        meta[2] = num_combos

        tile_k = knobs.tile_k_value(ndim)
        smem_floats = knobs.smem_floats_for_call(0, lay.coef_floats, self.max_smem_floats_per_wg)
        max_cached_ch, max_register_ch = knobs.channel_tier(n_channels, ndim,
                                                            self.dev.type == 'cpu')
        wg_size = knobs.wg_size_value(ndim, adjoint, max_register_ch >= max_cached_ch)
        cluster_add = knobs.cluster_add_env_decision(n_channels)
        if cluster_add is None:
            cluster_add = (knobs.cluster_add_default(n_channels, n_samples, primal.shape[:ndim],
                                                     self.group_reduce, self.subgroup_size)
                           if adjoint else 0)
        if not (adjoint and self.subgroup_caps_ok):
            cluster_add = 0
        elif cluster_add and not knobs.cluster_add_allowed(tile_k, wg_size):
            cluster_add = 0
            if (tile_k, wg_size) not in _CA_REFUSED:
                _CA_REFUSED.add((tile_k, wg_size))
                log.warning('[vk_tuned] CLUSTER_ADD off at TILE_K=%d, WG_SIZE=%d: the adjoint '
                            'scatter is only trusted at TILE_K 1, or 2 with WG <= 128 (§1.11)',
                            tile_k, wg_size)
        # v5-addressing fold (spec ids 7, 8): bake a table_period / stride
        # shared by every dim; 0 / INT32_MAX select the general UBO path.
        periods = {b.table.shape[0] for b in tpb}
        strides = {b.stride for b in tpb}
        spec_table_period = periods.pop() if len(periods) == 1 else 0
        spec_stride = strides.pop() if len(strides) == 1 else INT32_MAX
        # Spec id 9: a polynomial degree shared by every dim unrolls Horner.
        degp1s = {b.coefficients.shape[2] for b in tpb}
        spec_degp1 = degp1s.pop() if len(degp1s) == 1 else 0
        # Spec id 10: dims whose table is the shared identity table (tagged
        # and read-only, so the mask cannot go stale) skip the table load.
        identity_mask = sum(1 << d for d, b in enumerate(tpb) if b.table.identity)

        coalesce = knobs.coalesce_dual(n_channels, ndim, adjoint, max_cached_ch,
                                       max_register_ch, self.dev.type == 'cpu')
        cs0, cs1 = knobs.combo_split(ndim, adjoint, n_samples, [b.coefficients.shape[1] for b in tpb],
                                     tile_k, wg_size, max_cached_ch, max_register_ch,
                                     self.dev.type == 'cpu')
        spec = (ndim, max_cached_ch, tile_k, wg_size, smem_floats, max_register_ch,
                cluster_add, spec_table_period, spec_stride, spec_degp1, identity_mask,
                int(bool(adjoint)), int(not accumulate and not adjoint), coalesce, cs0, cs1)
        if spec not in self.apply_slot.variants:
            self._check_apply_resources(spec)
        pipe = self.apply_slot.get(spec)
        chunk = wg_size // (cs0 * cs1) * tile_k   # samples per workgroup per grid step

        prep = _ApplyPrep()
        prep.meta, prep.lay, prep.pipe, prep.spec = meta, lay, pipe, spec
        group_x = min(-(-n_samples // chunk), knobs.max_workgroups(), self.max_group_x)
        # Channel chunks across gl_WorkGroupID.y when the samples alone leave
        # the GPU underfilled (small n, many channels).
        group_y = min(knobs.chunk_split(n_channels, max_cached_ch, group_x, self.dev.type == 'cpu'),
                      self.max_group_y)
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
        do_ts = self.timestamps
        if prep.ndim > 1:
            srcs = [b.coefficients for b in tpb] + [b.table for b in tpb]
            lay.concat = self._concat_for(prep.concat_key, list(zip(srcs, prep.concat_offsets)),
                                          prep.concat_bytes, op)
            key = (prep.rbase, lay.concat.id, do_ts)
        else:
            key = (prep.rbase, do_ts)
        self.last_apply_spec = prep.spec
        index = self._apply_index
        slot, hit = self._claim(self.apply_ring, index, key, op)
        adjoint = prep.adjoint
        out = primal if adjoint else dual
        # Forward overwrite is spec constant 12 (no fill); the adjoint scatters
        # with atomics, so its output is cleared by a fill in the recording.
        fill = (out.buffer, out.nbytes) if (prep.overwrite and adjoint) else None

        # The profiled dispatch is this call's apply (it accumulates);
        # dispatching again would add the contribution twice.
        if self.perf is not None and self.perf.maybe_profile(
                self, slot, tpb, x_encoded, primal, dual, adjoint, prep.meta, prep.pipe,
                prep.groups, lay, fill):
            out.version += 1
            return

        if not hit:
            slot.write_meta(prep.meta)
            self._fill_apply_writes(slot, tpb, x_encoded, primal, dual, lay)
            if self.push_descriptor is None:
                _vkUpdateDescriptorSets(dev.device, 6, slot.writes, 0, None)
            cmd = slot.cmd
            flags = _record_flags()
            _begin(cmd, op, flags)  # re-submittable on cache hits
            ts_lo = 2 * slot.index
            if do_ts:
                _vkCmdResetQueryPool(cmd, self.query_pool, ts_lo, 2)
                _vkCmdWriteTimestamp(cmd, _ST_TOP, self.query_pool, ts_lo)
            self._record_apply_body(cmd, slot, tpb, prep.pipe, prep.groups, lay, fill)
            if do_ts:
                _vkCmdWriteTimestamp(cmd, _ST_BOTTOM, self.query_pool, ts_lo + 1)
            _end(cmd, op, self.dev.uma)
            self._commit(slot, index, key, flags)

        sync = not knobs.async_dispatch()
        out.version += 1
        slot.submit(op, wait=sync)
        if do_ts:  # read when the slot is reclaimed, or by wait_idle
            slot.ts_pending = (adjoint, prep.ndim, prep.n_samples)

    def _fill_apply_writes(self, slot, tpb, x_encoded, primal, dual, lay) -> None:
        """Bindings 0..4 (types and the meta binding 5 are preset)."""
        d0, d1, d2, d3, d4, _ = slot.dbi_items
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

    def _record_apply_body(self, cmd, slot, tpb, pipe, groups, lay, fill=None) -> None:
        """Output fill (``fill`` = (buffer, bytes): accumulate=False), bind,
        descriptors, dispatch. A concat fill is its own submission."""
        if fill is not None:
            _vkCmdFillBuffer(cmd, fill[0], 0, fill[1], 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        _vkCmdBindPipeline(cmd, _COMPUTE, pipe)
        self._bind_descriptors(cmd, slot, self.apply_slot.pll, 6)
        _vkCmdDispatch(cmd, groups[0], groups[1], 1)

    # ---- encode family -----------------------------------------------------------

    def _require(self, name: str) -> PipelineSlot:
        slot = self.encode_slots.get(name)
        if slot is None:
            raise NotImplementedError(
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

    def _claim_enc(self, name: str, key, op: str):
        return self._claim(self.enc_rings[name], self._enc_index[name], key, op)

    def _finish(self, slot: RingSlot, name: str, key, flags: int, op: str) -> None:
        """End a new encode-family recording and cache it under ``key``."""
        _end(slot.cmd, op, self.dev.uma)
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
        slot, hit = self._claim_enc('encode', key, op)
        x_encoded.version += 1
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
        flags = _record_flags()
        _begin(cmd, op, flags)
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
        slot, hit = self._claim_enc('histogram', key, op)
        sample_indices.version += 1
        bucket_offsets.version += 1
        if hit:
            slot.submit(op, wait=not knobs.async_dispatch())
            return
        em = self._encode_meta(n_samples, B=B)
        em[_EM_N_KNOTS][:ndim] = [a.kv.shape[0] for a in axes]
        slot.write_meta(em)

        cmd = slot.cmd
        flags = _record_flags()
        _begin(cmd, op, flags)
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
        slot, hit = self._claim_enc('permute', key, op)
        dst.version += 1
        if not hit:
            slot.write_meta(self._encode_meta(n_samples, stride=lanes))
            pipe = pslot.get()
            cmd = slot.cmd
            flags = _record_flags()
            _begin(cmd, op, flags)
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
        """Read the timestamps of every retired apply still holding them."""
        done = self.dev.completed_value()
        for s in sorted(self.apply_ring, key=lambda s: s.signal_value):
            if s.ts_pending is not None and s.signal_value <= done:
                self._read_ts(s)

    def release(self) -> None:
        d = self.dev.device
        self.dev.flush('release')
        vk.vkDeviceWaitIdle(d)
        for ring in (self.apply_ring, *self.enc_rings.values()):
            for s in ring:
                s.destroy()
        for c in self._concat.values():
            self.dev.destroy_buffer(c.buf, c.mem)
        self._concat.clear()
        for sc in (self.hist_cursors, self.hist_rank, self.hist_partials):
            sc.destroy()
        self.apply_slot.destroy()
        for p in self.encode_slots.values():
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
# On-disk pipeline cache (GS_VK_TUNED_CACHE_DIR). §5.
# ---------------------------------------------------------------------------

def _pipeline_cache_path(dev: Device, directory: str) -> str:
    p = dev.props
    return os.path.join(directory, f'gs_vk_pipeline_cache_v{int(p.vendorID)}'
                                   f'_d{int(p.deviceID)}_dv{int(p.driverVersion)}.bin')


def _load_pipeline_cache(dev: Device):
    """Create the VkPipelineCache, seeded with the prior run's blob if any.
    The driver validates the blob header and silently drops mismatches."""
    directory = knobs.pipeline_cache_dir()
    blob = b''
    if directory:
        try:
            with open(_pipeline_cache_path(dev, directory), 'rb') as f:
                blob = f.read()
        except OSError:
            blob = b''
    buf = ctypes.create_string_buffer(blob, len(blob)) if blob else None
    pcci = vk.VkPipelineCacheCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, initialDataSize=len(blob),
        pInitialData=ctypes.cast(buf, ctypes.c_void_p).value if buf else None)
    pc = vk.VkPipelineCache()
    if vk.vkCreatePipelineCache(dev.device, pcci.ref, None, pc.ref) is not vk.VK_SUCCESS:
        pc = vk.VkPipelineCache()  # VK_NULL_HANDLE is a legal "no cache"
    if directory:
        log.info('[vk_tuned] device %d: pipeline cache %s (%s)', dev.index,
                 'active' if pc else 'create failed', 'loaded prior blob' if blob else 'fresh')
    return pc


def _save_pipeline_cache(dev: Device, pc) -> None:
    """Persist atomically (tmp + rename); failures only cost the next cold start."""
    directory = knobs.pipeline_cache_dir()
    if not directory or not pc:
        return
    n = vk.size(0)
    if vk.vkGetPipelineCacheData(dev.device, pc, n.ref, None) is not vk.VK_SUCCESS or not n.value:
        return
    buf = ctypes.create_string_buffer(n.value)
    if vk.vkGetPipelineCacheData(dev.device, pc, n.ref, buf) is not vk.VK_SUCCESS:
        return
    path = _pipeline_cache_path(dev, directory)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as f:
            f.write(buf.raw[:n.value])
        os.replace(tmp, path)
    except OSError as e:
        log.warning('[vk_tuned] pipeline cache: write to %s failed: %s', path, e)
        try:
            os.remove(tmp)
        except OSError:
            pass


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
                    _vkUpdateDescriptorSets(d, 6, slot.writes, 0, None)
                # A performance query must not be reset in the command buffer
                # that begins it (VUID-vkCmdBeginQuery-None-02863).
                _begin(cmd, 'perf: reset', _ONE_TIME)
                _vkCmdResetQueryPool(cmd, pool, 0, 1)
                _end(cmd, 'perf: reset')
                dev.submit(cmd, 'perf: reset', wait=True)
                _begin(cmd, 'perf', _ONE_TIME)
                vk.vkCmdBeginQuery(cmd, pool, 0, 0)
                kernel._record_apply_body(cmd, slot, tpb, pipe, groups, lay, fill)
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


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _lock_of(t, what: str):
    """The device lock to validate and dispatch under, taken from one input
    tensor. Validating under it keeps another thread's free() from
    destroying a buffer between the liveness check and the recording."""
    if not isinstance(t, Tensor):
        raise InvalidError(f'{what}: expected gsvk.Tensor, got {type(t).__name__}')
    return t.device._lock


def kernel_for(dev: Device) -> Kernel:
    """The device's kernel cache, built on first use."""
    k = dev.kernel
    if k is None:
        with dev._lock:
            if dev.kernel is None:
                dev.kernel = Kernel(dev)
            k = dev.kernel
    return k


def apply(tpb, x_encoded: Tensor, primal: Tensor, dual: Tensor, adjoint: bool = False,
          accumulate: bool = True) -> None:
    """Forward (``dual += A(x) primal``) or adjoint (``primal += Aᵀ(x) dual``).

    Accumulates into the output, like every genspline kernel;
    ``accumulate=False`` overwrites it instead (``dual = A(x) primal``),
    with the clearing folded into the same submission.
    ``x_encoded`` rows are walked in the order given; see :func:`permute`
    for the sort-layout fast path. Returns once the work is submitted;
    reading an output (``Tensor.numpy``) waits for everything before it.
    With ``GS_VK_TUNED_ASYNC=0`` it returns once the GPU is done.
    """
    adjoint, accumulate = bool(adjoint), bool(accumulate)
    with _lock_of(x_encoded, 'x_encoded'):
        dev = x_encoded.device
        # Validated-call cache: an identical call (same tensors, strides and
        # direction) reuses what the last one derived. Tensor shapes are
        # immutable per uid; liveness is rechecked after any free on the
        # device. Everything happens under the device lock (see _lock_of).
        try:
            key = (adjoint, accumulate, x_encoded.uid, primal.uid, dual.uid,
                   tuple([(b.coefficients.uid, b.table.uid, b.stride) for b in tpb]))
        except (AttributeError, TypeError):
            key = None  # not tensors / bases: let validation report it
        k = dev.kernel
        prep = k.preps.get(key) if (k is not None and key is not None) else None
        if prep is not None:
            epoch = dev.free_epoch
            if prep.epoch != epoch and _all_alive(tpb, x_encoded, primal, dual):
                prep.epoch = epoch
            if prep.epoch != epoch:
                prep = None
            else:
                k.run(prep, tpb, x_encoded, primal, dual)
        if prep is None:
            epoch = dev.free_epoch  # snapshot before the liveness checks
            dev = validate_apply_inputs(tpb, x_encoded, primal, dual)
            k = kernel_for(dev)
            prep = k.prepare(tpb, x_encoded, primal, dual, adjoint, accumulate)
            if prep is not None:
                if key is not None:
                    if len(k.preps) >= PREP_CACHE_MAX:
                        k.preps.clear()
                    prep.epoch = epoch
                    k.preps[key] = prep
                k.run(prep, tpb, x_encoded, primal, dual)


def _all_alive(tpb, x_encoded, primal, dual) -> bool:
    if not (x_encoded._finalizer.alive and primal._finalizer.alive and dual._finalizer.alive):
        return False
    for b in tpb:
        if not (b.coefficients._finalizer.alive and b.table._finalizer.alive):
            return False
    return True


def encode(axes, x_world: Tensor, x_encoded: Tensor) -> None:
    """World coordinates → ``interval + frac`` per sample and dim (caller order)."""
    with _lock_of(x_world, 'x_world'):
        dev = validate_encode_inputs(axes, x_world, x_encoded)
        kernel_for(dev).encode(axes, x_world, x_encoded)



def histogram(axes, x_encoded: Tensor, sample_indices: Tensor, bucket_offsets: Tensor) -> None:
    """Counting-sort metadata over the composite (row-major) bucket key.

    ``sample_indices[k]`` is the original sample in sorted slot ``k``;
    ``bucket_offsets`` (length ``bucket_count(axes) + 1``) is the exclusive
    prefix sum of bucket counts. Order within a bucket is unspecified.
    """
    with _lock_of(x_encoded, 'x_encoded'):
        dev = validate_histogram_inputs(axes, x_encoded, sample_indices, bucket_offsets)
        kernel_for(dev).histogram(axes, x_encoded, sample_indices, bucket_offsets)



def permute(src: Tensor, dst: Tensor, sample_indices: Tensor, inverse: bool = False) -> None:
    """Gather (``dst[i] = src[si[i]]``) or, with ``inverse``, scatter
    (``dst[si[i]] = src[i]``) whole rows. ``src`` and ``dst`` must not alias."""
    with _lock_of(src, 'permute: src'):
        dev, lanes = validate_permute_inputs(src, dst, sample_indices)
        kernel_for(dev).permute(src, dst, sample_indices, lanes, inverse)



def flush(dev: Device | None = None) -> None:
    """Hand deferred submissions to the driver now (every device, or just
    ``dev``). Never needed for correctness: any wait flushes what it waits
    on. Useful before long host-side work, so the GPU is not left idle."""
    from .device import _devices
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        with d._lock:
            d.flush()


def wait_idle(dev: Device | None = None) -> None:
    """Drain in-flight kernel work (every device, or just ``dev``)."""
    from .device import _devices
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        d.wait_idle()  # outside the device lock
        with d._lock:
            if not d.closed and d.kernel is not None:
                d.kernel.collect_timestamps()


def release(dev: Device | None = None) -> None:
    """Free the kernel caches (pipelines, rings, pools); rebuilt on next use."""
    from .device import _devices
    for d in ([dev] if dev is not None else list(_devices.values())):
        if d.closed:
            continue
        with d._lock:
            if d.kernel is not None:
                d.kernel.release()
                d.kernel = None
