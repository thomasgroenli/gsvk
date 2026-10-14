"""Shader modules and pipelines: SPIR-V loading and the subgroup operations
a module declares, PipelineSlot (layouts plus a variant cache per
spec-constant tuple), the on-disk pipeline cache, and pipeline statistics."""

from __future__ import annotations

import array
import ctypes
import logging
import os
import sys
from importlib.resources import files

import volkano as vk
from volkano.cbase import Pointer

from . import knobs
from ._vk import check, cstr, device_command
from .device import Device

log = logging.getLogger('gsvk')

def _load_spv(name: str) -> bytes:
    return (files('gsvk') / 'shaders' / 'spirv' / f'{name}.spv').read_bytes()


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


def strip_nan_preserve(spv: bytes) -> bytes:
    """The module without its SignedZeroInfNanPreserve execution mode (mode
    4461) and capability (4466), for a device that does not support them
    (float controls): the gather, scatter and map modules then run with the
    device's default NaN handling. Nothing refers to either instruction, so
    they drop out of the word stream with no other change."""
    words = memoryview(spv).cast('I')
    out, i = list(words[:5]), 5
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xFFFF
        drop = (op == 17 and words[i + 1] == 4466) or (op == 16 and words[i + 2] == 4461)
        if not drop:
            out.extend(words[i:i + n])
        i += n
    return array.array('I', out).tobytes()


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


class PipelineSlot:
    """Spec-const-independent resources plus a variant cache. §1.6."""

    def __init__(self, dev: Device, spv_name: str, bindings, push_descriptor: bool,
                 pipeline_cache, stats_fns=None, spv: bytes | None = None,
                 spec_ids: tuple | None = None, layout_of: PipelineSlot | None = None):
        """``spec_ids``: constant id of each spec-tuple position (default
        0..n-1). ``layout_of``: share that slot's descriptor-set and pipeline
        layouts (same bindings) instead of creating them; it must outlive
        this slot."""
        self.dev = dev
        self.name = spv_name
        self.pipeline_cache = pipeline_cache
        # (vkGetPipelineExecutableProperties, ...Statistics) → capture and log
        # compile-time stats for every variant; see pipeline_stats_fns().
        self.stats_fns = stats_fns
        self.spec_ids = spec_ids
        self.variants: dict[tuple, vk.VkPipeline] = {}
        self._owns_layout = layout_of is None
        self.dsl = _create_dsl(dev, bindings, push_descriptor) if layout_of is None else layout_of.dsl
        if spv is None:
            spv = _load_spv(spv_name)
        code = (ctypes.c_uint32 * (len(spv) // 4)).from_buffer_copy(spv)
        smci = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(spv),
            pCode=ctypes.cast(code, Pointer[vk.uint32]))
        self.sm = vk.VkShaderModule()
        check(vk.vkCreateShaderModule(dev.device, smci.ref, None, self.sm.ref),
              f'vkCreateShaderModule({spv_name})')
        if layout_of is not None:
            self.pll = layout_of.pll
            return
        plci = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=self.dsl.ptr)
        self.pll = vk.VkPipelineLayout()
        check(vk.vkCreatePipelineLayout(dev.device, plci.ref, None, self.pll.ref),
              f'vkCreatePipelineLayout({spv_name})')

    def get(self, spec: tuple = ()):
        """Pipeline for spec constants ``spec`` (constant ids ``spec_ids``)."""
        pipe = self.variants.get(spec)
        if pipe is not None:
            return pipe
        si = None
        if spec:
            data = (ctypes.c_int32 * len(spec))(*spec)
            entries = (vk.VkSpecializationMapEntry * len(spec))()
            for i in range(len(spec)):
                entries[i].constantID = self.spec_ids[i] if self.spec_ids else i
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
        vk.vkDestroyShaderModule(d, self.sm, None)
        if self._owns_layout:
            vk.vkDestroyPipelineLayout(d, self.pll, None)
            vk.vkDestroyDescriptorSetLayout(d, self.dsl, None)


def pipeline_stats_fns(dev: Device):
    """The VK_KHR_pipeline_executable_properties entry points, or None."""
    if not dev.has_pipeline_stats:
        return None
    fns = (device_command(dev.device, 'vkGetPipelineExecutablePropertiesKHR'),
           device_command(dev.device, 'vkGetPipelineExecutableStatisticsKHR'))
    return fns if all(fns) else None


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
