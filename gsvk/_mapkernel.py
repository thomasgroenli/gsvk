"""Device side of gsvk.Map: kernel_map's pipelines, the reduction's
partials, and the recording ring, one MapKernel per device, owned by its
Kernel (``Kernel.map``).

A program's pipeline is kernel_map with map_prog replaced by the tape for
one assignment of the call's tensors to bindings (gsvk/_spirv.py
splice_map); identical modules share one PipelineSlot. Map pipelines use
push descriptors only, like the fit's.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import _spirv
from ._abi import _MAP_BINDINGS, MAP_META_INTS, MAP_RED_GROUPS, MAP_SPEC_IDS
from ._pipeline import PipelineSlot, _load_spv, pipeline_stats_fns, strip_nan_preserve
from ._ring import RingSlot, _begin, _end, _vkCmdFillBuffer
from . import knobs
from .device import Tensor
from .errors import UnsupportedError

MAP_RECORDINGS = 16     # map recordings kept (key-indexed LRU, shared by every Map)


class MapKernel:
    def __init__(self, k):
        dev = k.dev
        if k.push_descriptor is None:
            raise UnsupportedError(f'gsvk.Map needs VK_KHR_push_descriptor on {dev.name}')
        need = len(_MAP_BINDINGS) - 1
        have = int(dev.props.limits.maxPerStageDescriptorStorageBuffers)
        if have < need:
            raise UnsupportedError(f'gsvk.Map needs {need} storage buffers per stage; '
                                   f'{dev.name} has {have}')
        self.k, self.dev = k, dev
        self.stats = stats = pipeline_stats_fns(dev) if knobs.debug_enabled() else None
        spv = _load_spv('kernel_map')
        self.base = spv if dev.nan_preserve32 else strip_nan_preserve(spv)
        # Owns the layouts every program's slot shares.
        self.layout = PipelineSlot(dev, 'kernel_map', _MAP_BINDINGS, True, k.pipeline_cache,
                                   stats, spv=self.base, spec_ids=MAP_SPEC_IDS)
        self.programs: dict[bytes, PipelineSlot] = {}
        # (map uid, binding assignment) -> pipeline handle per reduction kind.
        self.pipes: dict[tuple, int] = {}
        self.ring = [RingSlot(dev, k.cmd_pool, MAP_META_INTS, len(_MAP_BINDINGS), i)
                     for i in range(MAP_RECORDINGS)]
        for s in self.ring:
            s.preset(_MAP_BINDINGS, len(_MAP_BINDINGS) - 1)
        self.index: dict = {}
        # The reduction's partials: a counter, a pad, then (hi, lo) per
        # workgroup. Zeroed by a fill in a ring slot, queued before any map
        # call: the call holds the device lock, and Tensor.zero would take the
        # transfer lock after it (transfers take it first).
        self.parts = Tensor(dev, (2 + 2 * MAP_RED_GROUPS,), np.int32)
        s = self.ring[0]
        _begin(s.cmd, 'Map: init')
        _vkCmdFillBuffer(s.cmd, self.parts.buffer, 0, self.parts.nbytes, 0)
        _end(s.cmd, 'Map: init')
        s.submit('Map: init', wait=False)

    def pipeline(self, uid: int, tape, slots_in: tuple, slots_out: tuple, red: int) -> int:
        """The pipeline of Map ``uid``'s tape with inputs and outputs at the
        given bindings."""
        key = (uid, slots_in, slots_out)
        pipe = self.pipes.get(key)
        if pipe is None:
            spv = _spirv.splice_map(self.base, tape.instrs, tape.literals, slots_in, slots_out)
            h = hashlib.sha1(spv).digest()
            slot = self.programs.get(h)
            if slot is None:
                slot = self.programs[h] = PipelineSlot(
                    self.dev, 'kernel_map', _MAP_BINDINGS, True, self.k.pipeline_cache,
                    self.stats, spv=spv, spec_ids=MAP_SPEC_IDS, layout_of=self.layout)
            pipe = self.pipes[key] = slot.get((red,))
        return pipe

    def release(self) -> None:
        for s in self.ring:
            s.destroy()
        self.index.clear()
        for slot in self.programs.values():
            slot.destroy()          # share the layout slot's layouts: destroy them first
        self.programs.clear()
        self.pipes.clear()
        self.layout.destroy()
        self.parts.free()


def map_kernel_for(k) -> MapKernel:
    mk = k.map
    if mk is None:
        mk = k.map = MapKernel(k)
    return mk
