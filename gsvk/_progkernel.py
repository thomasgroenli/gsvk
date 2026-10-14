"""Device side of gsvk.Gather and gsvk.Scatter (gsvk/gather.py): the
programmable kernels' pipelines (kernel_gather, kernel_scatter) and their
recording ring, one ProgKernel per device, owned by its Kernel
(``Kernel.prog``).

The scatter takes the same build as the apply adjoint (_grp, plain or
_nosg, with _af where float atomics exist): both scatter through
kernel_apply_scatter*.glsl, so the device's subgroup support decides both
alike. The pipelines use push descriptors only, like the encode family.
"""

from __future__ import annotations

import hashlib

from . import _spirv
from ._abi import _PROG_BINDINGS, APPLY_META_INTS, PROG_META_INTS, PROG_SPEC_IDS
from ._pipeline import PipelineSlot, _load_spv, pipeline_stats_fns, strip_nan_preserve
from ._ring import RingSlot, _align_up
from . import knobs
from .errors import UnsupportedError


PROG_RECORDINGS = 16     # Gather / Scatter recordings kept (key-indexed LRU)


class ProgKernel:
    def __init__(self, k):
        dev = k.dev
        if k.push_descriptor is None:
            raise UnsupportedError(f'gsvk.Gather / Scatter need VK_KHR_push_descriptor on '
                                   f'{dev.name}')
        self.k, self.dev = k, dev
        suffix = k.adj_spv_name.split('kernel_apply_adj_tuned', 1)[1]   # '_af_grp', '', ...
        self.adj_spv_name = 'kernel_scatter' + suffix
        self.group_reduce = k.group_reduce
        self.cluster_add_ok = k.cluster_add_ok
        self.stats = stats = pipeline_stats_fns(dev) if knobs.debug_enabled() else None
        # The modules run IEEE-exact where the device allows it
        # (kernel_prog_common.glsl); elsewhere the mode is stripped. A
        # module's program stubs are spliced per program (program()); this
        # slot only owns the layouts every program's slot shares.
        spv = lambda name: (_load_spv(name) if dev.nan_preserve32
                            else strip_nan_preserve(_load_spv(name)))
        self.base = {'fwd': spv('kernel_gather'), 'adj': spv(self.adj_spv_name)}
        self.layout = PipelineSlot(dev, 'kernel_gather', _PROG_BINDINGS, True, k.pipeline_cache,
                                   stats, spv=self.base['fwd'], spec_ids=PROG_SPEC_IDS)
        self.programs: dict[bytes, PipelineSlot] = {}
        # Recordings (a key-indexed LRU, as apply's). Each slot's meta UBO
        # holds the apply meta (binding 5) and, from pmeta_off bytes on, the
        # program meta (binding 8).
        align = max(16, int(dev.props.limits.minUniformBufferOffsetAlignment))
        self.pmeta_off = _align_up(4 * APPLY_META_INTS, align)
        self.meta_ints = self.pmeta_off // 4 + PROG_META_INTS
        # Timestamp query indices after apply's (Kernel.query_pool).
        self.ring = [RingSlot(dev, k.cmd_pool, self.meta_ints, len(_PROG_BINDINGS),
                              len(k.apply_ring) + i) for i in range(PROG_RECORDINGS)]
        for s in self.ring:
            s.preset(_PROG_BINDINGS, 5)
        self.index: dict = {}
        #: Prepared calls of Gather / Scatter (validated call identity -> prep).
        self.preps: dict = {}
        #: The calls as passed (gather._call_key) -> [prep, the device's
        #: free epoch when validated]: a repeated call skips validation.
        self.calls: dict = {}

    def program(self, kind: str, **tapes) -> PipelineSlot:
        """The pipeline slot of a program: module ``kind`` ('fwd', the gather,
        or 'adj', the scatter) with its stubs replaced by the tapes
        (gsvk/_spirv.py splice), one slot per distinct module, sharing the
        layout slot's layouts."""
        spv = _spirv.splice(self.base[kind], **tapes)
        key = hashlib.sha1(spv).digest()
        slot = self.programs.get(key)
        if slot is None:
            name = 'kernel_gather' if kind == 'fwd' else self.adj_spv_name
            slot = self.programs[key] = PipelineSlot(
                self.dev, name, _PROG_BINDINGS, True, self.k.pipeline_cache, self.stats,
                spv=spv, spec_ids=PROG_SPEC_IDS, layout_of=self.layout)
        return slot

    def release(self) -> None:
        for s in self.ring:
            s.destroy()
        self.index.clear()
        self.preps.clear()
        self.calls.clear()
        for slot in self.programs.values():
            slot.destroy()          # share the layout slot's layouts: destroy them first
        self.programs.clear()
        self.layout.destroy()


def prog_kernel_for(k) -> ProgKernel:
    pk = k.prog
    if pk is None:
        pk = k.prog = ProgKernel(k)
    return pk
