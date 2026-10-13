"""Device side of gsvk.fit: the fit pipelines and recycled recording slots,
one FitKernel per device, owned by its Kernel (``Kernel.fit``).

The fit adjoint takes the same build as the apply adjoint (_grp, plain or
_nosg, with _af where float atomics exist): both scatter through
kernel_apply_scatter*.glsl, so the device's subgroup support decides both
alike. Fit pipelines use push descriptors only, like the encode family.
"""

from __future__ import annotations

import hashlib

from . import _spirv
from ._abi import _FIT_BINDINGS, APPLY_META_INTS, FIT_LOSS_SPEC_IDS, FIT_META_INTS, FIT_SPEC_IDS
from ._pipeline import PipelineSlot, _load_spv, pipeline_stats_fns, strip_nan_preserve
from ._ring import RingSlot, _align_up
from . import knobs
from .errors import UnsupportedError


GS_RECORDINGS = 16     # Gather / Scatter recordings kept (key-indexed LRU)


class FitKernel:
    def __init__(self, k):
        dev = k.dev
        if k.push_descriptor is None:
            raise UnsupportedError(f'gsvk.fit needs VK_KHR_push_descriptor on {dev.name}')
        self.k, self.dev = k, dev
        suffix = k.adj_spv_name.split('kernel_apply_adj_tuned', 1)[1]   # '_af_grp', '', ...
        self.adj_spv_name = 'kernel_fit_adj' + suffix
        self.group_reduce = k.group_reduce
        self.cluster_add_ok = k.cluster_add_ok
        self.stats = stats = pipeline_stats_fns(dev) if knobs.debug_enabled() else None
        # The fit modules run IEEE-exact where the device allows it
        # (kernel_fit_common.glsl); elsewhere the mode is stripped. A module's
        # program stubs are spliced per program (program()); this slot only
        # owns the layouts every program's slot shares.
        spv = lambda name: (_load_spv(name) if dev.nan_preserve32
                            else strip_nan_preserve(_load_spv(name)))
        self.base = {'fwd': spv('kernel_fit_fwd'), 'adj': spv(self.adj_spv_name)}
        self.fwd = PipelineSlot(dev, 'kernel_fit_fwd', _FIT_BINDINGS, True, k.pipeline_cache,
                                stats, spv=self.base['fwd'], spec_ids=FIT_SPEC_IDS)
        self.programs: dict[bytes, PipelineSlot] = {}
        self.loss = PipelineSlot(dev, 'kernel_fit_loss', _FIT_BINDINGS, True, k.pipeline_cache,
                                 stats, spec_ids=FIT_LOSS_SPEC_IDS, layout_of=self.fwd)
        # Slots returned by dropped fits, by (meta ints, writes); each carries
        # the timeline value after which the GPU no longer reads it.
        self._spare: dict[tuple, list] = {}
        # Gather / Scatter recordings (a key-indexed LRU, as apply's). Each
        # slot's meta UBO holds the apply meta (binding 5) and, from
        # fmeta_off bytes on, the fit meta (binding 8).
        align = max(16, int(dev.props.limits.minUniformBufferOffsetAlignment))
        self.fmeta_off = _align_up(4 * APPLY_META_INTS, align)
        self.meta_ints = self.fmeta_off // 4 + FIT_META_INTS
        self.ring = [RingSlot(dev, k.cmd_pool, self.meta_ints, len(_FIT_BINDINGS), i)
                     for i in range(GS_RECORDINGS)]
        for s in self.ring:
            s.preset(_FIT_BINDINGS, 5)
        self.index: dict = {}
        #: Validated-call cache of Gather / Scatter (call identity -> prep).
        self.preps: dict = {}

    def program(self, kind: str, **tapes) -> PipelineSlot:
        """The pipeline slot of a program: module ``kind`` ('fwd' or 'adj')
        with its stubs replaced by the tapes (gsvk/_spirv.py splice), one
        slot per distinct module, sharing the base slot's layouts."""
        spv = _spirv.splice(self.base[kind], **tapes)
        key = hashlib.sha1(spv).digest()
        slot = self.programs.get(key)
        if slot is None:
            name = 'kernel_fit_fwd' if kind == 'fwd' else self.adj_spv_name
            slot = self.programs[key] = PipelineSlot(
                self.dev, name, _FIT_BINDINGS, True, self.k.pipeline_cache, self.stats,
                spv=spv, spec_ids=FIT_SPEC_IDS, layout_of=self.fwd)
        return slot

    def slot(self, meta_ints: int, n_writes: int, types, meta_binding: int) -> RingSlot:
        spare = self._spare.get((meta_ints, n_writes))
        if spare:
            s = spare.pop()
            if s.signal_value > self.dev.completed:
                self.dev.wait_value(s.signal_value, 'fit: slot reuse')
            s.key = None
        else:
            s = RingSlot(self.dev, self.k.cmd_pool, meta_ints, n_writes)
        s.preset(types, meta_binding)
        return s

    def give_back(self, s: RingSlot, meta_ints: int, n_writes: int, signal: int) -> None:
        """A dropped fit's slot; reusable once the timeline passes ``signal``.
        Called from finalizers: no lock, no waiting."""
        s.signal_value = max(s.signal_value, signal)
        self._spare.setdefault((meta_ints, len(s.writes)), []).append(s)

    def release(self) -> None:
        for s in self.ring:
            s.destroy()
        self.index.clear()
        self.preps.clear()
        for spare in self._spare.values():
            for s in spare:
                s.destroy()
        self._spare.clear()
        for slot in self.programs.values():
            slot.destroy()          # share fwd's layouts: destroy them first
        self.programs.clear()
        self.loss.destroy()
        self.fwd.destroy()


def fit_kernel_for(k) -> FitKernel:
    fk = k.fit
    if fk is None:
        fk = k.fit = FitKernel(k)
    return fk
