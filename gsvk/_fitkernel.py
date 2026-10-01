"""Device side of gsvk.fit: the fit pipelines and recycled recording slots,
one FitKernel per device, owned by its Kernel (``Kernel.fit``).

The fit adjoint takes the same build as the apply adjoint (_grp, plain or
_nosg, with _af where float atomics exist): both scatter through
kernel_apply_scatter*.glsl, so the device's subgroup support decides both
alike. Fit pipelines use push descriptors only, like the encode family.
"""

from __future__ import annotations

from ._abi import _FIT_BINDINGS, _FIT_UPDATE_BINDINGS, FIT_LOSS_SPEC_IDS, FIT_SPEC_IDS
from ._pipeline import PipelineSlot, pipeline_stats_fns
from ._ring import RingSlot
from . import knobs
from .errors import UnsupportedError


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
        stats = pipeline_stats_fns(dev) if knobs.debug_enabled() else None
        self.fwd = PipelineSlot(dev, 'kernel_fit_fwd', _FIT_BINDINGS, True, k.pipeline_cache,
                                stats, spec_ids=FIT_SPEC_IDS)
        self.adj = PipelineSlot(dev, self.adj_spv_name, _FIT_BINDINGS, True, k.pipeline_cache,
                                stats, spec_ids=FIT_SPEC_IDS, layout_of=self.fwd)
        self.upd = PipelineSlot(dev, 'kernel_fit_update', _FIT_UPDATE_BINDINGS, True,
                                k.pipeline_cache, stats)
        self.loss = PipelineSlot(dev, 'kernel_fit_loss', _FIT_BINDINGS, True, k.pipeline_cache,
                                 stats, spec_ids=FIT_LOSS_SPEC_IDS, layout_of=self.fwd)
        # Slots returned by dropped fits, by (meta ints, writes); each carries
        # the timeline value after which the GPU no longer reads it.
        self._spare: dict[tuple, list] = {}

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
        for spare in self._spare.values():
            for s in spare:
                s.destroy()
        self._spare.clear()
        self.adj.destroy()          # shares fwd's layouts: destroy them first
        self.loss.destroy()
        self.fwd.destroy()
        self.upd.destroy()


def fit_kernel_for(k) -> FitKernel:
    fk = k.fit
    if fk is None:
        fk = k.fit = FitKernel(k)
    return fk
