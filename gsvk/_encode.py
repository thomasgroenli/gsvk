"""Device side of the encode family (gsvk.encode, gsvk.histogram,
gsvk.permute): their pipelines, the histogram's scratch and a recording
ring per op, one EncodeKernel per device (``Kernel.enc``). The calls are
validated in gsvk.kernel; docs/TUNING.md §1.12 has the histogram's modes."""

from __future__ import annotations

import numpy as np

from . import knobs
from ._abi import (
    _EM_KV_OFFSET,
    _EM_N_KNOTS,
    _EM_STRIDE,
    _ENCODE_BINDINGS,
    ENCODE_META_INTS,
    INT32_MAX,
    LOCAL_SIZE_X,
    SCAN_TILE,
)
from ._pipeline import PipelineSlot
from ._ring import (
    _COMPUTE,
    _MB_T2C_RW,
    _ST_COMPUTE,
    _ST_TRANSFER,
    _WHOLE,
    RingSlot,
    _align_up,
    _barrier,
    _compute_to_compute,
    _Scratch,
    _vkCmdBindPipeline,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
)
from .basis import bucket_count
from .device import Tensor
from .errors import InvalidError, UnsupportedError

RING_SIZE = 4        # recordings kept per encode-family op (encode, histogram, permute)
HIST_SMEM_SAMPLES_PER_WG = 4096   # shared-memory count: samples per workgroup (grid stride)


def push5(k, cmd, slot: RingSlot, pll, b0, b1, b2, b3, r2: int = _WHOLE) -> None:
    """Push the encode-family layout's 4 SSBOs (bindings 0..3, offset 0;
    binding 2's range is ``r2``) plus the slot's meta UBO (binding 4,
    preset). Order statistics share the layout."""
    d0, d1, d2, d3, _ = slot.dbi_items
    d0.buffer = b0
    d1.buffer = b1
    d2.buffer, d2.range = b2, r2
    d3.buffer = b3
    k.push_descriptor(cmd, _COMPUTE, pll, 0, 5, slot.writes)


def require_push_descriptor(k, op: str) -> None:
    if k.push_descriptor is None:
        raise UnsupportedError(f'{op}: needs VK_KHR_push_descriptor on {k.dev.name}; use '
                               'gsvk.reference for a host fallback')


class EncodeKernel:
    """The encode family's pipelines, scratch and rings (module docstring)."""

    def __init__(self, k):
        require_push_descriptor(k, 'encode / histogram / permute')
        self.k, self.dev = k, k.dev
        dev = k.dev
        self.slots = {name: PipelineSlot(dev, name, _ENCODE_BINDINGS, True, k.pipeline_cache,
                                         k.stats_fns)
                      for name in ('encode', 'count', 'scan', 'scan_reduce', 'scan_add',
                                   'indices', 'permute')}
        # Histogram scratch, shared by every histogram recording.
        self.hist_cursors = _Scratch(dev)    # per-bucket cursors (indices, atomic mode)
        self.hist_rank = _Scratch(dev)       # per-sample rank (rank mode)
        self.hist_partials = _Scratch(dev)   # per-tile sums of the 3-pass scan
        # One recording cache per op: a sort iteration runs 5 ops, so a shared
        # ring of 4 would evict on every call.
        self.rings: dict[str, list] = {}
        self.index: dict[str, dict] = {}
        for name in ('encode', 'histogram', 'permute'):
            ring = [RingSlot(dev, k.cmd_pool, ENCODE_META_INTS, 5, i) for i in range(RING_SIZE)]
            for s in ring:
                s.preset(_ENCODE_BINDINGS, 4)
            self.rings[name] = ring
            self.index[name] = {}
        self._emeta = np.zeros(ENCODE_META_INTS, np.int32)

    def _meta(self, n_samples: int, B: int = 0, stride: int = 0) -> np.ndarray:
        em = self._emeta
        em[:] = 0
        em[0], em[1], em[_EM_STRIDE] = n_samples, B, stride
        return em

    def _run(self, name: str, key, op: str, uses, writes, record) -> None:
        self.k.run(self.rings[name], self.index[name], key, op, uses, writes, record)

    def encode(self, axes, x_world: Tensor, x_encoded: Tensor) -> None:
        """Per-sample world → encoded; no sort. One dispatch."""
        op = 'encode'
        k = self.k
        pslot = self.slots['encode']
        ndim = len(axes)
        n_samples = x_world.shape[0]
        if n_samples == 0:
            return
        kv_counts = [a.kv.shape[0] for a in axes]
        kv_offsets = [sum(kv_counts[:d]) for d in range(ndim)]
        kv_bytes = 4 * sum(kv_counts)
        groups = k._check_groups(-(-n_samples // LOCAL_SIZE_X), op)

        # The meta and every binding follow from these tensors' shapes.
        if ndim > 1:
            concat = k._concat_for(('encode', tuple([a.kv.uid for a in axes])),
                                   [(a.kv, 4 * kv_offsets[d]) for d, a in enumerate(axes)],
                                   kv_bytes, op)
            key = (x_world.uid, x_encoded.uid, concat.id)
            kv, kv_range = concat.buf, kv_bytes
        else:
            key = (x_world.uid, x_encoded.uid, axes[0].kv.uid)
            kv, kv_range = axes[0].kv.buffer, _WHOLE

        def record(slot):
            em = self._meta(n_samples, B=axes[0].kv.shape[0] - 1)
            em[_EM_N_KNOTS][:ndim] = kv_counts
            if ndim > 1:
                em[_EM_KV_OFFSET][:ndim] = kv_offsets
            slot.write_meta(em)
            cmd = slot.cmd
            _vkCmdBindPipeline(cmd, _COMPUTE, pslot.get((ndim,)))
            push5(k, cmd, slot, pslot.pll, x_world.buffer, x_encoded.buffer, kv, x_world.buffer,
                  kv_range)
            _vkCmdDispatch(cmd, groups, 1, 1)
        self._run('encode', key, op, (x_world, x_encoded) + tuple(a.kv for a in axes),
                  (x_encoded,), record)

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
        k = self.k
        p_count, p_reduce, p_scan, p_add, p_idx = (
            self.slots[n] for n in ('count', 'scan_reduce', 'scan', 'scan_add', 'indices'))
        ndim = len(axes)
        n_samples = x_encoded.shape[0]
        if n_samples == 0:
            return
        B = bucket_count(axes)
        if B <= 0 or B > INT32_MAX:
            raise InvalidError(f'{op}: bucket count {B} out of range (ndim={ndim}); '
                               'composite-key counting sort needs Π(intervals) ≤ INT_MAX')
        scan_tiles = -(-B // SCAN_TILE)
        groups = k._check_groups(-(-n_samples // LOCAL_SIZE_X), op)
        k._check_groups(scan_tiles, op)
        mode = knobs.histogram_mode(B, n_samples, k.max_smem_floats_per_wg)
        one_tile = scan_tiles == 1

        partials = self.hist_partials
        partials.ensure(4 * scan_tiles)
        slots = self.hist_rank if mode == 'rank' else self.hist_cursors
        slots.ensure(4 * (n_samples if mode == 'rank' else B))
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:
            cap._use_scratch(partials, slots)
        key = (x_encoded.uid, sample_indices.uid, bucket_offsets.uid,
               tuple([a.kv.uid for a in axes]), mode, partials.generation, slots.generation)

        def record(slot):
            em = self._meta(n_samples, B=B)
            em[_EM_N_KNOTS][:ndim] = [a.kv.shape[0] for a in axes]
            slot.write_meta(em)
            cmd = slot.cmd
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
                push5(k, cmd, slot, p_count.pll, dummy, xe, dummy, bo)
                _vkCmdDispatch(cmd, min(groups, -(-n_samples // HIST_SMEM_SAMPLES_PER_WG)), 1, 1)
            else:
                rank_mode = 1 if mode == 'rank' else 0
                _vkCmdBindPipeline(cmd, _COMPUTE, p_count.get((ndim, rank_mode, 1)))
                push5(k, cmd, slot, p_count.pll, slots.buf if rank_mode else dummy, xe, dummy, bo)
                _vkCmdDispatch(cmd, groups, 1, 1)
            _compute_to_compute(cmd)

            if not one_tile:
                # Pass 2a: reduce — counts(0) → per-tile partials(2).
                _vkCmdBindPipeline(cmd, _COMPUTE, p_reduce.get())
                push5(k, cmd, slot, p_reduce.pll, bo, dummy, partials.buf, dummy)
                _vkCmdDispatch(cmd, scan_tiles, 1, 1)
                _compute_to_compute(cmd)
                # Pass 2b: scan partials in place, single WG.
                _vkCmdBindPipeline(cmd, _COMPUTE, p_scan.get())
                push5(k, cmd, slot, p_scan.pll, partials.buf, partials.buf, dummy, dummy)
                _vkCmdDispatch(cmd, 1, 1, 1)
                _compute_to_compute(cmd)

            # Pass 2c: scan-add — counts(0) + partials(2) → offsets(1), in place.
            _vkCmdBindPipeline(cmd, _COMPUTE, p_add.get())
            push5(k, cmd, slot, p_add.pll, bo, bo, partials.buf, dummy)
            _vkCmdDispatch(cmd, scan_tiles, 1, 1)
            _compute_to_compute(cmd)

            # Pass 3: indices — sample_indices[offsets[b] + slot] = sn, the slot
            # from the recorded rank or a per-bucket cursor.
            use_rank = 1 if mode == 'rank' else 0
            _vkCmdBindPipeline(cmd, _COMPUTE, p_idx.get((ndim, use_rank)))
            push5(k, cmd, slot, p_idx.pll, xe, bo, slots.buf, si,
                  4 * n_samples if use_rank else 4 * B)
            _vkCmdDispatch(cmd, groups, 1, 1)
        self._run('histogram', key, op, (x_encoded, sample_indices, bucket_offsets),
                  (sample_indices, bucket_offsets), record)

    def permute(self, src: Tensor, dst: Tensor, sample_indices: Tensor, lanes: int,
                inverse: bool) -> None:
        """inverse=False: dst[i] = src[si[i]] (gather); True: dst[si[i]] = src[i].
        ``lanes`` = 4-byte elements per row (validate_permute_inputs)."""
        op = 'unpermute' if inverse else 'permute'
        k = self.k
        pslot = self.slots['permute']
        n_samples = src.shape[0]
        if n_samples == 0:
            return
        if lanes <= 0:
            raise InvalidError(f'{op}: zero-width rows')
        groups = k._check_groups(-(-(n_samples * lanes) // LOCAL_SIZE_X), op)

        def record(slot):
            slot.write_meta(self._meta(n_samples, stride=lanes))
            cmd = slot.cmd
            _vkCmdBindPipeline(cmd, _COMPUTE, pslot.get((int(inverse),)))   # INVERSE
            push5(k, cmd, slot, pslot.pll, src.buffer, sample_indices.buffer, dst.buffer,
                  src.buffer)
            _vkCmdDispatch(cmd, groups, 1, 1)
        self._run('permute', (inverse, src.uid, dst.uid, sample_indices.uid), op,
                  (src, dst, sample_indices), (dst,), record)

    def release(self) -> None:
        for ring in self.rings.values():
            for s in ring:
                s.destroy()
        for sc in (self.hist_cursors, self.hist_rank, self.hist_partials):
            sc.destroy()
        for p in self.slots.values():
            p.destroy()


def encode_kernel_for(k) -> EncodeKernel:
    ek = k.enc
    if ek is None:
        ek = k.enc = EncodeKernel(k)
    return ek
