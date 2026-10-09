"""Least-squares fitting of one primal against terms with programmable residuals.

A :class:`Term` is a set of sample positions with the tpbs evaluated there,
per-sample payload and a residual program::

    def pde(E, p, k):                     # E[j][c]: tpb j on channel c at the sample
        return [E[1][0] + E[2][0] - p[0]]  # p[i]: payload column; k.name: a constant

    term = gsvk.Term([tpb_xx, tpb_yy], pde, x_col, payload=f)
    fit = gsvk.Fit(primal, [data_term, term])
    for _ in range(steps):
        fit.step(omega=1.5)               # primal -= omega * D^-1 * grad(1/2 sum r^2)

The program language (``gsvk._trace``): ``E[j][c]``, ``p[i]``, ``k.name``,
``+ - *``, unary minus, positive integer powers, division by a Python number;
Python numbers are compiled in, ``k.`` values are not. The loss is the sum
over terms, samples and residuals of rho(r), 1/2 r^2 unless the term gives
the residual a loss (``Term(loss=...)``, docs/LOSS.md): the gradient is
J^T psi with psi = rho'(r), and the Gauss-Newton products use J^T W J with
the loss's weight W (default 1). Weight a term by scaling its residuals.

A sample with a NaN fraction in x is masked: it adds nothing to the loss,
the gradient or the products, and :meth:`Fit.residuals` reads NaN for it.
A NaN residual at an unmasked sample is not a mask: it stays NaN, in the
loss and in the gradient at the coefficients the sample addresses.

Per call, every term runs a forward pass (the jet of its tpbs, then the
program, which stores each sample's minimal saved state) before any
adjoint pass (the backward program on the saved state, scattered through
the tpbs). The tpbs of a term share their addressing in every dim and may
differ in their pieces; one walk over the combos serves them all.
:meth:`Fit.hvp` is the Gauss-Newton product J^T W J v at the last forward's
primal: a tangent forward over v (y = J v) and an adjoint of W y.
:meth:`Fit.diagonal` is diag(J^T W J) there, one adjoint pass.
:meth:`Fit.loss` reduces sum rho(r) on the GPU.

Limits of this version: primal ndim <= 8 and <= 16 channels; per term <= 16
tpbs, <= 4 distinct pieces (variants) per dim, degp1 <= 15, the jet <= 64
(tpb, channel) pairs, the order of the highest-order dim <= 16, programs up
to 512 instructions per tape. Needs VK_KHR_push_descriptor.
"""

from __future__ import annotations

import contextlib
import math
import weakref

import numpy as np
import volkano as vk

from . import knobs
from ._abi import (
    _AM,
    _FIT_BINDINGS,
    _FIT_UPDATE_BINDINGS,
    APPLY_META_INTS,
    FIT_LOSS_SPEC_FIELDS,
    FIT_LOSS_WG,
    FIT_MAX_CH,
    FIT_MAX_JET,
    FIT_MAX_NDIM,
    FIT_MAX_OPS,
    FIT_MAX_ORDER0,
    FIT_MAX_VAR,
    FIT_META_INTS,
    FIT_META_TOTAL,
    FIT_SPEC_FIELDS,
    FIT_UPDATE_LOCAL_SIZE,
    FIT_UPDATE_META_INTS,
    INT32_MAX,
    pack_degp1,
    pack_fit_tables,
    pack_identity_mask,
    pack_x_col,
)
from ._fitkernel import fit_kernel_for
from ._kernel import kernel_for
from ._ring import (
    _COMPUTE,
    _MB_T2C_RW,
    _ST_COMPUTE,
    _ST_TRANSFER,
    _WHOLE,
    _AC_SR,
    _AC_SW,
    _barrier,
    _begin,
    _end,
    _memory_barrier,
    _record_flags,
    _vkCmdBindPipeline,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
)
from . import _trace
from ._trace import Trace
from .device import Tensor, _bump, _no_capture
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, NdimError, ShapeError
from .validate import validate_tpb

_F32 = np.dtype(np.float32)
# Dispatch -> dispatch that reads, writes or atomically updates what the first wrote.
_MB_RW = _memory_barrier(_AC_SW, _AC_SR | _AC_SW)


def _rw_barrier(cmd) -> None:
    _barrier(cmd, _ST_COMPUTE, _ST_COMPUTE, _MB_RW)


class Term:
    """One set of sample positions of a :class:`Fit`.

    tpbs    : sequence of tpbs, each a sequence of :class:`gsvk.Basis1D`, one
              per primal dim. In every dim they share order, coef_period,
              stride and table (the same tensor); their pieces may differ.
    program : ``fn(E, p, k) -> [residuals]``, traced when the Fit is made.
    x       : (n, ndim) gsvk.ENCODED sample positions, in any order (sorted
              by cell is much faster for the adjoint pass; see sort_plan).
    payload : (n, P) float32 per-sample data, rows in x's order, or None.
    consts  : {name: value} the program may read as ``k.name``; change them
              with :meth:`Fit.set_consts`.
    loss    : each residual's loss (docs/LOSS.md). None: 1/2 r^2. A callable
              ``loss(r, p, k) -> rho`` or ``-> (rho, W)`` for every residual,
              or a list with one per residual (None for 1/2 r^2). r is the
              residual (traced), p and k are the program's; the language is
              the program's. The gradient is J^T psi with psi = rho'(r), which
              the tracer derives; hvp, diagonal and scaling use J^T W J. W >= 0
              is the loss's Gauss-Newton weight, by default 1: exact for
              1/2 r^2, and an upper bound on rho'' for losses normalised to
              1/2 r^2 at 0 (robust, wrapped), so a step that lowers the model
              lowers the loss. A loss scaled by w needs W = w (or scale r).
              Write rho with rho(0) = 0: the loss sum's float32 rounding is
              relative to the sum of |rho|.
    """

    def __init__(self, tpbs, program, x, payload=None, consts=None, loss=None):
        self.tpbs = [list(t) for t in tpbs]
        self.program = program
        self.x = x
        self.payload = payload
        self.consts = {str(k): float(v) for k, v in (consts or {}).items()}
        self.loss = loss


class _Plan:
    """A term compiled against the fit's primal: tables, specs, buffers."""

    def __init__(self, fit: 'Fit', t: int, term: Term):
        dev, fk, k = fit.dev, fit.fk, fit.k
        primal = fit.primal
        what = f'terms[{t}]'
        ndim, C = primal.ndim - 1, primal.shape[-1]
        tpbs = term.tpbs
        if not 1 <= len(tpbs) <= FIT_MAX_OPS:
            raise InvalidError(f'{what}: {len(tpbs)} tpbs (1 to {FIT_MAX_OPS})')
        for j, tpb in enumerate(tpbs):
            if validate_tpb(tpb) is not dev:
                raise DeviceMismatchError(f'{what}.tpbs[{j}] is not on the primal\'s device')
            if len(tpb) != ndim:
                raise NdimError(f'{what}.tpbs[{j}]: {len(tpb)} dims, the primal has {ndim}')
        for d in range(ndim):
            b0 = tpbs[0][d]
            for j, tpb in enumerate(tpbs[1:], 1):
                b = tpb[d]
                if b.coefficients.shape[:2] != b0.coefficients.shape[:2]:
                    raise ShapeError(f'{what}.tpbs[{j}][{d}]: (coef_period, order) '
                                     f'{b.coefficients.shape[:2]} != tpbs[0][{d}]\'s '
                                     f'{b0.coefficients.shape[:2]}: a term\'s tpbs share '
                                     'their addressing')
                if b.stride != b0.stride or b.table is not b0.table:
                    raise InvalidError(f'{what}.tpbs[{j}][{d}]: stride / table differ from '
                                       f'tpbs[0][{d}]\'s: a term\'s tpbs share their '
                                       'addressing (pass the same table tensor)')
            for j, tpb in enumerate(tpbs):
                if tpb[d].coefficients.shape[2] > 15:
                    raise InvalidError(f'{what}.tpbs[{j}][{d}]: degp1 '
                                       f'{tpb[d].coefficients.shape[2]} > 15')
        x = term.x
        if not isinstance(x, Tensor):
            raise InvalidError(f'{what}.x: expected gsvk.Tensor, got {type(x).__name__}')
        if not x._finalizer.alive:
            raise InvalidError(f'{what}.x: tensor has been freed')
        if x.device is not dev:
            raise DeviceMismatchError(f'{what}.x is on device {x.device.index}, expected {dev.index}')
        if x.dtype != ENCODED:
            raise InvalidError(f'{what}.x: dtype {x.dtype}, expected gsvk.ENCODED')
        if x.ndim != 2 or x.shape[1] != ndim:
            raise ShapeError(f'{what}.x: shape {x.shape}, expected (n, {ndim})')
        n = x.shape[0]
        pay = term.payload
        if pay is None:
            P = 0
        else:
            if not isinstance(pay, Tensor) or not pay._finalizer.alive:
                raise InvalidError(f'{what}.payload: expected a live gsvk.Tensor')
            if pay.device is not dev:
                raise DeviceMismatchError(f'{what}.payload is on device {pay.device.index}')
            if pay.dtype != _F32:
                raise InvalidError(f'{what}.payload: dtype {pay.dtype}, expected float32')
            if pay.ndim != 2 or pay.shape[0] != n:
                raise ShapeError(f'{what}.payload: shape {pay.shape}, expected ({n}, P)')
            P = pay.shape[1]
        for tt, name in ((x, 'x'), (pay, 'payload')):
            if tt is not None and tt.nbytes > dev.max_ssbo_bytes:
                raise InvalidError(f'{what}.{name}: {tt.nbytes} bytes exceeds maxStorageBufferRange')

        tr = self.trace = Trace(term.program, len(tpbs), C, P, term.consts, term.loss)
        self.const_names = tr.const_names
        if tr.J > FIT_MAX_JET:
            raise InvalidError(f'{what}: the program reads {tr.J} (tpb, channel) pairs, '
                               f'more than {FIT_MAX_JET}')
        ops = tr.ops_used                                  # tpbs the program reads
        opmap = {j: i for i, j in enumerate(ops)}
        jet = [(opmap[j], c) for j, c in tr.jet]

        # Shader dims: descending order, as apply (TUNING §2.6).
        perm = sorted(range(ndim), key=lambda d: -tpbs[0][d].coefficients.shape[1])
        self.perm = perm
        variants, opvar, vdeg = [], [[0] * ndim for _ in ops], []
        for i, d in enumerate(perm):
            vs = []
            for oi, j in enumerate(ops):
                c = tpbs[j][d].coefficients
                for v, cv in enumerate(vs):
                    if cv is c:
                        break
                else:
                    v = len(vs)
                    vs.append(c)
                opvar[oi][i] = v
            if len(vs) > FIT_MAX_VAR:
                raise InvalidError(f'{what}: dim {d} has {len(vs)} distinct pieces among '
                                   f'the tpbs, more than {FIT_MAX_VAR}')
            variants.append(vs)
            vdeg.append([c.shape[2] for c in vs])
        orders = [tpbs[0][d].coefficients.shape[1] for d in perm]
        if orders[0] > FIT_MAX_ORDER0:
            raise InvalidError(f'{what}: order {orders[0]} > {FIT_MAX_ORDER0}')
        combos = math.prod(orders)
        if combos > INT32_MAX:
            raise InvalidError(f'{what}: Π(order) = {combos} > INT32_MAX')

        # Coefficient / table concat: every variant of every dim, then the tables.
        var_off, parts, nc = np.zeros(FIT_META_INTS, np.int32), [], 0
        for i, vs in enumerate(variants):
            for v, c in enumerate(vs):
                var_off[i * FIT_MAX_VAR + v] = nc
                parts.append((c, 4 * nc))
                nc += c.nbytes // 4
        var_off[FIT_META_TOTAL] = nc
        table_base = -(-4 * nc // k.ssbo_align) * k.ssbo_align
        tables = [tpbs[0][d].table for d in perm]
        table_offs, nt = [], 0
        for tb in tables:
            table_offs.append(nt)
            parts.append((tb, table_base + 4 * nt))
            nt += tb.nbytes // 4
        self.concat_parts = parts
        self.concat_key = ('fit', tuple(t.uid for t, _ in parts))
        self.concat_bytes = table_base + 4 * nt
        self.coefs_bytes, self.table_base, self.table_bytes = 4 * nc, table_base, 4 * nt
        if self.concat_bytes > dev.max_ssbo_bytes:
            raise InvalidError(f'{what}: coefficients and tables exceed maxStorageBufferRange')

        meta = np.zeros(APPLY_META_INTS, np.int32)
        meta[0], meta[1], meta[2] = n, C, combos
        for i, d in enumerate(perm):
            b = tpbs[0][d]
            meta[_AM['coef_period']][i] = b.coefficients.shape[0]
            meta[_AM['order']][i] = orders[i]
            meta[_AM['degp1']][i] = vdeg[i][0]
            meta[_AM['stride']][i] = b.stride
            meta[_AM['table_period']][i] = b.table.shape[0]
            meta[_AM['primal_extent']][i] = primal.shape[d]
            meta[_AM['pstride']][i] = primal.strides[d]
            meta[_AM['coef_offset']][i] = var_off[i * FIT_MAX_VAR]
            meta[_AM['table_offset']][i] = table_offs[i]

        # Spec constants shared by the three pipelines, then per pipeline.
        periods = {b.table.shape[0] for b in tpbs[0]}
        strides = {b.stride for b in tpbs[0]}
        spc = n / max(1, math.prod(primal.shape[:ndim]))
        cluster_add = knobs.cluster_add_env_decision(C)
        if cluster_add is None:
            # From the samples' measured order, as apply's adjoint (docs/ORDER.md §4.1).
            pairs, changes, _, _ = k._order_stats(tpbs[0], x, primal, ())
            cluster_add = knobs.cluster_add_default(C, changes / pairs if pairs else 1.0,
                                                    fk.group_reduce, k.subgroup_size)
        if not fk.cluster_add_ok:
            cluster_add = 0
        wg_f = knobs.wg_size_value(ndim, False, True)
        wg_a = knobs.wg_size_value(ndim, True, True)
        tk_f = knobs._tile_k_env() or 1
        tk_a = knobs.tile_k_value(ndim, bool(cluster_add) and fk.group_reduce, C, spc,
                                  2 * k.subgroup_size)
        if tr.J > 32 and knobs._tile_k_env() is None:
            tk_a = 1                                         # register budget
        runs = knobs.runs_scatter(cluster_add, fk.group_reduce, tk_a, spc, k.subgroup_size)
        base = dict(ndim=ndim, max_cached_ch=C, max_register_ch=C,
                    smem_floats=knobs.smem_floats_for_call(0, nc, k.max_smem_floats_per_wg),
                    table_period=periods.pop() if len(periods) == 1 else 0,
                    stride=strides.pop() if len(strides) == 1 else INT32_MAX,
                    identity_mask=pack_identity_mask(tpbs[0][d].table.identity for d in perm),
                    dim0_cache=0, nact=ndim, cluster_add=cluster_add, queue=0,
                    **pack_degp1([g[0] for g in vdeg]),
                    **pack_x_col(perm), fit_nops=len(ops), fit_jet=len(jet), fit_nsave=tr.n_saved,
                    fit_npay=max(P, 1), fit_order0=orders[0],
                    **pack_fit_tables(opvar, vdeg, jet))
        base['sg_full'] = knobs.full_subgroups(wg_a, k.subgroup_size, cluster_add, fk.group_reduce)

        def pipeline(tape_name, tap, wg, tk, runs=0, **fields):
            """The pipeline running tape ``tape_name``: its module with the
            program spliced in (gsvk/_spirv.py), then specialised. tap: the
            adjoint's per-tap phase (_trace.tap_phase), None for a forward."""
            tp = tr.tape(tape_name)
            needx = int(any(i[0] == _trace.OP_LDX for i in tp.instrs))
            v = dict(base, wg_size=wg, tile_k=tk, runs=runs, fit_needx=needx, fit_naux=1,
                     fit_ng=tr.J, fit_merge=0)
            v.update(fields)
            if tap is None:
                slot = fk.program('fwd', fwd=(tp.instrs, tp.literals))
            else:
                slot = fk.program('adj', adj=(tp.instrs, tp.literals),
                                  tap=_trace.tap_phase(tp, tap, jet, len(ops)))
            return slot.get(tuple(v[f] for f in FIT_SPEC_FIELDS))

        self.variant = dict(base, tile_k_fwd=tk_f, tile_k_adj=tk_a, wg_fwd=wg_f, wg_adj=wg_a,
                            runs=runs)
        self.pipe_fwd = pipeline('forward', None, wg_f, tk_f)
        self.pipe_adj = (pipeline('backward', 'linear', wg_a, tk_a, runs),
                         pipeline('scaling', 'abs', wg_a, tk_a, runs))
        # hvp's and the diagonal's pipelines, and J v's buffer: on first use.
        self._pipeline, self._hvp_args = pipeline, (wg_f, tk_f, wg_a, tk_a, runs)
        self.pipe_tan, self.jv = None, None
        self.pipe_diag, self._diag_pipes, self._merge = None, {}, (None, 0)

        def gx(wg, tk, adjoint):
            g = max(1, min(-(-n // (wg * tk)), knobs.max_workgroups(k.max_group_x)))
            if not adjoint or cluster_add:
                return g
            # Per-lane atomics (CLUSTER_ADD off): residency from the samples'
            # measured working set, as apply's adjoint (§1.4). With CLUSTER_ADD,
            # the natural grid: apply's rule sizes the window its chunk queue
            # keeps contiguous, and the fit kernels stride the grid instead (§9.3).
            cap = k._adjoint_cap(tpbs[0], x, primal, wg, wg * tk, combos, C, False)
            return min(g, cap) if cap else g
        self.groups_fwd = gx(wg_f, tk_f, False)
        self.groups_adj = gx(wg_a, tk_a, True)
        self._gx, self._runs = gx, lambda tk: knobs.runs_scatter(cluster_add, fk.group_reduce,
                                                                  tk, spc, k.subgroup_size)
        self._perm_extents = [primal.shape[d] for d in perm]
        self.n, self.M = n, tr.M

        # Buffers and descriptors. The binding slot's meta UBO holds the apply
        # meta (binding 5); the fit meta is a second UBO (binding 8). Made
        # under the device lock without a transfer; Fit zeroes and fills them
        # once it has let the lock go (fill()).
        self.saved = dev.empty((max(n, 1), tr.n_saved))
        self.consts = dev.empty((max(1, len(self.const_names)),))
        self.own_payload = pay is None
        self.payload = pay if pay is not None else dev.empty((1,))
        self.slot = fk.slot(APPLY_META_INTS, len(_FIT_BINDINGS), _FIT_BINDINGS, 5)
        self.slot.write_meta(meta)
        self.fmeta_buf, self.fmeta_mem, raw, _ = dev.create_host_visible(
            4 * FIT_META_INTS, vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
        raw[:4 * FIT_META_INTS].view(np.int32)[:] = var_off
        items = self.slot.dbi_items
        for i, tt in ((0, x), (2, self.saved), (6, self.payload), (7, self.consts),
                      (9, self.saved)):
            items[i].buffer, items[i].offset, items[i].range = tt.buffer, 0, _WHOLE
        items[8].buffer, items[8].offset, items[8].range = self.fmeta_buf, 0, 4 * FIT_META_INTS
        self.term = term
        self.tensors = [x, self.saved, self.consts] + ([pay] if pay is not None else []) \
            + [t for t, _ in parts]
        self.set_consts(term.consts)

    def fill(self) -> None:
        """The buffers' first contents: transfers, so outside the device lock."""
        self.saved.zero()
        if self.own_payload:
            self.payload.zero()
        self.consts.write(self.consts_array())

    def hvp_ready(self, fit: 'Fit') -> None:
        """The tangent forward (v -> y = J v, the saved state as aux) and the
        hvp adjoint (y as aux), with y's buffer."""
        if self.pipe_tan is not None:
            return
        tr, (wg_f, tk_f, wg_a, tk_a, runs) = self.trace, self._hvp_args
        if self.jv is None:
            # The tangent forward writes every row the hvp adjoint reads (zeros
            # for NaN-skipped samples).
            self.jv = fit.dev.empty((max(self.n, 1), tr.M))
            self.tensors.append(self.jv)
        if len(self.pipe_adj) == 2:
            self.pipe_adj += (self._pipeline('hvp', 'linear', wg_a, tk_a, runs, fit_naux=tr.M),)
        self.pipe_tan = self._pipeline('tangent', None, wg_f, tk_f, fit_nsave=tr.M,
                                       fit_naux=tr.n_saved)

    def _tables(self) -> list:
        return [self.term.tpbs[0][d].table for d in self.perm]

    def merge_current(self) -> bool:
        """Whether read_merge() saw the tables as they are now."""
        return self._merge[0] == tuple((t.uid, t.version) for t in self._tables())

    def read_merge(self) -> None:
        """FIT_MERGE for the tables as they are now: the dims where two taps
        of a sample can address one coefficient. Tables are read back when
        they change: transfers, so outside the device lock (a freed table is
        left to the call's liveness check)."""
        tables = self._tables()
        key = tuple((t.uid, t.version) for t in tables)
        if self._merge[0] == key or not all(t._finalizer.alive for t in tables):
            return
        mask = 0
        for i, (t, ext) in enumerate(zip(tables, self._perm_extents)):
            if t.identity:
                clash = t.shape[1] > ext
            else:
                rows = np.mod(t.device.read(t, _capture_ok=True).astype(np.int64), ext)
                clash = any(len(set(r)) < len(r) for r in rows)
            mask |= int(clash) << i
        self._merge = (key, mask)

    def diag_ready(self, fit: 'Fit') -> None:
        """The diagonal's pipeline for read_merge()'s FIT_MERGE."""
        mask = self._merge[1]
        pipe = self._diag_pipes.get(mask)
        if pipe is None:
            tr, (_, _, wg_a, tk_a, _) = self.trace, self._hvp_args
            tr.tape('jacobian')                              # sets jac_entries
            nnz = len(tr.jac_entries)
            # G[TILE_K][nonzeros] per lane: K 1 past 32 of them.
            tk = 1 if nnz > 32 and knobs._tile_k_env() is None else tk_a
            pipe = self._diag_pipes[mask] = self._pipeline(
                'jacobian', 'square', wg_a, tk, self._runs(tk), fit_ng=max(nnz, 1),
                fit_merge=mask)
            self.groups_diag = self._gx(wg_a, tk, True)
        self.pipe_diag = pipe

    def lin_state(self) -> tuple:
        """What the saved state depends on besides the primal: the positions,
        the bases (after refresh), the payload and the constants."""
        x, pay = self.term.x, self.payload
        return (x.uid, x.version, self.concat_id, tuple(t.version for t, _ in self.concat_parts),
                pay.uid, pay.version, self.consts.version)

    def loss_ready(self, fit: 'Fit', part0: int) -> None:
        """The loss reduction's pass over this term's residuals, its partials
        from ``part0`` on."""
        tr = self.trace
        spec = dict(loss_mode=0, loss_n=self.n, loss_nsave=tr.n_saved, loss_m=self.M,
                    loss_part0=part0, loss_nparts=0, loss_col0=tr.rho0 if tr.has_loss else 0,
                    loss_rho=int(tr.has_loss))
        self.pipe_loss = fit.fk.loss.get(tuple(spec[f] for f in FIT_LOSS_SPEC_FIELDS))

    def set_consts(self, values: dict) -> None:
        """The constants' values; consts_array() is what to write (outside the
        device lock)."""
        missing = [n for n in self.const_names if n not in values]
        if missing:
            raise InvalidError(f'constants {missing} have no value')
        self.values = {n: float(values[n]) for n in self.const_names}

    def consts_array(self) -> np.ndarray:
        a = np.zeros(self.consts.shape, np.float32)
        a[:len(self.const_names)] = [self.values[n] for n in self.const_names]
        return a

    def refresh(self, k) -> None:
        """Bind the concat buffer at its current contents (a refill is queued
        ahead of the caller's submission when a basis changed)."""
        c = k._concat_for(self.concat_key, self.concat_parts, self.concat_bytes, 'fit')
        items = self.slot.dbi_items
        items[3].buffer, items[3].offset, items[3].range = c.buf, 0, max(self.coefs_bytes, 4)
        items[4].buffer, items[4].offset, items[4].range = c.buf, self.table_base, \
            max(self.table_bytes, 4)
        self.concat_id = c.id


class Fit:
    """A primal (``(*extents, n_channels)`` float32) fitted against terms.

    Every call records its passes once and resubmits them; it returns once the
    work is queued (``residuals`` and ``loss`` read back and wait)."""

    def __init__(self, primal: Tensor, terms):
        if not isinstance(primal, Tensor) or not primal._finalizer.alive:
            raise InvalidError('primal: expected a live gsvk.Tensor')
        if primal.dtype != _F32:
            raise InvalidError(f'primal: dtype {primal.dtype}, expected float32')
        if not 2 <= primal.ndim <= FIT_MAX_NDIM + 1:
            raise NdimError(f'primal: ndim {primal.ndim}: (*extents, n_channels), '
                            f'1 to {FIT_MAX_NDIM} dims')
        if not 1 <= primal.shape[-1] <= FIT_MAX_CH:
            raise ShapeError(f'primal: {primal.shape[-1]} channels (1 to {FIT_MAX_CH})')
        if primal.nbytes > primal.device.max_ssbo_bytes:
            raise InvalidError('primal exceeds maxStorageBufferRange')
        terms = list(terms)
        if not terms:
            raise InvalidError('terms: empty')
        self.dev = dev = primal.device
        self.primal = primal
        with dev._lock:
            self.k = k = kernel_for(dev)
            self.fk = fk = fit_kernel_for(k)
            self._slots = []                         # (slot, meta ints) returned on drop
            self._fmeta = []
            self._signal = 0
            self.plans = []
            try:
                for t, term in enumerate(terms):
                    p = _Plan(self, t, term)
                    self._slots.append((p.slot, APPLY_META_INTS))
                    self._fmeta.append((p.fmeta_buf, p.fmeta_mem))
                    self.plans.append(p)
                # hvp's linearisation: the state of the last forward's inputs
                # (_lin_state); only terms whose hvp and diagonal read the saved
                # state need one: saved jet entries, or a weight W(r).
                self._lin = None
                self._nonlinear = any(p.trace.reads_lin and p.n for p in self.plans)
                # The loss reduction: per term up to 256 workgroups' partials.
                self._loss_groups = [min(-(-p.n // (FIT_LOSS_WG * 8)), 256) for p in self.plans]
                self._loss_parts = None              # partials buffer, made on first use
                self._loss_out = None                # loss()'s (hi, lo) when out is None
                self._grad = None                    # step's gradient buffer
                self._D = None                       # step's scaling
                self._omega = None
                self._recs: dict[str, object] = {}
                self._upd = fk.slot(FIT_UPDATE_META_INTS, len(_FIT_UPDATE_BINDINGS),
                                    _FIT_UPDATE_BINDINGS, 3)
                self._slots.append((self._upd, FIT_UPDATE_META_INTS))
            finally:
                self._finalizer = weakref.finalize(self, _release, fk, dev, self._slots,
                                                   self._fmeta)
            self._epoch = dev.free_epoch
        # No Device transfer under the device lock: a transfer takes the
        # transfer lock first and holds it while it waits for the GPU outside
        # the device lock, so one started under it can deadlock against
        # another thread's (as _kernel.py order_stats). No other thread has
        # this fit yet.
        for p in self.plans:
            p.fill()

    # ---- public ----------------------------------------------------------------------------
    @property
    def terms(self):
        return [p.term for p in self.plans]

    def set_consts(self, term: int, **values) -> None:
        """Change term ``term``'s constants (k.name values); no recompile."""
        with self.dev._lock:
            p = self.plans[term]
            unknown = sorted(set(values) - set(p.term.consts))
            if unknown:
                raise InvalidError(f'terms[{term}]: no constants {unknown}; it has '
                                   f'{sorted(p.term.consts)}')
            p.term.consts.update({n: float(v) for n, v in values.items()})
            p.set_consts({**p.values, **values})
            a = p.consts_array()
        p.consts.write(a)                            # a transfer: outside the device lock

    def residuals(self) -> list[np.ndarray]:
        """Each term's residuals at the current primal, (n, n_residuals) float32
        in its x order; a masked sample (a NaN fraction in x) reads as NaN.

        The saved state holds zeros for a masked sample, so the loss pass
        leaves it out without reading x; the NaN rows are set here, from x
        read back with the residuals."""
        _no_capture(self.dev, 'fit.residuals')
        with self.dev._lock:
            self._check_alive()
            self._submit('residuals', None, lambda cmd: self._rec_forwards(cmd))
            self._lin = self._lin_state()
        out = []
        for p in self.plans:
            r = p.saved.numpy()[:p.n, :p.M]
            r[np.isnan(p.term.x.numpy()['frac']).any(axis=1)] = np.nan
            out.append(r)
        return out

    def loss(self, out: Tensor | None = None):
        """The sum over every term, sample and residual of rho(r) (1/2 r^2
        unless the term gives the residual a loss), at the current primal:
        the forwards run unless their inputs are unchanged since the last (as
        after ``gradient``), then a reduction on the GPU. Its sums are
        double-float, about float64's accuracy over the float32 residuals (or
        rho, relative to the sum of |rho|), in an order fixed by the sizes:
        the same residuals give the same bits.

        Returns the loss as a float (reading back two floats). With ``out``,
        a (2,) float32 tensor, it writes (hi, lo), the loss being hi + lo,
        and returns out without waiting. Inside a capture, pass ``out``."""
        if out is None:
            _no_capture(self.dev, 'fit.loss() (pass out=, a (2,) tensor)')
        with self.dev._lock:
            if out is not None:
                if not isinstance(out, Tensor) or out.device is not self.dev:
                    raise InvalidError('out: expected a gsvk.Tensor on the fit\'s device')
                if out.dtype != _F32 or out.shape != (2,):
                    raise ShapeError(f'out: {out.shape} {out.dtype}, expected (2,) float32')
                self._check_alive(out)
            else:
                self._check_alive()
                if self._loss_out is None:              # written in full by every loss
                    self._loss_out = self.dev.empty((2,))
            dst = out if out is not None else self._loss_out
            if self._loss_parts is None:
                part0 = 0
                for p, g in zip(self.plans, self._loss_groups):
                    p.loss_ready(self, part0)
                    part0 += g
                spec = dict(loss_mode=1, loss_n=0, loss_nsave=1, loss_m=1, loss_part0=0,
                            loss_nparts=part0, loss_col0=0, loss_rho=0)
                self._loss_final = self.fk.loss.get(tuple(spec[f] for f in FIT_LOSS_SPEC_FIELDS))
                # Every partial is written before the final pass reads it.
                self._loss_parts = self.dev.empty((max(part0, 1), 2))
            for p in self.plans:
                p.refresh(self.k)
            stale = self._lin != self._lin_state()
            self._captured(not stale, dst)

            def rec(cmd):
                if stale:
                    self._rec_forwards(cmd)
                    _rw_barrier(cmd)
                self._rec_loss(cmd, dst)
            self._submit('loss+forward' if stale else 'loss', (dst.uid,), rec)
            if stale:
                self._set_lin()
            _bump(dst)
        if out is not None:
            return out
        hi, lo = dst.numpy().astype(np.float64)
        return float(hi + lo)

    def gradient(self, out: Tensor, accumulate: bool = True) -> Tensor:
        """``out (+)= d loss / d primal`` (J^T psi, psi = rho'(r)); out has the
        primal's shape."""
        with self.dev._lock:
            self._check_out(out, 'out')
            self._check_alive(out)
            self._captured(False, out)
            fill = None if accumulate else out

            def rec(cmd):
                self._rec_forwards(cmd, fill)
                _rw_barrier(cmd)
                self._rec_adjoints(cmd, out, 0)
            self._submit('gradient', (out.uid, bool(accumulate)), rec)
            self._set_lin()
            _bump(out)
        return out

    def scaling(self, out: Tensor | None = None) -> Tensor:
        """The Jacobi scaling D: per coefficient, the absolute row sum of the
        loss's Gauss-Newton matrix J^T W J at the current primal (so step's
        omega < 2 is stable for a linear program and 1/2 r^2 losses; with
        rho'' <= W, omega <= 1 lowers the loss). Into ``out`` (the primal's
        shape), or the fit's own D, which step uses."""
        with self.dev._lock:
            if out is None:
                if self._D is None:                     # the recording fills it
                    self._D = self.dev.empty(self.primal.shape)
                out = self._D
            self._check_out(out, 'out')
            self._check_alive(out)
            self._captured(False, out)

            def rec(cmd):
                self._rec_forwards(cmd, out)
                _rw_barrier(cmd)
                self._rec_adjoints(cmd, out, 1)
            self._submit('scaling', (out.uid,), rec)
            self._set_lin()
            _bump(out)
        return out

    def step(self, omega: float = 1.0) -> None:
        """One Jacobi-scaled gradient step: ``primal -= omega * grad / D``, D
        from the last ``scaling()`` (made now if there is none). For a linear
        program omega in (0, 2) is stable; for a nonlinear one, refresh D with
        ``scaling()`` as the primal moves."""
        omega = float(omega)
        if self._D is None or self._grad is None:
            # Setup of the first step: a capture's replay would not redo it.
            cap = getattr(self.dev._tls, 'capture', None)
            with cap.first_only() if cap is not None else contextlib.nullcontext():
                if self._D is None:
                    self.scaling()
                if self._grad is None:
                    # Zero before the first step (the update re-zeroes it after
                    # each): a transfer, so made outside the device lock.
                    g = self.dev.zeros(self.primal.shape)
                    with self.dev._lock:
                        if self._grad is None:
                            self._grad, g = g, None
                    if g is not None:
                        g.free()
        with self.dev._lock:
            self._check_alive()
            dev = self.dev
            n = int(np.prod(self.primal.shape))
            omega_bits = int(np.array([omega], np.float32).view(np.int32)[0])
            cap = self._captured(False, self._grad, self._D)
            if cap is not None:
                # Its own (n, omega) in the capture: a later step may use another.
                upd = cap.slot_like(self._upd)
                upd.write_meta(np.array([n, omega_bits, 0, 0], np.int32))
            else:
                upd = self._upd
                if omega != self._omega:
                    if upd.signal_value > dev.completed:   # a queued step still reads it
                        dev.wait_value(upd.signal_value, 'fit.step: omega')
                    upd.meta_view[0] = n
                    upd.meta_view[1] = omega_bits
                    self._omega = omega

            def rec(cmd):
                self._rec_forwards(cmd)
                _rw_barrier(cmd)
                self._rec_adjoints(cmd, self._grad, 0)
                _rw_barrier(cmd)
                items = upd.dbi_items
                for i, tt in enumerate((self.primal, self._grad, self._D)):
                    items[i].buffer, items[i].offset, items[i].range = tt.buffer, 0, _WHOLE
                _vkCmdBindPipeline(cmd, _COMPUTE, self.fk.upd.get())
                self.k.push_descriptor(cmd, _COMPUTE, self.fk.upd.pll, 0, 4, upd.writes)
                _vkCmdDispatch(cmd, -(-n // FIT_UPDATE_LOCAL_SIZE), 1, 1)
            self._submit('step', (self._grad.uid, self._D.uid), rec, slot=self._upd)
            self._set_lin()                          # the forward's primal; stale below
            _bump(self.primal)

    def hvp(self, v: Tensor, out: Tensor, accumulate: bool = True) -> Tensor:
        """``out (+)= J^T W J v``: the loss's Gauss-Newton matrix times v, J the
        Jacobian of every residual in the primal, W each residual's loss
        weight (1 for 1/2 r^2); v and out have its shape.

        J is taken at the primal of the last forward pass (``residuals``,
        ``loss``, ``gradient``, ``scaling``), as a CG solve inside a
        Gauss-Newton step wants: a call then walks v once and scatters once
        per term. If the primal, a term's positions or a basis has changed
        since (``step`` included), the call runs the forwards first. A
        linear program's J is constant and needs no forward, unless a loss's
        W depends on r."""
        with self.dev._lock:
            self._check_out(v, 'v', read_only=True)
            self._check_out(out, 'out')
            if out is v:
                raise InvalidError('out: must not be v')
            self._check_alive(v, out)
            for p in self.plans:
                p.hvp_ready(self)
                p.refresh(self.k)
            relin = self._nonlinear and self._lin != self._lin_state()
            self._captured(self._nonlinear and not relin, v, out)
            fill = None if accumulate else out

            def rec(cmd):
                if relin:
                    self._rec_forwards(cmd)
                    _rw_barrier(cmd)
                self._rec_forwards(cmd, fill, v)
                _rw_barrier(cmd)
                self._rec_adjoints(cmd, out, 2)
            self._submit('hvp+forward' if relin else 'hvp', (v.uid, out.uid, bool(accumulate)),
                         rec)
            if relin:
                self._set_lin()
            _bump(out)
        return out

    def diagonal(self, out: Tensor, accumulate: bool = True) -> Tensor:
        """``out (+)= diag(J^T W J)``: per coefficient, the sum over samples
        and residuals of W (dr/dc_i)^2, the Gauss-Newton matrix's diagonal (for
        Marquardt damping and Jacobi preconditioning; ``scaling`` is a bound
        on its row sums instead). J is the last forward's, as for ``hvp``;
        one adjoint pass, after the forwards only if the primal, a term's x
        or a basis has changed since."""
        while True:
            for p in self.plans:
                p.read_merge()                       # table read-backs: outside the device lock
            with self.dev._lock:
                self._check_out(out, 'out')
                self._check_alive(out)
                if not all(p.merge_current() for p in self.plans):
                    continue                         # a table changed since: read it again
                for p in self.plans:
                    p.diag_ready(self)
                    p.refresh(self.k)
                relin = self._nonlinear and self._lin != self._lin_state()
                masks = tuple(p._merge[1] for p in self.plans)
                cap = self._captured(self._nonlinear and not relin, out)
                if cap is not None:
                    cap.check(('merge', id(self)), *self._merge_check(masks))

                def rec(cmd):
                    if not accumulate:
                        _vkCmdFillBuffer(cmd, out.buffer, 0, out.nbytes, 0)
                        _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
                    if relin:
                        self._rec_forwards(cmd)
                        _rw_barrier(cmd)
                    self._rec_adjoints(cmd, out, 3)
                self._submit('diagonal+forward' if relin else 'diagonal',
                             (out.uid, bool(accumulate), masks), rec)
                if relin:
                    self._set_lin()
                _bump(out)
                return out

    def _merge_check(self, masks: tuple):
        """A capture's replay check of the diagonal's FIT_MERGE: read the
        tables back (outside the device lock) if they changed, then (under it)
        the masks must be the recorded ones."""
        def prepare():
            for p in self.plans:
                p.read_merge()

        def verify() -> bool:
            if not all(p.merge_current() for p in self.plans):
                return False
            if tuple(p._merge[1] for p in self.plans) != masks:
                raise InvalidError('capture: a table changed which taps of a sample can share a '
                                   'coefficient, so the diagonal would record another pipeline; '
                                   'capture again')
            return True
        return prepare, verify

    # ---- recording ---------------------------------------------------------------------
    def _rec_forwards(self, cmd, fill: Tensor | None = None, v: Tensor | None = None) -> None:
        """Every term's forward, or with v its tangent forward (y = J v)."""
        if fill is not None:
            _vkCmdFillBuffer(cmd, fill.buffer, 0, fill.nbytes, 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        for p in self.plans:
            if p.n == 0:
                continue
            items = p.slot.dbi_items
            items[1].buffer = self.primal.buffer if v is None else v.buffer
            items[2].buffer = p.saved.buffer if v is None else p.jv.buffer
            items[9].buffer = p.saved.buffer
            _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe_fwd if v is None else p.pipe_tan)
            self.k.push_descriptor(cmd, _COMPUTE, self.fk.fwd.pll, 0, len(_FIT_BINDINGS),
                                   p.slot.writes)
            _vkCmdDispatch(cmd, p.groups_fwd, 1, 1)

    def _rec_adjoints(self, cmd, out: Tensor, mode: int) -> None:
        """Every term's adjoint into out: mode 0 gradient, 1 scaling, 2 hvp,
        3 diagonal."""
        for p in self.plans:
            if p.n == 0:
                continue
            items = p.slot.dbi_items
            items[1].buffer, items[2].buffer = out.buffer, p.saved.buffer
            items[9].buffer = p.jv.buffer if mode == 2 else p.saved.buffer
            _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe_diag if mode == 3 else p.pipe_adj[mode])
            self.k.push_descriptor(cmd, _COMPUTE, self.fk.fwd.pll, 0, len(_FIT_BINDINGS),
                                   p.slot.writes)
            _vkCmdDispatch(cmd, p.groups_diag if mode == 3 else p.groups_adj, 1, 1)

    def _rec_loss(self, cmd, out: Tensor) -> None:
        """Each term's partial sums, then the final pass into out."""
        parts = self._loss_parts.buffer
        for p, g in zip(self.plans, self._loss_groups):
            if p.n == 0:
                continue
            items = p.slot.dbi_items
            items[1].buffer, items[2].buffer, items[9].buffer = out.buffer, p.saved.buffer, parts
            _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe_loss)
            self.k.push_descriptor(cmd, _COMPUTE, self.fk.fwd.pll, 0, len(_FIT_BINDINGS),
                                   p.slot.writes)
            _vkCmdDispatch(cmd, g, 1, 1)
        _rw_barrier(cmd)
        p = self.plans[0]
        items = p.slot.dbi_items
        items[1].buffer, items[2].buffer, items[9].buffer = out.buffer, p.saved.buffer, parts
        _vkCmdBindPipeline(cmd, _COMPUTE, self._loss_final)
        self.k.push_descriptor(cmd, _COMPUTE, self.fk.fwd.pll, 0, len(_FIT_BINDINGS),
                               p.slot.writes)
        _vkCmdDispatch(cmd, 1, 1, 1)

    def _submit(self, name: str, key, record, slot=None) -> None:
        """Replay (or record) the recording ``name`` for ``key`` and queue it."""
        k = self.k
        for p in self.plans:
            p.refresh(k)
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:                          # into the capture (gsvk/capture.py)
            cap.record(record)
            return
        full_key = (key, tuple(p.concat_id for p in self.plans))
        s = slot if slot is not None else self._recs.get(name)
        if s is None:
            s = self._recs[name] = self.fk.slot(4, 1, (), 0)
            self._slots.append((s, 4))
        if s.key != full_key:
            if s.signal_value > self.dev.completed and not s.simultaneous:
                self.dev.wait_value(s.signal_value, f'fit.{name}: re-record')
            flags = _record_flags()
            _begin(s.cmd, f'fit.{name}', flags)
            record(s.cmd)
            _end(s.cmd, f'fit.{name}', self.dev.uma)
            s.key, s.simultaneous = full_key, bool(flags)
        s.submit(f'fit.{name}', wait=not knobs.async_dispatch())
        self._note_signal(s.signal_value)

    def _note_signal(self, signal: int) -> None:
        """A submission running this fit's commands signals ``signal``: its
        slots are not reused before (the finalizer's _release)."""
        self._signal = max(self._signal, signal)
        for sl, _ in self._slots:
            sl.signal_value = max(sl.signal_value, signal)

    # ---- capture (gsvk/capture.py) --------------------------------------------------------
    def _set_lin(self) -> None:
        """The forwards just recorded are the linearisation (a capture replays
        the assignment)."""
        self._lin = self._lin_state()
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:
            cap.lin(self)

    def _captured(self, assumes_current: bool, *tensors):
        """Inside a capture: this call and the tensors it binds. With
        ``assumes_current`` the call skipped the forwards, taking the saved
        state as current."""
        cap = getattr(self.dev._tls, 'capture', None)
        if cap is not None:
            cap.use_fit(self, assumes_current)
            cap.uses(*tensors)
        return cap

    def _replay_relinearise(self) -> None:
        """Before a capture's replay, under the device lock: its first call on
        this fit skipped the forwards; if the inputs moved since, run them
        first, as that call would have."""
        for p in self.plans:
            p.refresh(self.k)
        if self._lin != self._lin_state():
            self._check_alive()
            self._submit('residuals', None, lambda cmd: self._rec_forwards(cmd))
            self._lin = self._lin_state()

    def _lin_state(self) -> tuple:
        """The inputs of the forwards' saved state, as of now (plans refreshed)."""
        return (self.primal.uid, self.primal.version) + tuple(p.lin_state() for p in self.plans)

    # ---- checks ------------------------------------------------------------------------
    def _check_out(self, out, what: str, read_only: bool = False) -> None:
        if not isinstance(out, Tensor):
            raise InvalidError(f'{what}: expected gsvk.Tensor, got {type(out).__name__}')
        if out.device is not self.dev:
            raise DeviceMismatchError(f'{what} is on device {out.device.index}')
        if out.dtype != _F32 or out.shape != self.primal.shape:
            raise ShapeError(f'{what}: {out.shape} {out.dtype}, expected the primal\'s '
                             f'{self.primal.shape} float32')
        if out is self.primal and not read_only:
            raise InvalidError(f'{what}: must not be the primal')

    def _check_alive(self, *extra) -> None:
        epoch = self.dev.free_epoch
        tensors = list(extra)
        if epoch != self._epoch:
            tensors += [self.primal] + [t for p in self.plans for t in p.tensors] \
                + [t for t in (self._grad, self._D) if t is not None]
        for t in tensors:
            if not t._finalizer.alive:
                raise InvalidError('fit: a tensor it uses has been freed')
        if epoch != self._epoch:
            self._epoch = epoch


def _release(fk, dev, slots, fmeta) -> None:
    """Finalizer: hand the slots back and retire the fit-meta UBOs once the
    GPU is past the fit's last submission. No lock, no waiting."""
    signal = max([s.signal_value for s, _ in slots] + [0])
    for s, meta_ints in slots:
        fk.give_back(s, meta_ints, len(s.writes), signal)
    if dev.closed:
        return
    for buf, mem in fmeta:
        dev.retire_buffer(buf, mem)
