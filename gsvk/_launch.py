"""A gsvk.Gather or gsvk.Scatter call, after its program: validation, the
validated-call and prepared-call caches, the launch planning (shader dims,
variants, concat, metas, channel tiers, grid, the specialisation; the
defaults are gsvk/knobs.py's rules) and the recording. gsvk/gather.py
holds the API and the tracing; gsvk/_progkernel.py the device state."""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import knobs
from ._abi import (
    _AM,
    _PROG_BINDINGS,
    INT32_MAX,
    PROG_MAX_VAR,
    PROG_META_DEGP1,
    PROG_META_KMAP,
    PROG_META_TOTAL,
    PROG_QUEUE_BINDING,
    PROG_SPEC_FIELDS,
    QUEUE_ROWS,
    WALK_META_INTS,
    pack_identity_mask,
    pack_prog_tables,
    pack_x_col,
)
from ._args import scalar_slots
from ._kernel import kernel_for
from ._progkernel import PREP_CACHE_MAX, prog_kernel_for
from ._ring import (
    _COMPUTE,
    _MB_C2TC,
    _MB_T2C_RW,
    _ST_BOTTOM,
    _ST_COMPUTE,
    _ST_TOP,
    _ST_TRANSFER,
    _WHOLE,
    _barrier,
    _vkCmdBindPipeline,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
    _vkCmdResetQueryPool,
    _vkCmdWriteTimestamp,
)
from .basis import table_of
from .device import Tensor, _writable
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, ShapeError
from .validate import MAX_NDIM, validate_tpb

_F32 = np.dtype(np.float32)
_uids = itertools.count(1)


# ---- validation -----------------------------------------------------------------------------

def _check_tpbs(prog, tpbs, ndim: int, dev, op: str) -> list:
    if isinstance(tpbs, (str, bytes)) or not hasattr(tpbs, '__iter__'):
        raise InvalidError(f'{op}: tpbs is a list of tpbs (each a list of Basis1D per dim)')
    tpbs = [list(t) for t in tpbs]
    need = max(prog._ops) + 1
    if len(tpbs) < need:
        raise InvalidError(f'{op}: {len(tpbs)} tpbs, the program reads tpb {need - 1}')
    for j in prog._ops:
        tpb = tpbs[j]
        if validate_tpb(tpb) is not dev:
            raise DeviceMismatchError(f'{op}: tpbs[{j}] is not on the primal\'s device')
        if len(tpb) != ndim:
            raise ShapeError(f'{op}: tpbs[{j}]: {len(tpb)} dims, the primal has {ndim}')
    j0 = prog._ops[0]
    for d in range(ndim):
        b0 = tpbs[j0][d]
        for j in prog._ops:
            b = tpbs[j][d]
            if b.pieces.shape[:2] != b0.pieces.shape[:2]:
                raise ShapeError(f'{op}: tpbs[{j}][{d}]: (coef_period, order) '
                                 f'{b.pieces.shape[:2]} != tpbs[{j0}][{d}]\'s '
                                 f'{b0.pieces.shape[:2]}: the tpbs share their addressing')
            if b.stride != b0.stride or b.table is not b0.table:
                raise InvalidError(f'{op}: tpbs[{j}][{d}]: stride / table differ from '
                                   f'tpbs[{j0}][{d}]\'s: the tpbs share their addressing '
                                   '(pass the same table tensor, or None for each)')
    return tpbs


def merge_tables(tpbs, field, ops):
    """Per dim, whether two taps of a sample can share a coefficient, as
    readers of the bases' tables (a nonlinear tap's merge mask); validation
    proper happens under the lock."""
    try:
        tpb = list(list(tpbs)[ops[0]])
        ext = field.shape[:len(tpb)]
        return [_TableRead(b, int(e)) for b, e in zip(tpb, ext)]
    except (TypeError, AttributeError, IndexError):
        return []


class _TableRead:
    """A basis's table rows mod the extent, read back when the table changes
    (an identity table clashes exactly when the order passes the extent)."""
    _cache: dict = {}

    __slots__ = ('t', 'order', 'ext')

    def __init__(self, b, ext: int):
        self.t, self.order, self.ext = b.table, b.pieces.shape[1], ext

    def key(self):
        t = self.t
        return (0, self.order, self.ext) if t is None else (t.uid, t.version, self.ext)

    def read(self) -> None:
        t = self.t
        if self.key() in _TableRead._cache:
            return
        if t is None:
            clash = self.order > self.ext
        elif not isinstance(t, Tensor) or not t.alive:
            return
        else:
            rows = np.mod(t.device._read(t, _capture_ok=True).astype(np.int64), self.ext)
            clash = any(len(set(r)) < len(r) for r in rows)
        if len(_TableRead._cache) > 256:
            _TableRead._cache.clear()
        _TableRead._cache[self.key()] = bool(clash)

    def clash(self):
        return _TableRead._cache.get(self.key())


def call(prog, kind, tpbs, x, field, outs, ins, k, at, shared, accumulate, tables=None,
         masked: str | None = None):
    """Validate, prepare (cached) and queue one call. False when a table a
    nonlinear tap's merge depends on changed since it was read: read again;
    'zero' when a scatter with no samples must clear out (a transfer: the
    caller does it, outside the device lock)."""
    op = 'Gather' if kind == 'gather' else 'Scatter'
    if not isinstance(x, Tensor):
        raise InvalidError(f'{op}: x: expected gsvk.Tensor, got {type(x).__name__}')
    mask_zero = masked != 'keep'
    dev = x.device
    with dev._lock:
        epoch = dev._free_epoch                  # before the liveness checks
        for name, t in (('x', x), ('primal' if kind == 'gather' else 'out', field)):
            if not isinstance(t, Tensor):
                raise InvalidError(f'{op}: {name}: expected gsvk.Tensor, got {type(t).__name__}')
        tensors = [x, field] + list(outs) + list(ins) + ([k] if isinstance(k, Tensor) else [])
        for t in tensors:
            if t.device is not dev:
                raise DeviceMismatchError(f'{op}: tensors on devices {dev.index} and '
                                          f'{t.device.index}')
            if not t.alive:
                raise InvalidError(f'{op}: a tensor has been freed')
        if x.dtype != ENCODED:
            raise InvalidError(f'{op}: x: dtype {x.dtype}, expected gsvk.ENCODED')
        fname = 'primal' if kind == 'gather' else 'out'
        if field.dtype != _F32:
            raise InvalidError(f'{op}: {fname}: dtype {field.dtype}, expected float32')
        ndim = field.ndim - 1
        if ndim < 1:
            raise ShapeError(f'{op}: {fname}: shape {field.shape}, expected (*extents, channels)')
        if ndim > MAX_NDIM:
            raise ShapeError(f'{op}: {ndim} dims, at most {MAX_NDIM}')
        C = field.shape[-1]
        if C == 0 or C % prog.K:
            raise ShapeError(f'{op}: {fname} has {C} channels, not a multiple of the '
                             f'program\'s {prog.K} components')
        B = C // prog.K                                  # groups
        if x.ndim != 2 or x.shape[1] != ndim:
            raise ShapeError(f'{op}: x: shape {x.shape}, expected (n, {ndim})')
        n = x.shape[0]
        if len(ins) != prog.n_in:
            raise InvalidError(f'{op}: {len(ins)} inputs, the program takes {prog.n_in}')
        if isinstance(shared, (str, bytes)) or not hasattr(shared, '__iter__'):
            raise InvalidError(f'{op}: shared is a list of input indices')
        shared = list(shared)
        for i in shared:
            if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) \
                    or not 0 <= i < len(ins):
                raise InvalidError(f'{op}: shared[...] = {i!r}: an index into ins')
        # An input is per group, (n, B w), unless shared by the groups, (n, w).
        widths, grouped = [], 0
        for i, t in enumerate(ins):
            if t.dtype != _F32 or t.ndim != 2 or t.shape[0] != n:
                raise ShapeError(f'{op}: ins[{i}]: {t.shape} {t.dtype}, expected ({n}, width) '
                                 'float32')
            if i in shared:
                w = t.shape[1]
            else:
                grouped |= 1 << i
                if t.shape[1] % B:
                    raise ShapeError(f'{op}: ins[{i}] has {t.shape[1]} columns, not a multiple '
                                     f'of the {B} groups (or mark it shared)')
                w = t.shape[1] // B
            if w < max(prog.in_cols[i], 1):
                raise ShapeError(f'{op}: ins[{i}] has {w} columns a group, the program reads '
                                 f'column {prog.in_cols[i] - 1}')
            widths.append(w)
        for o, t in enumerate(outs):
            if t.dtype != _F32 or t.shape != (n, B * prog.widths[o]):
                raise ShapeError(f'{op}: outs[{o}]: {t.shape} {t.dtype}, expected '
                                 f'({n}, {B * prog.widths[o]}) float32 ({B} groups of '
                                 f'{prog.widths[o]})')
            _writable(t, op)
            if t.aliases(field) or t.aliases(x):
                raise InvalidError(f'{op}: outs[{o}] is the primal or x')
            # An output that is an input: each (sample, group) row is read
            # before it is written, so the input must have the output's
            # layout and be read per group (a shared row is every group's).
            for i, u in enumerate(ins):
                if t.aliases(u) and not (t.shape == u.shape and (
                        B == 1 or (i not in shared and widths[i] == prog.widths[o]))):
                    raise InvalidError(
                        f'{op}: outs[{o}] overlaps ins[{i}]: an output can be an input only '
                        'with its shape, read per group (not shared), so that each row is '
                        'read before it is written')
        if len(outs) == 2 and outs[0].aliases(outs[1]):
            raise InvalidError(f'{op}: the two outputs are one tensor')
        if kind == 'scatter':
            _writable(field, op)
            if any(field.aliases(t) for t in ins) or field.aliases(x):
                raise InvalidError(f'{op}: out is an input or x')
        kmap = scalar_slots(prog.names, k, at, outs + ([field] if kind == 'scatter' else []), op)
        if prog.names and kind == 'scatter' and field.aliases(k):
            raise InvalidError(f'{op}: k must not be out')
        for t in tensors:
            if t.nbytes > dev.max_ssbo_bytes:
                raise InvalidError(f'{op}: a tensor exceeds maxStorageBufferRange')
        tpbs = _check_tpbs(prog, tpbs, ndim, dev, op)
        merge = 0
        if tables is not None:
            clashes = [t.clash() for t in tables]
            if any(c is None for c in clashes) or len(tables) != ndim:
                return False                         # changed since read: read again
            perm = _perm(tpbs, prog._ops[0], ndim)
            merge = sum(int(clashes[d]) << i for i, d in enumerate(perm))
        if n == 0:
            return 'zero' if kind == 'scatter' and not accumulate else True
        kern = kernel_for(dev)
        pk = prog_kernel_for(kern)
        key = (prog._uid, kind, tuple(tuple((b.pieces.uid, _table_uid(b), b.stride)
                                            for b in tpbs[j]) for j in prog._ops),
               x.uid, field.uid, tuple(t.uid for t in ins), tuple(t.uid for t in outs),
               k.uid if isinstance(k, Tensor) else 0, kmap, bool(accumulate), merge, grouped,
               bool(mask_zero))
        # This path validates every tensor, so a cached prep (keyed on uids,
        # which are never reused) is for live tensors.
        prep = pk.preps.get(key)
        if prep is None:
            prep = prepare(prog, kind, kern, pk, tpbs, x, field, widths, grouped, kmap, merge,
                           mask_zero)
            if len(pk.preps) >= PREP_CACHE_MAX:
                pk.preps.clear()
            pk.preps[key] = prep
        if tables is None:                      # the next identical call: _fast
            ck = call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked)
            if len(pk.calls) >= PREP_CACHE_MAX:
                pk.calls.clear()
            pk.calls[ck] = [prep, epoch]
        if tables is not None and dev.capturing:
            dev.current_capture._check(('merge', prog._uid, tuple(t.key()[:1] for t in tables)),
                                      *_merge_check(tables, merge, perm))
        run(prep, kind, kern, pk, tpbs, x, field, ins, outs, k, accumulate)
    return True


def _table_uid(b) -> int:
    """A basis's table in a cache key: its uid, 0 for the identity (the
    order, which fixes it, is in the pieces' shape)."""
    return 0 if b.table is None else b.table.uid


def call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked):
    """A call's identity as passed: the program, the tensors' uids (never
    reused), the arguments as given, then the tpbs' (piece, table, stride)
    per op and dim (the one variable-length part, last)."""
    return (prog._uid, x.uid, field.uid, 0 if k is None else k.uid, accumulate, masked,
            tuple([t.uid for t in ins]), tuple([t.uid for t in outs]),
            tuple(at.items()) if at else None, tuple(shared) if shared else None,
            *[(b.pieces.uid, _table_uid(b), b.stride) for j in prog._ops for b in tpbs[j]])


_SEQ = (list, tuple)


def fast(prog, kind, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked,
         written) -> bool:
    """Run a call validated before with the same tensors and arguments
    (ProgKernel.calls): directly while
    nothing on the device has been freed since, else once its tensors are
    found alive. False when it is not such a call: the caller validates
    (and reports). Not for a nonlinear tap, whose merge reads the tables."""
    try:
        if type(ins) not in _SEQ or type(outs) not in _SEQ or type(shared) not in _SEQ:
            return False                        # (an iterator is read once, by validation)
        ck = call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked)
        dev = x.device
        kern = dev._kernel
        ent = kern.prog.calls.get(ck)
    except (AttributeError, TypeError, IndexError, KeyError):
        return False
    if ent is None:
        return False
    with dev._lock:
        if dev._kernel is not kern:              # released meanwhile
            return False
        epoch = dev._free_epoch
        if ent[1] != epoch:
            if not _alive(prog, tpbs, x, field, outs, ins, k):
                return False
            ent[1] = epoch
        for t in written:
            if t.read_only:
                return False
        run(ent[0], kind, kern, kern.prog, tpbs, x, field, ins, outs, k, accumulate)
    return True


def _alive(prog, tpbs, x, field, outs, ins, k) -> bool:
    for t in (x, field, *outs, *ins):
        if not t.alive:
            return False
    if k is not None and not k.alive:
        return False
    for j in prog._ops:
        for b in tpbs[j]:
            if not (b.pieces.alive and (b.table is None or b.table.alive)):
                return False
    return True


def _merge_check(tables, mask, perm):
    """A capture's replay check of a nonlinear tap's merge: read the tables
    back (outside the device lock) if they changed, then (under it) the mask
    must be the recorded one."""
    def prepare():
        for t in tables:
            t.read()

    def verify() -> bool:
        clashes = [t.clash() for t in tables]
        if any(c is None for c in clashes):
            return False
        if sum(int(clashes[d]) << i for i, d in enumerate(perm)) != mask:
            raise InvalidError('capture: a table changed which taps of a sample can share a '
                               'coefficient, so the scatter would record another pipeline; '
                               'capture again')
        return True
    return prepare, verify


def _perm(tpbs, j0: int, ndim: int) -> list:
    """Shader dims: descending order of basis order (TUNING §2.6)."""
    return sorted(range(ndim), key=lambda d: -tpbs[j0][d].pieces.shape[1])


# ---- planning and recording -------------------------------------------------------------------

class _Prep:
    """A call's derived state. No tensor references: ``parts`` names the
    concat's sources as (tpb, dim, 'pieces' | 'table', byte offset), taken
    from the call's tpbs when it runs."""
    __slots__ = ('uid', 'pipe', 'meta', 'pmeta', 'parts', 'concat_key', 'concat_bytes',
                 'coefs_bytes', 'table_base', 'table_bytes', 'groups', 'queue', 'variant',
                 'direct')


#: Accumulator floats a lane may hold for the gather's jets (TILE_K x
#: register groups x jet) or the general scatter's G and tap values: the
#: largest register tier of one-float channels, 16 at TILE_K 2.
REG_BUDGET = 32


def _tiers(prog, kind, B: int, ndim: int, cpu: bool) -> tuple:
    """(chunk, register tier) in the module's unit: the gather's groups, the
    scatter's channels. With one component and a one-entry jet (or the linear
    one-tpb tap) the channel tiers exactly (knobs.channel_tier); a wider
    jet takes as many groups as the tier has channels' worth of
    accumulators, at least one; the general scatter's tap holds each
    register group's G, register tier only."""
    K = prog.K
    if kind == 'gather':
        J = len(prog.jet)
        mcc, reg = knobs.channel_tier(B * J, ndim, cpu)
        cg = max(1, mcc // J)
        rg = cg if reg >= mcc else reg // J
        return cg, rg
    if prog._tap_linear:
        mcc, reg = knobs.channel_tier(B * K, ndim, cpu)
        cg = max(1, mcc // K)
        rg = cg if reg >= mcc else reg // K
        return cg * K, rg * K
    env = knobs._max_cached_ch_env()
    cg = max(1, env // K) if env is not None else \
        max(1, min(B, REG_BUDGET // (prog._n_g + K)))
    return cg * K, cg * K


def prepare(prog, kind, k, pk, tpbs, x, field, widths, grouped, kmap, merge,
            mask_zero) -> _Prep:
    """Everything a call derives from its validated inputs: shader dims
    (descending order, order-1 dims last and folded), variants, the
    coefficient and table concat, the metas, the channel tiers, combo split,
    dim-0 cache, staged store, grid, chunk queue and residency, and the
    specialisation."""
    dev = k.dev
    ndim, C = field.ndim - 1, field.shape[-1]
    K = prog.K
    B = C // K
    n = x.shape[0]
    adjoint = kind == 'scatter'
    cpu = dev.type == 'cpu'
    ops = prog._ops
    opmap = {j: i for i, j in enumerate(ops)}
    jet = [(opmap[j], c) for j, c in prog.jet]
    perm = _perm(tpbs, ops[0], ndim)
    variants, opvar, vdeg = [], [[0] * ndim for _ in ops], []
    for i, d in enumerate(perm):
        vs = []
        for oi, j in enumerate(ops):
            c = tpbs[j][d].pieces
            for v, cv in enumerate(vs):
                if cv is c:
                    break
            else:
                v = len(vs)
                vs.append(c)
            opvar[oi][i] = v
        if len(vs) > PROG_MAX_VAR:
            raise InvalidError(f'{kind}: dim {d} has {len(vs)} distinct pieces among the tpbs, '
                               f'more than {PROG_MAX_VAR}')
        variants.append(vs)
        vdeg.append([c.shape[2] for c in vs])
    b0 = tpbs[ops[0]]
    orders = [b0[d].pieces.shape[1] for d in perm]
    combos = math.prod(orders)
    if combos > INT32_MAX:
        raise InvalidError(f'{kind}: Π(order) = {combos} > INT32_MAX')
    # Dims with order > 1 come first after the sort; the order-1 dims after
    # them fold into a per-op tail as a sample loads (SPEC_NACT).
    nact = max(1, sum(1 for o in orders if o > 1))

    # Coefficient / table concat: every variant of every dim, then the tables.
    pmeta = np.zeros(pk.meta_ints - pk.pmeta_off // 4, np.int32)
    parts, srcs, nc = [], [], 0
    for i, vs in enumerate(variants):
        d = perm[i]
        for v, c in enumerate(vs):
            pmeta[i * PROG_MAX_VAR + v] = nc
            pmeta[PROG_META_DEGP1 + i * PROG_MAX_VAR + v] = c.shape[2]
            j = next(ops[oi] for oi in range(len(ops)) if opvar[oi][i] == v)
            parts.append((c, 4 * nc))
            srcs.append((j, d, 'pieces', 4 * nc))
            nc += c.nbytes // 4
    pmeta[PROG_META_TOTAL] = nc
    pmeta[PROG_META_KMAP:PROG_META_KMAP + len(kmap)] = kmap
    table_base = -(-4 * nc // k.ssbo_align) * k.ssbo_align
    table_offs, nt = [], 0
    tables = [table_of(b, dev) for b in b0]
    for d in perm:
        tb = tables[d]
        table_offs.append(nt)
        parts.append((tb, table_base + 4 * nt))
        srcs.append((ops[0], d, 'table', table_base + 4 * nt))
        nt += tb.nbytes // 4
    p = _Prep()
    p.uid = next(_uids)
    p.parts, p.pmeta = srcs, pmeta
    p.concat_key = ('prog', tuple(t.uid for t, _ in parts))
    p.concat_bytes = table_base + 4 * nt
    p.coefs_bytes, p.table_base, p.table_bytes = 4 * nc, table_base, 4 * nt
    # One piece and one table (1D, one variant): bound as they are, with no
    # concat. (tpb, dim) of each.
    p.direct = (srcs[0][0], srcs[0][1], srcs[1][0], srcs[1][1]) if len(srcs) == 2 else None
    if p.concat_bytes > dev.max_ssbo_bytes:
        raise InvalidError(f'{kind}: coefficients and tables exceed maxStorageBufferRange')

    meta = np.zeros(WALK_META_INTS, np.int32)
    meta[0], meta[1], meta[2], meta[3] = n, C, combos, int(adjoint)
    for i, d in enumerate(perm):
        b = b0[d]
        meta[_AM['coef_period']][i] = b.pieces.shape[0]
        meta[_AM['order']][i] = orders[i]
        meta[_AM['degp1']][i] = vdeg[i][0]
        meta[_AM['stride']][i] = b.stride
        meta[_AM['table_period']][i] = tables[d].shape[0]
        meta[_AM['primal_extent']][i] = field.shape[d]
        meta[_AM['pstride']][i] = field.strides[d]
        meta[_AM['coef_offset']][i] = pmeta[i * PROG_MAX_VAR]
        meta[_AM['table_offset']][i] = table_offs[i]
    p.meta = meta

    # Channel tiers (the gather's in groups, the scatter's in channels).
    mcc, reg = _tiers(prog, kind, B, ndim, cpu)
    unit = len(jet) if kind == 'gather' else 1           # floats a tier slot holds
    J = len(jet)
    smem_floats = knobs.smem_floats_for_call(nc, k.max_smem_floats_per_wg)
    wg = knobs.wg_size_value(ndim, adjoint, reg >= mcc)
    spc = n / max(1, math.prod(field.shape[:ndim]))
    if adjoint:
        cluster_add = knobs.cluster_add_env_decision(C)
        if cluster_add is None:
            # From the samples' measured order (docs/ORDER.md §4.1).
            pairs, changes, _, _ = pk.order_stats(b0, x, field, ())
            cluster_add = knobs.cluster_add_default(C, changes / pairs if pairs else 1.0,
                                                    pk.group_reduce, pk.subgroup_size)
        if not pk.cluster_add_ok:
            cluster_add = 0
        tk = knobs.tile_k_value(ndim, bool(cluster_add) and pk.group_reduce, C, spc,
                                2 * pk.subgroup_size)
        # The general tap's G and values per register group: K 1 past the budget.
        if not prog._tap_linear and knobs._tile_k_env() is None \
                and tk * (mcc // K) * (prog._n_g + K) > REG_BUDGET:
            tk = 1
    else:
        cluster_add = 0
        tk = knobs.tile_k_value(ndim, False, C, spc, 2 * pk.subgroup_size)
        if knobs._tile_k_env() is None and tk * max(reg, 1) * J > REG_BUDGET:
            tk = 1
    periods = {t.shape[0] for t in tables}
    strides = {b.stride for b in b0}
    out_cols = B * prog.widths[0] if kind == 'gather' else C
    coalesce = knobs.coalesce_dual(out_cols, ndim, adjoint, mcc, reg, cpu)
    cs0, cs1 = knobs.combo_split(ndim, adjoint, n, orders, tk, wg, mcc, reg, cpu)
    npre = len(prog._pre) if kind == 'gather' else 0
    if kind == 'gather' and (coalesce or cs0 * cs1 > 1):
        # The staging tile holds a row of every group's jet a lane; acc_smem's
        # one float and s_queue_next besides (_check_resources).
        stage = tk * wg * (mcc * J + 1)
        if 4 * (smem_floats + stage + 2) > pk.max_smem_bytes:
            coalesce, cs0, cs1 = 0, 1, 1
    nvar0 = len(vdeg[0])
    dim0 = knobs.dim0_cache(ndim, orders[0], cs0, tk, adjoint, mcc * unit)
    if dim0 and nvar0 * dim0 * tk > knobs.DIM0_CACHE_MAX:
        dim0 = 0
    chunk = wg // (cs0 * cs1) * tk
    n_chunks = -(-n // chunk)
    group_x = min(n_chunks, knobs.max_workgroups(k.max_group_x))
    if adjoint:
        cap = pk.adjoint_cap(b0, x, field, wg, chunk, combos, C, bool(cluster_add))
    else:
        cap = (knobs.residency_override() or 0) * max(0, dev.sm_count)
    if cap:
        group_x = min(group_x, cap)
    units = B if kind == 'gather' else C
    group_y = min(knobs.chunk_split(units, mcc, group_x, cpu), pk.max_group_y, QUEUE_ROWS)
    if cap:
        group_x = max(1, min(group_x, cap // group_y))
    queue = int(bool(cap) and group_x < n_chunks)

    v = dict(ndim=ndim, max_cached_ch=mcc, max_register_ch=reg, tile_k=tk, wg_size=wg,
             smem_floats=smem_floats,
             table_period=periods.pop() if len(periods) == 1 else 0,
             stride=strides.pop() if len(strides) == 1 else INT32_MAX,
             identity_mask=pack_identity_mask(b0[d].table is None for d in perm),
             dim0_cache=dim0, nact=nact, queue=queue,
             **pack_x_col(perm),
             coalesce_dual=coalesce, combo_split0=cs0, combo_split1=cs1,
             cluster_add=cluster_add, runs=0, sg_full=0,
             prog_k=K, prog_nops=len(ops), prog_jet=max(J, 1),
             prog_ng=getattr(prog, '_n_g', 1), prog_nk=len(kmap),
             prog_nout0=prog.widths[0] if kind == 'gather' else 1,
             prog_nout1=(prog.widths[1] if len(prog.widths) > 1 else 0) if kind == 'gather'
             else 0,
             prog_nin0=(widths + [1, 1, 1])[0], prog_nin1=(widths + [1, 1, 1])[1],
             prog_nin2=(widths + [1, 1, 1])[2], prog_grouped=grouped,
             prog_merge=merge if adjoint else 0,
             prog_tap_linear=int(adjoint and prog._tap_linear),
             prog_mask_zero=int(mask_zero), prog_npre=npre,
             **pack_prog_tables(opvar, vdeg, jet))
    if adjoint:
        v['sg_full'] = knobs.full_subgroups(wg, pk.subgroup_size, cluster_add, pk.group_reduce)
        v['runs'] = knobs.runs_scatter(cluster_add, pk.group_reduce, tk, spc, pk.subgroup_size)
    check_resources(pk, v, unit, kind)
    p.variant = v
    p.pipe = prog._slot(pk).get(tuple(v[f] for f in PROG_SPEC_FIELDS))
    p.groups = (group_x, group_y)
    p.queue = bool(queue)
    return p


def check_resources(pk, v: dict, unit: int, kind: str) -> None:
    """A variant must fit the device's workgroup and shared-memory limits
    (knob overrides can exceed them, and the driver then fails or hangs)."""
    wg = v['wg_size']
    if wg > min(pk.max_wg_invocations, pk.max_wg_size_x):
        raise InvalidError(f'{kind}: WG_SIZE={wg} exceeds the device limit '
                           f'{min(pk.max_wg_invocations, pk.max_wg_size_x)}')
    # The module's shared declarations: smem, acc_smem, the gather's stage
    # (one float unless staged; the scatter has none) and s_queue_next.
    smem_slots = v['max_cached_ch'] - v['max_register_ch']
    acc = v['tile_k'] * smem_slots * unit * wg if smem_slots > 0 else 1
    if kind == 'gather':
        staged = (v['coalesce_dual'] or v['combo_split0'] * v['combo_split1'] > 1) \
            and smem_slots <= 0
        stage = v['tile_k'] * wg * (v['max_cached_ch'] * unit + 1) if staged else 1
    else:
        stage = 0
    need = 4 * (v['smem_floats'] + acc + stage + 1)
    if need > pk.max_smem_bytes:
        raise InvalidError(f'{kind}: the variant needs {need} bytes of shared memory, the '
                           f'device has {pk.max_smem_bytes} (TILE_K={v["tile_k"]}, '
                           f'WG_SIZE={wg}, MAX_CACHED_CH={v["max_cached_ch"]}, '
                           f'MAX_REGISTER_CH={v["max_register_ch"]}); lower the '
                           'GSVK_* overrides')


def run(p: _Prep, kind, k, pk, tpbs, x, field, ins, outs, kt, accumulate) -> None:
    """Refresh the concat buffer, replay or record the call, submit."""
    dev = k.dev
    op = 'Gather' if kind == 'gather' else 'Scatter'
    capturing = getattr(dev._tls, 'capture', None) is not None
    # GPU timestamps around the recording when the kernel takes them
    # (ProgKernel.timestamps: GSVK_DEBUG, or a bench).
    do_ts = pk.timestamps and not capturing
    if p.direct is not None:
        j, d, jt, dt = p.direct
        cb, tb = tpbs[j][d].pieces, table_of(tpbs[jt][dt], dev)
        srcs = (cb, tb)
        key = (p.uid, do_ts)
    else:
        parts = [(tpbs[j][d].pieces if what == 'pieces' else table_of(tpbs[j][d], dev), off)
                 for j, d, what, off in p.parts]
        c = k._concat_for(p.concat_key, parts, p.concat_bytes, op)
        srcs = [t for t, _ in parts]
        key = (p.uid, c.id, do_ts)
    pk.last_prep = p
    adjoint = kind == 'scatter'
    fill = adjoint and not accumulate
    uses = ([x, field, *ins, *outs, *srcs] + ([kt] if kt is not None else [])
            if capturing else ())             # a capture records what the call reads

    def record(slot):
        mv = slot.meta_view
        mv[:WALK_META_INTS] = p.meta
        off = pk.pmeta_off // 4
        mv[off:off + len(p.pmeta)] = p.pmeta
        items = slot.dbi_items
        dummy = x.buffer
        if adjoint:
            bound = {0: x, 1: field, 6: ins[0] if len(ins) > 0 else None,
                     9: ins[1] if len(ins) > 1 else None, 2: ins[2] if len(ins) > 2 else None}
        else:
            bound = {0: x, 1: field, 2: outs[0], 10: outs[1] if len(outs) > 1 else None,
                     6: ins[0] if len(ins) > 0 else None, 9: ins[1] if len(ins) > 1 else None,
                     11: ins[2] if len(ins) > 2 else None}
        bound[7] = kt
        for b in (0, 1, 2, 6, 7, 9, 10, 11):
            t = bound.get(b)
            items[b].buffer, items[b].offset, items[b].range = \
                (t.buffer if t is not None else dummy), 0, _WHOLE
        if p.direct is not None:
            items[3].buffer, items[3].offset, items[3].range = cb.buffer, 0, _WHOLE
            items[4].buffer, items[4].offset, items[4].range = tb.buffer, 0, _WHOLE
        else:
            items[3].buffer, items[3].offset, items[3].range = c.buf, 0, max(p.coefs_bytes, 4)
            items[4].buffer, items[4].offset, items[4].range = c.buf, p.table_base, \
                max(p.table_bytes, 4)
        items[8].buffer, items[8].offset, items[8].range = \
            slot.meta_ubo, slot.meta_offset + pk.pmeta_off, 4 * len(p.pmeta)
        q = items[PROG_QUEUE_BINDING]
        q.buffer, q.offset, q.range = pk.chunk_queue.buf, 0, _WHOLE
        cmd = slot.cmd
        ts_lo = 2 * slot.index
        if do_ts:
            _vkCmdResetQueryPool(cmd, pk.query_pool, ts_lo, 2)
            _vkCmdWriteTimestamp(cmd, _ST_TOP, pk.query_pool, ts_lo)
        if p.queue:
            _barrier(cmd, _ST_COMPUTE, _ST_TRANSFER, _MB_C2TC)
            _vkCmdFillBuffer(cmd, pk.chunk_queue.buf, 0, 4 * p.groups[1], 0)
        if fill:
            _vkCmdFillBuffer(cmd, field.buffer, 0, field.nbytes, 0)
        if fill or p.queue:
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe)
        k.push_descriptor(cmd, _COMPUTE, pk.layout.pll, 0, len(_PROG_BINDINGS), slot.writes)
        _vkCmdDispatch(cmd, p.groups[0], p.groups[1], 1)
        if do_ts:
            _vkCmdWriteTimestamp(cmd, _ST_BOTTOM, pk.query_pool, ts_lo + 1)
    slot = k.run(pk.ring, pk.index, key, op, uses, (field,) if adjoint else outs, record)
    if do_ts:                  # read when the slot is reclaimed, or by wait_idle
        slot.ts_pending = (adjoint, field.ndim - 1, x.shape[0])
