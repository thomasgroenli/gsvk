"""Float64 oracles: one per kernel, taking that kernel's own arguments.

    gsvk.evaluate(tpb, x, primal, dual)       reference.evaluate(tpb, x, primal, dual)
    gsvk.spread(tpb, x, primal, dual)            reference.spread(tpb, x, primal, dual)
    g(tpbs, x, primal, outs, ins=..., k=S, at=)  reference.gather(g, tpbs, x, primal, outs, ...)
    s(tpbs, x, primal, ins=..., k=S, at=)        reference.scatter(s, tpbs, x, primal, ...)
    m(outs, ins, k=S, at=)                       reference.map(m, outs, ins, k=S, at=)
    gsvk.order_stats(tpb, x, shape, windows)     reference.order_stats(tpb, x, shape, windows)

Each takes what the call takes, gsvk.Tensor or numpy arrays alike: a tpb
is a list of gsvk.Basis1D per dim, whose ``pieces`` and ``table`` may be
tensors or arrays (``table=None`` for the identity). Instead of returning
nothing and writing a tensor, an oracle returns the arrays the call would
leave in the tensors it writes, from the values it was given. Scalars are
the call's ``k`` and ``at``, or ``k={name: value}``.

The encode oracle is :meth:`gsvk.KnotVector.encode`; ``bucket_keys`` is the
histogram's. The builder oracles (:func:`bspline`, :func:`ispline`,
:func:`dx`, :func:`integral`) are genspline's scalar builders, ported with
fixes to their numerics (gsvk/_reference_builders.py).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ._reference_builders import (bspline, dx, fd, integral,  # noqa: F401 (the builder oracles)
                                  integral_transform, ispline)
from .device import Tensor
from .encoded import ENCODED
from .errors import InvalidError

__all__ = ['bspline', 'bucket_keys', 'dx', 'fd', 'gather', 'integral', 'integral_transform',
           'evaluate', 'ispline', 'map', 'order_stats', 'scatter', 'spread']


def _host(a, dtype=np.float64) -> np.ndarray:
    """A tensor's contents or an array, as a numpy array."""
    if isinstance(a, Tensor):
        a = a.numpy()
    return np.asarray(a) if dtype is None else np.asarray(a, dtype)


def _encoded(x_encoded):
    x = _host(x_encoded, None)
    if x.dtype != ENCODED:
        raise InvalidError(f'x_encoded: dtype {x.dtype}, expected gsvk.ENCODED '
                        '(gsvk.pack_encoded converts interval + frac floats)')
    return x


def _basis(b) -> tuple:
    """(pieces float64 (coef_period, order, degp1), stride, table int64
    (period, order)) of one dim's basis; the identity table for None."""
    p = _host(b.pieces)
    t = (np.arange(p.shape[1], dtype=np.int64)[None] if b.table is None
         else _host(b.table, np.int64))
    return p, int(b.stride), t


def _walk(tpbs, ops, x, extents):
    """The stencil walk of a sample set, float64: (rows, combos), rows the
    unmasked samples, combos per combo (primal offset in channel rows, {j:
    tpb j's weight}) over those rows. The tpbs share their addressing, so
    tpb ops[0]'s strides and tables address them all."""
    ndim = x.shape[1]
    pstride = np.cumprod((1,) + tuple(extents)[::-1][:-1])[::-1]
    rows = np.nonzero(~np.isnan(x['frac']).any(axis=1))[0]
    frac = x['frac'][rows].astype(np.float64)
    ix = x['interval'][rows].astype(np.int64)
    bases = {j: [_basis(b) for b in tpbs[j]] for j in ops}
    addressing = bases[ops[0]]
    orders = [p.shape[1] for p, _, _ in addressing]

    def weight(p, idx, d):
        q = p[np.mod(ix[:, d], p.shape[0]), idx]
        r = q[:, -1]
        for kk in range(q.shape[1] - 2, -1, -1):
            r = r * frac[:, d] + q[:, kk]
        return r
    combos = []
    for combo in np.ndindex(*orders):
        prim = np.zeros(len(rows), np.int64)
        w = {j: np.ones(len(rows)) for j in ops}
        for d in range(ndim):
            _, stride, tb = addressing[d]
            idx = combo[d]
            s = ix[:, d] * stride + tb[np.mod(ix[:, d], tb.shape[0]), idx]
            prim += np.mod(s, extents[d]) * pstride[d]
            for j in ops:
                w[j] = w[j] * weight(bases[j][d][0], idx, d)
        combos.append((prim, w))
    return rows, combos


def _scalars(prog, k, at) -> list:
    """The program's scalars in its name order: ``k[at[name]]`` as the call
    reads them, or ``k[name]`` from a mapping."""
    if not prog.names:
        return []
    if isinstance(k, Mapping):
        return [float(k[nm]) for nm in prog.names]
    kv = _host(k).ravel()
    return [float(kv[at[nm]]) for nm in prog.names]


def _program_leaf(ins, kvals, rows, b: int = 0, B: int = 1, shared=()):
    """A Gather / Scatter program's input and scalar leaves at ``rows`` for
    group b of B: a per-group input's columns b w .. (b + 1) w, a shared
    input's own (gsvk/_program.py names the leaves)."""
    vals = []
    for i, t in enumerate(ins):
        a = t
        if i not in shared:
            w = a.shape[1] // B
            a = a[:, b * w:(b + 1) * w]
        vals.append(a)

    def leaf(t):
        if t[0] == 'in':
            return vals[t[1]][rows, t[2]]
        if t[0] == 'k':
            return kvals[t[1]]
        raise KeyError(t)
    return leaf


def gather(prog, tpbs, x, primal, outs=None, ins=(), k=None, at=None, shared=(),
           masked: str = 'zero') -> list:
    """Float64 oracle of the :class:`gsvk.Gather` call ``prog(tpbs, x, primal,
    outs, ins, k, at, shared, masked)``: the list of its outputs, ``(n, B
    width)`` each (B = channels / components groups). A masked sample's rows
    are zeros (``masked='zero'``) or ``outs``' (``'keep'``; zeros without
    ``outs``)."""
    from ._trace import evaluate as run_tape
    x = _encoded(x)
    n = x.shape[0]
    primal = _host(primal)
    C = primal.shape[-1]
    B = C // prog.K
    pflat = primal.reshape(-1, C)
    ins = [_host(t) for t in ins]
    kvals = _scalars(prog, k, at)
    rows, combos = _walk(tpbs, prog._ops, x, primal.shape[:-1])
    tp = prog._tape
    if outs is not None and masked == 'keep':
        out = [_host(t).copy() for t in outs]
    else:
        out = [np.zeros((n, B * w)) for w in prog.widths]
    for b in range(B):
        E = {}
        for j, c in prog.jet:
            E[(j, c)] = sum(w[j] * pflat[prim, b * prog.K + c] for prim, w in combos)
        base = _program_leaf(ins, kvals, rows, b, B, shared)
        leaf = lambda t: E[t[1:]] if t[0] == 'E' else base(t)
        vals = run_tape(tp.g, [o[2] for o in tp.outs], leaf, len(rows))
        for (kind, c, _), v in zip(tp.outs, vals):
            o = 0 if kind == 'sts' else 1
            out[o][rows, b * prog.widths[o] + c] = v
    return out


def scatter(prog, tpbs, x, primal, ins=(), k=None, at=None, accumulate: bool = True,
            shared=()) -> np.ndarray:
    """Float64 oracle of the :class:`gsvk.Scatter` call ``prog(tpbs, x, primal,
    ins, k, at, accumulate, shared)``: ``primal`` (``(*extents, channels)``)
    after the call, its taps added per group of the program's components. A
    tap that is not linear in w sees each coefficient once per sample, with
    the summed weight of the sample's taps that address it."""
    from ._trace import evaluate as run_tape
    x = _encoded(x)
    base_out = _host(primal)
    shape = base_out.shape
    C = shape[-1]
    K = prog.K
    B = C // K
    ins = [_host(t) for t in ins]
    kvals = _scalars(prog, k, at)
    rows, combos = _walk(tpbs, prog._ops, x, shape[:-1])
    acc = base_out.reshape(-1, C).copy() if accumulate else np.zeros((int(np.prod(shape[:-1])), C))
    tp, tt = prog._tape, prog._tap_tape
    if not prog.linear:
        ncoef = acc.shape[0]
        local = np.arange(len(rows), dtype=np.int64)
        keys = np.concatenate([local * ncoef + prim for prim, _ in combos])
        u, inv = np.unique(keys, return_inverse=True)
        summed = {j: np.bincount(inv, np.concatenate([w[j] for _, w in combos]), len(u))
                  for j in prog._ops}
    for b in range(B):
        base = _program_leaf(ins, kvals, rows, b, B, shared)
        G = np.stack(run_tape(tp.g, [o[2] for o in tp.outs], base, len(rows)), 1) \
            if tp.outs else np.zeros((len(rows), 0))

        def tap(sel, weights):
            def leaf(t):
                if t[0] == 'G':
                    return G[sel, t[1]]
                if t[0] == 'w':
                    return weights[t[1]]
                if t[0] == 'k':
                    return kvals[t[1]]
                raise KeyError(t)
            return run_tape(tt.g, [o[2] for o in tt.outs], leaf, len(sel))
        if prog.linear:
            everyone = np.arange(len(rows))
            for prim, w in combos:
                for (_, c, _), v in zip(tt.outs, tap(everyone, w)):
                    np.add.at(acc[:, b * K + c], prim, v)
        else:
            for (_, c, _), v in zip(tt.outs, tap(u // ncoef, summed)):
                np.add.at(acc[:, b * K + c], u % ncoef, v)
    return acc.reshape(shape)


def map(prog, outs, ins, k=None, at=None) -> tuple:
    """Float64 oracle of the :class:`gsvk.Map` call ``prog(outs, ins, k,
    at)``: ``(outputs, k)``, the outputs shaped as ``outs`` and the scalars
    after the call, ``k`` with the reduced value at its slot (the sum in
    float64; with ``sum=('hi', 'lo')`` hi its float32 rounding and lo the
    rest; max and min propagate NaN, and are -inf / +inf over no elements),
    or None when the program reduces nothing."""
    from ._trace import evaluate as run_tape
    xs = [_host(t).reshape(-1) for t in ins]
    shapes = [_host(t).shape for t in outs]
    n = len(xs[0]) if xs else int(np.prod(shapes[0])) if shapes else 0
    kvals = _scalars(prog, k, at)
    tp = prog._tape

    def leaf(t):
        if t[0] == 'in':
            return xs[t[1]]
        if t[0] == 'k':
            return kvals[t[1]]
        raise KeyError(t)
    vals = run_tape(tp.g, [o[2] for o in tp.outs], leaf, n)
    res, red = [None] * prog.n_out, None
    for (kind, m, _), v in zip(tp.outs, vals):
        if kind == 'sts':
            res[m] = np.array(v).reshape(shapes[m])
        else:
            red = np.asarray(v)
    if prog.reduce is None:
        return res, None
    kind = prog.reduce[0]
    with np.errstate(invalid='ignore'):
        if kind == 'sum':
            value = float(red.sum()) if n else 0.0
        elif kind == 'max':
            value = float(np.max(red)) if n else -np.inf
        else:
            value = float(np.min(red)) if n else np.inf
    targets = prog._targets
    if len(targets) == 2:
        hi = float(np.float32(value))
        parts = {targets[0]: hi, targets[1]: value - hi}
    else:
        parts = {targets[0]: value}
    if isinstance(k, Mapping):
        return res, {**k, **parts}
    knew = _host(k).astype(np.float64).copy()
    flat = knew.reshape(-1)
    for nm, v in parts.items():
        flat[at[nm]] = v
    return res, knew


def evaluate(tpb, x, primal, dual=None, accumulate: bool = False) -> np.ndarray:
    """Float64 oracle of :func:`gsvk.evaluate`: ``dual`` after the call,
    ``(n, C)``. A masked sample's row keeps ``dual``'s (zeros without one)."""
    x = _encoded(x)
    primal = _host(primal)
    C = primal.shape[-1]
    out = np.zeros((x.shape[0], C)) if dual is None else _host(dual).copy()
    rows, combos = _walk([tpb], [0], x, primal.shape[:-1])
    pflat = primal.reshape(-1, C)
    val = sum(w[0][:, None] * pflat[prim] for prim, w in combos)
    out[rows] = (out[rows] if accumulate else 0.0) + val
    return out


def spread(tpb, x, primal, dual, accumulate: bool = True) -> np.ndarray:
    """Float64 oracle of :func:`gsvk.spread`: ``primal`` after the call,
    ``(*extents, C)``."""
    x = _encoded(x)
    primal = _host(primal)
    dual = _host(dual)
    C = primal.shape[-1]
    acc = primal.reshape(-1, C).copy() if accumulate else np.zeros((primal.size // C, C))
    rows, combos = _walk([tpb], [0], x, primal.shape[:-1])
    for prim, w in combos:
        np.add.at(acc, prim, w[0][:, None] * dual[rows])
    return acc.reshape(primal.shape)


def bucket_keys(kvs, x_encoded):
    """Composite row-major bucket per sample, as the count/indices shaders
    compute it: the interval per dim wrapped mod intervals; samples with a
    NaN fraction → bucket 0."""
    x = _encoded(x_encoded)
    nints = [max(len(kv) - 1, 1) for kv in kvs]
    nan = np.isnan(x['frac']).any(axis=1)
    b = np.zeros(len(x), np.int64)
    for d, nint in enumerate(nints):
        b = b * nint + np.mod(x['interval'][:, d].astype(np.int64), nint)
    return np.where(nan, 0, b)


def _stencil_image(cells, tables, pext):
    """Primal cells the stencils of ``cells`` touch: each row holds a
    sample's key per dim (row * pext + b); dim d's key (row, b) touches
    (b + table[row][o]) mod pext, o < order, applied one dim at a time."""
    cur = cells
    for d, (t, pe) in enumerate(zip(tables, pext)):
        if len(cur) == 0:
            break
        row, b = cur[:, d] // pe, cur[:, d] % pe
        rep = np.repeat(cur, t.shape[1], axis=0)
        rep[:, d] = np.mod(b[:, None] + t[row], pe).ravel()
        cur = np.unique(rep, axis=0)
    return cur


def order_stats(tpb, x_encoded, primal_shape, windows, starts=4):
    """Host oracle of :func:`gsvk.order_stats`: the same keys, windows,
    starts and counts (docs/ORDER.md §3, §5)."""
    from .order import OrderStats, window_starts
    x = _encoded(x_encoded)
    n, ndim = x.shape
    iv = x['interval'].astype(np.int64)
    valid = ~np.isnan(x['frac']).any(axis=1)
    both = valid[1:] & valid[:-1]
    pairs = int(both.sum())
    changes = int((both & (iv[1:] != iv[:-1]).any(axis=1)).sum())
    bases = [_basis(b) for b in tpb]
    strides, tables = [s for _, s, _ in bases], [t for _, _, t in bases]
    pext = [int(e) for e in primal_shape[:ndim]]
    keys = np.empty((n, ndim), np.int64)
    for d in range(ndim):
        prod = iv[:, d] * int(strides[d])
        prod = (prod + 2 ** 31) % 2 ** 32 - 2 ** 31          # int32, as the shaders
        keys[:, d] = np.mod(iv[:, d], tables[d].shape[0]) * pext[d] + np.mod(prod, pext[d])
    windows = tuple(int(w) for w in windows)
    st = window_starts(n, windows[-1], int(starts))
    distinct = np.zeros((len(st), len(windows)), np.int64)
    working_set = np.zeros_like(distinct)
    for i, s in enumerate(st):
        for j, length in enumerate(windows):
            win = keys[s:s + length][valid[s:s + length]]
            cells = np.unique(win, axis=0) if len(win) else win
            distinct[i, j] = len(cells)
            working_set[i, j] = len(_stencil_image(cells, tables, pext))
    return OrderStats(n, pairs, changes, windows, st, distinct, working_set)
