"""NumPy reference implementation of apply — the correctness oracle.

A direct port of gs/src/internal/kernel_math.h (cpu_naive's math). Float32
arithmetic throughout so it tracks the C oracle rather than a float64
ideal. Operates on numpy arrays, not tensors. The encode oracle is
:meth:`gsvk.KnotVector.encode`; the builder oracles are :func:`bspline` and
:func:`ispline` (genspline's scalar builders, gsvk/_reference_builders.py).

    coefficients : list of (coef_period, order, degp1) float32 arrays
    strides      : list of int
    tables       : list of (period, order) int32 arrays
    x_encoded    : (n_samples, ndim) gsvk.ENCODED arrays (interval, frac)
"""

from __future__ import annotations

import numpy as np

from ._reference_builders import (bspline, dx, fd, integral,  # noqa: F401 (the builder oracles)
                                  integral_transform, ispline)
from .encoded import ENCODED

_f32 = np.float32


def _encoded(x_encoded):
    x = np.asarray(x_encoded)
    if x.dtype != ENCODED:
        raise TypeError(f'x_encoded: dtype {x.dtype}, expected gsvk.ENCODED '
                        '(gsvk.pack_encoded converts interval + frac floats)')
    return x


def _positive_modulo(a, b):
    return np.mod(a, b)  # numpy's % already takes the divisor's sign


def _horner(poly, x):
    """``poly`` (..., degp1) low-to-high, ``x`` broadcast over leading axes."""
    r = poly[..., -1]
    for k in range(poly.shape[-1] - 2, -1, -1):
        r = (r * x + poly[..., k]).astype(_f32)
    return r


def apply(coefficients, strides, tables, x_encoded, primal, dual, adjoint=False):
    """Accumulate ``dual += A(x) primal`` (forward) or ``primal += Aᵀ(x) dual``
    (adjoint) in place, as cpu_naive does. Samples with a NaN fraction are
    skipped. The interval and fraction come from ``x_encoded`` as stored,
    as the shaders read them.
    """
    x = _encoded(x_encoded)
    n_samples, ndim = x.shape
    n_channels = dual.shape[1]
    pflat = primal.reshape(-1, n_channels)
    extents = primal.shape[:ndim]
    pstride = np.cumprod((1,) + extents[::-1][:-1])[::-1]  # in channel rows

    keep = ~np.isnan(x['frac']).any(axis=1)
    x = x[keep]
    rows = np.nonzero(keep)[0]
    frac = x['frac']
    ix = x['interval'].astype(np.int64)

    orders = [c.shape[1] for c in coefficients]
    for combo in np.ndindex(*orders[::-1]):
        combo = combo[::-1]  # dim 0 fastest, matching the mixed-radix counter
        prim = np.zeros(len(x), np.int64)
        weight = np.ones(len(x), _f32)
        for d in range(ndim):
            c, tb, idx = coefficients[d], tables[d], combo[d]
            coef_row = _positive_modulo(ix[:, d], c.shape[0])
            table_row = _positive_modulo(ix[:, d], tb.shape[0])
            s = ix[:, d] * strides[d] + tb[table_row, idx]
            prim += _positive_modulo(s, extents[d]) * pstride[d]
            weight = (weight * _horner(c[coef_row, idx], frac[:, d])).astype(_f32)
        if not adjoint:
            dual[rows] += (pflat[prim] * weight[:, None]).astype(_f32)
        else:
            np.add.at(pflat, prim, (dual[rows] * weight[:, None]).astype(_f32))
    return primal if adjoint else dual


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


def order_stats(x_encoded, strides, tables, primal_shape, windows, starts=4):
    """Host version of :func:`gsvk.order_stats` from host arrays: the same
    keys, windows, starts and counts (docs/ORDER.md §3, §5)."""
    from .order import OrderStats, window_starts
    x = _encoded(x_encoded)
    n, ndim = x.shape
    iv = x['interval'].astype(np.int64)
    valid = ~np.isnan(x['frac']).any(axis=1)
    both = valid[1:] & valid[:-1]
    pairs = int(both.sum())
    changes = int((both & (iv[1:] != iv[:-1]).any(axis=1)).sum())
    tables = [np.asarray(t, np.int64) for t in tables]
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


def _walk(tpbs, ops, strides, tables, x, extents):
    """The stencil walk of a sample set, float64: (rows, combos), rows the
    unmasked samples, combos per combo (primal offset in channel rows, {j:
    tpb j's weight}) over those rows."""
    ndim = x.shape[1]
    pstride = np.cumprod((1,) + tuple(extents)[::-1][:-1])[::-1]
    rows = np.nonzero(~np.isnan(x['frac']).any(axis=1))[0]
    frac = x['frac'][rows].astype(np.float64)
    ix = x['interval'][rows].astype(np.int64)
    j0 = ops[0]
    orders = [np.asarray(c).shape[1] for c in tpbs[j0]]

    def weight(c, idx, d):
        p = np.asarray(c, np.float64)[np.mod(ix[:, d], c.shape[0]), idx]
        r = p[:, -1]
        for kk in range(p.shape[1] - 2, -1, -1):
            r = r * frac[:, d] + p[:, kk]
        return r
    combos = []
    for combo in np.ndindex(*orders):
        prim = np.zeros(len(rows), np.int64)
        w = {j: np.ones(len(rows)) for j in ops}
        for d in range(ndim):
            tb, idx = np.asarray(tables[d]), combo[d]
            s = ix[:, d] * strides[d] + tb[np.mod(ix[:, d], tb.shape[0]), idx]
            prim += np.mod(s, extents[d]) * pstride[d]
            for j in ops:
                w[j] = w[j] * weight(np.asarray(tpbs[j][d]), idx, d)
        combos.append((prim, w))
    return rows, combos


def _program_leaf(prog, ins, k, rows):
    """A Gather / Scatter program's input and scalar leaves at ``rows``."""
    from .gather import _IN_LEAF
    vals = [np.asarray(t, np.float64) for t in ins]
    kv = [float((k or {})[nm]) for nm in prog.names]

    def leaf(t):
        if t[0] in _IN_LEAF:
            return vals[_IN_LEAF.index(t[0])][rows, t[1]]
        if t[0] == 'ldk':
            return kv[t[1]]
        raise KeyError(t)
    return leaf


def gather(prog, tpbs, strides, tables, x_encoded, primal, ins=(), k=None):
    """Float64 oracle of :class:`gsvk.Gather` ``prog`` on numpy arrays: the
    list of its outputs, (n, width) each, zeros for a masked sample.

    tpbs    : per tpb, the per-dim coefficient arrays (coef_period, order, degp1)
    strides, tables : per dim, shared by the tpbs
    ins     : the input arrays, (n, width) each;  k : {name: value}
    """
    from ._trace import evaluate
    x = _encoded(x_encoded)
    n = x.shape[0]
    primal = np.asarray(primal)
    C = primal.shape[-1]
    pflat = primal.astype(np.float64).reshape(-1, C)
    rows, combos = _walk(tpbs, prog.ops, strides, tables, x, primal.shape[:-1])
    E = {}
    for j, c in prog.jet:
        E[(j, c)] = sum(w[j] * pflat[prim, c] for prim, w in combos)
    base = _program_leaf(prog, ins, k, rows)
    leaf = lambda t: E[t[1:]] if t[0] == 'E' else base(t)
    tp = prog.tape
    vals = evaluate(tp.g, [o[2] for o in tp.outs], leaf, len(rows))
    out = [np.zeros((n, w)) for w in prog.widths]
    for (kind, c, _), v in zip(tp.outs, vals):
        out[0 if kind == 'sts' else 1][rows, c] = v
    return out


def scatter(prog, tpbs, strides, tables, x_encoded, shape, ins=(), k=None):
    """Float64 oracle of :class:`gsvk.Scatter` ``prog`` on numpy arrays: its
    taps scattered into zeros of ``shape`` (``(*extents, channels)``). A tap
    that is not linear in w sees each coefficient once per sample, with the
    summed weight of the sample's taps that address it."""
    from ._trace import evaluate
    x = _encoded(x_encoded)
    shape = tuple(shape)
    C = shape[-1]
    rows, combos = _walk(tpbs, prog.ops, strides, tables, x, shape[:-1])
    base = _program_leaf(prog, ins, k, rows)
    tp = prog.tape
    G = np.stack(evaluate(tp.g, [o[2] for o in tp.outs], base, len(rows)), 1) \
        if tp.outs else np.zeros((len(rows), 0))
    out = np.zeros((int(np.prod(shape[:-1])), C))
    tt = prog.tap_tape
    kv = [float((k or {})[nm]) for nm in prog.names]

    def tap(sel, weights):
        def leaf(t):
            if t[0] == 'lde':
                return G[sel, t[1]]
            if t[0] == 'w':
                return weights[t[1]]
            if t[0] == 'ldk':
                return kv[t[1]]
            raise KeyError(t)
        return evaluate(tt.g, [o[2] for o in tt.outs], leaf, len(sel))
    if prog.linear:
        everyone = np.arange(len(rows))
        for prim, w in combos:
            for (_, c, _), v in zip(tt.outs, tap(everyone, w)):
                np.add.at(out[:, c], prim, v)
    else:
        ncoef = out.shape[0]
        local = np.arange(len(rows), dtype=np.int64)
        keys = np.concatenate([local * ncoef + prim for prim, _ in combos])
        u, inv = np.unique(keys, return_inverse=True)
        summed = {j: np.bincount(inv, np.concatenate([w[j] for _, w in combos]), len(u))
                  for j in prog.ops}
        for (_, c, _), v in zip(tt.outs, tap(u // ncoef, summed)):
            np.add.at(out[:, c], u % ncoef, v)
    return out.reshape(shape)


def fit_term(tpbs, strides, tables, x_encoded, primal, program, payload=None, consts=None,
             v=None, diagonal=False, loss=None):
    """Float64 oracle of one :class:`gsvk.Term` at ``primal``, on numpy arrays.

    tpbs    : per tpb, the per-dim coefficient arrays (coef_period, order, degp1)
    strides, tables : per dim, shared by the tpbs (a term's tpbs share addressing)
    payload : (n, P) or None;  consts : {name: value};  loss : as gsvk.Term's

    Returns a dict: ``residuals`` (n, M), ``saved`` (the forward's saved state),
    ``loss`` (sum rho(r) over unmasked rows) and ``gradient`` (its d/d primal,
    J^T psi, shaped like primal). With
    ``v`` (primal's shape), also ``hvp``: J^T W J v, the Gauss-Newton matrix
    times v. With ``diagonal``, also ``diagonal``: diag(J^T W J), each
    sample's sqrt(W) dr/dc_i summed over the taps that reach c_i before the
    square. A masked row (a NaN fraction) adds nothing: its
    residuals are NaN, as :meth:`gsvk.Fit.residuals` reads them, and its
    saved state zeros, as the forward writes it.
    """
    from ._trace import Trace
    x = _encoded(x_encoded)
    n, ndim = x.shape
    primal = np.asarray(primal)
    C = primal.shape[-1]
    P = 0 if payload is None else np.asarray(payload).shape[1]
    consts = dict(consts or {})
    tr = Trace(program, len(tpbs), C, P, consts, loss)
    K = [consts[name] for name in tr.const_names]
    Pm = np.zeros((n, max(P, 1))) if payload is None else np.asarray(payload, np.float64)
    extents = primal.shape[:ndim]
    pflat = primal.astype(np.float64).reshape(-1, C)
    pstride = np.cumprod((1,) + extents[::-1][:-1])[::-1]
    rows = np.nonzero(~np.isnan(x['frac']).any(axis=1))[0]
    frac = x['frac'][rows].astype(np.float64)
    ix = x['interval'][rows].astype(np.int64)
    orders = [c.shape[1] for c in tpbs[0]]
    ops = sorted({j for j, _ in tr.jet})

    def weight(c, idx, d):
        p = np.asarray(c, np.float64)[np.mod(ix[:, d], c.shape[0]), idx]
        r = p[:, -1]
        for kk in range(p.shape[1] - 2, -1, -1):
            r = r * frac[:, d] + p[:, kk]
        return r

    combos = []
    for combo in np.ndindex(*orders):
        prim = np.zeros(len(rows), np.int64)
        w = {j: np.ones(len(rows)) for j in ops}
        for d in range(ndim):
            tb, idx = np.asarray(tables[d]), combo[d]
            s = ix[:, d] * strides[d] + tb[np.mod(ix[:, d], tb.shape[0]), idx]
            prim += np.mod(s, extents[d]) * pstride[d]
            for j in ops:
                w[j] = w[j] * weight(tpbs[j][d], idx, d)
        combos.append((prim, w))
    def jet(flat):
        out = np.zeros((len(rows), tr.J))
        for prim, w in combos:
            for e, (j, c) in enumerate(tr.jet):
                out[:, e] += w[j] * flat[prim, c]
        return out
    S = tr.host_saved(jet(pflat), Pm[rows], K)
    G = tr.host_backward(S, Pm[rows], K)
    grad = np.zeros_like(pflat)
    for prim, w in combos:
        for e, (j, c) in enumerate(tr.jet):
            np.add.at(grad[:, c], prim, w[j] * G[:, e])
    saved = np.zeros((n, tr.n_saved))
    saved[rows] = S
    residuals = np.full((n, tr.M), np.nan)
    residuals[rows] = S[:, :tr.M]
    rho = S[:, tr.rho0:tr.rho0 + tr.M] if tr.has_loss else 0.5 * S[:, :tr.M] ** 2
    out = dict(residuals=residuals, saved=saved, loss=float(rho.sum()),
               gradient=grad.reshape(primal.shape))
    if v is not None:
        Y = tr.host_tangent(S, jet(np.asarray(v, np.float64).reshape(-1, C)), Pm[rows], K)
        Gv = tr.host_hvp(S, Y, Pm[rows], K)
        hv = np.zeros_like(pflat)
        for prim, w in combos:
            for e, (j, c) in enumerate(tr.jet):
                np.add.at(hv[:, c], prim, w[j] * Gv[:, e])
        out['hvp'] = hv.reshape(primal.shape)
    if diagonal:
        JN = tr.host_jacobian(S, Pm[rows], K)
        ncoef = pflat.size
        dg = np.zeros(ncoef)
        local = np.arange(len(rows), dtype=np.int64)
        for m in range(tr.M):
            keys, vals = [], []
            for prim, w in combos:
                for c in range(C):
                    val = np.zeros(len(rows))
                    for nz, (mm, e) in enumerate(tr.jac_entries):
                        j, ce = tr.jet[e]
                        if mm == m and ce == c:
                            val += JN[:, nz] * w[j]
                    keys.append(local * ncoef + prim * C + c)
                    vals.append(val)
            u, inv = np.unique(np.concatenate(keys), return_inverse=True)
            d = np.bincount(inv, np.concatenate(vals))     # dr_m/dc_i per (sample, i)
            dg += np.bincount(u % ncoef, d * d, minlength=ncoef)
        out['diagonal'] = dg.reshape(primal.shape)
    return out
