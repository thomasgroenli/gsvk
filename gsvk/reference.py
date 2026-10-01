"""NumPy reference implementation — the correctness oracle.

A direct port of gs/src/internal/kernel_math.h (cpu_naive's math) plus
gs_encode_host. Float32 arithmetic throughout so it tracks the C oracle
rather than a float64 ideal. Operates on numpy arrays, not tensors.

    coefficients : list of (coef_period, order, degp1) float32 arrays
    strides      : list of int
    tables       : list of (period, order) int32 arrays
    x_encoded    : (n_samples, ndim) gsvk.ENCODED arrays (interval, frac)
"""

from __future__ import annotations

import numpy as np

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


def _locate(base, w):
    """Interval index and fraction of each ``w`` in [base[0], base[-1]):
    the width is positive; a ghost interval (an infinite knot) has fraction 0."""
    n = np.clip(np.searchsorted(base, w, side='right') - 1, 0, len(base) - 2)
    lo = base[n]
    width = (base[n + 1] - lo).astype(_f32)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(np.isinf(width), _f32(0), (w - lo) / width).astype(_f32)
    return n, f


def encode(kvs, x_world):
    """``gs_encode_host``: world coords → (interval, frac) per dim, as
    :data:`gsvk.ENCODED`, the fraction in [0, 1]. An axis with finite end
    knots is periodic; one with an infinite end knot covers [kv_lo, kv_hi].
    A coordinate with no position (NaN, +-inf on a periodic axis, outside a
    non-periodic one) gets a NaN fraction, which apply skips."""
    x = np.asarray(x_world, _f32)
    out = np.empty(x.shape, ENCODED)
    for d, kv in enumerate(kvs):
        base = np.asarray(kv, _f32)
        xs = x[:, d]
        lo, hi = base[0], base[-1]
        period = _f32(hi - lo)
        skip = np.isnan(xs)
        if np.isfinite(period):
            # Take whole periods off until w is in [lo, hi); none inside.
            w = xs.copy()
            out_ = ~((xs >= lo) & (xs < hi)) & ~skip
            with np.errstate(invalid='ignore'):
                k = np.floor((xs[out_] - lo) / period)
                # xs - k * period rounded once, as the shader's fma
                w[out_] = (xs[out_].astype(np.float64)
                           - k.astype(np.float64) * np.float64(period)).astype(_f32)
            skip |= np.isnan(w)                       # xs = +-inf
            w[skip] = lo
            w[~((w >= lo) & (w < hi))] = lo           # within rounding of the seam
            n, f = _locate(base, w)
        else:
            # Not periodic: [lo, hi], no wrap; outside has no position.
            skip |= ~((xs >= lo) & (xs <= hi))
            n, f = _locate(base, np.where(skip, lo, xs))
            end = (xs == hi) & np.isfinite(hi)        # end of the last non-empty interval
            n[end] = np.clip(np.searchsorted(base, hi, side='left') - 1, 0, len(base) - 2)
            f[end] = 1
        n[skip], f[skip] = 0, np.nan
        out['interval'][:, d], out['frac'][:, d] = n, f
    return out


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


def fit_term(tpbs, strides, tables, x_encoded, primal, program, payload=None, consts=None,
             v=None, diagonal=False):
    """Float64 oracle of one :class:`gsvk.Term` at ``primal``, on numpy arrays.

    tpbs    : per tpb, the per-dim coefficient arrays (coef_period, order, degp1)
    strides, tables : per dim, shared by the tpbs (a term's tpbs share addressing)
    payload : (n, P) or None;  consts : {name: value}

    Returns a dict: ``residuals`` (n, M), ``saved`` (the forward's saved state),
    ``gradient`` (d/d primal of 1/2 sum r^2) and ``scaling`` (the absolute row
    sums of the Gauss-Newton matrix, gsvk.Fit.scaling's D), the last two
    shaped like primal. With ``v`` (primal's shape), also ``hvp``: J^T J v,
    the Gauss-Newton matrix times v. With ``diagonal``, also ``diagonal``:
    diag(J^T J), each sample's dr/dc_i summed over the taps that reach c_i
    before the square. Rows with a NaN fraction are skipped (zeros).
    """
    from ._trace import Trace
    x = _encoded(x_encoded)
    n, ndim = x.shape
    primal = np.asarray(primal)
    C = primal.shape[-1]
    P = 0 if payload is None else np.asarray(payload).shape[1]
    consts = dict(consts or {})
    tr = Trace(program, len(tpbs), C, P, consts)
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
    X = np.ones((len(rows), tr.J))
    for e, (j, c) in enumerate(tr.jet):
        for d in range(ndim):
            X[:, e] *= sum(np.abs(weight(tpbs[j][d], i, d)) for i in range(orders[d]))
    Gh = tr.host_scaling(S, Pm[rows], K, X)
    grad, D = np.zeros_like(pflat), np.zeros_like(pflat)
    for prim, w in combos:
        for e, (j, c) in enumerate(tr.jet):
            np.add.at(grad[:, c], prim, w[j] * G[:, e])
            np.add.at(D[:, c], prim, np.abs(w[j]) * Gh[:, e])
    saved = np.zeros((n, tr.n_saved))
    saved[rows] = S
    out = dict(residuals=saved[:, :tr.M], saved=saved, gradient=grad.reshape(primal.shape),
               scaling=D.reshape(primal.shape))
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
