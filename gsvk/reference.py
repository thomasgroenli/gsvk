"""NumPy reference implementation — the correctness oracle.

A direct port of gs/src/internal/kernel_math.h (cpu_naive's math) plus
gs_encode_host. Float32 arithmetic throughout so it tracks the C oracle
rather than a float64 ideal. Operates on numpy arrays, not tensors.

    coefficients : list of (coef_period, order, degp1) float32 arrays
    strides      : list of int
    tables       : list of (period, order) int32 arrays
"""

from __future__ import annotations

import numpy as np

_f32 = np.float32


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
    (adjoint) in place, as cpu_naive does. NaN samples are skipped.

    Interval ``floor(x)`` and fraction ``x - floor(x)``, as the GPU shaders
    compute them. cpu_naive uses modf (truncation), which differs for x < 0;
    encode() never produces negative coordinates, so the difference only
    shows for hand-made x_encoded.
    """
    x = np.asarray(x_encoded, _f32)
    n_samples, ndim = x.shape
    n_channels = dual.shape[1]
    pflat = primal.reshape(-1, n_channels)
    extents = primal.shape[:ndim]
    pstride = np.cumprod((1,) + extents[::-1][:-1])[::-1]  # in channel rows

    keep = ~np.isnan(x).any(axis=1)
    x = x[keep]
    rows = np.nonzero(keep)[0]
    ipart = np.floor(x)  # the shaders' floor; C's cpu_naive truncates (differs for x < 0)
    frac = (x - ipart).astype(_f32)
    ix = ipart.astype(np.int64)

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


def _locate(base, x):
    n_int = len(base) - 1
    n = np.clip(np.searchsorted(base, x, side='right') - 1, 0, n_int - 1)
    lo, hi = base[n], base[n + 1]
    width = (hi - lo).astype(_f32)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = ((x - lo) / width).astype(_f32)
    out = (n + f).astype(_f32)
    bad = (width == 0) | np.isnan(f)
    out[bad] = n[bad]
    return out


def encode(kvs, x_world):
    """``gs_encode_host``: world coords → ``interval + frac`` per dim."""
    x = np.asarray(x_world, _f32)
    out = np.empty_like(x)
    for d, kv in enumerate(kvs):
        base = np.asarray(kv, _f32)
        n_int = len(base) - 1
        xs = x[:, d]
        a = base[0]
        ext = _f32(base[-1] - a)
        if np.isfinite(ext):
            xx = xs.copy()
            below = xx < a
            n_periods = np.ceil((a - xx[below]) / ext).astype(_f32)
            xx[below] = xx[below] + n_periods * ext
            diff = (xx - a).astype(_f32)
            q = np.floor(diff / ext).astype(_f32)
            r = (diff - q * ext).astype(_f32)
            out[:, d] = _locate(base, (r + a).astype(_f32))
        else:
            res = _locate(base, xs)
            res[xs < base[0]] = n_int - 1
            res[xs >= base[-1]] = 0.0
            out[:, d] = res
    return out


def bucket_keys(kvs, x_encoded):
    """Composite row-major bucket per sample, as the count/indices shaders
    compute it: floor per dim wrapped mod intervals; NaN samples → bucket 0."""
    x = np.asarray(x_encoded, _f32)
    nints = [max(len(kv) - 1, 1) for kv in kvs]
    nan = np.isnan(x).any(axis=1)
    xs = np.where(np.isnan(x), 0, x)
    b = np.zeros(len(x), np.int64)
    for d, nint in enumerate(nints):
        b = b * nint + np.mod(np.floor(xs[:, d]).astype(np.int64), nint)
    return np.where(nan, 0, b)
