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


def _locate(base, x):
    """Interval index and fraction of each ``x`` in knot vector ``base``."""
    n_int = len(base) - 1
    n = np.clip(np.searchsorted(base, x, side='right') - 1, 0, n_int - 1)
    lo, hi = base[n], base[n + 1]
    width = (hi - lo).astype(_f32)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = ((x - lo) / width).astype(_f32)
    f[(width == 0) | np.isnan(f)] = 0
    return n, f


def encode(kvs, x_world):
    """``gs_encode_host``: world coords → (interval, frac) per dim, as
    :data:`gsvk.ENCODED`."""
    x = np.asarray(x_world, _f32)
    out = np.empty(x.shape, ENCODED)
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
            w = (r + a).astype(_f32)
            w[~((w >= a) & (w < base[-1]))] = a      # rounded out of the period (or NaN)
            inside = (xs >= a) & (xs < base[-1])     # located as given: no round trip via a
            w[inside] = xs[inside]
            n, f = _locate(base, w)
        else:
            n, f = _locate(base, xs)
            below, above = xs < base[0], xs >= base[-1]
            n[below], f[below] = n_int - 1, 0
            n[above], f[above] = 0, 0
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
