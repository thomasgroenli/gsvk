"""Shared programs and problems for the programmable kernels' tests: tpbs
with random pieces per (dim, variant) and shared addressing, positions,
payload, a primal, and the oracle's arrays (gsvk.reference.gather /
scatter)."""

from __future__ import annotations

import types

import numpy as np

import gsvk
from gsvk import ops


def ns3(E, p, k):
    """Steady incompressible Navier-Stokes shape: tpbs 0 value, 1-3 first and
    4-6 second variants per dim; channels u v w p."""
    R = [E[1][0] + E[2][1] + E[3][2]]
    for f in range(3):
        adv = E[0][0] * E[1][f] + E[0][1] * E[2][f] + E[0][2] * E[3][f]
        R.append(adv + E[1 + f][3] - k.nu * (E[4][f] + E[5][f] + E[6][f]) - p[f])
    return R


NS_VARIANTS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2]]


def transcendental(E, p, k):
    """Every smooth function of gsvk.ops, on arguments inside their domains."""
    return [ops.exp(0.5 * E[0][0]) * ops.sin(E[1][1]) + ops.cos(E[2][0] * k.a) - p[0],
            ops.log(E[0][1] * E[0][1] + 0.5) + ops.sqrt(E[1][0] ** 2 + 1.0)
            - ops.tanh(E[2][1]) - p[1],
            ops.atan2(E[0][0], E[0][1] + 3.0) + ops.pow(E[1][1] ** 2 + 0.5, 0.7 + 0.1 * E[0][0])
            + ops.rsqrt(E[2][0] ** 2 + 2.0) + E[0][0] / (E[1][0] ** 2 + 1.5)
            + ops.log1p(0.1 * E[2][1]) + ops.expm1(0.2 * E[0][1]) + 2.0 / (E[2][0] ** 2 + 1.0)
            + (E[1][1] ** 2 + 1.0) ** 0.5 - p[2]]


def piecewise(E, p, k):
    """Selects and kinks. The Huber residual's other branch is a square root
    of a negative wherever |r| < d / 2: NaN there, and dropped."""
    r = E[0][0] - p[0]
    a = abs(r)
    return [ops.where(a <= k.d, r, ops.sign(r) * ops.sqrt(2 * k.d * a - k.d ** 2)),
            ops.min(E[0][1], E[1][0]) * ops.max(E[1][1], -0.2) + ops.wrap(E[0][0] - p[1], 1.5)
            + ops.where((E[0][1] > 0.1) | ~(E[1][0] >= 0.0), E[1][1] ** 2, -E[0][0]),
            round(2 * E[0][0]) * 0.5 + 0.1 * E[1][0]]


CASES = {
    '1d_data': dict(extents=(12,), orders=(4,), C=2, n=800, variants=[[0]],
                    program=lambda E, p, k: [E[0][c] - p[c] for c in range(2)], P=2),
    '2d_nonlinear': dict(extents=(9, 7), orders=(4, 3), C=2, n=900,
                         variants=[[0, 0], [1, 0], [0, 1]], P=2, consts={'a': 0.7},
                         program=lambda E, p, k: [E[0][0] * E[1][1] + k.a * E[2][0] - p[0],
                                                  E[1][0] ** 2 - p[1]]),
    '3d_ns': dict(extents=(6, 5, 4), orders=(4, 4, 4), C=4, n=3000, variants=NS_VARIANTS,
                  program=ns3, P=3, consts={'nu': 0.3}),
    '3d_order1': dict(extents=(6, 5, 3), orders=(2, 4, 1), C=1, n=1500,
                      variants=[[0, 0, 0], [0, 1, 0]],
                      program=lambda E, p, k: [E[0][0] - 2 * E[1][0] / 3 - p[0]], P=1),
    '2d_tables_nan': dict(extents=(10, 8), orders=(3, 3), C=3, n=1200, variants=[[0, 0], [1, 1]],
                          program=lambda E, p, k: [E[0][c] * E[1][(c + 1) % 3] - p[c]
                                                   for c in range(3)], P=3, strides=[2, -1],
                          tables=[np.array([[0, 1, 2], [1, 2, 0]], np.int32),
                                  np.array([[2, 1, 0]], np.int32)], nan=0.05, x_lo=-0.5),
    '2d_16ch_jet64': dict(extents=(7, 6), orders=(3, 3), C=16, n=700,
                          variants=[[0, 0], [1, 0], [0, 1], [1, 1]], P=16,
                          program=lambda E, p, k: [E[0][c] + E[1][c] * E[2][c] - E[3][c] - p[c]
                                                   for c in range(16)]),
    '2d_unsorted': dict(extents=(11, 9), orders=(4, 4), C=4, n=2000, variants=[[0, 0], [1, 0]],
                        program=lambda E, p, k: [E[0][c] - E[1][(c + 1) % 4] ** 2 - p[c]
                                                 for c in range(4)], P=4, sort=False),
    # Two taps of a sample on one coefficient: an extent below the order, and
    # a table row with entries equal mod the extent (0 and 3, extent 3).
    '1d_wrap': dict(extents=(3,), orders=(4,), C=2, n=200, variants=[[0]],
                    program=lambda E, p, k: [E[0][c] - p[c] for c in range(2)], P=2),
    # sin, cos and log are the GPU's: absolute error ~4e-7 on [-pi, pi] and
    # ~2e-6 for log near 1 (TUNING §9.6).
    '2d_transcendental': dict(extents=(9, 8), orders=(4, 4), C=2, n=1200,
                              variants=[[0, 0], [1, 0], [0, 1]], P=3, consts={'a': 0.8},
                              program=transcendental, tol=2e-5),
    '2d_piecewise': dict(extents=(10, 7), orders=(3, 4), C=2, n=1500, variants=[[0, 0], [1, 0]],
                         P=2, consts={'d': 0.3}, program=piecewise),
    '2d_dup_table': dict(extents=(3, 7), orders=(3, 3), C=1, n=500, variants=[[0, 0], [1, 0]],
                         program=lambda E, p, k: [E[0][0] * E[1][0] - p[0]], P=1,
                         tables=[np.array([[0, 1, 3], [2, 2, 1]], np.int32),
                                 np.array([[0, 1, 2]], np.int32)]),
    # MAX_NDIM dims, three active (unsorted orders: the host sorts them) and
    # 29 of order 1 folded into per-tpb tails, two of them with a second
    # piece in some tpb.
    '32d_order1': dict(extents=(5, 2, 4, 2, 6) + (1,) * 27, orders=(3, 1, 2, 1, 4) + (1,) * 27,
                       C=2, n=1000, P=2,
                       variants=[[0] * 32, [1] + [0] * 31, [0] * 3 + [1] + [0] * 28,
                                 [0] * 31 + [2]],
                       program=lambda E, p, k: [E[0][0] * E[1][1] - E[2][0] - p[0],
                                                E[3][1] + E[2][1] * E[0][1] - p[1]]),
    # Pieces of degp1 17, past the spec table's 15: the Horner loop, its
    # degree from the meta (variant 0) and the program meta (variant 1).
    '2d_degp1_17': dict(extents=(9, 5), orders=(3, 2), C=2, n=600, P=2, degp1=17,
                        variants=[[0, 0], [1, 0], [0, 1]],
                        program=lambda E, p, k: [E[0][0] * E[1][1] - E[2][0] - p[0],
                                                 E[1][0] - p[1]]),
    # Eight active dims: deep combo odometer (384 combos a sample).
    '8d': dict(extents=(4, 3, 3, 3, 3, 3, 3, 3), orders=(3,) + (2,) * 7, C=1, n=400,
               variants=[[0] * 8, [0] * 7 + [1]], P=1,
               program=lambda E, p, k: [E[0][0] - E[1][0] ** 2 - p[0]]),
}


def make_case(dev, rng, extents, orders, C, n, variants, program, P=0, consts=None,
              strides=None, tables=None, nan=0.0, x_lo=0.0, sort=True, degp1=None, tol=None):
    """Random pieces per (dim, variant) (variant v has degp1 max(1, 4 - v)
    unless degp1 is given), shared addressing, random positions (sorted by
    cell unless sort=False). Returns a namespace: tpbs, x, payload (tensors
    or None), primal (array), program, consts, and the oracle's host_tpbs
    (Basis1D over numpy arrays), coefs, strides, tables, x and payload
    arrays."""
    ndim = len(extents)
    strides = strides or [1] * ndim
    tabs = tables or [np.arange(o, dtype=np.int32)[None] for o in orders]
    ttab = [None if tables is None else dev.tensor(tabs[d]) for d in range(ndim)]
    htab = [None if tables is None else tabs[d] for d in range(ndim)]
    pieces, bases, host = {}, {}, {}
    for row in variants:
        for d, v in enumerate(row):
            if (d, v) not in pieces:
                g = degp1 if degp1 is not None else max(1, 4 - v)
                pieces[(d, v)] = rng.standard_normal(
                    (extents[d] if d % 2 == 0 else 1, orders[d], g)).astype(np.float32)
                bases[(d, v)] = gsvk.Basis1D(dev.tensor(pieces[(d, v)]), strides[d], ttab[d])
                host[(d, v)] = gsvk.Basis1D(pieces[(d, v)], strides[d], htab[d])
    xw = np.stack([rng.uniform(x_lo * e, e, n) for e in extents], 1)
    if nan:
        xw[rng.random(n) < nan, 0] = np.nan
    if sort and n:
        xw = xw[np.lexsort([np.floor(np.nan_to_num(xw[:, d])) for d in reversed(range(ndim))])]
    x = gsvk.pack_encoded(xw)
    pay = rng.standard_normal((n, P)).astype(np.float32) if P else None
    return types.SimpleNamespace(
        tpbs=[[bases[(d, v)] for d, v in enumerate(row)] for row in variants],
        x=dev.tensor(x), payload=None if pay is None else dev.tensor(pay),
        primal=(0.5 * rng.standard_normal((*extents, C))).astype(np.float32),
        program=program, consts=dict(consts or {}), C=C, n=n, P=P, B=1,
        host_tpbs=[[host[(d, v)] for d, v in enumerate(row)] for row in variants],
        coefs=[[pieces[(d, v)] for d, v in enumerate(row)] for row in variants],
        strides=strides, tables=tabs, x_np=x, pay_np=pay)


def grouped(dev, case, B: int, rng):
    """The case with B groups: a primal of B x C channels, a per-group
    payload (n, B x P)."""
    case.B = B
    case.primal = (0.5 * rng.standard_normal((*case.primal.shape[:-1], B * case.C))) \
        .astype(np.float32)
    if case.P:
        case.pay_np = rng.standard_normal((case.n, B * case.P)).astype(np.float32)
        case.payload = dev.tensor(case.pay_np)
    return case


def scalars(dev, case):
    """The case's constants as a scalar tensor and its at=, Map-style."""
    names = tuple(sorted(case.consts))
    if not names:
        return names, {}
    S = dev.tensor(np.array([case.consts[nm] for nm in names], np.float32))
    return names, dict(k=S, at={nm: i for i, nm in enumerate(names)})
