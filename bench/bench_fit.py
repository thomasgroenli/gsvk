"""gsvk.Fit cost against N separate tuned applies (TUNING §9.1).

A periodic uniform cubic with value / first / second-derivative variants,
samples sorted by cell, 4 channels. Per term: ``Fit.gradient``, ``Fit.hvp``,
``Fit.diagonal`` and ``Fit.loss(out)`` (at a linearised primal, as inside a
Gauss-Newton step; the loss then only reduces) and ``Fit.step`` (ms per call, the minimum over repeats of a timed loop drained
at the end) against the sum over its tpbs of one tuned forward and one tuned
adjoint apply, each timed on its own.

    python bench/bench_fit.py --device 0
    python bench/bench_fit.py --device 0 --terms ns3:3:16 data:2:64 --n-samples 1000000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

import gsvk  # noqa: E402

CUBIC = np.array([[[1, -3, 3, -1], [4, 0, -6, 3], [1, 3, 3, -3], [0, 0, 0, 1]]], np.float64) / 6


def pieces(n: int):
    """Value, d/dx and d2/dx2 pieces of the uniform cubic on n cells of [0, 1)."""
    v0 = CUBIC[0]
    d1 = v0[:, 1:] * np.arange(1, 4)
    d2 = d1[:, 1:] * np.arange(1, 3)
    return [v0[None], (d1 * n)[None], (d2 * n * n)[None]]


def navier_stokes(E, p, k):
    """Steady incompressible Navier-Stokes in 3D: channels u v w p; tpbs 0 value,
    1-3 d/dx_d, 4-6 d2/dx_d2."""
    R = [E[1][0] + E[2][1] + E[3][2]]
    for f in range(3):
        adv = E[0][0] * E[1][f] + E[0][1] * E[2][f] + E[0][2] * E[3][f]
        R.append(adv + E[1 + f][3] - k.nu * (E[4][f] + E[5][f] + E[6][f]) - p[f])
    return R


def _unit(nd, d, v):
    row = [0] * nd
    row[d] = v
    return row


TERMS = {
    # name: (program, payload columns, variants per tpb (per dim), consts)
    'data': (lambda E, p, k: [E[0][c] - p[c] for c in range(4)], 4,
             lambda nd: [[0] * nd], {}),
    'linear4': (lambda E, p, k: [sum((p[j] * E[j][c] for j in range(4)), 0.0) - p[4 + c]
                                 for c in range(4)], 8,
                lambda nd: [[0] * nd, _unit(nd, 0, 1), _unit(nd, nd - 1, 1), _unit(nd, 0, 2)], {}),
    'ns3': (navier_stokes, 3,
            lambda nd: [[0] * 3] + [_unit(3, d, 1) for d in range(3)] + [_unit(3, d, 2) for d in range(3)],
            {'nu': 0.01}),
}


def make(dev, name, ndim, n, m, seed=0):
    fn, P, variants, consts = TERMS[name]
    if name == 'ns3' and ndim != 3:
        raise SystemExit('ns3 is 3D')
    rng = np.random.default_rng(seed)
    x = rng.random((m, ndim)) * n
    key = np.zeros(m, np.int64)
    for d in range(ndim):
        key = key * n + np.floor(x[:, d]).astype(np.int64)
    x = x[np.argsort(key, kind='stable')]
    table = gsvk.identity_table(dev, 4)
    bases = [gsvk.Basis1D(dev.tensor(p.astype(np.float32)), 1, table) for p in pieces(n)]
    tpbs = [[bases[v] for v in row] for row in variants(ndim)]
    term = gsvk.Term(tpbs, fn, dev.tensor(gsvk.pack_encoded(x)),
                     dev.tensor(rng.standard_normal((m, P)).astype(np.float32)), consts)
    primal = dev.tensor((0.1 * rng.standard_normal((n,) * ndim + (4,))).astype(np.float32))
    return gsvk.Fit(primal, [term])


def timed(fn, dev, iters: int, reps: int) -> float:
    fn()
    gsvk.wait_idle(dev)
    best = float('inf')
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        gsvk.wait_idle(dev)
        best = min(best, (time.perf_counter() - t0) / iters)
    return 1e3 * best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--terms', nargs='+', default=['data:2:64', 'linear4:2:64', 'data:3:16',
                                                   'linear4:3:16', 'ns3:3:16', 'ns3:3:24'],
                    help='name:ndim:cells_per_dim (names: ' + ', '.join(TERMS) + ')')
    ap.add_argument('--n-samples', type=int, default=1_000_000)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--reps', type=int, default=7)
    args = ap.parse_args()
    dev = gsvk.device(args.device)
    print(f'{dev}  n_samples={args.n_samples}')
    for spec in args.terms:
        name, nd, n = spec.split(':')
        fit = make(dev, name, int(nd), int(n), args.n_samples)
        g = dev.zeros(fit.primal.shape)
        tg = timed(lambda: fit.gradient(g), dev, args.iters, args.reps)
        v, hv = dev.tensor(np.ones(fit.primal.shape, np.float32)), dev.zeros(fit.primal.shape)
        th = timed(lambda: fit.hvp(v, hv), dev, args.iters, args.reps)
        td = timed(lambda: fit.diagonal(hv), dev, args.iters, args.reps)
        lout = dev.zeros((2,))
        tl = timed(lambda: fit.loss(lout), dev, args.iters, args.reps)
        ts = timed(lambda: fit.step(1.0), dev, args.iters, args.reps)
        term = fit.terms[0]
        dual = dev.zeros((args.n_samples, 4))
        ta = 0.0
        for tpb in term.tpbs:
            ta += timed(lambda: gsvk.apply(tpb, term.x, fit.primal, dual, accumulate=False),
                        dev, args.iters, args.reps)
            ta += timed(lambda: gsvk.apply(tpb, term.x, g, dual, adjoint=True),
                        dev, args.iters, args.reps)
        p = fit.plans[0]
        print(f'{spec:14s} tpbs {len(term.tpbs)} jet {p.trace.J:2d} saved {p.trace.n_saved:2d} | '
              f'gradient {tg:7.3f} ms  hvp {th:7.3f}  diagonal {td:7.3f}  loss {tl:6.3f}  '
              f'step {ts:7.3f} | '
              f'N x (fwd + adj) {ta:7.3f} ms | '
              f'ratio {tg / ta:.2f}')


if __name__ == '__main__':
    main()
