"""A preconditioned CG solve issued call by call, against captured and
replayed (docs/CAPTURE.md §4).

Per problem: one nonlinear 2D least-squares term (tests/cases.py
'2d_nonlinear' at the given extents and samples) and 24 CG iterations, each
one Gauss-Newton product (a tangent gsvk.Gather over p and a gsvk.Scatter
of W y, the programs from gsvk.Derivatives) and three gsvk.Map passes
(p.Ap; the x, r, z update with r.z; the new direction), the step lengths
computed on the GPU from scalar slots.
Milliseconds per solve, the minimum of 5 drained solves, and the host time
of one replay() call.

    python bench/bench_capture.py --device 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

import gsvk  # noqa: E402
from gsvk import ops  # noqa: E402
from tests.cases import CASES, make_case  # noqa: E402

PROBLEMS = (((9, 7), 900), ((64, 64), 100_000), ((256, 256), 2_000_000))
ITERS = 24
RZ, PAP, RZN, MU = 0, 1, 2, 3           # scalar slots


def cg_init(g, d, k):
    z = -g / (d + k.mu)
    return [-g, z, z], g * g / (d + k.mu)


def cg_update(x, r, p, ap, d, k):
    a = ops.where(k.pap > 0, k.rz / k.pap, 0.0)
    r1 = r - a * ap
    z = r1 / (d + k.mu)
    return [x + a * p, r1, z], r1 * z


INIT = gsvk.Map(cg_init, k=('mu', 'rz'), sum='rz')
PAP_DOT = gsvk.Map(lambda p, ap, k: ([], p * ap), k=('pap',), sum='pap')
UPDATE = gsvk.Map(cg_update, k=('rz', 'pap', 'mu', 'rzn'), sum='rzn')
DIRECTION = gsvk.Map(lambda z, p, k: [z + ops.where(k.rz > 0, k.rzn / k.rz, 0.0) * p],
                     k=('rz', 'rzn'))


class GaussNewton:
    """The term's forward (residuals and saved entries) and the
    Gauss-Newton product J^T J v: a tangent gather, then a scatter."""

    def __init__(self, dev, c):
        prog = c.program
        D = gsvk.Derivatives(prog)
        M, ns = D.n_outputs, len(D.saved)
        sv = lambda s: [s[M + i] for i in range(ns)]
        names = tuple(sorted(c.consts))
        self.fwd = gsvk.Gather(lambda E, p, k: [*prog(E, p, k), *[E[j][ch] for j, ch in D.saved]],
                               components=c.C, k=names)
        self.grad = gsvk.Scatter(lambda s, p, k: D.vjp(sv(s), [s[m] for m in range(M)], p, k=k),
                                 components=c.C, k=names)
        self.tan = gsvk.Gather(lambda E, s, p, k: D.jvp(sv(s), E, p, k=k), components=c.C,
                               k=names)
        self.gn = gsvk.Scatter(lambda s, y, p, k: D.vjp(sv(s), [y[m] for m in range(M)], p, k=k),
                               components=c.C, k=names)
        self.c = c
        self.K = dev.tensor(np.array([c.consts[nm] for nm in names], np.float32))
        self.kw = dict(k=self.K, at={nm: i for i, nm in enumerate(names)})
        self.S = dev.zeros((c.n, M + ns))
        self.y = dev.zeros((c.n, M))

    def linearise(self, primal, g) -> None:
        c = self.c
        self.fwd(c.tpbs, c.x, primal, [self.S], ins=[c.payload], **self.kw)
        self.grad(c.tpbs, c.x, g, ins=[self.S, c.payload], accumulate=False, **self.kw)

    def hvp(self, v, out) -> None:
        c = self.c
        self.tan(c.tpbs, c.x, v, [self.y], ins=[self.S, c.payload], **self.kw)
        self.gn(c.tpbs, c.x, out, ins=[self.S, self.y, c.payload], accumulate=False, **self.kw)


def solve(gn, S, g, d, x, r, z, p, ap) -> None:
    INIT([r, z, p], [g, d], k=S, at={'mu': MU, 'rz': RZ})
    for it in range(ITERS):
        rz, rzn = (RZ, RZN) if it % 2 == 0 else (RZN, RZ)   # rz and rz_new swap slots
        gn.hvp(p, ap)
        PAP_DOT([], [p, ap], k=S, at={'pap': PAP})
        UPDATE([x, r, z], [x, r, p, ap, d], k=S, at={'rz': rz, 'pap': PAP, 'mu': MU, 'rzn': rzn})
        DIRECTION([p], [z, p], k=S, at={'rz': rz, 'rzn': rzn})


def best_of(f, dev, S, repeats: int = 5) -> float:
    f()
    dev.read(S)
    best = float('inf')
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        dev.read(S)
        best = min(best, time.perf_counter() - t)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--device', type=int, default=0)
    args = ap.parse_args()
    dev = gsvk.device(args.device)
    print(f'{dev.name}: CG, {ITERS} iterations')
    for extents, n in PROBLEMS:
        c = make_case(dev, np.random.default_rng(0),
                      **dict(CASES['2d_nonlinear'], extents=extents, n=n))
        gn = GaussNewton(dev, c)
        g, x, r, z, p, ap_ = (dev.zeros(c.primal.shape) for _ in range(6))
        d = dev.tensor(np.ones(c.primal.shape, np.float32))
        S = dev.tensor(np.array([0, 0, 0, 1e-2, 0, 0, 0, 0], np.float32))
        gn.linearise(dev.tensor(c.primal), g)
        vectors = (gn, S, g, d, x, r, z, p, ap_)
        with dev.capture() as cg:
            solve(*vectors)
        issued = best_of(lambda: solve(*vectors), dev, S)
        replayed = best_of(cg.replay, dev, S)
        t = time.perf_counter()
        cg.replay()
        host = time.perf_counter() - t
        dev.read(S)
        print(f'{str(extents):>11} {n:>9} samples: issued {issued * 1e3:6.2f} ms, '
              f'replayed {replayed * 1e3:6.2f} ms ({issued / replayed:.2f}x), '
              f'{cg.n_ops} commands, replay() {host * 1e6:.0f} us host')
    return 0


if __name__ == '__main__':
    sys.exit(main())
