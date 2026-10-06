"""gsvk.Map against vkCmdCopyBuffer (docs/MAP.md §4).

Per length n: ``dev.copy`` (vkCmdCopyBuffer), and Maps for a copy, an axpy
(in place), a dot product (double-float sum), max |x|, and one pass of
preconditioned CG (r -= alpha Ap, z = r / (d + mu), sum r z: three inputs,
two outputs). Microseconds per call, the minimum over repeats of a timed
loop drained at the end, and GB/s counting each tensor read or written once.

    python bench/bench_map.py --device 0
    python bench/bench_map.py --device 0 --log2n 20 24 26
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

import gsvk  # noqa: E402


def cg_update(r, ap, d, k):
    r1 = r - k.alpha * ap
    z = r1 / (d + k.mu)
    return [r1, z], r1 * z


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--log2n', type=int, nargs='+', default=[14, 18, 20, 22, 24, 26])
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    dev = gsvk.device(args.device)
    S = dev.tensor(np.array([0, 0, 2.5, 0, 0, 0.1, 0, 0], np.float32))
    copy = gsvk.Map(lambda x, k: [x])
    axpy = gsvk.Map(lambda x, y, k: [y + k.alpha * x], k=('alpha',))
    dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
    amax = gsvk.Map(lambda a, k: ([], abs(a)), k=('m',), max='m')
    step = gsvk.Map(cg_update, k=('alpha', 'mu', 'rz'), sum='rz')

    def timeit(f, reps):
        f()
        dev.read(S)
        best = float('inf')
        for _ in range(args.repeats):
            t = time.perf_counter()
            for _ in range(reps):
                f()
            dev.read(S)
            best = min(best, (time.perf_counter() - t) / reps)
        return best

    print(f'{dev.name}: us per call (GB/s)')
    print(f'{"n":>10} {"vkCmdCopy":>15} {"copy":>15} {"axpy":>15} {"dot":>15} '
          f'{"max|x|":>15} {"CG update+dot":>15}')
    for lg in args.log2n:
        n = 1 << lg
        a, b, c, d, e = (dev.zeros((n,)) for _ in range(5))
        d.write(np.ones(n, np.float32))
        reps = max(20, min(2000, (1 << 28) // n))
        rows = [(dev.copy, (a, b), 8),
                (copy, ([b], [a]), 8),
                (axpy, ([b], [a, b]), 12, {'alpha': 2}),
                (dot, ([], [a, b]), 8, {'out': 3}),
                (amax, ([], [a]), 4, {'m': 6}),
                (step, ([c, e], [c, a, d]), 20, {'alpha': 2, 'mu': 5, 'rz': 1})]
        cells = []
        for f, fargs, bpe, *at in rows:
            if at:
                t = timeit(lambda: f(*fargs, k=S, at=at[0]), reps)
            else:
                t = timeit(lambda: f(*fargs), reps)
            cells.append(f'{t * 1e6:7.1f} ({bpe * n / t / 1e9:4.0f})')
        print(f'{n:>10} ' + ' '.join(f'{c:>15}' for c in cells))
        for t in (a, b, c, d, e):
            t.free()
    return 0


if __name__ == '__main__':
    sys.exit(main())
