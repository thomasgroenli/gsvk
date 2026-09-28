"""Per-call host (Python/ctypes) cost, GPU excluded.

Stubs the queue submit, so the numbers do not depend on GPU speed or on
other processes sharing the GPU. Reports µs per call for apply call patterns
that cycle through `period` distinct signatures (a recording cache with R
entries hits only when the pattern fits in it), the share spent in
validation, and the encode / histogram / permute entry points.

    python bench/bench_host.py --device 3
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

import gsvk  # noqa: E402
from gsvk import _kernel as K  # noqa: E402
from gsvk import _ring  # noqa: E402
from gsvk.validate import validate_apply_inputs  # noqa: E402

PERIODS = (1, 2, 3, 5, 9)


def _stub_submit(self, op, wait):
    # Claim a timeline value as submit() would, then give it back so later
    # real waits (tensor transfers, wait_idle) never wait on it.
    self.dev.next_signal()
    self.dev.last_signal -= 1


def time_us(fn, n, repeats):
    for _ in range(n // 10 + 1):
        fn()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        for _ in range(n):
            fn()
        ts.append((time.perf_counter_ns() - t) / n / 1e3)
    return min(ts), statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 4])
    ap.add_argument('--n-samples', type=int, default=256)
    ap.add_argument('--channels', type=int, default=4)
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--repeat', type=int, default=7)
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    rng = np.random.default_rng(0)
    n, nch, order = args.n_samples, args.channels, args.order
    records = [0]
    record_body = K.Kernel._record_apply_body

    def counting(self, *a, **kw):
        records[0] += 1
        return record_body(self, *a, **kw)

    _ring.RingSlot.submit, K.Kernel._record_apply_body = _stub_submit, counting
    print(f'{dev}  host only (submit stubbed)  n_samples={n} channels={nch} order={order}')
    print('  µs per call, min / median of repeats; rec = recordings per call')
    for ndim in args.ndim:
        extent = {1: 64, 2: 16, 3: 8}.get(ndim, 6)
        tpb = [gsvk.upload_basis(dev, rng.standard_normal((extent, order, order))
                                 .astype(np.float32)) for _ in range(ndim)]
        x = dev.tensor(gsvk.pack_encoded(rng.uniform(0, extent, (n, ndim))))
        primal = dev.tensor(rng.standard_normal((extent,) * ndim + (nch,)).astype(np.float32))
        duals = [dev.zeros((n, nch)) for _ in range(max(PERIODS))]
        calls = [lambda d=d: gsvk.apply(tpb, x, primal, d) for d in duals]
        for period in PERIODS:
            i = [0]

            def fn(seq=calls[:period], p=period):
                seq[i[0] % p]()
                i[0] += 1
            records[0] = 0
            lo, med = time_us(fn, args.iters, args.repeat)
            rate = records[0] / (i[0] or 1)
            print(f'  {ndim}D apply period {period}: {lo:7.1f} / {med:7.1f}   rec {rate:4.2f}')
        lo, med = time_us(lambda: validate_apply_inputs(tpb, x, primal, duals[0]),
                          args.iters, args.repeat)
        print(f'  {ndim}D   of which validate_apply_inputs: {lo:5.1f} / {med:5.1f}')

        if K.kernel_for(dev).encode_slots:
            axes = [gsvk.upload_axis(dev, np.linspace(0, 1, 9, dtype=np.float32))
                    for _ in range(ndim)]
            xw = dev.tensor(rng.uniform(0, 1, (n, ndim)).astype(np.float32))
            xe, xs = dev.zeros((n, ndim), gsvk.ENCODED), dev.zeros((n, ndim), gsvk.ENCODED)
            si = dev.zeros((n,), np.int32)
            bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
            ds, d = dev.zeros((n, nch)), dev.zeros((n, nch))
            ops = {'encode': lambda: gsvk.encode(axes, xw, xe),
                   'histogram': lambda: gsvk.histogram(axes, xe, si, bo),
                   'permute': lambda: gsvk.permute(xe, xs, si),
                   'unpermute': lambda: gsvk.permute(ds, d, si, inverse=True)}
            cells = [f'{name} {"/".join(f"{v:.1f}" for v in time_us(op, args.iters // 4, args.repeat))}'
                     for name, op in ops.items()]
            print(f'  {ndim}D   ' + '   '.join(cells))


if __name__ == '__main__':
    main()
