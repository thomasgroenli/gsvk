"""Steady-state apply throughput on sorted input.

Measures only `apply fwd sorted` / `apply adj sorted` (encode, histogram
and permute run once, outside the timed region). A time-based pre-warm
ramps GPU clocks before timing — see TUNING.md §1.4 on DVFS: short runs
measure under-ramped and slow.

    python bench/bench_apply.py --device 0 --ndim 4 --n-samples 1000000
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import gsvk


def build(dev, ndim, order, extent, n_samples, n_channels, seed=0):
    rng = np.random.default_rng(seed)
    kvs = [np.linspace(0, 1, extent + 1, dtype=np.float32) for _ in range(ndim)]
    axes = [gsvk.upload_axis(dev, kv) for kv in kvs]
    tpb = [gsvk.upload_basis(dev, rng.standard_normal((extent, order, order)).astype(np.float32))
           for _ in range(ndim)]
    xw = rng.uniform(0, 1, (n_samples, ndim)).astype(np.float32)
    xe = dev.zeros(xw.shape)
    gsvk.encode(axes, dev.tensor(xw), xe)
    si = dev.zeros((n_samples,), np.int32)
    bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
    gsvk.histogram(axes, xe, si, bo)
    xs = dev.zeros(xw.shape)
    gsvk.permute(xe, xs, si)
    primal = dev.tensor(rng.standard_normal((extent,) * ndim + (n_channels,)).astype(np.float32))
    dual = dev.tensor(rng.standard_normal((n_samples, n_channels)).astype(np.float32))
    return tpb, xs, primal, dual


def time_calls(fn, warm_s, iters, repeats):
    end = time.perf_counter() + warm_s
    while time.perf_counter() < end:
        fn()
    best = float('inf')
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        gsvk.wait_idle()
        best = min(best, (time.perf_counter() - t) / iters)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--extent', type=int, default=None,
                    help='intervals per dim (default: ~1000 cells per sample-axis)')
    ap.add_argument('--n-samples', type=int, default=1_000_000)
    ap.add_argument('--channels', type=int, default=4)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=10)
    ap.add_argument('--warm', type=float, default=8.0, help='pre-warm seconds per config')
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    print(f'{dev}  n_samples={args.n_samples} channels={args.channels} order={args.order}')
    for ndim in args.ndim:
        extent = args.extent or {1: 1000, 2: 64, 3: 16, 4: 8}.get(ndim, 4)
        tpb, xs, primal, dual = build(dev, ndim, args.order, extent, args.n_samples, args.channels)
        fwd = time_calls(lambda: gsvk.apply(tpb, xs, primal, dual), args.warm, args.iters,
                         args.repeat)
        adj = time_calls(lambda: gsvk.apply(tpb, xs, primal, dual, adjoint=True), args.warm,
                         args.iters, args.repeat)
        n = args.n_samples
        print(f'  {ndim}D extent={extent:5d}  apply fwd sorted {fwd * 1e3:8.3f} ms '
              f'({n / fwd / 1e6:8.1f} MS/s)   apply adj sorted {adj * 1e3:8.3f} ms '
              f'({n / adj / 1e6:8.1f} MS/s)')


if __name__ == '__main__':
    main()
