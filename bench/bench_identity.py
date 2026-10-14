"""apply against the identity programs: gsvk.apply and gsvk.Gather /
gsvk.Scatter with one tpb, K = 1 and the identity program, on the same
problems in one process (docs/CORE.md §7, phase 2, decision 5).

  forward  apply(tpb, x, primal, dual)                    dual += A primal
           Gather(E + d)([tpb], x, primal, [dual], ins=[dual], masked='keep')
  adjoint  apply(tpb, x, primal, dual, adjoint=True)      primal += Aᵀ dual
           Scatter({(0, 0): d})([tpb], x, primal, ins=[dual])

and with --forms ovw the overwriting forms (accumulate=False): the gather
of E alone (masked='keep') and the scatter with accumulate=False.

Per config and direction the two run interleaved (ABBA windows over
--repeat rounds), so clock drift and contention hit both alike; each window
is time-boxed and ends with a timeline drain, as bench_apply's. Reported:
wall median per call for each and their ratio (identity / apply), GPU
median per call from the recordings' timestamps and its ratio, and the
first call (pipeline compile). The problems are bench_apply's (sorted
input, order 4, --spc sets samples per cell). Gate per config: one call
of each from the same inputs agree (forward rel err; adjoint rel err).

--wide runs the many-channel case instead: 1D along axis 0 of an E^4 grid
(the other axes as channels: E^3 channels, 400 MB at E = 100) at --n
samples.

    python bench/bench_identity.py --device 0 --ndim 1 2 3 4 --channels 4 32 256 \\
        --spc 1 16 64 256 --mode sync async --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_apply as BA  # noqa: E402

import gsvk  # noqa: E402
from gsvk._kernel import APPLY_RECORDINGS, RING_SIZE, kernel_for  # noqa: E402

ACC = gsvk.Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)
PUT = gsvk.Gather(lambda E, k: [E[0][0]], components=1)
ADJ = gsvk.Scatter(lambda d, k: {(0, 0): d[0]}, components=1)


class Wide:
    """1D along axis 0 of an E^4 grid: the primal (E, E^3), a 1D tpb."""

    def __init__(self, dev, extent: int, n: int, order: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.ndim, self.n, self.order = 1, n, order
        self.extent, self.n_channels = extent, extent ** 3
        self.spc = n / extent
        kv = np.linspace(0, 1, extent + 1, dtype=np.float32)
        axes = [gsvk.upload_axis(dev, kv)]
        self.coefs = [rng.standard_normal((extent, order, order)).astype(np.float32)]
        self.tpb = [gsvk.upload_basis(dev, self.coefs[0])]
        xw = np.sort(rng.uniform(0, 1, (n, 1)).astype(np.float32), axis=0)
        self.x = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(xw), self.x)
        self.primal = dev.tensor(rng.standard_normal((extent, self.n_channels))
                                 .astype(np.float32))
        self.dual = dev.tensor(rng.standard_normal((n, self.n_channels)).astype(np.float32))


def pair(prob, adjoint: bool, form: str = 'acc'):
    tpb, x, primal, dual = prob.tpb, prob.x, prob.primal, prob.dual
    acc = form == 'acc'
    if adjoint:
        return (lambda: gsvk.apply(tpb, x, primal, dual, adjoint=True, accumulate=acc),
                lambda: ADJ([tpb], x, primal, ins=[dual], accumulate=acc))
    if acc:
        return (lambda: gsvk.apply(tpb, x, primal, dual),
                lambda: ACC([tpb], x, primal, [dual], ins=[dual], masked='keep'))
    return (lambda: gsvk.apply(tpb, x, primal, dual, accumulate=False),
            lambda: PUT([tpb], x, primal, [dual], masked='keep'))


def gate(dev, prob, adjoint: bool) -> float:
    """One call of each from the same inputs: their relative difference."""
    tpb, x = prob.tpb, prob.x
    if adjoint:
        a, b = dev.zeros(prob.primal.shape), dev.zeros(prob.primal.shape)
        gsvk.apply(tpb, x, a, prob.dual, adjoint=True)
        ADJ([tpb], x, b, ins=[prob.dual])
    else:
        a, b = dev.zeros(prob.dual.shape), dev.zeros(prob.dual.shape)
        gsvk.apply(tpb, x, prob.primal, a)
        ACC([tpb], x, prob.primal, [b], ins=[b], masked='keep')
    a, b = a.numpy(), b.numpy()
    err = float(np.abs(a - b).max() / max(float(np.abs(a).max()), 1e-30))
    del a, b
    return err


def window(dev, fn, args) -> float:
    n = 0
    t0 = time.perf_counter()
    while n < args.iters or time.perf_counter() - t0 < args.window:
        fn()
        n += 1
    dev.wait_idle()
    return (time.perf_counter() - t0) / n


def interleaved(dev, fa, fb, args, warm_s: float) -> tuple[list, list]:
    """ABBA windows: per round, apply then identity, then the reverse."""
    end = time.perf_counter() + warm_s
    calls = 0
    while calls < RING_SIZE or time.perf_counter() < end:
        fa()
        fb()
        calls += 1
    dev.wait_idle()
    ta, tb = [], []
    for r in range(args.repeat):
        if r % 2 == 0:
            ta.append(window(dev, fa, args))
            tb.append(window(dev, fb, args))
        else:
            tb.append(window(dev, fb, args))
            ta.append(window(dev, fa, args))
    return ta, tb


def gpu_times(dev, fn, calls: int, prog: bool) -> list[float]:
    """GPU µs per call from the recording's timestamps (apply's ring, or the
    gather / scatter ring)."""
    k = kernel_for(dev)
    if not k.ts_supported:
        return []
    k.timestamps = True
    try:
        for _ in range(RING_SIZE):            # re-record with timestamps
            fn()
        gsvk.wait_idle(dev)
        k.gpu_times.clear()
        for _ in range(calls):
            fn()
        gsvk.wait_idle(dev)
        return [t[-1] / 1000.0 for t in k.gpu_times if (t[3] >= APPLY_RECORDINGS) == prog]
    finally:
        k.timestamps = False


def first_call(dev, fn) -> float:
    t0 = time.perf_counter()
    fn()
    dev.wait_idle()
    return (time.perf_counter() - t0) * 1e3


def run(dev, prob, adjoint: bool, args, warm_s: float, form: str = 'acc') -> dict:
    fa, fb = pair(prob, adjoint, form)
    first = (first_call(dev, fa), first_call(dev, fb))
    err = gate(dev, prob, adjoint)
    ta, tb = interleaved(dev, fa, fb, args, warm_s)
    ga = gpu_times(dev, fa, args.ts_calls, False)
    gb = gpu_times(dev, fb, args.ts_calls, True)
    med = statistics.median
    row = {'ndim': prob.ndim, 'extent': prob.extent, 'samples_per_cell': prob.spc,
           'n_samples': prob.n, 'channels': prob.n_channels, 'order': prob.order,
           'adjoint': adjoint, 'form': form, 'mode': args.current_mode, 'gate_rel_err': err,
           'first_ms': first,
           'apply_wall_us': [t * 1e6 for t in ta], 'ident_wall_us': [t * 1e6 for t in tb],
           'apply_gpu_us': ga, 'ident_gpu_us': gb,
           'apply_variant': dict(kernel_for(dev).last_apply_variant)}
    row['wall_ratio'] = med(tb) / med(ta)
    row['gpu_ratio'] = med(gb) / med(ga) if ga and gb else None
    # Noise: the spread of apply's own windows (p90 / min).
    row['apply_wall_spread'] = BA.quantile(ta, .9) / min(ta)
    row['ident_wall_spread'] = BA.quantile(tb, .9) / min(tb)
    return row


def fmt(r: dict) -> str:
    med = statistics.median
    ga = f'{med(r["apply_gpu_us"]):9.1f}' if r['apply_gpu_us'] else f'{"n/a":>9}'
    gb = f'{med(r["ident_gpu_us"]):9.1f}' if r['ident_gpu_us'] else f'{"n/a":>9}'
    gr = f'{r["gpu_ratio"]:6.3f}' if r['gpu_ratio'] else f'{"n/a":>6}'
    gate_flag = ' GATE-FAIL' if r['gate_rel_err'] > 1e-4 else ''
    return (f'  {r["ndim"]}D {"adj" if r["adjoint"] else "fwd"} {r["form"]} {r["channels"]:7d}ch '
            f'{r["samples_per_cell"]:7.1f}spc | {med(r["apply_wall_us"]):9.1f} '
            f'{med(r["ident_wall_us"]):9.1f} {r["wall_ratio"]:6.3f} | {ga} {gb} {gr} | '
            f'{r["apply_wall_spread"]:5.2f} {r["ident_wall_spread"]:5.2f} | '
            f'{r["first_ms"][0]:7.1f} {r["first_ms"][1]:7.1f} | {r["gate_rel_err"]:.1e}'
            f'{gate_flag}')


HEADER = (f'  {"config":34s} | {"apply µs":>9} {"ident µs":>9} {"ratio":>6} | '
          f'{"apply gpu":>9} {"ident gpu":>9} {"ratio":>6} | {"spread":>11} | '
          f'{"1st ms (a, i)":>15} | gate')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--n-samples', type=int, default=1_000_000)
    ap.add_argument('--spc', type=float, nargs='+', default=[None])
    ap.add_argument('--mode', nargs='+', choices=('sync', 'async'), default=['sync'])
    ap.add_argument('--forms', nargs='+', choices=('acc', 'ovw'), default=['acc'],
                    help='accumulate (apply\'s default) and / or overwrite')
    ap.add_argument('--wide', type=int, default=0, metavar='E',
                    help='the many-channel case instead: 1D along axis 0 of an E^4 grid')
    ap.add_argument('--n', type=int, default=100, help='--wide: samples')
    ap.add_argument('--warm', type=float, default=8.0)
    ap.add_argument('--config-warm', type=float, default=0.3)
    ap.add_argument('--window', type=float, default=0.1)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=10)
    ap.add_argument('--ts-calls', type=int, default=100)
    ap.add_argument('--json', metavar='PATH')
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    prov = BA.provenance(dev, args)
    print(f'{dev}  driver={prov["driver"]}  git={prov["git"] or "-"}  '
          f'env={prov["env"] or "-"}')
    print(f'  contention={BA.contention(dev)}')
    rows, warmed = [], False
    for mode in args.mode:
        BA.set_mode(dev, mode)
        args.current_mode = mode
        print(f'\n[{mode}]')
        print(HEADER)
        if args.wide:
            probs = [lambda: Wide(dev, args.wide, args.n, args.order)]
        else:
            probs = [lambda nc=nc, nd=nd, spc=spc: BA.Problem(dev, nd, args.order,
                                                              args.n_samples, nc, spc=spc)
                     for nc in args.channels for nd in args.ndim for spc in args.spc]
        for make in probs:
            prob = make()
            for form in args.forms:
                for adjoint in (False, True):
                    warm_s = args.config_warm if warmed else max(args.warm, args.config_warm)
                    warmed = True
                    r = run(dev, prob, adjoint, args, warm_s, form)
                    rows.append(r)
                    print(fmt(r), flush=True)
            del prob
            dev.wait_idle()
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({**prov, 'rows': rows}, f, indent=1, default=str)


if __name__ == '__main__':
    main()
