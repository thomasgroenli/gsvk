"""Steady-state cost of applying a tpb on sorted input (the identity programs,
gsvk/_identity.py: gsvk.Gather / gsvk.Scatter with one tpb, K = 1): wall
clock, GPU time and host overhead.

Encode, histogram and permute run once per config, outside the timed region;
only the forward and the transpose on the sorted samples are timed (accumulating).
Per config and direction:

  wall    min / median / p90 over repeats of the mean time per call. Each
          repeat is time-boxed (>= --window s and >= --iters calls) and ends
          with a timeline drain (Device.wait_idle), so queued async work is
          paid for inside the window.
  gpu     min / median / p90 of GPU timestamps around the call's recording.
  over    median wall - median GPU: host work, submission and wake-up.
  floor   median wall at n=64, the dispatch floor (the C bench's N_FLOOR).
  first   the first call of the config, which includes pipeline compiles.

In sync mode the wall column is per-call latency; in async mode it is the
steady-state throughput interval. GPU clocks ramp over several seconds of
load (TUNING.md §1.4), so the run starts with one --warm pre-warm.

Each config is gated before timing: 512 forward rows are checked against
gsvk.reference, and the adjoint passes a float64 dot test
<A p, d> = <p, A^T d>. A contention probe reports other compute processes on
the same GPU (NVIDIA only) and flags GPU-time dispersion (p90/min > 1.25)
as time-slicing.

The default extents (EXTENT) give 244+ samples per cell. --spc sets the
average samples per cell instead, extent round((n / spc) ** (1 / ndim)):
the adjoint's TILE_K, CLUSTER_ADD and residency defaults all turn on density
and the samples' order (TUNING §1.1, §1.4, §1.11; docs/ORDER.md), so sweep
it, e.g. --spc 1 16 32 64 256.

    python bench/bench_apply.py --device 1 --ndim 1 2 3 4 --channels 4 32 \\
        --mode sync async --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # run from a checkout without installing

import gsvk  # noqa: E402
from gsvk import knobs  # noqa: E402
from gsvk import reference as ref  # noqa: E402
from gsvk import _identity  # noqa: E402
from gsvk._kernel import kernel_for  # noqa: E402
from gsvk._progkernel import PROG_RECORDINGS  # noqa: E402
from gsvk._progkernel import prog_kernel_for  # noqa: E402

EXTENT = {1: 1000, 2: 64, 3: 16, 4: 8}
N_FLOOR = 64
GATE_ROWS = 512
PREEMPT_RATIO = 1.25


def quantile(values, q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def stats(values) -> dict:
    return {'min': min(values), 'med': statistics.median(values), 'p90': quantile(values, .9)}


# ---- provenance and contention ----------------------------------------------

def device_uuid(dev) -> str:
    import volkano as vk
    from gsvk._vk import void_ptr
    idp = vk.VkPhysicalDeviceIDProperties(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES)
    p2 = vk.VkPhysicalDeviceProperties2(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, pNext=void_ptr(idp))
    vk.vkGetPhysicalDeviceProperties2(dev.phys, p2.ref)
    b = bytes(int(idp.deviceUUID[i]) & 0xFF for i in range(16)).hex()
    return f'GPU-{b[:8]}-{b[8:12]}-{b[12:16]}-{b[16:20]}-{b[20:]}'


def contention(dev) -> dict:
    """Other compute processes on this GPU plus its utilization (nvidia-smi only)."""
    try:
        uuid = device_uuid(dev)
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                               '--format=csv,noheader'], capture_output=True, text=True,
                              timeout=10).stdout.splitlines()
        util = subprocess.run(['nvidia-smi', f'--id={uuid}',
                               '--query-gpu=utilization.gpu,clocks.sm,clocks.mem',
                               '--format=csv,noheader,nounits'], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return {'probe': f'unavailable ({e.__class__.__name__})'}
    others = []
    for line in apps:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 2 and parts[0] == uuid and parts[1] != str(os.getpid()):
            others.append(parts[1])
    return {'uuid': uuid, 'other_pids': len(others), 'util_sm_mem': util}


def provenance(dev, args) -> dict:
    try:
        git = subprocess.run(['git', 'describe', '--always', '--dirty'], capture_output=True,
                             text=True, cwd=REPO, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git = ''
    return {'device': repr(dev), 'driver': dev.driver_info, 'git': git,
            'env': {k: v for k, v in os.environ.items() if k.startswith('GS_VK_TUNED_')},
            'args': vars(args)}


# ---- problem setup and gate --------------------------------------------------

class Problem:
    """One sorted problem plus the host copies the gate needs."""

    def __init__(self, dev, ndim: int, order: int, n: int, n_channels: int, seed: int = 0,
                 spc: float | None = None):
        rng = np.random.default_rng(seed)
        self.ndim, self.n, self.order, self.n_channels = ndim, n, order, n_channels
        extent = self.extent = (EXTENT.get(ndim, 4) if spc is None
                                else max(2, round((n / spc) ** (1.0 / ndim))))
        self.spc = n / extent ** ndim
        kvs = [np.linspace(0, 1, extent + 1, dtype=np.float32) for _ in range(ndim)]
        axes = [gsvk.upload_axis(dev, kv) for kv in kvs]
        self.coefs = [rng.standard_normal((extent, order, order)).astype(np.float32)
                      for _ in range(ndim)]
        self.tpb = [gsvk.upload_basis(dev, c) for c in self.coefs]
        xw = rng.uniform(0, 1, (n, ndim)).astype(np.float32)
        xe = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(xw), xe)
        si = dev.zeros((n,), np.int32)
        bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
        gsvk.histogram(axes, xe, si, bo)
        self.x = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.permute(xe, self.x, si)
        self.p_host = rng.standard_normal((extent,) * ndim + (n_channels,)).astype(np.float32)
        self.d_host = rng.standard_normal((n, n_channels)).astype(np.float32)
        self.primal = dev.tensor(self.p_host)
        self.dual = dev.tensor(self.d_host)
        self.x_floor = dev.tensor(self.x.numpy()[:N_FLOOR])
        self.dual_floor = dev.zeros((N_FLOOR, n_channels))

    def call(self, adjoint: bool, floor: bool = False):
        x, dual = (self.x_floor, self.dual_floor) if floor else (self.x, self.dual)
        tpb, primal = self.tpb, self.primal
        if adjoint:
            return lambda: _identity.transpose(tpb, x, primal, dual)
        return lambda: _identity.forward(tpb, x, primal, dual)

    def gate(self, dev) -> tuple[float, float]:
        """(forward rel err on GATE_ROWS rows, adjoint dot-test rel err)."""
        tables = [np.arange(self.order, dtype=np.int32)[None]] * self.ndim
        x_host = self.x.numpy()
        y = dev.zeros(self.dual.shape)
        _identity.forward(self.tpb, self.x, self.primal, y)
        y = y.numpy()
        rows = np.random.default_rng(1).choice(self.n, min(GATE_ROWS, self.n), replace=False)
        want = ref.apply(self.coefs, [1] * self.ndim, tables, x_host[rows], self.p_host,
                         np.zeros((len(rows), self.n_channels), np.float32))
        fwd = float(np.abs(y[rows] - want).max() / max(np.abs(want).max(), 1e-30))
        g = dev.zeros(self.primal.shape)
        _identity.transpose(self.tpb, self.x, g, self.dual)
        g = g.numpy()
        terms = y.astype(np.float64) * self.d_host
        lhs = terms.sum()
        rhs = float(np.vdot(self.p_host.astype(np.float64), g.astype(np.float64)))
        adj = abs(lhs - rhs) / max(np.sqrt((terms ** 2).sum()), 1e-30)
        return fwd, adj


# ---- timing ------------------------------------------------------------------

def set_mode(dev, mode: str) -> None:
    dev.wait_idle()
    os.environ['GS_VK_TUNED_ASYNC'] = '1' if mode == 'async' else '0'
    knobs.async_dispatch.cache_clear()


def timed(dev, fn, args, warm_s: float) -> list[float]:
    """Per-repeat mean seconds per call; each repeat ends with a timeline drain."""
    end = time.perf_counter() + warm_s
    calls = 0
    while calls < PROG_RECORDINGS or time.perf_counter() < end:
        fn()
        calls += 1
    dev.wait_idle()
    out = []
    for _ in range(args.repeat):
        n = 0
        t0 = time.perf_counter()
        while n < args.iters or time.perf_counter() - t0 < args.window:
            fn()
            n += 1
        dev.wait_idle()
        out.append((time.perf_counter() - t0) / n)
    return out


def gpu_times(dev, fn, calls: int) -> list[float]:
    """GPU µs per call from the recording's timestamps."""
    k = kernel_for(dev)
    if not k.ts_supported:
        return []
    k.timestamps = True
    try:
        for _ in range(PROG_RECORDINGS):  # re-record every slot with timestamps
            fn()
        gsvk.wait_idle(dev)
        k.gpu_times.clear()
        for _ in range(calls):
            fn()
        gsvk.wait_idle(dev)  # reads timestamps still pending under async
        return [t[-1] / 1000.0 for t in k.gpu_times]
    finally:
        k.timestamps = False


def run_config(dev, prob: Problem, adjoint: bool, args, warm_s: float, gate) -> dict:
    fn = prob.call(adjoint)
    k = kernel_for(dev)
    t0 = time.perf_counter()
    fn()
    dev.wait_idle()
    first_ms = (time.perf_counter() - t0) * 1e3
    before = contention(dev)
    wall = timed(dev, fn, args, warm_s)
    variant = dict(prog_kernel_for(k).last_prep.variant)
    floor = timed(dev, prob.call(adjoint, floor=True), args, 0.1)
    gpu = gpu_times(dev, fn, args.ts_calls)
    row = {'ndim': prob.ndim, 'extent': prob.extent, 'samples_per_cell': prob.spc,
           'n_samples': prob.n,
           'channels': prob.n_channels, 'order': prob.order, 'adjoint': adjoint,
           'mode': args.current_mode, 'variant': variant, 'first_call_ms': first_ms,
           'wall_us': {k_: v * 1e6 for k_, v in stats(wall).items()},
           'floor_us': statistics.median(floor) * 1e6,
           'gpu_us': stats(gpu) if gpu else None,
           'gate': {'fwd_rel_err': gate[0], 'adj_dot_rel_err': gate[1]},
           'contention': {'before': before, 'after': contention(dev)},
           'wall_per_repeat_s': wall, 'gpu_samples_us': gpu}
    if gpu:
        row['overhead_us'] = row['wall_us']['med'] - row['gpu_us']['med']
        row['time_sliced'] = row['gpu_us']['p90'] / max(row['gpu_us']['min'], 1e-9) > PREEMPT_RATIO
    row['msamples_per_s'] = prob.n / (row['wall_us']['med'] * 1e-6) / 1e6
    return row


def fmt_row(r: dict) -> str:
    w, g = r['wall_us'], r['gpu_us']
    gpu = f'{g["min"]:9.1f} {g["med"]:9.1f} {g["p90"]:9.1f}' if g else f'{"n/a":>29}'
    over = f'{r["overhead_us"]:8.1f}' if g else f'{"n/a":>8}'
    others = r['contention']['after'].get('other_pids')
    flags = ''.join((' SLICED' if r.get('time_sliced') else '',
                     f' +{others}proc' if others else '',
                     ' GATE-FAIL' if (r['gate']['fwd_rel_err'] > 2e-4
                                      or r['gate']['adj_dot_rel_err'] > 1e-4) else ''))
    v = r['variant']
    return (f'  {r["ndim"]}D {"adj" if r["adjoint"] else "fwd"} {r["channels"]:3d}ch '
            f'{r["samples_per_cell"]:6.0f}spc '
            f'{w["min"]:9.1f} {w["med"]:9.1f} {w["p90"]:9.1f} | {gpu} | {over} | '
            f'{r["floor_us"]:7.1f} | {r["first_call_ms"]:7.1f} | {r["msamples_per_s"]:8.1f} | '
            f'tk={v.get("tile_k")} wg={v.get("wg_size")} mcc={v.get("max_cached_ch")} '
            f'ca={v.get("cluster_add")}{flags}')


HEADER = (f'  {"config":22s} {"µs min":>9} {"med":>9} {"p90":>9} | '
          f'{"µs  min":>9} {"med":>9} {"p90":>9} | {"over µs":>8} | {"floor":>7} | '
          f'{"1st ms":>7} | {"MS/s":>8} | variant')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--n-samples', type=int, default=1_000_000)
    ap.add_argument('--spc', type=float, nargs='+', default=[None],
                    help='average samples per cell (default: the EXTENT table)')
    ap.add_argument('--mode', nargs='+', choices=('sync', 'async'), default=['sync'])
    ap.add_argument('--warm', type=float, default=8.0,
                    help='pre-warm seconds before the first config (GPU clock ramp)')
    ap.add_argument('--config-warm', type=float, default=0.3,
                    help='warm-up seconds per config')
    ap.add_argument('--window', type=float, default=0.1, help='min seconds per repeat')
    ap.add_argument('--iters', type=int, default=20, help='min calls per repeat')
    ap.add_argument('--repeat', type=int, default=10)
    ap.add_argument('--ts-calls', type=int, default=100, help='calls in the GPU-time pass')
    ap.add_argument('--json', metavar='PATH', help='also write every row as JSON')
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    prov = provenance(dev, args)
    print(f'{dev}  driver={prov["driver"]}  git={prov["git"] or "-"}  '
          f'env={prov["env"] or "-"}')
    print(f'  n_samples={args.n_samples} order={args.order}  contention={contention(dev)}')
    rows = []
    warmed = False
    for mode in args.mode:
        set_mode(dev, mode)
        args.current_mode = mode
        print(f'\n[{mode}]' + (' wall = latency per call' if mode == 'sync'
                               else ' wall = throughput interval per call'))
        print(HEADER)
        for n_channels in args.channels:
            for ndim in args.ndim:
                for spc in args.spc:
                    prob = Problem(dev, ndim, args.order, args.n_samples, n_channels, spc=spc)
                    gate = prob.gate(dev)
                    for adjoint in (False, True):
                        warm_s = args.config_warm if warmed else max(args.warm, args.config_warm)
                        warmed = True
                        r = run_config(dev, prob, adjoint, args, warm_s, gate)
                        rows.append(r)
                        print(fmt_row(r), flush=True)
                    del prob
                    dev.wait_idle()
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({**prov, 'rows': rows}, f, indent=1, default=str)


if __name__ == '__main__':
    main()
