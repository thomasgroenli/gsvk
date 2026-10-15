"""Compile-time pipeline statistics of the identity programs' variants
(gsvk.interpolate and gsvk.spread: the gather and the scatter with one
tpb, K = 1), without dispatching.

Uses VK_KHR_pipeline_executable_properties to report what the driver's
compiler produced for the variant a call would take: on NVIDIA, Register
Count, Shared Memory Size (declared shared memory plus register spill) and
Local Memory Size. The variant comes from the call's own planning
(gsvk.gather._prepare) on a problem of the given shape; nothing runs on the
GPU (CLUSTER_ADD and the residency cap are fixed by knobs, which would
otherwise measure the samples' order), so it works on busy or shared GPUs
and turns a knob re-sweep into a deterministic spill check.

    python scripts/pipeline_stats.py --device 1                 # ndim 1-4, 4 channels
    python scripts/pipeline_stats.py --device 1 --channels 4 32 --spc 1 256
    python scripts/pipeline_stats.py --device 1 --env GS_VK_TUNED_WG_SIZE=128
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

COLUMNS = ('Register Count', 'Shared Memory Size', 'Local Memory Size', 'Binary Size')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--n-samples', type=int, default=1_000_000)
    ap.add_argument('--spc', type=float, nargs='+', default=[256.0],
                    help='samples per cell (sets the extent; TILE_K and RUNS read it)')
    ap.add_argument('--env', action='append', default=[], metavar='KEY=VALUE',
                    help='a GS_VK_TUNED_* knob for every variant (repeatable)')
    args = ap.parse_args()
    # Knobs are read once per process: set them before gsvk loads. The
    # scatter's CLUSTER_ADD and residency default to measuring the samples'
    # order, a dispatch: fix them here (CLUSTER_ADD on up to 256 channels,
    # the natural grid) unless given.
    os.environ['GS_VK_TUNED_DEBUG'] = '1'              # pipelines capture statistics
    os.environ.setdefault('GS_VK_TUNED_CA_MAX_NCH', '256')
    os.environ.setdefault('GS_VK_TUNED_RESIDENCY', '0')
    for kv in args.env:
        k, _, v = kv.partition('=')
        os.environ[k] = v

    import numpy as np
    import gsvk
    from gsvk import gather, identity
    from gsvk._abi import PROG_SPEC_FIELDS
    from gsvk._kernel import kernel_for
    from gsvk._progkernel import prog_kernel_for

    dev = gsvk.device(args.device)
    k = kernel_for(dev)
    pk = prog_kernel_for(k)
    if pk.stats is None:
        sys.exit(f'{dev.name}: VK_KHR_pipeline_executable_properties not available')
    rng = np.random.default_rng(0)
    print(f'{dev}  driver={dev.driver_info}  scatter build={pk.scatter_spv_name}  '
          f'env={ {e: os.environ[e] for e in os.environ if e.startswith("GS_VK_TUNED_")} }')
    print(f'  {"config":24s} {"variant":44s} ' + '  '.join(f'{c:>18s}' for c in COLUMNS))
    x = None
    for ch, nd, spc, adjoint in itertools.product(args.channels, args.ndim, args.spc,
                                                  (False, True)):
        extent = max(2, round((args.n_samples / spc) ** (1.0 / nd)))
        tpb = [gsvk.upload_basis(dev, rng.standard_normal((extent, args.order, args.order))
                                 .astype(np.float32)) for _ in range(nd)]
        if x is None or x.shape[1] != nd:
            x = dev.zeros((args.n_samples, nd), gsvk.ENCODED)   # shapes only: no data read
        field = dev.zeros((extent,) * nd + (ch,))
        if adjoint:
            prog, kind, widths, grouped = identity._T, 'scatter', [1], 1
        else:
            prog, kind, widths, grouped = identity._PUT, 'gather', [], 0
        p = gather._prepare(prog, kind, k, pk, [tpb], x, field, widths, grouped, (), 0, False)
        v = p.variant
        label = f'{nd}D {"adj" if adjoint else "fwd"} {ch:3d}ch {spc:g}spc'
        short = (f'tk={v["tile_k"]} wg={v["wg_size"]} mcc={v["max_cached_ch"]}/'
                 f'{v["max_register_ch"]} ca={v["cluster_add"]} co={v["coalesce_dual"]} '
                 f'cs={v["combo_split0"]}x{v["combo_split1"]} d0={v["dim0_cache"]}')
        for st in prog._slot(pk).stats(tuple(v[f] for f in PROG_SPEC_FIELDS)):
            if any(c in st for c in COLUMNS):
                cells = '  '.join(f'{st.get(c, "-")!s:>18s}' for c in COLUMNS)
            else:  # other vendors name their statistics differently
                cells = str(st)
            print(f'  {label:24s} {short:44s} {cells}', flush=True)
        del field, tpb


if __name__ == '__main__':
    main()
