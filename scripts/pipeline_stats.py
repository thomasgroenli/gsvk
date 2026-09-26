"""Compile-time pipeline statistics per apply variant, without dispatching.

Uses VK_KHR_pipeline_executable_properties to report what the driver's
compiler produced for each spec-constant tuple: on NVIDIA, Register Count,
Shared Memory Size (declared shared memory plus register spill) and Local
Memory Size. Nothing runs on the GPU, so it works on busy or shared GPUs
and turns a knob re-sweep into a deterministic spill check.

    python scripts/pipeline_stats.py --device 1                 # default variants, ndim 1-4
    python scripts/pipeline_stats.py --device 1 --channels 4 32 --wg 32 64 96 128
    python scripts/pipeline_stats.py --device 1 --spec 3,4,1,64,1,4,0,1,1
    python scripts/pipeline_stats.py --device 1 --spv variant.spv   # out-of-tree SPIR-V

Spec tuples follow gsvk._abi.APPLY_SPEC_FIELDS.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout

import gsvk  # noqa: E402
import volkano as vk  # noqa: E402

from gsvk import _abi, _pipeline  # noqa: E402
from gsvk import kernel as K  # noqa: E402
from gsvk import knobs  # noqa: E402

COLUMNS = ('Register Count', 'Shared Memory Size', 'Local Memory Size', 'Binary Size')


def default_spec(ndim: int, n_channels: int, adjoint: bool, wg: int | None,
                 degp1: int = 4) -> tuple:
    """The spec tuple Kernel.prepare would pick, for the shared identity tables,
    stride 1 and a shared polynomial degree (the bench's cubic bases: degp1 4)."""
    mcc, reg = knobs.channel_tier(n_channels, ndim)
    lo, hi = _abi.pack_degp1([degp1] * ndim)
    ca = 1 if adjoint and n_channels <= 256 else 0
    tk = knobs.tile_k_value(ndim)
    return (ndim, mcc, tk,
            wg or knobs.wg_size_value(ndim, adjoint, reg >= mcc), 1, reg, ca, 1, 1, lo,
            (1 << ndim) - 1, int(adjoint), 0,
            knobs.coalesce_dual(n_channels, ndim, adjoint, mcc, reg), 1, 1, hi,
            knobs.dim0_cache(ndim, 4, 1, tk, adjoint, mcc))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--wg', type=int, nargs='+', default=[None])
    ap.add_argument('--spec', action='append', default=[],
                    help='explicit comma-separated spec tuple (repeatable)')
    ap.add_argument('--spv', help='SPIR-V file to compile instead of the shipped apply shader')
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    fns = _pipeline.pipeline_stats_fns(dev)
    if fns is None:
        sys.exit(f'{dev.name}: VK_KHR_pipeline_executable_properties not available')
    k = K.kernel_for(dev)
    spv = Path(args.spv).read_bytes() if args.spv else None
    name = Path(args.spv).stem if args.spv else k.apply_spv_name
    slot = _pipeline.PipelineSlot(dev, name, _abi._APPLY_BINDINGS, k.push_descriptor is not None,
                          vk.VkPipelineCache(), fns, spv)
    if args.spec:
        specs = [(None, tuple(int(v) for v in s.split(','))) for s in args.spec]
    else:
        specs = [(f'{nd}D {"adj" if adj else "fwd"} {ch:3d}ch',
                  default_spec(nd, ch, adj, wg))
                 for ch, nd, adj, wg in itertools.product(args.channels, args.ndim,
                                                          (False, True), args.wg)]
    print(f'{dev}  driver={dev.driver_info}  shader={name}')
    print(f'  spec = ({", ".join(_abi.APPLY_SPEC_FIELDS)})')
    print(f'  {"config":14s} {"spec":>36s}  ' + '  '.join(f'{c:>18s}' for c in COLUMNS))
    try:
        for label, spec in specs:
            for st in slot.stats(spec):
                if any(c in st for c in COLUMNS):
                    cells = '  '.join(f'{st.get(c, "-")!s:>18s}' for c in COLUMNS)
                else:  # other vendors name their statistics differently
                    cells = str(st)
                print(f'  {label or "":14s} {str(spec):>36s}  {cells}')
    finally:
        slot.destroy()


if __name__ == '__main__':
    main()
