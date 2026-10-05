"""Compile-time pipeline statistics per apply variant, without dispatching.

Uses VK_KHR_pipeline_executable_properties to report what the driver's
compiler produced for each spec-constant tuple: on NVIDIA, Register Count,
Shared Memory Size (declared shared memory plus register spill) and Local
Memory Size. Nothing runs on the GPU, so it works on busy or shared GPUs
and turns a knob re-sweep into a deterministic spill check.

    python scripts/pipeline_stats.py --device 1                 # default variants, ndim 1-4
    python scripts/pipeline_stats.py --device 1 --channels 4 32 --wg 32 64 96 128
    python scripts/pipeline_stats.py --device 1 --spec adj:3,4,1,64,1,4,1,1,1092,7,0,4,1
    python scripts/pipeline_stats.py --device 1 --spv-adj variant.spv   # out-of-tree SPIR-V

Spec tuples follow gsvk._abi.FWD_SPEC_FIELDS / ADJ_SPEC_FIELDS (one module
per direction); --spec takes a fwd: or adj: prefix.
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
                 degp1: int = 4, subgroup_size: int = 32, grouped: bool = True,
                 samples_per_cell: float = 256.0, queue: int = 0) -> tuple:
    """The spec tuple Kernel.prepare would pick, for the shared identity tables,
    stride 1 and a shared polynomial degree (the bench's cubic bases: degp1 4),
    with CLUSTER_ADD on in the adjoint, at the bench's density (256 samples
    per cell, which decides the grouped adjoint's TILE_K). ``queue``: the
    chunk queue (a grid short of the chunks)."""
    mcc, reg = knobs.channel_tier(n_channels, ndim)
    wg_size = wg or knobs.wg_size_value(ndim, adjoint, reg >= mcc)
    tk = knobs.tile_k_value(ndim, adjoint and n_channels <= 256 and grouped, n_channels,
                            samples_per_cell, 2 * subgroup_size)
    v = dict(ndim=ndim, max_cached_ch=mcc, tile_k=tk, wg_size=wg_size, smem_floats=1,
             max_register_ch=reg, table_period=1, stride=1,
             identity_mask=_abi.pack_identity_mask([True] * ndim),
             dim0_cache=knobs.dim0_cache(ndim, 4, 1, tk, adjoint, mcc),
             cluster_add=1 if adjoint and n_channels <= 256 else 0, overwrite=0,
             coalesce_dual=knobs.coalesce_dual(n_channels, ndim, adjoint, mcc, reg),
             combo_split0=1, combo_split1=1, nact=ndim, queue=queue,
             **_abi.pack_degp1([degp1] * ndim), **_abi.pack_x_col(range(ndim)))
    v['sg_full'] = knobs.full_subgroups(v['wg_size'], subgroup_size, v['cluster_add'], grouped)
    v['runs'] = knobs.runs_scatter(v['cluster_add'], grouped, tk, samples_per_cell, subgroup_size)
    return tuple(v[f] for f in (_abi.ADJ_SPEC_FIELDS if adjoint else _abi.FWD_SPEC_FIELDS))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--wg', type=int, nargs='+', default=[None])
    ap.add_argument('--spec', action='append', default=[],
                    help='explicit spec tuple, fwd:a,b,... or adj:a,b,... (repeatable)')
    ap.add_argument('--spv-fwd', help='SPIR-V to compile instead of the shipped forward module')
    ap.add_argument('--spv-adj', help='SPIR-V to compile instead of the shipped adjoint module')
    args = ap.parse_args()

    dev = gsvk.device(args.device)
    fns = _pipeline.pipeline_stats_fns(dev)
    if fns is None:
        sys.exit(f'{dev.name}: VK_KHR_pipeline_executable_properties not available')
    k = K.kernel_for(dev)
    push = k.push_descriptor is not None
    slots = {}
    for adjoint, path, shipped, ids in ((False, args.spv_fwd, k.fwd_slot.name, _abi.FWD_SPEC_IDS),
                                        (True, args.spv_adj, k.adj_slot.name, _abi.ADJ_SPEC_IDS)):
        spv = Path(path).read_bytes() if path else None
        name = Path(path).stem if path else shipped
        slots[adjoint] = _pipeline.PipelineSlot(dev, name, _abi._APPLY_BINDINGS, push,
                                                vk.VkPipelineCache(), fns, spv, spec_ids=ids)
    if args.spec:
        specs = []
        for s_ in args.spec:
            direction, _, values = s_.partition(':')
            if direction not in ('fwd', 'adj'):
                sys.exit(f'--spec {s_!r}: start with fwd: or adj:')
            specs.append((None, direction == 'adj', tuple(int(v) for v in values.split(','))))
    else:
        specs = [(f'{nd}D {"adj" if adj else "fwd"} {ch:3d}ch', adj,
                  default_spec(nd, ch, adj, wg, subgroup_size=k.subgroup_size,
                               grouped=k.group_reduce))
                 for ch, nd, adj, wg in itertools.product(args.channels, args.ndim,
                                                          (False, True), args.wg)]
    print(f'{dev}  driver={dev.driver_info}  shaders={slots[False].name}, {slots[True].name}')
    print(f'  fwd spec = ({", ".join(_abi.FWD_SPEC_FIELDS)})')
    print(f'  adj spec = ({", ".join(_abi.ADJ_SPEC_FIELDS)})')
    print(f'  {"config":14s} {"spec":>36s}  ' + '  '.join(f'{c:>18s}' for c in COLUMNS))
    try:
        for label, adjoint, spec in specs:
            for st in slots[adjoint].stats(spec):
                if any(c in st for c in COLUMNS):
                    cells = '  '.join(f'{st.get(c, "-")!s:>18s}' for c in COLUMNS)
                else:  # other vendors name their statistics differently
                    cells = str(st)
                print(f'  {label or "":14s} {str(spec):>36s}  {cells}')
    finally:
        for slot in slots.values():
            slot.destroy()


if __name__ == '__main__':
    main()
