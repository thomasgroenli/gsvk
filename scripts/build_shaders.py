"""Compile gsvk/shaders/*.comp.glsl to SPIR-V in gsvk/shaders/spirv/.

The .spv outputs are committed and shipped as package data, so the
wheel needs no shader compiler. Re-run this after editing any GLSL:

    python scripts/build_shaders.py            # glslangValidator from $GLSLANG, PATH,
                                               # or next to the running interpreter
    GLSLANG=/path/to/glslangValidator python scripts/build_shaders.py

glslang 16.5 (conda-forge) reproduces the committed bytes exactly; 15.1
builds kernel_scan_add differently and 14.0 most modules. tests/test_shaders.py
checks that the committed .spv match their GLSL.

Every shader builds once with no defines. Apply is two modules, forward
and adjoint, sharing kernel_apply_common.glsl and kernel_apply_samples.glsl
(#include, resolved next to the including file). The forward needs no
subgroup or atomic capability, so it has one build. The adjoint builds
again with -DUSE_ATOMIC_FLOAT (_af: float atomicAdd instead of a CAS loop),
-DNO_SUBGROUP (_nosg: no GroupNonUniform capability, for devices without
the subgroup operations CLUSTER_ADD needs) and -DSG_GROUP (_grp: the
grouped scatter, which also needs subgroup shuffle and ballot). The host
loads the first of _grp, plain, _nosg whose declared subgroup operations
the device supports.

Fit (gsvk.fit) is three modules. The fit forward shares the apply includes
plus kernel_fit_common.glsl and has one build; its program stubs are
replaced at pipeline creation (gsvk/_spirv.py). The
fit adjoint also includes the apply adjoint's scatter
(kernel_apply_scatter_head.glsl, kernel_apply_scatter.glsl,
kernel_apply_classify.glsl) and builds in the same six variants, chosen the
same way. kernel_fit_update is the elementwise Jacobi step, kernel_fit_loss
the loss reduction (no subgroup or atomic capability, one build).

kernel_map (gsvk.Map) has one build; its program stub is replaced at
pipeline creation, as the fit's.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SHADER_DIR = Path(__file__).resolve().parent.parent / 'gsvk' / 'shaders'
SPIRV_DIR = SHADER_DIR / 'spirv'      # build output, committed

# (glsl basename, spv basename, extra defines)
VARIANTS = [
    ('kernel_apply_fwd_tuned',   'kernel_apply_fwd_tuned',   []),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned',   []),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned_af', ['-DUSE_ATOMIC_FLOAT']),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned_nosg', ['-DNO_SUBGROUP']),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned_af_nosg', ['-DUSE_ATOMIC_FLOAT',
                                                                   '-DNO_SUBGROUP']),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned_grp', ['-DSG_GROUP']),
    ('kernel_apply_adj_tuned',   'kernel_apply_adj_tuned_af_grp', ['-DUSE_ATOMIC_FLOAT',
                                                                  '-DSG_GROUP']),
    ('kernel_fit_fwd',           'kernel_fit_fwd',           []),
    ('kernel_fit_adj',           'kernel_fit_adj',           []),
    ('kernel_fit_adj',           'kernel_fit_adj_af',        ['-DUSE_ATOMIC_FLOAT']),
    ('kernel_fit_adj',           'kernel_fit_adj_nosg',      ['-DNO_SUBGROUP']),
    ('kernel_fit_adj',           'kernel_fit_adj_af_nosg',   ['-DUSE_ATOMIC_FLOAT', '-DNO_SUBGROUP']),
    ('kernel_fit_adj',           'kernel_fit_adj_grp',       ['-DSG_GROUP']),
    ('kernel_fit_adj',           'kernel_fit_adj_af_grp',    ['-DUSE_ATOMIC_FLOAT', '-DSG_GROUP']),
    ('kernel_fit_update',        'kernel_fit_update',        []),
    ('kernel_fit_loss',          'kernel_fit_loss',          []),
    ('kernel_map',               'kernel_map',               []),
    ('kernel_encode_tuned',      'kernel_encode_tuned',      []),
    ('kernel_count_tuned',       'kernel_count_tuned',       []),
    ('kernel_scan_tuned',        'kernel_scan_tuned',        []),
    ('kernel_scan_reduce_tuned', 'kernel_scan_reduce_tuned', []),
    ('kernel_scan_add_tuned',    'kernel_scan_add_tuned',    []),
    ('kernel_indices_tuned',     'kernel_indices_tuned',     []),
    ('kernel_permute_tuned',     'kernel_permute_tuned',     []),
    ('kernel_unpermute_tuned',   'kernel_unpermute_tuned',   []),
    ('kernel_order_changes_tuned', 'kernel_order_changes_tuned', []),
    ('kernel_order_mark_tuned',  'kernel_order_mark_tuned',  []),
    ('kernel_order_dilate_tuned', 'kernel_order_dilate_tuned', []),
    ('kernel_order_hist_tuned',  'kernel_order_hist_tuned',  []),
]


def find_glslang() -> str:
    """$GLSLANG, else PATH, else the interpreter's own bin dir (conda/micromamba envs)."""
    exe = (os.environ.get('GLSLANG') or shutil.which('glslangValidator')
           or shutil.which('glslangValidator', path=str(Path(sys.executable).parent)))
    if not exe:
        sys.exit('glslangValidator not found: set $GLSLANG or put it on PATH')
    return exe


def compile_variant(exe: str, src: str, out: str, defines, dest: Path = SPIRV_DIR) -> Path:
    """Compile one variant to ``dest/out.spv``; raises RuntimeError with glslang's output."""
    glsl = SHADER_DIR / f'{src}.comp.glsl'
    spv = dest / f'{out}.spv'
    cmd = [exe, '-V', '--target-env', 'vulkan1.2', *defines, '-o', str(spv), str(glsl)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return spv


def main() -> int:
    exe = find_glslang()
    for src, out, defines in VARIANTS:
        try:
            spv = compile_variant(exe, src, out, defines)
        except RuntimeError as e:
            sys.stderr.write(str(e))
            return 1
        print(f'{spv.name:34s} {spv.stat().st_size:7d} bytes')
    return 0


if __name__ == '__main__':
    sys.exit(main())
