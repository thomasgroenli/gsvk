"""Compile gsvk/shaders/*.comp.glsl to SPIR-V in gsvk/shaders/spirv/.

The .spv outputs are committed and shipped as package data, so the
wheel needs no shader compiler. Re-run this after editing any GLSL:

    python scripts/build_shaders.py            # glslangValidator from $GLSLANG, PATH,
                                               # or next to the running interpreter
    GLSLANG=/path/to/glslangValidator python scripts/build_shaders.py

glslang 16.5 (conda-forge) reproduces the committed bytes exactly; 15.1
builds scan_add differently and 14.0 most modules. tests/test_shaders.py
checks that the committed .spv match their GLSL.

Every shader builds once with no defines. Gather and Scatter
(gsvk/gather.py) are gather and scatter, sharing walk_common.glsl,
prog_common.glsl, walk_main.glsl (main), prog_samples.glsl and the combo
odometer (combo_open.glsl, combo_close.glsl) (#include, resolved next to
the including file); their program stubs are replaced at pipeline
creation (gsvk/_spirv.py).
The gather needs no subgroup or atomic capability, so it has one build.
The scatter (with scatter_head.glsl, scatter_ops.glsl and
scatter_classify.glsl) has two: _grp, the grouped scatter (subgroup
basic, vote, arithmetic, ballot and shuffle), and -DNO_SUBGROUP (_nosg: no
GroupNonUniform capability, per-lane atomics), each again with
-DUSE_ATOMIC_FLOAT (_af: float atomicAdd instead of a CAS loop). The host
loads _grp where the device supports its subgroup operations (GPUs; CPU
devices by GSVK_GROUP_REDUCE=1), else _nosg.

map (gsvk.Map) has one build; its program stub is replaced at
pipeline creation, as the gather's. The encode family shares
encode_common.glsl; permute's inverse is a spec constant (INVERSE).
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
    ('gather',            'gather',            []),
    ('scatter',           'scatter_grp',       []),
    ('scatter',           'scatter_af_grp',    ['-DUSE_ATOMIC_FLOAT']),
    ('scatter',           'scatter_nosg',      ['-DNO_SUBGROUP']),
    ('scatter',           'scatter_af_nosg',   ['-DUSE_ATOMIC_FLOAT', '-DNO_SUBGROUP']),
    ('map',               'map',               []),
    ('encode',      'encode',      []),
    ('count',       'count',       []),
    ('scan',        'scan',        []),
    ('scan_reduce', 'scan_reduce', []),
    ('scan_add',    'scan_add',    []),
    ('indices',     'indices',     []),
    ('permute',     'permute',     []),
    ('order_changes', 'order_changes', []),
    ('order_mark',  'order_mark',  []),
    ('order_dilate', 'order_dilate', []),
    ('order_hist',  'order_hist',  []),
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
