"""Compile gsvk/shaders/*.comp.glsl to SPIR-V next to the sources.

The .spv outputs are committed and shipped as package data, so the
wheel needs no shader compiler. Re-run this after editing any GLSL:

    python scripts/build_shaders.py            # glslangValidator from $GLSLANG or PATH
    GLSLANG=/path/to/glslangValidator python scripts/build_shaders.py

Variants mirror the CMake `gs_add_shader_variant` calls in the original
C build: every shader once with no defines, plus the apply shader again
with -DUSE_ATOMIC_FLOAT as `kernel_apply_tuned_af.spv`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SHADER_DIR = Path(__file__).resolve().parent.parent / 'gsvk' / 'shaders'

# (glsl basename, spv basename, extra defines)
VARIANTS = [
    ('kernel_apply_tuned',       'kernel_apply_tuned',       []),
    ('kernel_apply_tuned',       'kernel_apply_tuned_af',    ['-DUSE_ATOMIC_FLOAT']),
    ('kernel_encode_tuned',      'kernel_encode_tuned',      []),
    ('kernel_count_tuned',       'kernel_count_tuned',       []),
    ('kernel_scan_tuned',        'kernel_scan_tuned',        []),
    ('kernel_scan_reduce_tuned', 'kernel_scan_reduce_tuned', []),
    ('kernel_scan_add_tuned',    'kernel_scan_add_tuned',    []),
    ('kernel_indices_tuned',     'kernel_indices_tuned',     []),
    ('kernel_permute_tuned',     'kernel_permute_tuned',     []),
    ('kernel_unpermute_tuned',   'kernel_unpermute_tuned',   []),
]


def find_glslang() -> str:
    exe = os.environ.get('GLSLANG') or shutil.which('glslangValidator')
    if not exe:
        sys.exit('glslangValidator not found: set $GLSLANG or put it on PATH')
    return exe


def main() -> int:
    exe = find_glslang()
    for src, out, defines in VARIANTS:
        glsl = SHADER_DIR / f'{src}.comp.glsl'
        spv = SHADER_DIR / f'{out}.spv'
        cmd = [exe, '-V', '--target-env', 'vulkan1.2', *defines, '-o', str(spv), str(glsl)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout + r.stderr)
            return r.returncode
        print(f'{spv.name:34s} {spv.stat().st_size:7d} bytes')
    return 0


if __name__ == '__main__':
    sys.exit(main())
