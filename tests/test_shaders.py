"""Committed SPIR-V matches a fresh glslang build of the committed GLSL.

Skipped when glslangValidator is not found ($GLSLANG, PATH, or next to the
interpreter). glslang 16.5 reproduces the committed bytes exactly (15.1
differs in kernel_scan_add).
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from tests.common import REPO

_spec = importlib.util.spec_from_file_location('build_shaders',
                                               REPO / 'scripts' / 'build_shaders.py')
build_shaders = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_shaders)


class CommittedSpirv(unittest.TestCase):
    def test_spv_matches_glsl(self):
        try:
            exe = build_shaders.find_glslang()
        except SystemExit:
            self.skipTest('glslangValidator not found')
        with tempfile.TemporaryDirectory() as tmp:
            for src, out, defines in build_shaders.VARIANTS:
                with self.subTest(out):
                    spv = build_shaders.compile_variant(exe, src, out, defines, Path(tmp))
                    self.assertEqual(spv.read_bytes(),
                                     (build_shaders.SHADER_DIR / f'{out}.spv').read_bytes(),
                                     f'{out}.spv is stale: run scripts/build_shaders.py')


if __name__ == '__main__':
    unittest.main()
