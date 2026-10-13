"""The two layers of gsvk (docs/CORE.md §2): the core (kernels and what they
need) never imports the spline layer, and the spline layer reads the core
through its public names only. Host-only: the modules' source, no device."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import gsvk

PKG = Path(gsvk.__file__).parent
#: The spline layer: knot vectors, spaces, builders, calculus, x @ A @ c and
#: the transfers between spaces, host-side on the core's public API.
SPLINE = {'knot_vector', 'space', 'builders', 'spline', 'transfers', '_reference_builders'}
#: Namespaces that gather both layers' public names (the package and the
#: oracles), on neither side of the line.
AGGREGATORS = {'__init__', 'reference'}


def modules() -> dict:
    return {p.stem: ast.parse(p.read_text(), str(p)) for p in sorted(PKG.glob('*.py'))}


def imports(tree):
    """(module, names) per relative import of a gsvk module, wherever it
    sits (a function-level import counts as much as a top-level one)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                yield node.module.split('.')[0], [a.name for a in node.names]
            elif node.level == 1:
                for a in node.names:
                    yield a.name, []
            elif node.module and node.module.split('.')[0] == 'gsvk':
                parts = node.module.split('.')
                yield (parts[1] if len(parts) > 1 else '__init__'), [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split('.')
                if parts[0] == 'gsvk' and len(parts) > 1:
                    yield parts[1], []


class Layers(unittest.TestCase):

    def test_the_modules_are_classified(self):
        mods = set(modules())
        self.assertLessEqual(SPLINE | AGGREGATORS, mods)

    def test_the_core_does_not_import_the_spline_layer(self):
        for name, tree in modules().items():
            if name in SPLINE or name in AGGREGATORS:
                continue
            for mod, _ in imports(tree):
                with self.subTest(module=name):
                    self.assertNotIn(mod, SPLINE, f'core module {name} imports {mod}')

    def test_the_spline_layer_reads_public_core_names(self):
        public = set(gsvk.__all__)
        for name, tree in modules().items():
            if name not in SPLINE:
                continue
            for mod, names in imports(tree):
                if mod in SPLINE:
                    continue
                with self.subTest(module=name, imports=mod):
                    self.assertTrue(names, f'{name} imports the core module {mod} whole')
                    private = [n for n in names if n not in public]
                    self.assertEqual(private, [], f'{name} imports {private} from {mod}, not '
                                     'public core names')

    def test_the_spline_layer_reads_no_private_core_attributes(self):
        """Attributes with a leading underscore read in the spline layer
        belong to its own objects: a name the core defines privately (a
        Tensor's or Device's) is not read there."""
        core_private = set()
        for name, tree in modules().items():
            if name in SPLINE or name in AGGREGATORS:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) \
                        and node.attr.startswith('_') and not node.attr.startswith('__'):
                    core_private.add(node.attr)
        spline_own = set()
        for name, tree in modules().items():
            if name not in SPLINE:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    spline_own.add(node.name)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                    spline_own.add(node.attr)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    spline_own.add(node.id)
        for name, tree in modules().items():
            if name not in SPLINE:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in core_private \
                        and node.attr not in spline_own:
                    with self.subTest(module=name, line=node.lineno):
                        self.fail(f'{name}:{node.lineno} reads the core\'s private .{node.attr}')


if __name__ == '__main__':
    unittest.main()
