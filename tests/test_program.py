"""The program language (gsvk/_trace.py): exact folding, IEEE values, the
host semantics of gsvk.ops, what a trace refuses, the tapes' limits.
Programs run through gsvk.reference.gather, the float64 evaluator the
kernels match (tests/test_gather.py checks the GPU against it). Host only."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import ops
from gsvk import reference as ref
from gsvk._trace import Graph
from gsvk.errors import InvalidError

ONE = [gsvk.Basis1D(np.ones((1, 1, 1), np.float32))]          # host tpbs: one dim, order 1
TWO = [gsvk.Basis1D(2 * np.ones((1, 1, 1), np.float32))]


def host(fn, E, P, tpbs=1, k=()):
    """fn's outputs at samples whose E[0][0] are E (and E[1][0] = 2 E with
    two tpbs): an order-1 constant piece per tpb over one cell per sample."""
    n = len(E)
    g = gsvk.Gather(fn, components=1, k=k)
    x = gsvk.pack_encoded(np.arange(n, dtype=np.float64)[:, None])
    return ref.gather(g, [ONE, TWO][:tpbs], x, np.asarray(E, np.float64)[:, None],
                      ins=[np.asarray(P, np.float64)])[0]


class Values(unittest.TestCase):

    def test_exact_values(self):
        """Program values fold only identities that hold for every input: 0 * x
        and x - x are computed (NaN or inf in x gives NaN), +0 + x keeps
        IEEE's sign of zero, and the literals 0.0 and -0.0 stay apart. The
        traced program agrees with the same function on numpy values."""
        progs = [lambda E, p, k: [p[0] - p[0] + E[0][0], 0.0 * p[0] + E[0][0],
                                  p[0] * 0 + E[0][0]],
                 lambda E, p, k: [1.0 / (0 + p[0] * E[0][0]), 1.0 / (p[0] - 0.0),
                                  1.0 / (-0.0 - p[0])],
                 lambda E, p, k: [ops.atan2(p[0] * 0.0, -E[0][0]),
                                  ops.atan2(p[0] * -0.0, -E[0][0])]]
        E = np.ones(5)
        P = np.array([[np.nan], [np.inf], [-np.inf], [2.0], [-0.0]])
        for fn in progs:
            got = host(fn, E, P)
            with np.errstate(all='ignore'):
                want = np.stack([np.broadcast_to(r, (5,))
                                 for r in fn([[E]], [P[:, 0]], None)], 1)
            np.testing.assert_array_equal(got, want)
        g = Graph()
        self.assertNotEqual(g.lit(0.0), g.lit(-0.0))
        self.assertEqual(g.lit(np.nan), g.lit(np.nan))

    def test_folding(self):
        """E[0][0] * 0 is computed, not folded (NaN for an infinite E[0][0]),
        so E[0][0] stays in the jet; its derivative is exactly 0."""
        fn = lambda E, p, k: [E[0][0] * 0 + E[1][0] * 1 - p[0] + 0]
        g = gsvk.Gather(fn, components=1)
        self.assertEqual(g.jet, [(0, 0), (1, 0)])
        got = host(fn, [np.inf, 2.0], np.zeros((2, 1)), tpbs=2)
        np.testing.assert_array_equal(got[:, 0], [np.nan, 4.0])
        D = gsvk.Derivatives(fn)
        self.assertEqual(D.saved, [])

    def test_ops_on_host_values(self):
        """gsvk.ops on numbers and arrays: the shaders' semantics with numpy."""
        nan = np.nan
        np.testing.assert_array_equal(ops.min([1.0, nan, 2.0], [nan, 1.0, 3.0]), [nan, nan, 2.0])
        np.testing.assert_array_equal(ops.max([1.0, nan, 2.0], [nan, 1.0, 3.0]), [nan, nan, 3.0])
        np.testing.assert_array_equal(ops.sign([-2.0, 0.0, nan, 3.0]), [-1.0, 0.0, nan, 1.0])
        np.testing.assert_array_equal(ops.round([0.5, 1.5, 2.5, -0.5]), [0.0, 2.0, 2.0, -0.0])
        w = ops.wrap(np.linspace(-7, 7, 101), 2.0)
        self.assertTrue((np.abs(w) <= 1.0).all())
        self.assertEqual(ops.where(True, 1.0, 2.0), 1.0)
        np.testing.assert_array_equal(ops.where(np.array([True, False]), 1.0, 2.0), [1.0, 2.0])
        np.testing.assert_array_equal(ops.isnan([1.0, nan, np.inf, -np.inf]),
                                      [False, True, False, False])
        self.assertEqual(ops.where(ops.isnan(nan), 1.0, 2.0), 1.0)
        self.assertAlmostEqual(float(ops.log1p(1e-10)), 1e-10)
        self.assertAlmostEqual(float(ops.atan2(1.0, 0.0)), np.pi / 2)


class Refusals(unittest.TestCase):

    def test_errors(self):
        bad = {
            'branch': lambda E, p, k: [E[0][0] if E[0][0] else p[0]],
            'compare': lambda E, p, k: [E[0][0] < 1],
            'compare_branch': lambda E, p, k: [E[0][0] if E[0][0] < 1 else p[0]],
            'builtin_min': lambda E, p, k: [min(E[0][0], p[0])],
            'equality': lambda E, p, k: [ops.where(E[0][0] == p[0], 1.0, 0.0)],
            'where_of_value': lambda E, p, k: [ops.where(E[0][0], 1.0, 0.0)],
            'cond_and_value': lambda E, p, k: [ops.where((E[0][0] > 0) & p[0], 1.0, 0.0)],
            'round_digits': lambda E, p, k: [round(E[0][0], 2)],
            'divide_literal_zero': lambda E, p, k: [E[0][0] / 0],
            'math_exp': lambda E, p, k: [__import__('math').exp(E[0][0])],
            'component_index': lambda E, p, k: [E[0][1]],
            'component_missing': lambda E, p, k: [E[0]],
            'const_unknown': lambda E, p, k: [E[0][0] - k.b],
            'no_outputs': lambda E, p, k: [],
            'not_a_list': lambda E, p, k: E[0][0],
            'no_jet': lambda E, p, k: [p[0] + 1],
            'numpy': lambda E, p, k: [np.sin(E[0][0])],
        }
        for name, fn in bad.items():
            with self.subTest(name), self.assertRaises((InvalidError, TypeError)):
                gsvk.Gather(fn, components=1, k=('a',))

    def test_limits(self):
        def long(E, p, k):
            r = E[0][0]
            for _ in range(300):
                r = r * E[0][0] + p[0]
            return [r]
        with self.assertRaisesRegex(InvalidError, 'tape'):
            gsvk.Gather(long, components=1)

        def many_literals(E, p, k):
            return [sum((E[0][0] * (i + 0.5) for i in range(40)), 0.0)]
        with self.assertRaisesRegex(InvalidError, 'literals'):
            gsvk.Gather(many_literals, components=1)


if __name__ == '__main__':
    unittest.main()
