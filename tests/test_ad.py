"""gsvk's differentiation (gsvk/ad.py): vjp and jvp on traced values, and
Derivatives across passes, against central differences of the same graphs
evaluated in float64 (gsvk._trace.evaluate). Host only, no device."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import ops
from gsvk._trace import Graph, Sym, evaluate
from gsvk.errors import InvalidError
from gsvk._program import Scalars
from tests.cases import CASES, ns3, piecewise, transcendental

H = 1e-6


def leaves(g: Graph, name: str, n: int) -> list:
    return [Sym(g, g.node((name, i))) for i in range(n)]


def run(g: Graph, syms, values: dict, n: int):
    """Evaluate traced values; values maps a leaf node to its (n,) array.
    A leaf without a value fails the test (the placeholders included)."""
    def leaf(t):
        if t not in values:
            raise AssertionError(f'leaf {t} read')
        return values[t]
    return evaluate(g, [s._i if isinstance(s, Sym) else g.lit(float(s)) for s in syms], leaf, n)


def every_op(a, b, c):
    return [ops.exp(0.5 * a) * ops.sin(b) + ops.cos(c * 0.7) - a / (b * b + 1.5),
            ops.log(a * a + 0.5) + ops.sqrt(b * b + 1.0) - ops.tanh(c) + ops.rsqrt(c * c + 2.0),
            ops.atan2(a, b + 3.0) + ops.pow(b * b + 0.5, 0.7 + 0.1 * a) + ops.log1p(0.1 * c)
            + ops.expm1(0.2 * a) + (b * b + 1.0) ** 0.5 + 2.0 / (c * c + 1.0),
            ops.where((a > b) & (a < 2.0), a ** 3, ops.exp(a)) + ops.min(a, c) * ops.max(b, -0.2)
            + abs(a) * ops.sign(b - 3.0) + ops.wrap(a, 0.75 + c * c) + round(2 * b) * 0.5]


class SymLevel(unittest.TestCase):

    def fd_jacobian(self, g, outs, xs, X):
        n = X.shape[0]
        J = []
        for i in range(len(xs)):
            up = {g.nodes[x._i]: X[:, j] + (H if j == i else 0.0) for j, x in enumerate(xs)}
            dn = {g.nodes[x._i]: X[:, j] - (H if j == i else 0.0) for j, x in enumerate(xs)}
            J.append((np.stack(run(g, outs, up, n)) - np.stack(run(g, outs, dn, n))) / (2 * H))
        return np.stack(J, 2)                                  # (M, n, n_x)

    def test_vjp_and_jvp_every_op(self):
        g = Graph('program')
        xs = leaves(g, 'x', 3)
        out, pullback = gsvk.vjp(every_op, *xs)
        seeds = leaves(g, 'y', len(out))
        cot = pullback(*seeds)
        ts = leaves(g, 't', 3)
        out2, tan = gsvk.jvp(every_op, xs, ts)
        self.assertEqual([o._i for o in out], [o._i for o in out2])    # one graph, hash-consed
        rng = np.random.default_rng(1)
        n = 400
        X = rng.uniform(-1.5, 1.5, (n, 3))
        X = X[np.abs(X[:, 0] - X[:, 1]) > 1e-3]          # the where's kink
        X = X[np.abs(np.abs(2 * X[:, 1] - np.round(2 * X[:, 1])) - 0.5) > 1e-3]
        X = X[np.abs(X[:, 0] - X[:, 2]) > 1e-3]
        n = len(X)
        Y, T = rng.standard_normal((n, len(out))), rng.standard_normal((n, 3))
        J = self.fd_jacobian(g, out, xs, X)
        vals = {('x', i): X[:, i] for i in range(3)}
        vals.update({('y', m): Y[:, m] for m in range(len(out))})
        vals.update({('t', i): T[:, i] for i in range(3)})
        got = np.stack(run(g, list(cot), vals, n), 1)
        np.testing.assert_allclose(got, np.einsum('mni,nm->ni', J, Y), rtol=1e-6, atol=1e-6)
        got = np.stack(run(g, tan, vals, n), 0)
        np.testing.assert_allclose(got, np.einsum('mni,ni->mn', J, T), rtol=1e-6, atol=1e-6)

    def test_constants_and_single_output(self):
        """f's other operands are constants of the derivative; a single
        output gives a single value; an output that does not depend on a
        variable gives it a literal 0."""
        g = Graph('program')
        x, p = leaves(g, 'x', 1)[0], leaves(g, 'p', 1)[0]
        out, pb = gsvk.vjp(lambda x: p * x * x, x)
        self.assertIsInstance(out, Sym)
        (gx,) = pb(1.0)
        X, P = np.array([0.5, -2.0]), np.array([3.0, 0.25])
        np.testing.assert_allclose(run(g, [gx], {('x', 0): X, ('p', 0): P}, 2)[0], 2 * P * X)
        (z,) = gsvk.vjp(lambda x: p * 2.0, x)[1](1.0)
        self.assertEqual(g.litval(z._i), 0.0)
        _, t = gsvk.jvp(lambda x: [x * x, p], [x], [1.0])
        self.assertEqual(g.litval(t[1]._i), 0.0)

    def test_dropped_branch_is_guarded(self):
        """A branch where / min do not take leaves the derivative finite: x
        log x at x < 0, a product with an inf factor."""
        g = Graph('program')
        x, p, q = leaves(g, 'x', 1)[0], leaves(g, 'p', 1)[0], leaves(g, 'q', 1)[0]
        f = lambda x: [ops.where(x > 0.0, x * ops.log(x), 0.0), ops.min(1.0, -x * p),
                       ops.where(q > 0.0, x * p, x)]
        _, pb = gsvk.vjp(f, x)
        _, tan = gsvk.jvp(f, [x], [1.0])
        vals = {('x', 0): np.array([-1.0, 2.0, -3.0]), ('p', 0): np.array([np.inf, 1.0, np.inf]),
                ('q', 0): np.array([-1.0, 1.0, -1.0])}
        got = run(g, list(pb(1.0, 1.0, 1.0)) + tan, vals, 3)
        for a in got:
            self.assertTrue(np.isfinite(a).all(), a)

    def test_errors(self):
        g, g2 = Graph('program'), Graph('program')
        x, y = leaves(g, 'x', 1)[0], leaves(g2, 'x', 1)[0]
        with self.assertRaisesRegex(InvalidError, 'inside a program'):
            gsvk.vjp(lambda a: a, 1.0)
        with self.assertRaisesRegex(InvalidError, 'different traces'):
            gsvk.vjp(lambda a, b: a + b, x, y)
        with self.assertRaisesRegex(InvalidError, 'twice'):
            gsvk.vjp(lambda a, b: a * b, x, x)
        with self.assertRaisesRegex(InvalidError, 'seeds'):
            gsvk.vjp(lambda a: [a, a * a], x)[1](1.0)
        with self.assertRaisesRegex(InvalidError, 'tangents'):
            gsvk.jvp(lambda a: a, [x], [])
        with self.assertRaisesRegex(InvalidError, 'no values'):
            gsvk.vjp(lambda a: [], x)


class _Row:
    def __init__(self, g, name):
        self.g, self.name = g, name

    def __getitem__(self, c):
        return Sym(self.g, self.g.node((self.name, int(c))))


class AcrossPasses(unittest.TestCase):
    """Derivatives: what the derivatives read, and vjp / jvp / jacobian in
    another program's trace on those values alone."""

    PROGS = [
        ('ns3', ns3, ['nu']),
        ('transcendental', transcendental, ['a']),
        ('piecewise', piecewise, ['d']),
        ('2d_nonlinear', CASES['2d_nonlinear']['program'], ['a']),
        ('linear', lambda E, p, k: [E[0][0] - 2 * E[1][1] / 3 - p[0], k.w * E[1][0]], ['w']),
    ]

    def test_saved_is_the_minimal_state(self):
        """The entries the derivatives read: a product's other factor, a
        square's base; nothing for a linear program or term."""
        want = {
            'ns3': [(0, 0), (0, 1), (0, 2)] + [(j, f) for j in (1, 2, 3) for f in range(3)],
            '2d_nonlinear': [(0, 0), (1, 0), (1, 1)],
            'linear': [],
        }
        for name, fn, consts in self.PROGS:
            if name in want:
                with self.subTest(name):
                    D = gsvk.Derivatives(fn)
                    self.assertEqual(D.saved, want[name])
                    self.assertLessEqual(set(D.saved), set(D.jet))
        D = gsvk.Derivatives(self.PROGS[0][1])
        self.assertEqual((D.n_outputs, len(D.jet)), (4, 24))

    def test_vjp_jvp_jacobian(self):
        rng = np.random.default_rng(2)
        n = 300
        for name, fn, consts in self.PROGS:
            with self.subTest(name):
                D = gsvk.Derivatives(fn)
                J_n = len(D.jet)
                # The forward's own graph: the outputs from the whole jet.
                g0 = Graph('program')
                E0 = {e: Sym(g0, g0.node(('E',) + e)) for e in D.jet}

                class Ef:
                    def __getitem__(self, j):
                        return type('R', (), {'__getitem__': lambda _, c: E0[(j, c)]})()
                k0 = Scalars(g0, tuple(consts), 'program')
                out0 = fn(Ef(), _Row(g0, 'p'), k0)
                Ev = rng.uniform(-0.8, 0.8, (n, J_n))
                if name == 'piecewise':
                    Ev[:, D.jet.index((0, 0))] = rng.uniform(1.0, 2.0, n)   # away from the kinks
                P = rng.uniform(-0.5, 0.5, (n, 3))
                K = rng.uniform(0.5, 1.5, len(consts))
                base = {('p', c): P[:, c] for c in range(3)}
                base.update({('k', j): np.full(n, K[j]) for j in range(len(consts))})

                def outs(Evals):
                    v = {**base, **{('E',) + e: Evals[:, i] for i, e in enumerate(D.jet)}}
                    return np.stack(run(g0, out0, v, n), 1)              # (n, M)
                J = np.stack([(outs(Ev + H * np.eye(J_n)[i]) - outs(Ev - H * np.eye(J_n)[i]))
                              / (2 * H) for i in range(J_n)], 2)          # (n, M, J)
                # Another program: the saved entries' values and the inputs only.
                g = Graph('program')
                saved = leaves(g, 's', len(D.saved))
                k = Scalars(g, tuple(consts), 'program')
                p = _Row(g, 'p')
                seeds = leaves(g, 'y', D.n_outputs)
                G = D.vjp(saved, seeds, p, k=k)
                T = {e: Sym(g, g.node(('t',) + e)) for e in D.jet}

                class Et:
                    def __getitem__(self, j):
                        return type('R', (), {'__getitem__': lambda _, c: T[(j, c)]})()
                dy = D.jvp(saved, Et(), p, k=k)
                jac = D.jacobian(saved, p, k=k)
                Y, Tv = rng.standard_normal((n, D.n_outputs)), rng.standard_normal((n, J_n))
                vals = dict(base)
                vals.update({('s', i): Ev[:, D.jet.index(e)] for i, e in enumerate(D.saved)})
                vals.update({('y', m): Y[:, m] for m in range(D.n_outputs)})
                vals.update({('t',) + e: Tv[:, i] for i, e in enumerate(D.jet)})
                got = np.stack(run(g, [G[e] for e in D.jet], vals, n), 1)
                np.testing.assert_allclose(got, np.einsum('nmj,nm->nj', J, Y), rtol=1e-5,
                                           atol=1e-6)
                got = np.stack(run(g, dy, vals, n), 1)
                np.testing.assert_allclose(got, np.einsum('nmj,nj->nm', J, Tv), rtol=1e-5,
                                           atol=1e-6)
                dense = np.zeros_like(J)
                for m, row in enumerate(jac):
                    for e, v in row.items():
                        dense[:, m, D.jet.index(e)] = run(g, [v], vals, n)[0]
                np.testing.assert_allclose(dense, J, rtol=1e-5, atol=1e-6)

    def test_errors(self):
        D = gsvk.Derivatives(ns3)
        g = Graph('program')
        k = Scalars(g, ('nu',), 'program')
        s = leaves(g, 's', len(D.saved))
        with self.assertRaisesRegex(InvalidError, 'saved values for'):
            D.vjp(s[:-1], [1.0] * 4, _Row(g, 'p'), k=k)
        with self.assertRaisesRegex(InvalidError, 'inputs'):
            D.vjp(s, [1.0] * 4, k=k)
        with self.assertRaisesRegex(InvalidError, 'seeds'):
            D.vjp(s, [1.0], _Row(g, 'p'), k=k)
        with self.assertRaisesRegex(InvalidError, 'twice'):
            D.vjp([s[0]] * len(s), [1.0] * 4, _Row(g, 'p'), k=k)
        with self.assertRaisesRegex(InvalidError, 'program\'s k'):
            D.vjp(s, [1.0] * 4, _Row(g, 'p'), k=None)
        with self.assertRaisesRegex(InvalidError, 'positional'):
            gsvk.Derivatives(lambda E: [E[0][0]])
        with self.assertRaisesRegex(InvalidError, 'list of outputs'):
            gsvk.Derivatives(lambda E, k: E[0][0])


if __name__ == '__main__':
    unittest.main()
