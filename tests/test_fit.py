"""gsvk.fit: the tracer, the fit kernels against the float64 oracle
(gsvk.reference.fit_term), the Jacobi step, validation and the forced-knob
builds. Device under test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import gc
import unittest
import zlib

import numpy as np

import gsvk
from gsvk import ops
from gsvk import reference as ref
from gsvk._trace import Trace
from gsvk.errors import InvalidError, NdimError, ShapeError
from tests.common import device_under_test, rel_err, run_isolated, transfer_lock_order

TOL = 5e-6


def ns3(E, p, k):
    """Steady incompressible Navier-Stokes shape: tpbs 0 value, 1-3 first and
    4-6 second variants per dim; channels u v w p."""
    R = [E[1][0] + E[2][1] + E[3][2]]
    for f in range(3):
        adv = E[0][0] * E[1][f] + E[0][1] * E[2][f] + E[0][2] * E[3][f]
        R.append(adv + E[1 + f][3] - k.nu * (E[4][f] + E[5][f] + E[6][f]) - p[f])
    return R


NS_VARIANTS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2]]


def transcendental(E, p, k):
    """Every smooth function of gsvk.ops, on arguments inside their domains."""
    return [ops.exp(0.5 * E[0][0]) * ops.sin(E[1][1]) + ops.cos(E[2][0] * k.a) - p[0],
            ops.log(E[0][1] * E[0][1] + 0.5) + ops.sqrt(E[1][0] ** 2 + 1.0)
            - ops.tanh(E[2][1]) - p[1],
            ops.atan2(E[0][0], E[0][1] + 3.0) + ops.pow(E[1][1] ** 2 + 0.5, 0.7 + 0.1 * E[0][0])
            + ops.rsqrt(E[2][0] ** 2 + 2.0) + E[0][0] / (E[1][0] ** 2 + 1.5)
            + ops.log1p(0.1 * E[2][1]) + ops.expm1(0.2 * E[0][1]) + 2.0 / (E[2][0] ** 2 + 1.0)
            + (E[1][1] ** 2 + 1.0) ** 0.5 - p[2]]


def piecewise(E, p, k):
    """Selects and kinks. The Huber residual's other branch is a square root
    of a negative wherever |r| < d / 2: NaN there, and dropped."""
    r = E[0][0] - p[0]
    a = abs(r)
    return [ops.where(a <= k.d, r, ops.sign(r) * ops.sqrt(2 * k.d * a - k.d ** 2)),
            ops.min(E[0][1], E[1][0]) * ops.max(E[1][1], -0.2) + ops.wrap(E[0][0] - p[1], 1.5)
            + ops.where((E[0][1] > 0.1) | ~(E[1][0] >= 0.0), E[1][1] ** 2, -E[0][0]),
            round(2 * E[0][0]) * 0.5 + 0.1 * E[1][0]]


def make_term(dev, rng, extents, orders, C, n, variants, program, P=0, consts=None,
              strides=None, tables=None, nan=0.0, x_lo=0.0, sort=True, degp1=None):
    """Random pieces per (dim, variant) (variant v has degp1 max(1, 4 - v) unless
    degp1 is given), shared addressing, random sorted positions. Returns the
    Term, the primal array and the oracle's arguments."""
    ndim = len(extents)
    strides = strides or [1] * ndim
    tabs = tables or [np.arange(o, dtype=np.int32)[None] for o in orders]
    ttab = [gsvk.identity_table(dev, orders[d]) if tables is None else dev.tensor(tabs[d])
            for d in range(ndim)]
    pieces, bases = {}, {}
    for row in variants:
        for d, v in enumerate(row):
            if (d, v) not in pieces:
                g = degp1 if degp1 is not None else max(1, 4 - v)
                pieces[(d, v)] = rng.standard_normal(
                    (extents[d] if d % 2 == 0 else 1, orders[d], g)).astype(np.float32)
                bases[(d, v)] = gsvk.Basis1D(dev.tensor(pieces[(d, v)]), strides[d], ttab[d])
    coefs = [[pieces[(d, v)] for d, v in enumerate(row)] for row in variants]
    tpbs = [[bases[(d, v)] for d, v in enumerate(row)] for row in variants]
    xw = np.stack([rng.uniform(x_lo * e, e, n) for e in extents], 1)
    if nan:
        xw[rng.random(n) < nan, 0] = np.nan
    if sort and n:
        xw = xw[np.lexsort([np.floor(np.nan_to_num(xw[:, d])) for d in reversed(range(ndim))])]
    x = gsvk.pack_encoded(xw)
    pay = rng.standard_normal((n, P)).astype(np.float32) if P else None
    primal = (0.5 * rng.standard_normal((*extents, C))).astype(np.float32)
    term = gsvk.Term(tpbs, program, dev.tensor(x), None if pay is None else dev.tensor(pay),
                     consts)
    oracle = (coefs, strides, tabs, x, program, pay, consts)
    return term, primal, oracle


def oracle(o, primal, v=None, diagonal=False):
    coefs, strides, tabs, x, program, pay, consts = o
    return ref.fit_term(coefs, strides, tabs, x, primal, program, pay, consts, v=v,
                        diagonal=diagonal)


CASES = {
    '1d_data': dict(extents=(12,), orders=(4,), C=2, n=800, variants=[[0]],
                    program=lambda E, p, k: [E[0][c] - p[c] for c in range(2)], P=2),
    '2d_nonlinear': dict(extents=(9, 7), orders=(4, 3), C=2, n=900,
                         variants=[[0, 0], [1, 0], [0, 1]], P=2, consts={'a': 0.7},
                         program=lambda E, p, k: [E[0][0] * E[1][1] + k.a * E[2][0] - p[0],
                                                  E[1][0] ** 2 - p[1]]),
    '3d_ns': dict(extents=(6, 5, 4), orders=(4, 4, 4), C=4, n=3000, variants=NS_VARIANTS,
                  program=ns3, P=3, consts={'nu': 0.3}),
    '3d_order1': dict(extents=(6, 5, 3), orders=(2, 4, 1), C=1, n=1500,
                      variants=[[0, 0, 0], [0, 1, 0]],
                      program=lambda E, p, k: [E[0][0] - 2 * E[1][0] / 3 - p[0]], P=1),
    '2d_tables_nan': dict(extents=(10, 8), orders=(3, 3), C=3, n=1200, variants=[[0, 0], [1, 1]],
                          program=lambda E, p, k: [E[0][c] * E[1][(c + 1) % 3] - p[c]
                                                   for c in range(3)], P=3, strides=[2, -1],
                          tables=[np.array([[0, 1, 2], [1, 2, 0]], np.int32),
                                  np.array([[2, 1, 0]], np.int32)], nan=0.05, x_lo=-0.5),
    '2d_16ch_jet64': dict(extents=(7, 6), orders=(3, 3), C=16, n=700,
                          variants=[[0, 0], [1, 0], [0, 1], [1, 1]], P=16,
                          program=lambda E, p, k: [E[0][c] + E[1][c] * E[2][c] - E[3][c] - p[c]
                                                   for c in range(16)]),
    '2d_unsorted': dict(extents=(11, 9), orders=(4, 4), C=4, n=2000, variants=[[0, 0], [1, 0]],
                        program=lambda E, p, k: [E[0][c] - E[1][(c + 1) % 4] ** 2 - p[c]
                                                 for c in range(4)], P=4, sort=False),
    # Two taps of a sample on one coefficient: an extent below the order, and
    # a table row with entries equal mod the extent (0 and 3, extent 3).
    '1d_wrap': dict(extents=(3,), orders=(4,), C=2, n=200, variants=[[0]],
                    program=lambda E, p, k: [E[0][c] - p[c] for c in range(2)], P=2),
    # sin, cos and log are the GPU's: absolute error ~4e-7 on [-pi, pi] and
    # ~2e-6 for log near 1 (TUNING §9.6), so 6e-6 here where exact
    # arithmetic stays under 1e-6.
    '2d_transcendental': dict(extents=(9, 8), orders=(4, 4), C=2, n=1200,
                              variants=[[0, 0], [1, 0], [0, 1]], P=3, consts={'a': 0.8},
                              program=transcendental, tol=2e-5),
    '2d_piecewise': dict(extents=(10, 7), orders=(3, 4), C=2, n=1500, variants=[[0, 0], [1, 0]],
                         P=2, consts={'d': 0.3}, program=piecewise),
    '2d_dup_table': dict(extents=(3, 7), orders=(3, 3), C=1, n=500, variants=[[0, 0], [1, 0]],
                         program=lambda E, p, k: [E[0][0] * E[1][0] - p[0]], P=1,
                         tables=[np.array([[0, 1, 3], [2, 2, 1]], np.int32),
                                 np.array([[0, 1, 2]], np.int32)]),
}


class Tracer(unittest.TestCase):
    """The traced programs' tapes, on the host (no GPU)."""

    def check_derivatives(self, fn, n_ops, C, P, consts=()):
        tr = Trace(fn, n_ops, C, P, consts)
        rng = np.random.default_rng(3)
        n = 6
        E = rng.standard_normal((n, tr.J))
        Pm = rng.standard_normal((n, max(P, 1)))
        K = list(rng.uniform(0.5, 1.5, len(tr.const_names)))
        S = tr.host_saved(E, Pm, K)
        G = tr.host_backward(S, Pm, K)
        h = 1e-6
        Jfd = np.stack([(tr.host_saved(E + h * np.eye(tr.J)[e], Pm, K)[:, :tr.M]
                         - tr.host_saved(E - h * np.eye(tr.J)[e], Pm, K)[:, :tr.M]) / (2 * h)
                        for e in range(tr.J)], 2)
        R = S[:, :tr.M]
        np.testing.assert_allclose(G, np.einsum('nm,nme->ne', R, Jfd), rtol=1e-6, atol=1e-7)
        X = rng.uniform(0.5, 2, (n, tr.J))
        absJ = np.abs(Jfd)
        Gh = tr.host_scaling(S, Pm, K, X)
        want = np.einsum('nme,nm->ne', absJ, np.einsum('nme,ne->nm', absJ, X))
        np.testing.assert_allclose(Gh, want, rtol=1e-6, atol=1e-7)
        Ev = rng.standard_normal((n, tr.J))
        Y = tr.host_tangent(S, Ev, Pm, K)
        np.testing.assert_allclose(Y, np.einsum('nme,ne->nm', Jfd, Ev), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(tr.host_hvp(S, Y, Pm, K), np.einsum('nme,nm->ne', Jfd, Y),
                                   rtol=1e-6, atol=1e-7)
        JN = tr.host_jacobian(S, Pm, K)
        dense = np.zeros_like(Jfd)
        for nz, (m, e) in enumerate(tr.jac_entries):
            dense[:, m, e] = JN[:, nz]
        np.testing.assert_allclose(dense, Jfd, rtol=1e-6, atol=1e-7)
        groups = [(m, tr.jet[e][1]) for m, e in tr.jac_entries]     # contiguous groups
        self.assertEqual(groups, sorted(groups))
        return tr

    def test_derivatives(self):
        self.check_derivatives(ns3, 7, 4, 3, ['nu'])
        self.check_derivatives(lambda E, p, k: [E[0][0] ** 3 - 2 * E[1][0] * E[0][0] / 4 + k.a,
                                                (E[0][0] - E[1][0]) ** 2 * p[0], -E[1][0] ** 0],
                               2, 1, 1, ['a'])
        self.check_derivatives(lambda E, p, k: [sum((p[j] * E[j][c] for j in range(4)), 0.0)
                                                - p[4 + c] for c in range(3)], 4, 3, 7)

    def test_derivatives_instruction_set(self):
        self.check_derivatives(transcendental, 3, 2, 3, ['a'])
        self.check_derivatives(lambda E, p, k: [ops.where((E[0][0] > p[0]) & (E[0][0] < 2.0),
                                                          E[0][0] ** 3, ops.exp(E[0][0])),
                                                ops.min(E[0][0], p[0]) * ops.max(p[0], E[0][0]),
                                                abs(E[0][0]) * ops.sign(E[0][0] - 3.0)
                                                + ops.wrap(E[0][0], 0.75 + p[0] ** 2),
                                                ops.where(ops.isnan(p[0]) | (E[0][0] > 0.5),
                                                          E[0][0] ** 2, -E[0][0])],
                               1, 1, 1)

    def test_where_drops_the_other_branch(self):
        """The Huber residual at |r| < d / 2, where its other branch is
        sqrt(negative): the residual is r and every derivative is finite."""
        tr = Trace(piecewise, 2, 2, 2, ['d'])
        E = np.zeros((3, tr.J))
        E[:, tr.jet.index((0, 0))] = [0.05, 0.1, 2.0]
        P = np.zeros((3, 2))
        S = tr.host_saved(E, P, [0.3])
        np.testing.assert_allclose(S[:2, 0], [0.05, 0.1])
        self.assertTrue(np.isfinite(S).all())
        for G in (tr.host_backward(S, P, [0.3]), tr.host_jacobian(S, P, [0.3]),
                  tr.host_tangent(S, np.ones((3, tr.J)), P, [0.3])):
            self.assertTrue(np.isfinite(G).all())

    def test_where_drops_a_product(self):
        """A product in the dropped branch of a where or min with a NaN or
        inf factor (x log x at x < 0, x p at p = inf): every derivative is
        finite, as for the non-polynomial rules."""
        tr = Trace(lambda E, p, k: [ops.where(E[0][0] > 0.0, E[0][0] * ops.log(E[0][0]), 0.0),
                                    ops.min(1.0, -E[0][0] * p[0]),
                                    ops.where(p[1] > 0.0, E[0][0] * p[0], E[0][0])], 1, 1, 2)
        E = np.array([[-1.0], [2.0]])
        P = np.array([[np.inf, -1.0], [1.0, 1.0]])
        S = tr.host_saved(E, P, [])
        self.assertTrue(np.isfinite(S).all())
        for G in (tr.host_backward(S, P, []), tr.host_jacobian(S, P, []),
                  tr.host_tangent(S, np.ones((2, tr.J)), P, []),
                  tr.host_hvp(S, np.ones((2, tr.M)), P, []),
                  tr.host_scaling(S, P, [], np.ones((2, tr.J)))):
            self.assertTrue(np.isfinite(G).all())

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
        E = np.ones((5, 1))
        P = np.array([[np.nan], [np.inf], [-np.inf], [2.0], [-0.0]])
        for fn in progs:
            tr = Trace(fn, 1, 1, 1)
            got = tr.host_saved(E, P, [])[:, :tr.M]
            with np.errstate(all='ignore'):
                want = np.stack([np.broadcast_to(r, (5,))
                                 for r in fn([[E[:, 0]]], [P[:, 0]], None)], 1)
            np.testing.assert_array_equal(got, want)
        g = Trace(lambda E, p, k: [E[0][0]], 1, 1, 0).g
        self.assertNotEqual(g.lit(0.0), g.lit(-0.0))
        self.assertEqual(g.lit(np.nan), g.lit(np.nan))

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

    def test_minimal_saved_state(self):
        lin = Trace(lambda E, p, k: [p[0] * E[0][0] + 2 * E[1][1] - p[1]], 2, 2, 2)
        self.assertEqual((lin.J, lin.n_saved), (2, 1))          # residual only
        quad = Trace(lambda E, p, k: [E[0][0] * E[1][0] - p[0]], 2, 1, 1)
        self.assertEqual(quad.n_saved, 3)                       # residual + both factors
        self.assertEqual(Trace(ns3, 7, 4, 3, ['nu']).n_saved, 16)

    def test_folding(self):
        """E[0][0] * 0 is computed, not folded (NaN for an infinite E[0][0]),
        so E[0][0] stays in the jet; its derivative is exactly 0."""
        tr = Trace(lambda E, p, k: [E[0][0] * 0 + E[1][0] * 1 - p[0] + 0], 2, 1, 1)
        self.assertEqual(tr.jet, [(0, 0), (1, 0)])
        self.assertEqual(tr.ops_used, [0, 1])
        P = np.zeros((2, 1))
        S = tr.host_saved(np.array([[np.inf, 1.0], [2.0, 1.0]]), P, [])
        np.testing.assert_array_equal(S[:, 0], [np.nan, 1.0])
        np.testing.assert_array_equal(tr.host_backward(S, P, [])[1], [0.0, 1.0])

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
            'tpb_index': lambda E, p, k: [E[1][0]],
            'channel_index': lambda E, p, k: [E[0][1]],
            'channel_missing': lambda E, p, k: [E[0]],
            'payload_index': lambda E, p, k: [E[0][0] - p[1]],
            'const_unknown': lambda E, p, k: [E[0][0] - k.b],
            'no_residuals': lambda E, p, k: [],
            'not_a_list': lambda E, p, k: E[0][0],
            'no_jet': lambda E, p, k: [p[0] + 1],
            'numpy': lambda E, p, k: [np.sin(E[0][0])],
        }
        for name, fn in bad.items():
            with self.subTest(name), self.assertRaises((InvalidError, TypeError)):
                tr = Trace(fn, 1, 1, 1, ['a'])
                tr.tape('forward')

    def test_limits(self):
        def long(E, p, k):
            r = E[0][0]
            for i in range(300):
                r = r * E[0][0] + p[0]
            return [r]
        with self.assertRaisesRegex(InvalidError, 'tape'):
            Trace(long, 1, 1, 1).tape('backward')

        def many_literals(E, p, k):
            return [sum((E[0][0] * (i + 0.5) for i in range(40)), 0.0)]
        with self.assertRaisesRegex(InvalidError, 'literals'):
            Trace(many_literals, 1, 1, 0).tape('forward')


class FitOracle(unittest.TestCase):
    """Residuals, gradient and scaling against the float64 oracle."""

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def run_case(self, name, **kw):
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        cfg = {**CASES[name], **kw}
        tol = cfg.pop('tol', TOL)
        loss_tol = 1e-6 if tol == TOL else tol           # exact arithmetic: double-float sum
        term, primal, o = make_term(self.dev, rng, **cfg)
        v = rng.standard_normal(primal.shape).astype(np.float32)
        want = oracle(o, primal, v, diagonal=True)
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        r = fit.residuals()[0]
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        D = fit.scaling().numpy()
        h = fit.hvp(self.dev.tensor(v), self.dev.zeros(primal.shape), accumulate=False).numpy()
        dg = fit.diagonal(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(r, want['residuals']), tol)
        self.assertLess(rel_err(g, want['gradient']), tol)
        self.assertLess(rel_err(D, want['scaling']), tol)
        self.assertLess(rel_err(h, want['hvp']), tol)
        self.assertLess(rel_err(dg, want['diagonal']), tol)
        self.assertTrue((dg >= 0).all())
        self.assertTrue((D >= 0).all())
        self.assertLess(abs(fit.loss() / (0.5 * np.nansum(np.square(want['residuals']))) - 1),
                        loss_tol)
        return fit, want

    def test_cases(self):
        for name in CASES:
            with self.subTest(name):
                self.run_case(name)

    def test_nan_semantics(self):
        """min / max / sign / where with a NaN operand give the oracle's
        result on the GPU: NaN propagates through min, max and sign, and a
        comparison with NaN is false. The fit modules run IEEE-exact
        (SignedZeroInfNanPreserve); without it NVIDIA folds the comparisons
        into its min instruction, which drops the NaN."""
        def prog(E, p, k):
            x = E[0][0]
            return [ops.min(x, p[0]), ops.min(p[0], x), ops.max(x, p[0]), ops.max(p[0], x),
                    ops.sign(p[0]) + x, ops.where(p[0] > x, 1.0, 2.0) + x,
                    ops.where(p[0] <= x, 1.0, 2.0) + x]
        rng = np.random.default_rng(5)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=1)
        pay = o[5].copy()
        pay[::5, 0] = np.nan
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)['residuals']
        got = gsvk.Fit(self.dev.tensor(primal), [term]).residuals()[0]
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        ok = ~np.isnan(want)
        np.testing.assert_allclose(got[ok], want[ok], rtol=1e-5, atol=1e-6)

    def test_where_drops_a_product_gpu(self):
        """On the GPU: a product in the dropped branch of a where or min with
        an inf factor leaves the gradient, scaling, hvp and diagonal finite
        and equal to the oracle's."""
        prog = lambda E, p, k: [ops.where(p[1] > 0.0, E[0][0] * p[0], E[0][0]) - 0.5,
                                ops.min(1.0, abs(E[0][0]) * p[0])]
        rng = np.random.default_rng(8)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=2)
        pay = o[5].copy()
        pay[pay[:, 1] <= 0, 0] = np.inf
        term.payload.write(pay)
        v = rng.standard_normal(primal.shape).astype(np.float32)
        want = oracle(o[:5] + (pay,) + o[6:], primal, v, diagonal=True)
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        z = lambda: self.dev.zeros(primal.shape)
        got = {'gradient': fit.gradient(z(), accumulate=False).numpy(),
               'scaling': fit.scaling().numpy(),
               'hvp': fit.hvp(self.dev.tensor(v), z(), accumulate=False).numpy(),
               'diagonal': fit.diagonal(z(), accumulate=False).numpy()}
        for name, g in got.items():
            self.assertTrue(np.isfinite(want[name]).all(), name)
            self.assertLess(rel_err(g, want[name]), TOL, name)

    def test_isnan(self):
        """ops.isnan on the GPU is true for NaN only, not for ±inf; where()
        on it keeps a missing observation out of the residual, its
        derivatives and the loss."""
        def prog(E, p, k):
            x = E[0][0]
            return [ops.where(ops.isnan(p[0]), 1.0, 2.0) + x,
                    ops.where(~ops.isnan(p[0]), x - p[0], 0.0),
                    ops.where(ops.isnan(p[0]) | (x > 0.0), x, -x) * x]
        rng = np.random.default_rng(6)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=1)
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        pay = o[5].copy()
        pay[::5, 0] = np.nan
        for inf in (False, True):
            if inf:
                pay[1::7, 0], pay[2::7, 0] = np.inf, -np.inf
            term.payload.write(pay)
            want = oracle(o[:5] + (pay,) + o[6:], primal)
            got = fit.residuals()[0]
            np.testing.assert_array_equal(np.isinf(got), np.isinf(want['residuals']))
            self.assertFalse(np.isnan(got).any())
            fin = np.isfinite(want['residuals'])
            np.testing.assert_allclose(got[fin], want['residuals'][fin], rtol=1e-5, atol=1e-6)
        pay[np.isinf(pay)] = 0.0
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(g, want['gradient']), TOL)
        self.assertLess(abs(fit.loss() / (0.5 * np.square(want['residuals']).sum()) - 1), 1e-6)

    def test_accumulate_and_consts(self):
        rng = np.random.default_rng(7)
        term, primal, o = make_term(self.dev, rng, **CASES['2d_nonlinear'])
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        out = self.dev.tensor(np.ones(primal.shape, np.float32))
        fit.gradient(out)                                   # accumulates onto the ones
        want = oracle(o, primal)['gradient']
        self.assertLess(rel_err(out.numpy() - 1, want), TOL)
        fit.set_consts(0, a=-2.5)
        o2 = o[:6] + ({'a': -2.5},)
        fit.gradient(out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o2, primal)['gradient']), TOL)

    def test_several_terms(self):
        rng = np.random.default_rng(11)
        t1, primal, o1 = make_term(self.dev, rng, **CASES['2d_nonlinear'])
        spec = dict(CASES['2d_unsorted'], extents=(9, 7), orders=(4, 3), C=2,
                    program=lambda E, p, k: [E[0][c] - E[1][c] - p[c] for c in range(2)], P=2)
        t2, _, o2 = make_term(self.dev, rng, **spec)
        empty, _, _ = make_term(self.dev, rng, **dict(spec, n=0))
        fit = gsvk.Fit(self.dev.tensor(primal), [t1, empty, t2])
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        D = fit.scaling().numpy()
        v = rng.standard_normal(primal.shape).astype(np.float32)
        h = fit.hvp(self.dev.tensor(v), self.dev.zeros(primal.shape), accumulate=False).numpy()
        w1, w2 = oracle(o1, primal, v), oracle(o2, primal, v)
        self.assertLess(rel_err(g, w1['gradient'] + w2['gradient']), TOL)
        self.assertLess(rel_err(D, w1['scaling'] + w2['scaling']), TOL)
        self.assertLess(rel_err(h, w1['hvp'] + w2['hvp']), TOL)
        r = fit.residuals()
        self.assertEqual([a.shape for a in r], [(900, 2), (0, 2), (2000, 2)])
        exact = 0.5 * sum(np.square(a.astype(np.float64)).sum() for a in r)
        self.assertLess(abs(fit.loss() / exact - 1), 1e-7)       # one rounding per square

    def test_masked_and_nan_residuals(self):
        """A masked sample (a NaN fraction) reads NaN in residuals() and adds
        nothing to the loss or the gradient. A NaN residual at an unmasked
        sample (here a NaN payload) is not a mask: the loss is NaN, and so is
        the gradient at the coefficients that sample addresses, only there."""
        dev, rng = self.dev, np.random.default_rng(41)
        term, primal, o = make_term(dev, rng, **CASES['2d_tables_nan'])
        masked = np.isnan(o[3]['frac']).any(axis=1)
        self.assertTrue(masked.any())
        fit = gsvk.Fit(dev.tensor(primal), [term])
        r = fit.residuals()[0]
        np.testing.assert_array_equal(np.isnan(r), np.repeat(masked[:, None], 3, 1))
        exact = 0.5 * np.nansum(np.square(r.astype(np.float64)))
        self.assertLess(abs(fit.loss() / exact - 1), 1e-7)

        i = int(np.flatnonzero(~masked)[0])
        pay = o[5].copy()
        pay[i, 0] = np.nan                                  # only residual 0 reads p[0]
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)
        r = fit.residuals()[0]
        self.assertTrue(np.isnan(r[i, 0]) and not np.isnan(r[i, 1:]).any())
        self.assertLess(rel_err(r, want['residuals']), TOL)
        self.assertTrue(np.isnan(fit.loss()))
        g = fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertTrue(0 < np.isnan(g).sum() < g.size)
        self.assertLess(rel_err(g, want['gradient']), TOL)

    def test_sort_plan_term(self):
        """docs/FIT.md's recipe: a term on plan.x_sorted with its payload
        permuted gives the unsorted term's gradient."""
        dev, rng = self.dev, np.random.default_rng(13)
        spec = CASES['2d_unsorted']
        term, primal, _ = make_term(dev, rng, **spec)
        extents, n = spec['extents'], spec['n']
        axes = [gsvk.upload_axis(dev, np.arange(e + 1, dtype=np.float32)) for e in extents]
        xw = np.stack([rng.uniform(0, e, n) for e in extents], 1).astype(np.float32)
        plan = gsvk.sort_plan(axes, dev.tensor(xw))
        pay = term.payload
        pay_sorted = dev.zeros(pay.shape)
        gsvk.permute(pay, pay_sorted, plan.sample_indices)
        grads = []
        for x, pl in ((plan.x_encoded, pay), (plan.x_sorted, pay_sorted)):
            t = gsvk.Term(term.tpbs, term.program, x, pl, term.consts)
            fit = gsvk.Fit(dev.tensor(primal), [t])
            grads.append(fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy())
        self.assertLess(rel_err(grads[1], grads[0]), TOL)

    def test_loss_reduction(self):
        """The GPU loss is the float64 sum of the float32 residuals' squares
        where a float32 reduction is not (one r^2 of 2^30 among 300k ones),
        and gives the same bits twice."""
        dev, rng = self.dev, np.random.default_rng(31)
        n = 300_000
        term, primal, _ = make_term(dev, rng, **dict(CASES['1d_data'], n=n))
        pay = np.ones((n, 2), np.float32)
        pay[n // 3, 1] = 2.0 ** 15
        term.payload.write(pay)
        fit = gsvk.Fit(dev.zeros(primal.shape), [term])       # r = -p
        self.assertGreater(sum(fit._loss_groups), 100)
        exact = 0.5 * (2.0 ** 30 + 2 * n - 1)
        self.assertEqual(fit.loss(), exact)
        out = fit.loss(dev.zeros((2,)))
        hi, lo = out.numpy()
        self.assertEqual(float(hi) + float(lo), exact)
        self.assertNotEqual(float(lo), 0.0)                   # exact only through lo
        term, primal, _ = make_term(dev, rng, **CASES['3d_ns'])
        fit = gsvk.Fit(dev.tensor(primal), [term])
        self.assertEqual(fit.loss(), fit.loss())

    def test_loss_follows_inputs(self):
        """loss() reuses the last forward's residuals only while the primal,
        positions, bases, payload and constants are unchanged."""
        dev, rng = self.dev, np.random.default_rng(37)
        term, primal, o = make_term(dev, rng, **CASES['2d_nonlinear'])
        p = dev.tensor(primal)
        fit = gsvk.Fit(p, [term])

        def check(prim, oo):
            want = 0.5 * np.square(oracle(oo, prim)['residuals']).sum()
            self.assertLess(abs(fit.loss() / want - 1), 1e-6)
        fit.gradient(dev.zeros(primal.shape))
        check(primal, o)
        self.assertNotIn('loss+forward', fit._recs)            # the gradient's residuals
        fit.step(0.1)
        check(p.numpy(), o)
        pay2 = rng.standard_normal(term.payload.shape).astype(np.float32)
        term.payload.write(pay2)
        o = o[:5] + (pay2,) + o[6:]
        check(p.numpy(), o)
        fit.set_consts(0, a=-1.5)
        check(p.numpy(), o[:6] + ({'a': -1.5},))

    def test_hvp_linearisation(self):
        """hvp's J is the last forward's; a changed primal or x linearises again."""
        dev, rng = self.dev, np.random.default_rng(17)
        term, primal, o = make_term(dev, rng, **CASES['3d_ns'])
        p = dev.tensor(primal)
        fit = gsvk.Fit(p, [term])
        v = rng.standard_normal(primal.shape).astype(np.float32)
        vt, out = dev.tensor(v), dev.zeros(primal.shape)
        fit.gradient(dev.zeros(primal.shape))
        fit.hvp(vt, out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, primal, v)['hvp']), TOL)
        fit.hvp(vt, out)                                    # accumulates
        self.assertLess(rel_err(out.numpy(), 2 * oracle(o, primal, v)['hvp']), TOL)
        fit.step(0.1)                                       # the primal moved
        moved = p.numpy()
        fit.diagonal(out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, moved, diagonal=True)['diagonal']), TOL)
        fit.step(0.1)
        moved = p.numpy()
        fit.hvp(vt, out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, moved, v)['hvp']), TOL)
        xw = gsvk.unpack_encoded(o[3])                      # positions rewritten
        x2 = gsvk.pack_encoded(np.clip(xw * 0.9 + 0.2, 0, None))
        term.x.write(x2)
        fit.hvp(vt, out, accumulate=False)
        o2 = o[:3] + (x2,) + o[4:]
        self.assertLess(rel_err(out.numpy(), oracle(o2, moved, v)['hvp']), TOL)

    def test_hvp_identities(self):
        """Against the gradient path and finite differences, not the tapes:
        for a linear program J^T J v = grad(v) - grad(0); in general v^T H v
        = |J v|^2 with J v from central differences of the residuals, and
        u^T H v = v^T H u."""
        dev, rng = self.dev, np.random.default_rng(19)
        term, primal, o = make_term(dev, rng, **CASES['3d_order1'])
        v = rng.standard_normal(primal.shape).astype(np.float32)
        gs = []
        for c in (v, np.zeros_like(v)):
            f = gsvk.Fit(dev.tensor(c), [term])
            gs.append(f.gradient(dev.zeros(primal.shape), accumulate=False).numpy())
        h = f.hvp(dev.tensor(v), dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(h, gs[0] - gs[1]), TOL)
        f = gsvk.Fit(dev.tensor(v), [term])                 # v may be the primal itself
        h = f.hvp(f.primal, dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(h, gs[0] - gs[1]), TOL)

        term, primal, o = make_term(dev, rng, **CASES['2d_nonlinear'])
        fit = gsvk.Fit(dev.tensor(primal), [term])
        u, v = (rng.standard_normal(primal.shape).astype(np.float32) for _ in range(2))
        hu, hv = (fit.hvp(dev.tensor(a), dev.zeros(primal.shape), accumulate=False).numpy()
                  .astype(np.float64) for a in (u, v))
        eps, c = 1e-4, primal.astype(np.float64)
        jv = (oracle(o, c + eps * v)['residuals'] - oracle(o, c - eps * v)['residuals']) / (2 * eps)
        vhv = float((v * hv).sum())
        self.assertLess(abs(vhv / np.square(jv).sum() - 1), 1e-5)
        self.assertLess(abs(float((u * hv).sum()) - float((v * hu).sum())), 1e-5 * vhv)

    def test_diagonal_is_hvp_of_units(self):
        """diag(J^T J)_i = (J^T J e_i)_i for every coefficient, through hvp
        (no jacobian tape), with and without taps sharing a coefficient."""
        dev = self.dev
        for name in ('2d_nonlinear', '1d_wrap', '2d_dup_table'):
            with self.subTest(name):
                term, primal, _ = make_term(dev, np.random.default_rng(23), **CASES[name])
                fit = gsvk.Fit(dev.tensor(primal), [term])
                dg = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy().reshape(-1)
                e, out = np.zeros(primal.size, np.float32), dev.zeros(primal.shape)
                et = dev.zeros(primal.shape)
                want = np.empty(primal.size)
                for i in range(primal.size):
                    e[:] = 0
                    e[i] = 1
                    et.write(e.reshape(primal.shape))
                    want[i] = fit.hvp(et, out, accumulate=False).numpy().reshape(-1)[i]
                self.assertLess(rel_err(dg, want), TOL)

    def test_diagonal_follows_tables(self):
        """A table rewritten to put two taps on one coefficient switches the
        diagonal to merging them (and back)."""
        dev, rng = self.dev, np.random.default_rng(29)
        spec = dict(CASES['2d_dup_table'], tables=[np.array([[0, 1, 2], [2, 0, 1]], np.int32),
                                                   np.array([[0, 1, 2]], np.int32)])
        term, primal, o = make_term(dev, rng, **spec)
        fit = gsvk.Fit(dev.tensor(primal), [term])
        out = dev.zeros(primal.shape)
        tabs = o[2]
        for row in ([[0, 1, 2], [2, 0, 1]], [[0, 1, 3], [2, 2, 1]], [[0, 1, 2], [2, 0, 1]]):
            tab0 = np.array(row, np.int32)
            term.tpbs[0][0].table.write(tab0)
            o2 = o[:2] + ([tab0, tabs[1]],) + o[3:]
            fit.diagonal(out, accumulate=False)
            self.assertLess(rel_err(out.numpy(), oracle(o2, primal, diagonal=True)['diagonal']), TOL)
            self.assertEqual(fit.plans[0]._merge[1], int(len(set(np.mod(row[0], 3))) < 3
                                                          or len(set(np.mod(row[1], 3))) < 3))

    def test_step_reaches_least_squares(self):
        """A linear data fit: Jacobi steps with omega < 2 converge to the
        least-squares coefficients."""
        dev, rng = self.dev, np.random.default_rng(5)
        extents, n = (10, 8), 4000
        cubic = np.array([[[1, -3, 3, -1], [4, 0, -6, 3], [1, 3, 3, -3], [0, 0, 0, 1]]],
                         np.float32) / 6
        term, primal, o = make_term(dev, rng, extents=extents, orders=(4, 4), C=1, n=n,
                                    variants=[[0, 0]], P=1,
                                    program=lambda E, p, k: [E[0][0] - p[0]])
        term.tpbs = [[gsvk.Basis1D(dev.tensor(cubic), 1, gsvk.identity_table(dev, 4))] * 2]
        coefs, strides, tabs, x, *_ = o
        coefs = [[cubic, cubic]]
        # the design matrix column by column, through the oracle's gradient
        N = int(np.prod(extents))
        A = np.stack([ref.fit_term(coefs, strides, tabs, x, np.eye(N)[i].reshape(*extents, 1),
                                   lambda E, p, k: [E[0][0]], None)['residuals'][:, 0]
                      for i in range(N)], 1)
        # a smooth periodic target (noise would sit in the slowest, checkerboard
        # modes of the B-spline Gram matrix)
        xs = gsvk.unpack_encoded(x) / np.array(extents)
        y = np.sin(2 * np.pi * xs[:, 0]) * np.cos(2 * np.pi * xs[:, 1]) + 0.3 * np.sin(
            4 * np.pi * (xs[:, 0] + xs[:, 1]))
        term.payload.write(y[:, None].astype(np.float32))
        c_ls = np.linalg.lstsq(A, y, rcond=None)[0]
        fit = gsvk.Fit(dev.zeros((*extents, 1)), [term])
        losses = []
        for i in range(300):
            fit.step(1.5)
            if i % 50 == 49:
                losses.append(fit.loss())
        c = fit.primal.numpy().reshape(-1).astype(np.float64)
        self.assertTrue(all(b <= a * (1 + 1e-6) for a, b in zip(losses, losses[1:])))
        best = 0.5 * np.square(A @ c_ls - y).sum()
        self.assertLess(losses[-1] / best - 1, 1e-3)
        self.assertLess(np.abs(A @ (c - c_ls)).max() / np.abs(y).max(), 1e-3)

    def test_step_nonlinear_decreases(self):
        dev, rng = self.dev, np.random.default_rng(9)
        term, primal, _ = make_term(dev, rng, **CASES['2d_unsorted'])
        fit = gsvk.Fit(dev.tensor(primal * 0.2), [term])
        prev = fit.loss()
        for _ in range(5):
            fit.scaling()
            for _ in range(10):
                fit.step(0.5)
            cur = fit.loss()
            self.assertLess(cur, prev)
            prev = cur


class FitLockOrder(unittest.TestCase):
    def test_no_transfer_under_device_lock(self):
        """Every Fit call, from construction on: no Device transfer starts under
        the device lock (tests/common.py transfer_lock_order). The term has
        constants, a nonlinear program (hvp's y buffer) and tables that are
        not the identity (the diagonal reads them back)."""
        dev = device_under_test()
        spec = dict(CASES['2d_nonlinear'], tables=[np.array([[0, 1, 2, 3]], np.int32),
                                                   np.array([[0, 1, 2]], np.int32)])
        term, primal, _ = make_term(dev, np.random.default_rng(3), **spec)
        p, v, out = dev.tensor(primal), dev.tensor(primal), dev.zeros(primal.shape)
        bad = []
        with transfer_lock_order(dev, bad):
            fit = gsvk.Fit(p, [term])
            fit.set_consts(0, a=0.5)
            fit.residuals()
            fit.loss()
            fit.scaling()
            fit.step(0.5)
            fit.gradient(out)
            fit.hvp(v, out)
            fit.diagonal(out)
            term.tpbs[0][0].table.write(np.array([[1, 2, 3, 0]], np.int32))
            fit.diagonal(out)                        # the tables are read back again
            fit.loss()
        self.assertEqual(bad, [], '\n'.join(bad))


class FitValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def base(self, **kw):
        rng = np.random.default_rng(1)
        return make_term(self.dev, rng, **{**CASES['2d_nonlinear'], **kw})

    def test_addressing_must_match(self):
        term, primal, _ = self.base()
        b = term.tpbs[1][0]
        term.tpbs[1][0] = gsvk.Basis1D(b.coefficients, 2, b.table)
        with self.assertRaisesRegex(InvalidError, 'addressing'):
            gsvk.Fit(self.dev.tensor(primal), [term])
        term, primal, _ = self.base()
        other = gsvk.upload_basis(self.dev, np.ones((3, 4, 4), np.float32))
        term.tpbs[1][0] = other
        with self.assertRaisesRegex(ShapeError, 'addressing'):
            gsvk.Fit(self.dev.tensor(primal), [term])

    def test_shapes_and_limits(self):
        term, primal, _ = self.base()
        with self.assertRaises(NdimError):
            gsvk.Fit(self.dev.zeros((9, 7, 2, 2)), [term])
        with self.assertRaises(ShapeError):
            gsvk.Fit(self.dev.zeros((9, 7, 17)), [term])
        term.payload = self.dev.zeros((5, 2))
        with self.assertRaises(ShapeError):
            gsvk.Fit(self.dev.tensor(primal), [term])
        term, primal, _ = self.base()
        term.x = self.dev.zeros(term.x.shape)                  # float32, not ENCODED
        with self.assertRaisesRegex(InvalidError, 'ENCODED'):
            gsvk.Fit(self.dev.tensor(primal), [term])
        term, primal, _ = self.base(degp1=16, variants=[[0, 0]])
        with self.assertRaisesRegex(InvalidError, 'degp1'):
            gsvk.Fit(self.dev.tensor(primal), [term])
        term, primal, _ = self.base(variants=[[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]],
                                    program=lambda E, p, k: [sum((E[j][0] for j in range(5)), 0.0)
                                                             - p[0]])
        with self.assertRaisesRegex(InvalidError, 'distinct pieces'):
            gsvk.Fit(self.dev.tensor(primal), [term])

    def test_diagonal_limit(self):
        """A Jacobian over the diagonal's 128 nonzeros fails diagonal() only."""
        term, primal, _ = self.base(extents=(9,), orders=(4,), C=16, n=300,
                                    variants=[[0], [1], [2], [3]], P=1,
                                    program=lambda E, p, k: [
                                        sum((E[j][c] for j in range(4) for c in range(16)), 0.0)
                                        * (m + 1) - p[0] for m in range(3)])
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        fit.gradient(self.dev.zeros(primal.shape))
        with self.assertRaisesRegex(InvalidError, 'nonzero'):
            fit.diagonal(self.dev.zeros(primal.shape))

    def test_unused_tpbs_do_not_count(self):
        """Only the tpbs the program reads are evaluated (5 variants, 2 read)."""
        term, primal, o = self.base(variants=[[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]],
                                    program=lambda E, p, k: [E[4][0] + E[0][1] - p[0]])
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(g, oracle(o, primal)['gradient']), TOL)

    def test_outputs(self):
        term, primal, _ = self.base()
        p = self.dev.tensor(primal)
        fit = gsvk.Fit(p, [term])
        with self.assertRaises(ShapeError):
            fit.gradient(self.dev.zeros((9, 7, 1)))
        with self.assertRaises(InvalidError):
            fit.gradient(p)
        v = self.dev.zeros(primal.shape)
        with self.assertRaisesRegex(InvalidError, 'must not be v'):
            fit.hvp(v, v)
        with self.assertRaises(ShapeError):
            fit.hvp(self.dev.zeros((9, 7, 1)), v)
        with self.assertRaisesRegex(InvalidError, 'no constants'):
            fit.set_consts(0, b=1.0)

    def test_freed_tensor(self):
        term, primal, _ = self.base()
        fit = gsvk.Fit(self.dev.tensor(primal), [term])
        fit.gradient(self.dev.zeros(primal.shape))
        term.payload.free()
        with self.assertRaisesRegex(InvalidError, 'freed'):
            fit.gradient(self.dev.zeros(primal.shape))

    def test_drop_and_rebuild(self):
        """Dropped fits return their slots; new fits reuse them."""
        term, primal, o = self.base()
        want = oracle(o, primal)['gradient']
        for _ in range(6):
            fit = gsvk.Fit(self.dev.tensor(primal), [term])
            g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False)
            self.assertLess(rel_err(g.numpy(), want), TOL)
            del fit
            gc.collect()


class FitKnobs(unittest.TestCase):
    """Every build and path under forced knobs, in fresh processes."""

    CODE = '''
        import numpy as np, gsvk, sys
        sys.path.insert(0, {repo!r})
        from tests.test_fit import CASES, make_term, oracle
        from tests.common import device_under_test, rel_err
        dev = device_under_test()
        worst = 0.0
        for name in ('2d_nonlinear', '3d_ns', '2d_tables_nan', '2d_16ch_jet64', '2d_dup_table'):
            rng = np.random.default_rng(len(name))
            term, primal, o = make_term(dev, rng, **CASES[name])
            v = rng.standard_normal(primal.shape).astype(np.float32)
            want = oracle(o, primal, v)
            fit = gsvk.Fit(dev.tensor(primal), [term])
            g = fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy()
            D = fit.scaling().numpy()
            h = fit.hvp(dev.tensor(v), dev.zeros(primal.shape), accumulate=False).numpy()
            dg = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy()
            dw = oracle(o, primal, diagonal=True)['diagonal']
            worst = max(worst, rel_err(g, want['gradient']), rel_err(D, want['scaling']),
                        rel_err(h, want['hvp']), rel_err(dg, dw),
                        rel_err(fit.residuals()[0], want['residuals']))
        print('WORST', worst, fit.fk.adj_spv_name)
    '''

    def test_knob_grid(self):
        from tests.common import REPO
        grid = [
            {'GS_VK_TUNED_TILE_K': '1'},
            {'GS_VK_TUNED_TILE_K': '2'},
            {'GS_VK_TUNED_TILE_K': '2', 'GS_VK_TUNED_CA_MAX_NCH': '256'},
            {'GS_VK_TUNED_TILE_K': '1', 'GS_VK_TUNED_CA_MAX_NCH': '0'},
            {'GS_VK_TUNED_WG_SIZE': '64'},
            {'GS_VK_TUNED_WG_SIZE': '128', 'GS_VK_TUNED_TILE_K': '2'},
            {'GS_VK_TUNED_FORCE_CAS': '1'},
            {'GS_VK_TUNED_FORCE_NO_SUBGROUP': '1'},
            {'GS_VK_TUNED_GROUP_REDUCE': '0'},
            {'GS_VK_TUNED_SMEM_CAP': '0'},
        ]
        for env in grid:
            with self.subTest(**env):
                r = run_isolated(self.CODE.format(repo=str(REPO)), env)
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                line = [ln for ln in r.stdout.splitlines() if ln.startswith('WORST')][-1]
                self.assertLess(float(line.split()[1]), TOL, line)


if __name__ == '__main__':
    unittest.main()


class FitAbi(unittest.TestCase):
    """Host constants vs the committed fit SPIR-V (no GPU)."""

    FWD = ('kernel_fit_fwd',)
    ADJ = ('kernel_fit_adj', 'kernel_fit_adj_af', 'kernel_fit_adj_nosg', 'kernel_fit_adj_af_nosg',
           'kernel_fit_adj_grp', 'kernel_fit_adj_af_grp')

    @staticmethod
    def glsl_name(field: str) -> str:
        from tests.test_abi import SPEC_GLSL
        return SPEC_GLSL.get(field) or field.upper()

    def test_bindings(self):
        from gsvk import _abi as A
        from tests.test_abi import _kinds, reflect
        for spv in self.FWD + self.ADJ:
            with self.subTest(spv):
                self.assertEqual(reflect(spv)['bindings'], _kinds(A._FIT_BINDINGS))
        self.assertEqual(reflect('kernel_fit_update')['bindings'], _kinds(A._FIT_UPDATE_BINDINGS))
        self.assertEqual(reflect('kernel_fit_update')['local_size'], A.FIT_UPDATE_LOCAL_SIZE)

    def test_spec_ids(self):
        """Every spec id a fit module declares is the host's field at that id;
        the adjoint declares all of them, the forward all but the scatter's."""
        from gsvk import _abi as A
        from tests.test_abi import reflect
        want = {i: self.glsl_name(f) for f, i in A.FIT_SPEC}
        want[3] = '?'                       # WG_SIZE: the WorkgroupSize builtin, unnamed
        for spv in self.FWD + self.ADJ:
            with self.subTest(spv):
                r = reflect(spv)
                self.assertEqual(r['local_size'], ('spec', 3))
                spec = r['spec']
                self.assertEqual({i: n for i, n in spec.items()}, {i: want[i] for i in spec})
                missing = set(want) - set(spec)
                self.assertEqual(missing, set() if spv in self.ADJ else {6, 21, 28})

    def test_loss_module(self):
        """kernel_fit_loss: bindings 1, 2, 9 of the fit layout, its own spec ids."""
        from gsvk import _abi as A
        from tests.test_abi import _kinds, reflect
        r = reflect('kernel_fit_loss')
        fit_kinds = _kinds(A._FIT_BINDINGS)
        self.assertEqual(r['bindings'], {i: fit_kinds[i] for i in (1, 2, 9)})
        self.assertEqual(r['spec'], {i: f.upper() for f, i in A.FIT_LOSS_SPEC})
        self.assertEqual(r['local_size'], A.FIT_LOSS_WG)

    def test_nan_preserve_strip(self):
        """The fit modules declare the IEEE-exact mode, and strip_nan_preserve
        removes exactly its capability and execution-mode instructions."""
        import struct
        from gsvk._pipeline import _load_spv, strip_nan_preserve

        def marks(spv):
            w = struct.unpack(f'<{len(spv) // 4}I', spv)
            i, found = 5, []
            while i < len(w):
                n, op = w[i] >> 16, w[i] & 0xFFFF
                if (op == 17 and w[i + 1] == 4466) or (op == 16 and w[i + 2] == 4461):
                    found.append(op)
                i += n
            return found
        for name in ('kernel_fit_fwd', 'kernel_fit_adj', 'kernel_fit_adj_af_grp',
                     'kernel_fit_adj_nosg'):
            spv = _load_spv(name)
            self.assertEqual(sorted(marks(spv)), [16, 17], name)
            out = strip_nan_preserve(spv)
            self.assertEqual(marks(out), [], name)
            self.assertEqual(len(spv) - len(out), 24, name)        # 2 + 4 words

    def test_spirv_emission(self):
        """Every arithmetic opcode has its SPIR-V (gsvk/_spirv.py), and the
        spliced modules validate (spirv-val, when on PATH or next to the
        interpreter)."""
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        from gsvk import _spirv, _trace
        from gsvk._pipeline import _load_spv

        def every_op(E, p, k):
            a, b = E[0][0], E[1][0]
            return [ops.exp(a) + ops.log(b * b + 1.0) + ops.sin(a) * ops.cos(b) + ops.tanh(a)
                    + ops.log1p(b * b) + ops.expm1(a) + ops.pow(b * b + 0.5, a) + ops.atan2(a, b)
                    + ops.min(a, b) + ops.max(a, b) + ops.sign(a) * abs(b) + round(a)
                    + ops.wrap(a, 0.7) + ops.where(a > b, ops.sqrt(a * a + 1.0), 1.0 / (b * b + 1))
                    + ops.rsqrt(a * a + 2.0) + a / (b * b + 1.0) - p[0] * k.w
                    + ops.where(a <= b, a, b)]
        tr = _trace.Trace(every_op, 2, 1, 1, ['w'])
        used = set()
        for name in ('forward', 'backward', 'tangent', 'hvp', 'scaling', 'jacobian'):
            used |= {i[0] for i in tr.tape(name).instrs}
        arith = {v for v in _trace._ARITH.values()}
        self.assertEqual(arith - used, set())                      # every op is exercised
        jet = [(0, 0), (1, 0)]
        mods = {'fwd': _spirv.splice(_load_spv('kernel_fit_fwd'),
                                     fwd=(tr.tape('forward').instrs, tr.tape('forward').literals))}
        for name, kind in (('backward', 'linear'), ('scaling', 'abs'), ('jacobian', 'square')):
            tp = tr.tape(name)
            mods[name] = _spirv.splice(_load_spv('kernel_fit_adj_af_grp'),
                                       adj=(tp.instrs, tp.literals),
                                       tap=_trace.tap_phase(tp, kind, jet, 2))
        val = shutil.which('spirv-val') or os.path.join(os.path.dirname(sys.executable), 'spirv-val')
        if not os.path.exists(val):
            self.skipTest('spirv-val not found')
        for name, spv in mods.items():
            with tempfile.NamedTemporaryFile(suffix='.spv') as f:
                f.write(spv)
                f.flush()
                r = subprocess.run([val, '--target-env', 'vulkan1.2',
                                    '--uniform-buffer-standard-layout', f.name],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f'{name}: {r.stdout}{r.stderr}')

    def test_pack_fit_tables(self):
        """The decode below is the shader's fit_opvar / fit_vdeg / fit_nvar / fit_jop / fit_jch."""
        from gsvk import _abi as A
        rng = np.random.default_rng(0)
        ndim, n_ops = 8, 16
        vdeg = [list(rng.integers(1, 16, rng.integers(1, 5))) for _ in range(ndim)]
        opvar = [[int(rng.integers(0, len(vdeg[d]))) for d in range(ndim)] for _ in range(n_ops)]
        jet = [(int(rng.integers(0, 16)), int(rng.integers(0, 16))) for _ in range(64)]
        w = A.pack_fit_tables(opvar, vdeg, jet)
        for j in range(n_ops):
            for d in range(ndim):
                e = j * 8 + d
                self.assertEqual((w[f'fit_opvar_{e // 16}'] >> (2 * (e & 15))) & 3, opvar[j][d])
        for d in range(ndim):
            self.assertEqual(((w['fit_nvar'] >> (2 * d)) & 3) + 1, len(vdeg[d]))
            for v, g in enumerate(vdeg[d]):
                e = d * 4 + v
                self.assertEqual((w[f'fit_vdeg_{e // 8}'] >> (4 * (e & 7))) & 15, g)
        for e, (op, ch) in enumerate(jet):
            b = (w[f'fit_jetw_{e >> 2}'] >> (8 * (e & 3))) & 255
            self.assertEqual((b & 15, b >> 4), (op, ch))
        for v in w.values():
            self.assertTrue(-2 ** 31 <= v < 2 ** 31)

    def test_grouped_builds_have_no_integer_reductions(self):
        """The grouped fit adjoint classifies with ballots, shuffles and votes
        only: no integer subgroup reductions, the source of the NVIDIA 595
        REDUX fault (TUNING §1.11)."""
        from importlib.resources import files
        integer_reductions = {349, 351, 353, 354, 356, 357, 359, 360, 361}
        for spv in ('kernel_fit_adj_grp', 'kernel_fit_adj_af_grp'):
            data = (files('gsvk') / 'shaders' / 'spirv' / f'{spv}.spv').read_bytes()
            words = memoryview(data).cast('I')
            found, i = set(), 5
            while i < len(words):
                n, op = words[i] >> 16, words[i] & 0xFFFF
                if op in integer_reductions:
                    found.add(op)
                i += max(n, 1)
            with self.subTest(spv):
                self.assertEqual(found, set())


class FitNoPushDescriptor(unittest.TestCase):
    def test_unsupported(self):
        """Fit pipelines use push descriptors only; without them Fit says so."""
        code = '''
            import numpy as np, gsvk, sys
            sys.path.insert(0, {repo!r})
            from tests.test_fit import CASES, make_term
            from tests.common import device_under_test
            dev = device_under_test()
            term, primal, _ = make_term(dev, np.random.default_rng(0), **CASES['1d_data'])
            try:
                gsvk.Fit(dev.tensor(primal), [term])
            except gsvk.UnsupportedError as e:
                print('UNSUPPORTED', e)
        '''
        from tests.common import REPO
        r = run_isolated(code.format(repo=str(REPO)), {'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'})
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn('UNSUPPORTED', r.stdout)
