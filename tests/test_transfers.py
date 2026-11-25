"""gsvk.AxisMatrix, gsvk.prolongation and gsvk.projection (docs/TRANSFERS.md
§2, §3)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
from tests.common import device_under_test, rel_err
from tests.test_calculus import evaluate
from tests.test_notation import dirty_empty

KV = gsvk.KnotVector
INF = math.inf


def sparse(rng, shape, density=0.3):
    D = rng.standard_normal(shape)
    D[rng.uniform(size=shape) > density] = 0.0
    return D


class AxisMatrices(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(51)

    def test_dense_round_trip(self):
        D = sparse(self.rng, (7, 5))
        D[3] = 0.0                                    # an empty row
        M = gsvk.AxisMatrix.from_dense(D)
        self.assertEqual(M.shape, (7, 5))
        self.assertEqual(M.width, max(1, int((D != 0).sum(1).max())))
        np.testing.assert_array_equal(M.dense(), D)
        with self.assertRaises(ValueError):
            M.vals[0, 0] = 1.0                        # immutable

    def test_triplets_add_up(self):
        M = gsvk.AxisMatrix.from_triplets([0, 0, 1, 1], [2, 2, 0, 1], [1.0, 2.0, 5.0, -5.0],
                                          (3, 3))
        np.testing.assert_array_equal(M.dense(), [[0, 0, 3], [5, -5, 0], [0, 0, 0]])
        M = gsvk.AxisMatrix.from_triplets([0, 0], [1, 1], [2.0, -2.0], (1, 2))
        self.assertFalse(M.dense().any())             # exact zeros dropped

    def test_transpose_and_product(self):
        A, B = sparse(self.rng, (6, 4)), sparse(self.rng, (4, 9))
        MA, MB = gsvk.AxisMatrix.from_dense(A), gsvk.AxisMatrix.from_dense(B)
        np.testing.assert_allclose(MA.T.dense(), A.T)
        self.assertIs(MA.T.T, MA)
        np.testing.assert_allclose((MA @ MB).dense(), A @ B, atol=1e-14)
        np.testing.assert_allclose((MB.T @ MA.T).dense(), (A @ B).T, atol=1e-14)
        with self.assertRaises(gsvk.ShapeError):
            MA @ MA
        np.testing.assert_array_equal(gsvk.AxisMatrix.identity(4).dense(), np.eye(4))

    def test_prune(self):
        D = sparse(self.rng, (8, 8), density=0.7)
        for rtol in (0.0, 0.1, 0.5):
            row_max = np.abs(D).max(axis=1, keepdims=True)
            want = np.where(np.abs(D) >= rtol * row_max, D, 0.0)
            np.testing.assert_array_equal(gsvk.AxisMatrix.from_dense(D).prune(rtol).dense(), want)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.AxisMatrix.from_dense(D).prune(1.0)

    def test_validation(self):
        with self.assertRaises(gsvk.InvalidError):
            gsvk.AxisMatrix([[0, 3]], [[1.0, 1.0]], 3)
        with self.assertRaises(gsvk.ShapeError):
            gsvk.AxisMatrix([[0, 1]], [[1.0]], 3)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.AxisMatrix([[0]], [[math.nan]], 3)


def refined(b, times=1):
    """Midpoints inserted between distinct knots."""
    for _ in range(times):
        u = np.unique(b)
        b = np.sort(np.concatenate([b, (u[1:] + u[:-1]) / 2]))
    return b


RECIPES = {
    'periodic': lambda k, p: k,
    'pad': lambda k, p: k.left_pad(p).right_pad(p),
    'pad+R': lambda k, p: k.left_pad(p).right_pad(p).right_pad_inf(1),
    'pad+L': lambda k, p: k.left_pad(p).right_pad(p).left_pad_inf(1),
    'pad+LR': lambda k, p: k.left_pad(p).right_pad(p).left_pad_inf(1).right_pad_inf(1),
    'R': lambda k, p: k.right_pad_inf(1),
    'L': lambda k, p: k.left_pad_inf(1),
    'LR': lambda k, p: k.left_pad_inf(1).right_pad_inf(1),
}


class Prolongation(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(52)

    def reproduces(self, coarse, fine, P, label):
        c = self.rng.standard_normal(coarse.extent)
        fc = P.dense() @ c
        b = [v for v in coarse.kv.base if math.isfinite(v)]
        xs = list(self.rng.uniform(b[0] - 2, b[-1] + 2, 60))
        if not coarse.kv.periodic:
            xs += [INF, -INF]
        for x in xs:
            want = evaluate(coarse, c, x)
            with self.subTest(space=label, x=x):
                self.assertAlmostEqual(evaluate(fine, fc, x), want,
                                       delta=1e-12 * max(1.0, abs(want)))

    def test_bsplines(self):
        """Every recipe, orders 1-6, one and two dyadic refinements, a
        single inserted knot, a repeated interior knot."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        cases = [(b, refined(b)), (b, refined(b, 2)), (b, np.sort(np.append(b, 2.345))),
                 (np.insert(b, 4, b[4]), refined(np.insert(b, 4, b[4])))]
        for name, comp in RECIPES.items():
            for order in range(1, 7):
                for ci, (bc, bf) in enumerate(cases):
                    coarse = comp(KV(bc), order - 1)
                    if order > coarse.n_intervals:
                        continue
                    c = gsvk.bspline(coarse, order)
                    f = gsvk.bspline(comp(KV(bf), order - 1), order)
                    P = gsvk.prolongation(c, f)
                    self.assertEqual(P.shape, (f.extent, c.extent))
                    self.reproduces(c, f, P, f'{name} order {order} case {ci}')

    def test_refine_nests(self):
        """KnotVector.refine gives a fine space that contains the coarse one,
        for every recipe."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        for name, comp in RECIPES.items():
            coarse = comp(KV(b), 3)
            c, f = gsvk.bspline(coarse, 4), gsvk.bspline(coarse.refine(2), 4)
            self.reproduces(c, f, gsvk.prolongation(c, f), f'{name} refine(2)')

    def test_subdivision_mask(self):
        """Uniform periodic cubics: each column is 1/8 [1 4 6 4 1] (the
        Oslo-algorithm transfer)."""
        c = gsvk.bspline(KV(np.arange(9.0)), 4)
        f = gsvk.bspline(KV(np.arange(17.0) / 2), 4)
        P = gsvk.prolongation(c, f).dense()
        for j in range(c.extent):
            col = P[:, j]
            nz = np.flatnonzero(np.abs(col) > 1e-12)
            first = nz[0] if np.ptp(nz) == 4 else nz[np.argmax(np.diff(nz)) + 1]   # wrapped
            with self.subTest(column=j):
                self.assertEqual(len(nz), 5)
                np.testing.assert_allclose(col[(first + np.arange(5)) % f.extent] * 8,
                                           [1, 4, 6, 4, 1], atol=1e-12)

    def test_dg(self):
        """Discontinuous pieces, any basis of P2, three per interval."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        basis = self.rng.standard_normal((1, 3, 3))
        c = gsvk.Space1D(KV(b), basis, stride=3, extent=24)
        f = gsvk.Space1D(KV(refined(b)), basis, stride=3, extent=48)
        self.reproduces(c, f, gsvk.prolongation(c, f), 'DG')

    def test_not_nested(self):
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        bf = refined(b)
        basis = self.rng.standard_normal((1, 3, 3))
        cases = {
            'I-spline': (gsvk.ispline(KV(b), 4), gsvk.ispline(KV(bf), 4)),
            'random pieces': (gsvk.Space1D(KV(b), self.rng.standard_normal((8, 3, 3))),
                              gsvk.Space1D(KV(bf), self.rng.standard_normal((16, 3, 3)))),
            'lower degree': (gsvk.Space1D(KV(b), basis, stride=3, extent=24),
                             gsvk.Space1D(KV(bf), self.rng.standard_normal((1, 2, 2)), stride=2,
                                          extent=32)),
            'knot missing': (gsvk.bspline(KV(b), 4), gsvk.bspline(KV(np.delete(bf, 4)), 4)),
            'other ends': (gsvk.bspline(KV(b), 4), gsvk.bspline(KV(bf).right_pad_inf(1), 4)),
            'multiplicity': (gsvk.bspline(KV(b).left_pad(3), 4), gsvk.bspline(KV(bf).left_pad(2), 4)),
        }
        for name, (c, f) in cases.items():
            with self.subTest(case=name), self.assertRaises(gsvk.InvalidError):
                gsvk.prolongation(c, f)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.prolongation(np.eye(3), np.eye(3))

    def test_dead_rows(self):
        """Padding leaves fine coefficients that are identically 0: their
        rows are empty."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        f = gsvk.bspline(KV(refined(b)).left_pad(3).right_pad(3), 4)
        P = gsvk.prolongation(gsvk.bspline(KV(b).left_pad(3).right_pad(3), 4), f).dense()
        dead = [k for k in range(f.extent) if not any(
            f.pieces[I % f.coef_period, s].any() for I in range(f.n) for s in range(f.order)
            if (I + f.table[0, s]) % f.extent == k)]
        self.assertTrue(dead)
        self.assertFalse(P[dead].any())


class Projection(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(53)

    def test_nested_pairs_are_prolongation(self):
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        for name, comp in RECIPES.items():
            for order in (2, 4):
                c = gsvk.bspline(comp(KV(b), order - 1), order)
                f = gsvk.bspline(comp(KV(refined(b)), order - 1), order)
                with self.subTest(recipe=name, order=order):
                    np.testing.assert_allclose(gsvk.projection(c, f).dense(),
                                               gsvk.prolongation(c, f).dense(), atol=1e-12)

    def gram(self, src, dst):
        """G_dst, G_dst,src by brute force: 12 Gauss points on each piece of
        the common refinement, the basis through evaluate()."""
        bs, bd = np.asarray(src.kv.base), np.asarray(dst.kv.base)
        knots = np.unique(np.concatenate([bs[np.isfinite(bs)], bd[np.isfinite(bd)]]))
        t, w = np.polynomial.legendre.leggauss(12)
        G, Gs = np.zeros((dst.extent, dst.extent)), np.zeros((dst.extent, src.extent))
        eye_d, eye_s = np.eye(dst.extent), np.eye(src.extent)
        for lo, hi in zip(knots[:-1], knots[1:]):
            for ti, wi in zip(t, w):
                x = (lo + hi) / 2 + (hi - lo) / 2 * ti
                vd = np.array([evaluate(dst, eye_d[k], x) for k in range(dst.extent)])
                vs = np.array([evaluate(src, eye_s[k], x) for k in range(src.extent)])
                G += (hi - lo) / 2 * wi * np.outer(vd, vd)
                Gs += (hi - lo) / 2 * wi * np.outer(vd, vs)
        return G, Gs

    def test_against_gram(self):
        """Periodic, non-nested both ways: G_dst⁻¹ G_dst,src."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        for src, dst in ((gsvk.bspline(KV(b), 4), gsvk.ispline(KV(b), 4)),
                         (gsvk.ispline(KV(b), 4), gsvk.bspline(KV(refined(b)), 3))):
            G, Gs = self.gram(src, dst)
            np.testing.assert_allclose(gsvk.projection(src, dst).dense(),
                                       np.linalg.solve(G, Gs), atol=1e-10)

    def test_ghost_constants(self):
        """On a ghost interval the projection keeps the source's constant;
        on the finite knots it is the L2 best under that constraint."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        src = gsvk.bspline(KV(b).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1), 4)
        dst = gsvk.ispline(KV(b).left_pad_inf(1).right_pad_inf(1), 4)
        P = gsvk.projection(src, dst).dense()
        c = self.rng.standard_normal(src.extent)
        for x in (b[0] - 5.0, b[-1] + 5.0, INF, -INF):
            with self.subTest(x=x):
                self.assertAlmostEqual(evaluate(dst, P @ c, x), evaluate(src, c, x), delta=1e-10)
        # the constrained L2 optimum, by brute force: perturbations that keep
        # the ghost constants do not lower the finite-knot error
        G, Gs = self.gram(src, dst)
        err = lambda d: d @ G @ d - 2 * d @ Gs @ c
        base = err(P @ c)
        ghost = np.array([[evaluate(dst, np.eye(dst.extent)[k], x) for k in range(dst.extent)]
                          for x in (b[0] - 5.0, b[-1] + 5.0)])
        null = np.linalg.svd(ghost)[2][len(ghost):]
        for _ in range(20):
            d = null.T @ self.rng.standard_normal(len(null)) * 1e-3
            self.assertGreaterEqual(err(P @ c + d) - base, -1e-12)

    def test_dead_rows(self):
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        dst = gsvk.bspline(KV(refined(b)).left_pad(3).right_pad(3), 4)
        P = gsvk.projection(gsvk.bspline(KV(b).left_pad(3).right_pad(3), 3), dst).dense()
        self.assertFalse(P[:3].any())                 # the seam's dead coefficients

    def test_validation(self):
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        with self.assertRaises(gsvk.InvalidError):
            gsvk.projection(gsvk.bspline(KV(b), 4), gsvk.bspline(KV(b).right_pad_inf(1), 4))
        with self.assertRaises(gsvk.InvalidError):
            gsvk.projection(np.eye(3), np.eye(3))


def host_kron(mats, a):
    """(⊗ M_d) a on the host, a (*shape, n_ch)."""
    out = a.astype(np.float64)
    for d, m in enumerate(mats):
        if m is not None:
            out = np.moveaxis(np.tensordot(m.dense(), out, axes=([1], [d])), 0, d)
    return out


class Krons(unittest.TestCase):
    """gsvk.Kron on the GPU against a host tensordot."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(54)

    def mats(self, shapes):
        """Random sparse axis matrices (None for an identity axis)."""
        out = []
        for s in shapes:
            if s is None:
                out.append(None)
            else:
                D = sparse(self.rng, s, density=0.4)
                D[np.arange(s[0]), self.rng.integers(0, s[1], s[0])] += 1.0   # no empty rows
                out.append(gsvk.AxisMatrix.from_dense(D))
        return out

    def check(self, mats, shape_in, n_ch):
        dev = self.dev
        K = gsvk.Kron(mats)
        a = self.rng.standard_normal((*shape_in, n_ch)).astype(np.float32)
        A = dev.tensor(a)
        want = host_kron(mats, a)
        with dirty_empty():
            got = K @ A
        self.assertEqual(got.shape, want.shape)
        self.assertLess(rel_err(got.numpy(), want), 2e-6)
        d = dev.tensor(np.ones(want.shape, np.float32))
        K.apply(A, d)                                              # accumulates
        self.assertLess(rel_err(d.numpy(), want + 1), 2e-6)
        r = self.rng.standard_normal(want.shape).astype(np.float32)
        wt = host_kron([m.T if m is not None else None for m in mats], r)
        with dirty_empty():
            gt = K.T @ dev.tensor(r)
        self.assertLess(rel_err(gt.numpy(), wt), 2e-6)

    def test_shapes(self):
        cases = [
            ([(7, 4)], (4,), 1),
            ([(9, 5), (6, 6)], (5, 6), 3),
            ([(3, 8), None, (10, 4)], (8, 5, 4), 2),
            ([None, (12, 6), (5, 7), (8, 3)], (4, 6, 7, 3), 3),
            ([(16, 8), (16, 8), (16, 8), (20, 10)], (8, 8, 8, 10), 3),
            ([None, None], (4, 5), 2),                                  # no pass: a copy
        ]
        for mats, shape_in, n_ch in cases:
            with self.subTest(shape_in=shape_in, n_ch=n_ch):
                self.check(self.mats(mats), shape_in, n_ch)

    def test_pass_order(self):
        """Ascending until tune() measures both orders and keeps the faster;
        the result is the same in both orders, and tune() inside a capture
        raises."""
        mats = self.mats([(12, 6), (10, 5), (14, 7)])
        K = gsvk.Kron(mats)
        A = self.dev.tensor(self.rng.standard_normal((6, 5, 7, 2)).astype(np.float32))
        y = K @ A
        plan = next(iter(K._plans.values()))
        self.assertEqual(plan.order, 'ascending')
        self.assertFalse(plan.measured)
        with self.dev.capture():
            with self.assertRaises(gsvk.InvalidError):
                K.tune(A)
        order = K.tune(A)
        self.assertIn(order, ('ascending', 'descending'))
        self.assertTrue(plan.measured)
        self.assertEqual(list(plan.passes), [order])
        self.assertEqual(K.tune(A), order)                          # measured once
        self.assertLess(rel_err((K @ A).numpy(), y.numpy()), 2e-6)
        alt = gsvk.Kron(mats)
        alt_plan = alt._plan(A)
        alt_plan.order = 'descending'
        self.assertLess(rel_err((alt @ A).numpy(), y.numpy()), 2e-6)

    def test_capture(self):
        dev = self.dev
        mats = self.mats([(10, 5), (8, 4)])
        K = gsvk.Kron(mats)
        a = self.rng.standard_normal((5, 4, 3)).astype(np.float32)
        A, out = dev.tensor(a), dev.zeros((10, 8, 3))
        K.apply(A, out, accumulate=False)                         # uploads
        with dev.capture() as cg:
            K.apply(A, out, accumulate=False)
        a2 = self.rng.standard_normal(a.shape).astype(np.float32)
        A.write(a2)
        cg.replay()
        self.assertLess(rel_err(out.numpy(), host_kron(mats, a2)), 2e-6)

    def test_spaces(self):
        """prolongation of two Spaces is a Kron; the fine spline from P c is
        the coarse spline, through x @ A on the GPU."""
        dev = self.dev
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        coarse = gsvk.Space([gsvk.bspline(KV(b), 4),
                             gsvk.bspline(KV(b).left_pad(2).right_pad(2).right_pad_inf(1), 3)])
        fine = gsvk.Space([gsvk.bspline(KV(refined(b)), 4),
                           gsvk.bspline(KV(refined(b)).left_pad(2).right_pad(2).right_pad_inf(1), 3)])
        K = gsvk.prolongation(coarse, fine)
        self.assertIsInstance(K, gsvk.Kron)
        c = dev.tensor(self.rng.standard_normal((*coarse.shape, 2)).astype(np.float32))
        x = dev.tensor(np.stack([self.rng.uniform(b[0] - 2, b[-1] + 2, 300)] * 2, 1)
                       .astype(np.float32))
        want = ((x @ coarse) @ c).numpy()
        self.assertLess(rel_err(((x @ fine) @ (K @ c)).numpy(), want), 2e-5)
        P = gsvk.projection(fine, coarse)
        self.assertEqual([m.shape for m in P.mats], [(s.extent, t.extent)
                                                    for s, t in zip(coarse, fine)])
        with self.assertRaises(gsvk.ShapeError):
            gsvk.prolongation(coarse, gsvk.Space([fine[0]]))

    def test_identity_axes_skip(self):
        K = gsvk.Kron([gsvk.AxisMatrix.identity(5), None, self.mats([(6, 3)])[0]])
        A = self.dev.tensor(self.rng.standard_normal((5, 4, 3, 2)).astype(np.float32))
        K @ A
        plan = next(iter(K._plans.values()))
        self.assertEqual(len(plan.passes[plan.order]), 1)

    def test_validation(self):
        dev = self.dev
        K = gsvk.Kron(self.mats([(6, 3), (4, 2)]))
        A = dev.tensor(np.ones((3, 2, 1), np.float32))
        for bad in (dev.tensor(np.ones((3, 3, 1), np.float32)), dev.tensor(np.ones((3, 2), np.float32)),
                    dev.tensor(np.ones((3, 2, 1), np.int32))):
            with self.subTest(src=bad.shape), self.assertRaises(gsvk.ShapeError):
                K @ bad
        with self.assertRaises(gsvk.ShapeError):
            K.apply(A, dev.zeros((6, 4, 2)))
        same = gsvk.Kron([gsvk.AxisMatrix.from_dense(np.eye(3)[::-1]), None])
        B = dev.zeros((3, 2, 1))
        with self.assertRaises(gsvk.InvalidError):
            same.apply(B, B.view((3, 2, 1)))
        with self.assertRaises(gsvk.InvalidError):
            gsvk.Kron([np.eye(3)])
        with self.assertRaises(gsvk.ShapeError):
            gsvk.Kron([])


if __name__ == '__main__':
    unittest.main()
