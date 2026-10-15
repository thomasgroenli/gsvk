"""gsvk.bspline / gsvk.ispline and their oracles gsvk.reference.bspline /
ispline (docs/SPACES.md §4.4, §7)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import assert_encodes_like, device_under_test, host_tpb, rel_err

KV = gsvk.KnotVector
INF = math.inf

#: Knot-vector compositions: genspline's recipes (docs/SPACES.md §4.2) and
#: the one-sided and repeated-ghost variants. p is order - 1.
RECIPES = {
    'periodic': lambda k, p: k,
    'pad': lambda k, p: k.left_pad(p).right_pad(p),
    'pad+R': lambda k, p: k.left_pad(p).right_pad(p).right_pad_inf(1),
    'pad+L': lambda k, p: k.left_pad(p).right_pad(p).left_pad_inf(1),
    'pad+LR': lambda k, p: k.left_pad(p).right_pad(p).left_pad_inf(1).right_pad_inf(1),
    'R': lambda k, p: k.right_pad_inf(1),
    'L': lambda k, p: k.left_pad_inf(1),
    'LR': lambda k, p: k.left_pad_inf(1).right_pad_inf(1),
    'R^p': lambda k, p: k.right_pad_inf(max(p, 1)),
    'L^2R^2': lambda k, p: k.left_pad_inf(2).right_pad_inf(2),
    'Rpad': lambda k, p: k.right_pad(p),
}
#: Recipes whose basis sums to 1 at every finite x.
UNITY = ('periodic', 'pad', 'pad+R', 'pad+L', 'pad+LR', 'LR')


def knots(rng, kind):
    if kind == 'uniform':
        return np.arange(9) * 0.37 - 1.0
    b = np.sort(rng.uniform(-3.0, 7.0, 10))
    if kind == 'double':
        b = np.insert(b, 4, b[4])                    # a repeated interior knot
    if kind == 'far':
        b = b * 1e7 + 3e8                            # spacing and offset far from 1
    return b


def textbook(kv, I, f, order):
    """The order nonzero B-splines on interval I at local f, by the textbook
    recursion on values (0/0 = 0): slot s is the function starting at knot
    I - (order - 1) + s. Finite knots only."""
    t = kv.__getitem__
    x = t(I) + f * (t(I + 1) - t(I))
    N = [1.0]
    for d in range(1, order):
        new = []
        for s in range(d + 1):
            m = I - d + s
            v = 0.0
            if s >= 1 and t(m + d) != t(m):
                v += (x - t(m)) / (t(m + d) - t(m)) * N[s - 1]
            if s <= d - 1 and t(m + d + 1) != t(m + 1):
                v += (t(m + d + 1) - x) / (t(m + d + 1) - t(m + 1)) * N[s]
            new.append(v)
        N = new
    return np.array(N)


def values(pieces, I, f):
    """Each slot's piece on interval I at f."""
    return np.polynomial.polynomial.polyval(f, pieces[I].T)


class ReferenceBspline(unittest.TestCase):
    """gsvk.reference.bspline against the textbook recursion, partition of
    unity, and the two numerical fixes over genspline."""

    def setUp(self):
        self.rng = np.random.default_rng(21)

    def test_textbook(self):
        """Finite knot vectors, padding and repeated knots included."""
        for kind in ('uniform', 'random', 'double', 'far'):
            b = knots(self.rng, kind)
            for name in ('periodic', 'pad', 'Rpad'):
                for order in range(1, 7):
                    kv = RECIPES[name](KV(b), order - 1)
                    P = ref.bspline(kv, order)
                    err = 0.0
                    for x in self.rng.uniform(b[0], b[-1], 60):
                        I, f = kv.encode(x)
                        err = max(err, np.abs(values(P, I, f) - textbook(kv, I, f, order)).max())
                    with self.subTest(kind=kind, recipe=name, order=order):
                        self.assertLess(err, 1e-13)

    def test_partition_of_unity(self):
        b = knots(self.rng, 'random')
        xs = np.concatenate([self.rng.uniform(b[0] - 20, b[-1] + 20, 80), [b[0], b[-1]]])
        for name in UNITY:
            for order in range(1, 7):
                kv = RECIPES[name](KV(b), order - 1)
                P = ref.bspline(kv, order)
                for x in xs:
                    I, f = kv.encode(x)
                    with self.subTest(recipe=name, order=order, x=x):
                        self.assertAlmostEqual(values(P, I, f).sum(), 1.0, delta=1e-13)

    def test_scale(self):
        """Pieces are in local f: knots scaled by 1e±9 give the same pieces.
        genspline's were not (its u coordinates and epsilon threshold put a
        cubic off by up to 25 at spacing 1e5)."""
        b = knots(self.rng, 'random')
        for order in (3, 4, 6):
            want = ref.bspline(KV(b).left_pad(order - 1).right_pad(order - 1), order)
            for s in (1e-9, 1e9):
                got = ref.bspline(KV(b * s).left_pad(order - 1).right_pad(order - 1), order)
                with self.subTest(order=order, scale=s):
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)

    def test_narrow_interval(self):
        """An interval 1e-4 as wide as its neighbours: each piece is computed
        in its own interval's coordinate, so nothing cancels (genspline's
        substitution was off by ~1e5 at order 7)."""
        b = np.array([0.0, 1.0, 2.0, 3.0, 3.0001, 4.0, 5.0, 6.0, 7.0, 8.0])
        for order in (4, 7):
            kv = KV(b)
            P = ref.bspline(kv, order)
            I = 3
            for f in (0.1, 0.5, 0.9):
                with self.subTest(order=order, f=f):
                    np.testing.assert_allclose(values(P, I, f), textbook(kv, I, f, order),
                                               atol=1e-12)

    def test_ghost_limits(self):
        """Ghost intervals carry constant pieces; unreached intervals zeros."""
        b = knots(self.rng, 'random')
        for name in ('pad+R', 'pad+LR', 'R', 'L', 'LR', 'R^p', 'L^2R^2'):
            for order in range(1, 6):
                kv = RECIPES[name](KV(b), order - 1)
                P = ref.bspline(kv, order)
                base = np.asarray(kv.base)
                with np.errstate(invalid='ignore'):
                    w = base[1:] - base[:-1]
                with self.subTest(recipe=name, order=order):
                    self.assertTrue(np.isfinite(P).all())
                    self.assertFalse(P[w == INF][:, :, 1:].any())
                    self.assertFalse(P[base[1:] == base[:-1]].any())

    def test_order_too_high(self):
        with self.assertRaises(gsvk.InvalidError):
            ref.bspline(KV([0.0, 1.0, 2.0]), 3)
        ref.bspline(KV([0.0, 1.0, 2.0]).right_pad(1), 3)


class ReferenceIspline(unittest.TestCase):
    """gsvk.reference.ispline: polynomial reproduction and its labels."""

    def setUp(self):
        self.rng = np.random.default_rng(22)

    def test_reproduces_polynomials(self):
        """With continuity = order - 1 and the label c[j] = p(kv[j - (o-2)/2
        + bias]), a polynomial of degree <= order - 2 is reproduced exactly on
        every interval whose stencils stay inside the knots (no wrap)."""
        kv = KV(np.sort(self.rng.uniform(-3.0, 7.0, 16)))
        n = kv.n_intervals
        for order in range(2, 7):
            half = (order - 2) / 2
            for bias in (0.0, half, -half, 0.5):
                coef = self.rng.standard_normal(order - 1)
                p = lambda x: np.polynomial.polynomial.polyval(x, coef)
                pos = lambda j: j - half + bias          # where c[j] sits, in knot units
                c = np.array([p(kv[pos(j)]) for j in range(n)])
                P = ref.ispline(kv, order, bias=bias)
                inside = [I for I in range(n)       # the pieces on I read c[I .. I + order - 1]
                          if all(I + m < n and 0 <= pos(I + m) <= n for m in range(order))]
                self.assertGreaterEqual(len(inside), 3)
                for I in inside:
                    for f in (0.0, 0.3, 0.8):
                        x = kv[I] + f * (kv[I + 1] - kv[I])
                        got = values(P, I, f) @ c[(I + np.arange(order)) % n]
                        with self.subTest(order=order, bias=bias, I=I, f=f):
                            self.assertAlmostEqual(got, p(x), delta=1e-9 * (1 + abs(p(x))))

    def test_forward_interpolates(self):
        """bias = (order-2)/2: f(kv[j]) = c[j] at every knot."""
        b = knots(self.rng, 'random')
        kv = KV(b)
        for order in range(2, 7):
            P = ref.ispline(kv, order, bias=(order - 2) / 2)
            for I in range(kv.n_intervals):
                with self.subTest(order=order, I=I):
                    np.testing.assert_allclose(values(P, I, 0.0), np.eye(order)[0], atol=1e-12)

    def test_ghosts(self):
        """Saturation: the unbounded intervals carry constants, and x beyond
        a ghost evaluates as the boundary (clamp, docs/SPACES.md §4.2)."""
        b = knots(self.rng, 'random')
        kv = KV(b).left_pad_inf(1).right_pad_inf(1)
        for order in range(3, 7):
            P = ref.ispline(kv, order)
            n = kv.n_intervals
            self.assertFalse(P[[0, n - 1], :, 1:].any())
            c = self.rng.standard_normal(n)
            f = lambda I, t: values(P, I, t) @ c[(I + np.arange(order)) % n]
            self.assertAlmostEqual(f(n - 1, 0.0), f(n - 2, 1.0), delta=1e-12)
            self.assertAlmostEqual(f(0, 0.0), f(1, 0.0), delta=1e-12)

    def test_scale(self):
        b = knots(self.rng, 'random')
        for order in (3, 4, 6):
            want = ref.ispline(KV(b).right_pad_inf(1), order)
            for s in (1e-9, 1e9):
                got = ref.ispline(KV(b * s).right_pad_inf(1), order)
                with self.subTest(order=order, scale=s):
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)

    def test_validation(self):
        kv = KV([0.0, 1.0, 2.0, 3.0])
        for order, cont in ((1, None), (4, 0), (4, 4)):
            with self.subTest(order=order, continuity=cont), self.assertRaises(gsvk.InvalidError):
                ref.ispline(kv, order, continuity=cont)
        with self.assertRaises(gsvk.InvalidError):
            ref.ispline(kv.right_pad(1), 3)
        ref.ispline(kv.right_pad_inf(2), 3)          # repeated ±∞ ghosts are not padding


class Builders(unittest.TestCase):
    """gsvk.bspline / gsvk.ispline against the oracles, and their Space1D."""

    def setUp(self):
        self.rng = np.random.default_rng(23)

    def test_bspline_matches_reference(self):
        for kind in ('uniform', 'random', 'double', 'far'):
            b = knots(self.rng, kind)
            for name, comp in RECIPES.items():
                for order in range(1, 7):
                    kv = comp(KV(b), order - 1)
                    if order > kv.n_intervals:
                        continue
                    want = ref.bspline(kv, order)
                    got = gsvk.bspline(kv, order).pieces
                    with self.subTest(kind=kind, recipe=name, order=order):
                        np.testing.assert_allclose(got, want, rtol=0,
                                                   atol=1e-13 * max(1.0, np.abs(want).max()))

    def test_ispline_matches_reference(self):
        for kind in ('uniform', 'random', 'far'):
            b = knots(self.rng, kind)
            for name in ('periodic', 'R', 'L', 'LR', 'R^p', 'L^2R^2'):
                for order in range(2, 7):
                    kv = RECIPES[name](KV(b), order - 1)
                    half = (order - 2) / 2
                    for bias in (0.0, half, -half, 0.5):
                        for cont in sorted({1, order - 1}):
                            want = ref.ispline(kv, order, bias=bias, continuity=cont)
                            got = gsvk.ispline(kv, order, bias=bias, continuity=cont).pieces
                            with self.subTest(kind=kind, recipe=name, order=order, bias=bias,
                                              continuity=cont):
                                np.testing.assert_allclose(
                                    got, want, rtol=0, atol=1e-9 * max(1.0, np.abs(want).max()))

    def test_space(self):
        """Identity addressing, extent n, full-period pieces whatever the
        spacing (docs/SPACES.md §3.1)."""
        kv = KV(np.arange(11.0))                     # uniform
        s = gsvk.bspline(kv, 4)
        self.assertEqual((s.coef_period, s.order, s.degp1), (10, 4, 4))
        self.assertTrue(s.identity)
        self.assertEqual((s.stride, s.extent), (1, 10))
        s = gsvk.ispline(kv.left_pad_inf(1), 4, continuity=2)
        self.assertEqual((s.coef_period, s.order, s.degp1, s.extent), (11, 4, 4, 11))
        s = gsvk.bspline([0.0, 1.0, 2.5, 3.0], 2)    # knots as a sequence
        self.assertIsInstance(s.kv, gsvk.KnotVector)

    def test_validation(self):
        kv = KV([0.0, 1.0, 2.0, 3.0])
        for bad in (0, 4, 2.0, True):
            with self.subTest(order=bad), self.assertRaises(gsvk.InvalidError):
                gsvk.bspline(kv, bad)
        for order, cont in ((1, None), (4, 0), (4, 4)):
            with self.subTest(order=order, continuity=cont), self.assertRaises(gsvk.InvalidError):
                gsvk.ispline(kv, order, continuity=cont)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.ispline(KV([0.0, 1.0, 1.0, 2.0]), 3)

    def test_large(self):
        """A non-uniform knot vector large enough for the vectorized paths:
        partition of unity at random points."""
        b = np.cumsum(self.rng.uniform(0.01, 2.0, 20001))
        kv = KV(b).left_pad(3).right_pad(3)
        P = gsvk.bspline(kv, 4).pieces
        for x in self.rng.uniform(b[0], b[-1], 200):
            I, f = kv.encode(x)
            self.assertAlmostEqual(values(P, I, f).sum(), 1.0, delta=1e-12)


class OnDevice(unittest.TestCase):
    """Built spaces through Space.on, gsvk.encode and gsvk.apply."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(24)

    def test_apply(self):
        b = knots(self.rng, 'random')
        space = gsvk.Space([
            gsvk.bspline(RECIPES['pad+LR'](KV(b), 3), 4),
            gsvk.ispline(RECIPES['R'](KV(b), 3), 4),
            gsvk.bspline(KV(b), 3),
        ])
        n = 500
        x = np.stack([self.rng.uniform(b[0] - 5, b[-1] + 5, n) for _ in range(3)], 1)
        x[:4, 0] = [INF, -INF, b[0], b[-1]]
        x[4:6, 1] = [INF, -INF]
        dev = self.dev
        axes, tpb = space.on(dev)
        xw = dev.tensor(x.astype(np.float32))
        xe = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, xw, xe)
        xg = xe.numpy()
        assert_encodes_like(self, [s.kv for s in space], x.astype(np.float32), xg)
        coefs = [s.pieces.astype(np.float32) for s in space]
        tables = [s.table for s in space]
        primal = self.rng.standard_normal((*space.shape, 2)).astype(np.float32)
        out = dev.zeros((n, 2))
        gsvk.interpolate(tpb, xe, dev.tensor(primal), out, accumulate=True)
        want = ref.interpolate(host_tpb(coefs, [1, 1, 1], tables), xg, primal)
        self.assertLess(rel_err(out.numpy(), want), 2e-5)


if __name__ == '__main__':
    unittest.main()
