"""Space1D.dx / integral, Space.dx / integral and their oracles
gsvk.reference.dx / integral / integral_transform (docs/SPACES.md §3.2)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import apply, device_under_test, rel_err

KV = gsvk.KnotVector
INF = math.inf

BSPLINE = {
    'periodic': lambda k, p: k,
    'pad': lambda k, p: k.left_pad(p).right_pad(p),
    'pad+LR': lambda k, p: k.left_pad(p).right_pad(p).left_pad_inf(1).right_pad_inf(1),
    'pad+R': lambda k, p: k.left_pad(p).right_pad(p).right_pad_inf(1),
}
ISPLINE = {
    'periodic': lambda k: k,
    'R': lambda k: k.right_pad_inf(1),
    'LR': lambda k: k.left_pad_inf(1).right_pad_inf(1),
}


def spaces(rng):
    """Built spaces on random knots, and a hand-built cardinal one."""
    b = np.sort(rng.uniform(-3.0, 7.0, 11))
    out = []
    for name, comp in BSPLINE.items():
        for order in range(1, 7):
            out.append((f'B {name} {order}', gsvk.bspline(comp(KV(b), order - 1), order)))
    for name, comp in ISPLINE.items():
        for order in range(3, 7):
            for bias in (0.0, (order - 2) / 2):
                out.append((f'I {name} {order} {bias}', gsvk.ispline(comp(KV(b)), order, bias=bias)))
    return out


def evaluate(s, c, x):
    """The spline with coefficients c (extent,) at world x, through
    KnotVector.encode and the space's addressing, in float64."""
    I, f = s.kv.encode(x)
    if math.isnan(f):
        return math.nan
    row = s.pieces[I % s.coef_period]
    addr = (I * s.stride + s.table[I % s.period]) % s.extent
    return float(np.polynomial.polynomial.polyval(f, row.T) @ c[addr])


def inner_points(rng, s, count):
    """Random x inside finite, non-zero-width intervals, away from their ends."""
    b = np.asarray(s.kv.base)
    with np.errstate(invalid='ignore'):
        ok = np.flatnonzero(np.isfinite(b[1:] - b[:-1]) & (b[1:] > b[:-1]))
    I = rng.choice(ok, count)
    return b[I] + rng.uniform(0.2, 0.8, count) * (b[I + 1] - b[I]), b[I + 1] - b[I]


class Dx(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(31)

    def test_finite_differences(self):
        """dx(1) and dx(2) against central differences of the spline and of
        its first derivative."""
        for name, s in spaces(self.rng) + [('cardinal', gsvk.Space1D(
                KV(np.arange(9.0) * 0.5), self.rng.standard_normal((1, 4, 4))))]:
            c = self.rng.standard_normal(s.extent)
            d1, d2 = s.dx(1), s.dx(2)
            xs, w = inner_points(self.rng, s, 25)
            for x, wi in zip(xs, w):
                h = 1e-5 * wi
                for lo, hi, want in ((s, d1, None), (d1, d2, None)):
                    fd = (evaluate(lo, c, x + h) - evaluate(lo, c, x - h)) / (2 * h)
                    got = evaluate(hi, c, x)
                    with self.subTest(space=name, x=x, deriv=hi.degp1):
                        self.assertAlmostEqual(got, fd, delta=1e-5 * max(1.0, abs(fd)))

    def test_layout(self):
        """Full-period pieces, degp1 - k, the rest unchanged; dx(2) is
        dx(1).dx(1); dx(0) is the space; unbounded intervals give 0."""
        p = np.repeat(self.rng.standard_normal((1, 3, 3)), 7, axis=0)
        p[6] = 0.0                                   # [6, ∞)
        s = gsvk.Space1D(KV(np.arange(7.0)).right_pad_inf(1), p, table=[[-1, 0, 1]], extent=7)
        self.assertIs(s.dx(0), s)
        d = s.dx(1)
        self.assertEqual((d.coef_period, d.order, d.degp1), (7, 3, 2))
        np.testing.assert_array_equal(d.table, s.table)
        self.assertEqual((d.stride, d.extent), (1, 7))
        self.assertEqual(d.kv.base, s.kv.base)
        self.assertFalse(d.pieces[6].any())
        np.testing.assert_allclose(s.dx(2).pieces, d.dx(1).pieces, atol=1e-12)
        self.assertEqual(s.dx(5).degp1, 1)
        self.assertFalse(s.dx(5).pieces.any())
        for bad in (-1, 1.5, True):
            with self.subTest(k=bad), self.assertRaises(gsvk.InvalidError):
                s.dx(bad)

    def test_matches_reference(self):
        for name, s in spaces(self.rng):
            for k in (1, 2, 3):
                want = ref.dx(s.kv, s.pieces, k)
                with self.subTest(space=name, k=k):
                    np.testing.assert_allclose(s.dx(k).pieces, want, rtol=0,
                                               atol=1e-12 * max(1.0, np.abs(want).max()))


class Integral(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(32)

    def coefficients(self, s, t, total=0.0):
        """Random, 0 where a function saturates, with Σ c K = total."""
        c = self.rng.standard_normal(s.extent)
        c[~np.isfinite(t.K)] = 0.0
        live = np.flatnonzero(np.isfinite(t.K) & (t.K != 0))
        j = live[np.argmax(np.abs(t.K[live]))]
        c[j] += (total - (c[live] * t.K[live]).sum()) / t.K[j]
        return c

    def test_derivative_identity(self):
        """The antiderivative's derivative is the spline, on every interval
        x reaches (ghosts included)."""
        for name, s in spaces(self.rng):
            S, t = s.integral()
            c = self.coefficients(s, t)
            cc = t(c)
            D = S.dx(1)
            b = [v for v in s.kv.base if math.isfinite(v)]
            for x in self.rng.uniform(b[0] - 3, b[-1] + 3, 40):
                with self.subTest(space=name, x=x):
                    want = evaluate(s, c, x)
                    self.assertAlmostEqual(evaluate(D, cc, x), want,
                                           delta=1e-9 * max(1.0, abs(want)))

    def test_quadrature(self):
        """F(x2) - F(x1) is the integral of f from x1 to x2 (Gauss–Legendre
        per interval), inside the finite knots."""
        nodes, weights = np.polynomial.legendre.leggauss(8)
        for name, s in spaces(self.rng):
            S, t = s.integral()
            c = self.coefficients(s, t)
            cc = t(c)
            b = np.array([v for v in s.kv.base if math.isfinite(v)])
            scale = max(1.0, np.abs(S.pieces).max()) * max(1.0, np.abs(cc).max())
            for _ in range(5):
                x1, x2 = np.sort(self.rng.uniform(b[0], b[-1], 2))
                cuts = np.concatenate([[x1], b[(b > x1) & (b < x2)], [x2]])
                quad = 0.0
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    xs = (lo + hi) / 2 + (hi - lo) / 2 * nodes
                    quad += (hi - lo) / 2 * sum(w * evaluate(s, c, x) for w, x in zip(weights, xs))
                got = evaluate(S, cc, x2) - evaluate(S, cc, x1)
                with self.subTest(space=name, x1=x1, x2=x2):
                    self.assertAlmostEqual(got, quad, delta=1e-11 * scale)

    def test_constant_and_total(self):
        """Which antiderivatives each kind of space holds (docs/SPACES.md
        §3.2): the transform gives them, and raises for the others."""
        b = np.sort(self.rng.uniform(0.0, 6.0, 10))
        k = KV(b)
        cases = [  # space, Σ c K may be non-zero, c0 is free
            ('B periodic', gsvk.bspline(k, 4), False, True),
            ('B pad', gsvk.bspline(k.left_pad(3).right_pad(3), 4), False, False),
            ('B pad+R', gsvk.bspline(k.left_pad(3).right_pad(3).right_pad_inf(1), 4), False, False),
            ('B pad+LR', gsvk.bspline(k.left_pad(3).right_pad(3).left_pad_inf(1)
                                      .right_pad_inf(1), 4), True, False),
            ('B LR', gsvk.bspline(k.left_pad_inf(1).right_pad_inf(1), 4), True, False),
            ('I periodic', gsvk.ispline(k, 4), False, True),
            ('I R', gsvk.ispline(k.right_pad_inf(1), 4), False, False),
            ('I LR', gsvk.ispline(k.left_pad_inf(1).right_pad_inf(1), 4), False, False),
        ]
        for name, s, any_total, free in cases:
            S, t = s.integral()
            with self.subTest(space=name):
                c = self.coefficients(s, t)
                base = t(c)
                if free:
                    np.testing.assert_allclose(t(c, 1.5) - base, 1.5, atol=1e-12)
                    x = self.rng.uniform(b[0], b[-1])
                    self.assertAlmostEqual(evaluate(S, t(c, 1.5), x) - evaluate(S, base, x), 1.5,
                                           delta=1e-9)
                else:
                    with self.assertRaises(gsvk.InvalidError):
                        t(c, 1.5)
                c = self.coefficients(s, t, total=0.7)
                if any_total:
                    cc = t(c)
                    # Pinned: ∫ from −∞, so 0 left of the knots.
                    self.assertAlmostEqual(evaluate(S, cc, b[0] - 5.0), 0.0, delta=1e-12)
                else:
                    with self.assertRaises(gsvk.InvalidError):
                        t(c)

    def test_matches_reference(self):
        for name, s in spaces(self.rng):
            S, t = s.integral()
            want, K = ref.integral(s.kv, s.pieces)
            with self.subTest(space=name):
                # An I-spline function can integrate to almost 0, and A/K then
                # amplifies rounding (pieces up to ~5e4 at order 6).
                np.testing.assert_allclose(S.pieces, want, rtol=0,
                                           atol=1e-10 * max(1.0, np.abs(want).max()))
                np.testing.assert_allclose(t.K, K, rtol=1e-12, atol=1e-12 * np.abs(K[np.isfinite(K)]).max())
                c = self.coefficients(s, t)
                np.testing.assert_allclose(t(c), ref.integral_transform(c, K), rtol=1e-12,
                                           atol=1e-12)
                self.assertEqual((S.order, S.degp1, S.extent), (s.order + 1, s.degp1 + 1, s.n))

    def test_transform(self):
        """Along any axis, a c0 per fibre; saturating coefficients must be 0."""
        s = gsvk.bspline(KV(np.arange(9.0) * 0.7), 3)
        _, t = s.integral()
        many = np.stack([self.coefficients(s, t) for _ in range(3)], axis=1)
        c0 = np.array([0.0, 1.0, 2.0])
        got = t(many, c0=c0)
        for j in range(3):
            np.testing.assert_allclose(got[:, j], ref.integral_transform(many[:, j], t.K, c0[j]))
        np.testing.assert_allclose(t(many.T, c0=c0, axis=1), got.T)
        with self.assertRaises(gsvk.ShapeError):
            t(many[:-1])
        s = gsvk.bspline(KV(np.arange(8.0)).left_pad(2).right_pad(2).right_pad_inf(1), 3)
        _, t = s.integral()
        sat = np.flatnonzero(~np.isfinite(t.K))
        self.assertEqual(len(sat), 1)
        bad = self.coefficients(s, t)
        bad[sat] = 1.0
        with self.assertRaises(gsvk.InvalidError):
            t(bad)

    def test_layout_required(self):
        kv = KV(np.arange(7.0))
        p = np.ones((6, 2, 2))
        for kw in ({'table': [[-1, 0]]}, {'stride': 2, 'extent': 12}, {'extent': 3}):
            with self.subTest(**kw), self.assertRaises(gsvk.InvalidError):
                gsvk.Space1D(kv, p, **kw).integral()
        gsvk.Space1D(kv, np.ones((1, 2, 2))).integral()          # cardinal: expanded


class Spaces(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(33)

    def test_dx_and_integral(self):
        b = np.sort(self.rng.uniform(0.0, 5.0, 8))
        a, i = gsvk.bspline(KV(b), 4), gsvk.ispline(KV(b).right_pad_inf(1), 4)
        A = gsvk.Space([a, i])
        D = A.dx(1, 2)
        self.assertIs(D[0], a)
        np.testing.assert_array_equal(D[1].pieces, i.dx(2).pieces)
        S, t = A.integral(1)
        self.assertIs(S[0], a)
        self.assertEqual(S.shape, A.shape)
        _, t1 = i.integral()
        c = self.rng.standard_normal((*A.shape, 2))
        c[:, ~np.isfinite(t1.K)] = 0.0
        live = np.flatnonzero(np.isfinite(t1.K) & (t1.K != 0))
        j = live[np.argmax(np.abs(t1.K[live]))]                 # Σ c K = 0 per fibre
        c[:, j] -= np.einsum('ajc,j->ac', c[:, live], t1.K[live]) / t1.K[j]
        np.testing.assert_allclose(t(c), t1(c, axis=1))
        for d in (2, -1):
            with self.subTest(d=d), self.assertRaises(gsvk.InvalidError):
                A.dx(d)

    def test_derivative_bundle_on_device(self):
        """A derivative keeps the knot vectors: on the device it shares the
        axes (one encode serves the bundle), and it applies as the reference."""
        dev = device_under_test()
        b = np.sort(self.rng.uniform(0.0, 5.0, 9))
        A = gsvk.Space([gsvk.bspline(KV(b).left_pad(3).right_pad(3), 4), gsvk.bspline(KV(b), 3)])
        D = A.dx(0)
        axes, tpb = A.on(dev)
        daxes, dtpb = D.on(dev)
        self.assertIs(daxes[0].kv, axes[0].kv)
        self.assertIs(daxes[1].kv, axes[1].kv)
        self.assertIs(dtpb[1], tpb[1])
        x = np.stack([self.rng.uniform(b[0], b[-1], 300) for _ in range(2)], 1).astype(np.float32)
        xe = dev.zeros(x.shape, gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(x), xe)
        primal = self.rng.standard_normal((*A.shape, 1)).astype(np.float32)
        out = dev.zeros((300, 1))
        apply(dtpb, xe, dev.tensor(primal), out)
        want = ref.apply([s.pieces.astype(np.float32) for s in D], [1, 1], [s.table for s in D],
                         xe.numpy(), primal.copy(), np.zeros((300, 1), np.float32))
        self.assertLess(rel_err(out.numpy(), want), 2e-5)


if __name__ == '__main__':
    unittest.main()
