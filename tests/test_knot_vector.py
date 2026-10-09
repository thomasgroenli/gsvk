"""gsvk.KnotVector, the encode oracle: knots, periodic encoding, padding,
ghost knots (genspline's semantics), masking and asymptotic ±∞. Host only;
the shader's agreement is tests/test_sort.py's Encode."""

from __future__ import annotations

import math
import unittest

import gsvk
from gsvk.errors import InvalidError

INF = math.inf
BASE = [0.0, 0.5, 0.6, 0.7]


class Construction(unittest.TestCase):
    def test_rejected(self):
        for base, msg in (([0.0], 'at least 2'), ([0.0, 0.5, 0.4], 'ordered'),
                          ([1.0, 1.0], 'positive'), ([INF, INF], 'positive'),
                          ([0.0, math.nan, 1.0], 'NaN')):
            with self.assertRaisesRegex(InvalidError, msg):
                gsvk.KnotVector(base)

    def test_properties(self):
        kv = gsvk.KnotVector(BASE)
        self.assertEqual((kv.n_knots, kv.n_intervals, kv.interval), (4, 3, (0.0, 0.7)))
        self.assertAlmostEqual(kv.extent, 0.7)
        self.assertTrue(kv.periodic)
        self.assertFalse(kv.right_pad_inf(1).periodic)
        self.assertEqual(kv.right_pad_inf(1).extent, INF)


class Locate(unittest.TestCase):
    def setUp(self):
        self.kv = gsvk.KnotVector(BASE)

    def test_knots_and_ends(self):
        """A knot starts its interval; the last knot ends the last interval."""
        for i, v in enumerate(BASE[:-1]):
            self.assertEqual(self.kv.locate(v), (i, 0.0))
        self.assertEqual(self.kv.locate(BASE[-1]), (2, 1.0))

    def test_midpoint(self):
        i, f = self.kv.locate(0.55)
        self.assertEqual(i, 1)
        self.assertAlmostEqual(f, 0.5)

    def test_repeated_knots(self):
        """A zero-width interval gives fraction 0, bisect_right past it."""
        kv = gsvk.KnotVector([0.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual(kv.locate(1.0), (3, 0.0))

    def test_ghost_intervals(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, INF])
        for x in (2.0, 5.0, 1e10):
            self.assertEqual(kv.locate(x), (2, 0.0))
        kv = gsvk.KnotVector([-INF, 0.0, 1.0])
        self.assertEqual(kv.locate(-5.0), (0, 0.0))

    def test_end_differs_from_ghost_start(self):
        """At the last finite knot a plain knot vector is at the end of its
        last interval, one with a +∞ ghost at the start of the ghost
        interval: one point, different coefficients."""
        self.assertEqual(gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).locate(3.0), (2, 1.0))
        self.assertEqual(gsvk.KnotVector([0.0, 1.0, 2.0, 3.0, INF]).locate(3.0), (3, 0.0))


class EncodePeriodic(unittest.TestCase):
    def setUp(self):
        self.kv = gsvk.KnotVector(BASE)

    def test_in_range(self):
        for x in (0.0, 0.25, 0.5, 0.6):
            i, f = self.kv.encode(x)
            self.assertAlmostEqual(self.kv[(i, f)], x)

    def test_wrap(self):
        """Interval in [0, n_intervals), fraction in [0, 1], the position x
        modulo the period."""
        for x in (-100.0, -10.0, -1.0, -0.05, 0.7, 0.75, 1.4, 10.0, 100.0):
            i, f = self.kv.encode(x)
            self.assertTrue(0 <= i < self.kv.n_intervals and 0.0 <= f <= 1.0, (x, i, f))
            want = (x - BASE[0]) % self.kv.extent + BASE[0]
            got = self.kv[(i, f)]
            self.assertAlmostEqual(min(abs(got - want), self.kv.extent - abs(got - want)), 0.0,
                                   places=9)

    def test_ends_are_one_point(self):
        self.assertEqual(self.kv.encode(BASE[0]), self.kv.encode(BASE[-1]))
        self.assertEqual(self.kv.encode(BASE[-1]), (0, 0.0))

    def test_padded(self):
        """right_pad(p): the repeated end knots are zero-width intervals; the
        knot vector stays periodic."""
        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).right_pad(3)
        self.assertTrue(kv.periodic)
        self.assertEqual(kv.encode(2.0), (0, 0.0))
        self.assertEqual(kv.encode(1.999)[0], 1)


class EncodeGhosts(unittest.TestCase):
    """genspline's seam-in-the-unbounded-interval semantics, finite x."""

    def test_right_ghost(self):
        """x past either end lands in the one unbounded interval: one shared
        saturation coefficient."""
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad_inf(1)
        for x in (3.0, 5.0, 100.0, -1.0, -100.0):
            self.assertEqual(kv.encode(x), (3, 0.0))
        self.assertEqual(kv.encode(1.5)[0], 1)

    def test_right_ghost_left_multiplicity(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).left_pad(3).right_pad_inf(1)
        for x in (-1.0, -100.0):
            self.assertEqual(kv.encode(x), (kv.n_intervals - 1, 0.0))

    def test_left_ghost(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad(3).left_pad_inf(1)
        for x in (3.0, 5.0, 1e10, -1.0, -100.0):
            self.assertEqual(kv.encode(x), (0, 0.0))

    def test_bilateral(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).left_pad_inf(1).right_pad_inf(1)
        for x in (-1.0, -100.0, -1e10):
            self.assertEqual(kv.encode(x), (0, 0.0))
        for x in (3.0, 100.0, 1e10):
            self.assertEqual(kv.encode(x), (kv.n_intervals - 1, 0.0))

    def test_several_right_ghosts(self):
        """Right ghosts only: x below the first knot goes to the last
        interval, a zero-width [+∞, +∞) one (the I-spline-shaped B-spline
        reads nothing there)."""
        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).right_pad_inf(3)
        self.assertEqual(kv.encode(-1.0), (kv.n_intervals - 1, 0.0))
        self.assertEqual(kv.encode(5.0), (2, 0.0))


class EncodeMasked(unittest.TestCase):
    """NaN masks a sample, and so does ±∞ on a periodic knot vector."""

    def test_nan(self):
        for base in (BASE, [0.0, 1.0, INF], [-INF, 0.0, 1.0], [-INF, 0.0, 1.0, INF]):
            i, f = gsvk.KnotVector(base).encode(math.nan)
            self.assertEqual(i, 0)
            self.assertTrue(math.isnan(f), base)

    def test_inf_on_periodic(self):
        kv = gsvk.KnotVector(BASE)
        for x in (INF, -INF):
            i, f = kv.encode(x)
            self.assertEqual(i, 0)
            self.assertTrue(math.isnan(f), x)


class EncodeAsymptotic(unittest.TestCase):
    """±∞ with ghosts addresses what x approaching it addresses: the interval
    next to the finite knots on its side, +∞ at fraction 1."""

    def same_interval(self, kv, x, like):
        self.assertEqual(kv.encode(x)[0], kv.encode(like)[0], (kv.base, x, like))

    def test_right_ghost(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad_inf(1)
        self.assertEqual(kv.encode(INF), (3, 1.0))
        self.same_interval(kv, -INF, -1e30)

    def test_several_right_ghosts(self):
        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).right_pad_inf(3)
        self.assertEqual(kv.encode(INF), (2, 1.0))           # [2, +∞), not [+∞, +∞)
        self.same_interval(kv, INF, 1e30)
        self.same_interval(kv, -INF, -1e30)

    def test_left_ghosts(self):
        for n in (1, 2):
            kv = gsvk.KnotVector([0.0, 1.0, 2.0]).left_pad_inf(n)
            self.assertEqual(kv.encode(-INF), (n - 1, 0.0))   # [-∞, 0), not [-∞, -∞)
            self.same_interval(kv, -INF, -1e30)
            self.same_interval(kv, INF, 1e30)

    def test_bilateral(self):
        for n in (1, 2):
            kv = gsvk.KnotVector([0.0, 1.0, 2.0]).left_pad_inf(n).right_pad_inf(n)
            self.assertEqual(kv.encode(-INF), (n - 1, 0.0))
            self.assertEqual(kv.encode(INF), (n + 2, 1.0))
            self.same_interval(kv, -INF, -1e30)
            self.same_interval(kv, INF, 1e30)


class Index(unittest.TestCase):
    def setUp(self):
        self.kv = gsvk.KnotVector(BASE)

    def test_get_periods(self):
        n = self.kv.n_intervals
        for i in range(-5, 6):
            self.assertAlmostEqual(self.kv.get(i + n), self.kv.get(i) + self.kv.extent)
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, INF])
        self.assertEqual(kv.get(5), INF)
        self.assertEqual(kv.get(-1), -INF)

    def test_getitem(self):
        self.assertAlmostEqual(self.kv[2.5], 0.5 * self.kv[2] + 0.5 * self.kv[3])
        self.assertAlmostEqual(self.kv[(1, 0.5)], self.kv[1.5])
        self.assertEqual(self.kv[(1, 1.0)], self.kv.get(2))
        self.assertTrue(math.isnan(self.kv[(0, math.nan)]))
        with self.assertRaises(TypeError):
            self.kv[(1, 2, 3)]
        with self.assertRaises(ValueError):
            self.kv[(1, 2.0)]
        with self.assertRaises(TypeError):
            self.kv['x']

    def test_refine(self):
        kv = gsvk.KnotVector([0.0, 1.0, 3.0])
        self.assertEqual(kv.refine().base, [0.0, 0.5, 1.0, 2.0, 3.0])
        self.assertEqual(kv.refine(2).n_intervals, 8)
        self.assertEqual(kv.refine(0).base, kv.base)
        self.assertEqual(kv.refine().extent, kv.extent)          # the period
        ghosts = kv.left_pad(2).right_pad(1).left_pad_inf(1).right_pad_inf(2)
        self.assertEqual(ghosts.refine().base,
                         [-INF, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 3.0, INF, INF])
        for bad in (-1, 1.5, True):
            with self.subTest(times=bad), self.assertRaises(gsvk.InvalidError):
                kv.refine(bad)

    def test_pads(self):
        self.assertEqual(self.kv.left_pad(2).base[:3], [0.0, 0.0, 0.0])
        self.assertEqual(self.kv.right_pad(2).base[-3:], [0.7, 0.7, 0.7])
        self.assertEqual(self.kv.left_pad_inf(2).base[:2], [-INF, -INF])
        self.assertEqual(self.kv.right_pad_inf(2).base[-2:], [INF, INF])


if __name__ == '__main__':
    unittest.main()
