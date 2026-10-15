"""gsvk.Space1D / gsvk.Space: the invariants, device residency, and
hand-built spaces through encode and interpolate (docs/SPACES.md §3, §7)."""

from __future__ import annotations

import dataclasses
import gc
import math
import unittest
import weakref

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import assert_encodes_like, device_under_test, host_tpb, rel_err

TOL = 2e-5
INF = math.inf
KV6 = gsvk.KnotVector([0.0, 0.5, 1.5, 2.0, 3.25, 4.0, 5.0])     # 6 intervals


def pieces(rng, coef_period, order, degp1):
    return rng.standard_normal((coef_period, order, degp1))


class Invariants(unittest.TestCase):
    """Each invariant of docs/SPACES.md §3.1 rejects a space that breaks it;
    the layouts it leaves alone construct."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def make(self, kv=KV6, shape=(6, 4, 4), **kw):
        return gsvk.Space1D(kv, pieces(self.rng, *shape), **kw)

    def test_defaults(self):
        s = self.make()
        self.assertEqual((s.n, s.coef_period, s.order, s.degp1), (6, 6, 4, 4))
        self.assertEqual((s.period, s.stride, s.extent), (1, 1, 6))
        self.assertTrue(s.identity)
        np.testing.assert_array_equal(s.table, [[0, 1, 2, 3]])
        self.assertEqual(s.table.dtype, np.int32)
        self.assertEqual(s.pieces.dtype, np.float64)

    def test_kv_from_knots(self):
        s = gsvk.Space1D([0.0, 1.0, 2.0], np.ones((1, 1, 1)))
        self.assertIsInstance(s.kv, gsvk.KnotVector)
        self.assertEqual(s.n, 2)

    def test_immutable(self):
        """The arrays are copies and read-only, the knot vector is copied, and
        fields cannot be reassigned."""
        p = pieces(self.rng, 6, 2, 2)
        t = np.array([[0, 1]])
        kv = gsvk.KnotVector(KV6.base)
        s = gsvk.Space1D(kv, p, table=t)
        p[:] = 0.0
        t[:] = 5
        kv.base[0] = -1.0
        self.assertTrue(s.pieces.any())
        np.testing.assert_array_equal(s.table, [[0, 1]])
        self.assertEqual(s.kv.base[0], 0.0)
        with self.assertRaises(ValueError):
            s.pieces[0, 0, 0] = 1.0
        with self.assertRaises(ValueError):
            s.table[0, 0] = 1
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.stride = 2

    def test_shapes(self):
        """Invariant 1."""
        for bad in (np.ones((6, 4)), np.ones((0, 4, 4)), np.ones((6, 0, 4)), np.ones((6, 4, 0))):
            with self.subTest(shape=bad.shape), self.assertRaises(gsvk.ShapeError):
                gsvk.Space1D(KV6, bad)
        for table in ([0, 1, 2, 3], [[0, 1, 2]], np.zeros((0, 4), int)):
            with self.subTest(table=table), self.assertRaises(gsvk.ShapeError):
                self.make(table=table)
        with self.assertRaises(gsvk.InvalidError):
            self.make(table=[[0.0, 1.0, 2.0, 3.0]])
        with self.assertRaises(gsvk.InvalidError):
            self.make(table=[[0, 1, 2, 2 ** 31]])
        with self.assertRaises(gsvk.InvalidError):
            self.make(stride=2 ** 31)
        for extent in (0, -6):
            with self.subTest(extent=extent), self.assertRaises(gsvk.InvalidError):
                self.make(extent=extent)

    def test_periodic(self):
        """Invariant 2: coef_period and period divide n, extent divides
        n * stride."""
        for cp in (1, 2, 3, 6):
            self.make(shape=(cp, 4, 4))
        with self.assertRaises(gsvk.InvalidError):
            self.make(shape=(4, 4, 4))
        self.make(table=np.zeros((3, 4), int))
        with self.assertRaises(gsvk.InvalidError):
            self.make(table=np.zeros((4, 4), int))
        self.make(extent=3)                         # 6 * 1 % 3 == 0
        with self.assertRaises(gsvk.InvalidError):
            self.make(extent=4)                     # 6 % 4: would alias at the seam
        self.make(stride=2, extent=4)               # 12 % 4 == 0
        self.make(stride=-1, extent=6)

    def test_finite(self):
        """Invariant 3: finite pieces, in float32 as uploaded."""
        for v in (np.nan, np.inf, -np.inf, 1e39):
            p = pieces(self.rng, 6, 4, 4)
            p[2, 1, 3] = v
            with self.subTest(v=v), self.assertRaises(gsvk.InvalidError):
                gsvk.Space1D(KV6, p)

    def test_unbounded_constant(self):
        """Invariant 3: on an interval of infinite width only constant terms;
        a [∞, ∞) or zero-width interval is never reached and is free."""
        kv = gsvk.KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad_inf(1)          # [3, ∞) is 3
        p = pieces(self.rng, 4, 2, 3)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.Space1D(kv, p)
        p[3, :, 1:] = 0.0
        gsvk.Space1D(kv, p)
        with self.assertRaises(gsvk.InvalidError):   # shared pieces reach the ghost
            gsvk.Space1D(kv, pieces(self.rng, 1, 2, 3))
        gsvk.Space1D(kv, pieces(self.rng, 1, 2, 1))  # constant pieces everywhere

        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).left_pad_inf(1)               # [-∞, 0) is 0
        p = pieces(self.rng, 3, 2, 2)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.Space1D(kv, p)
        p[0, :, 1:] = 0.0
        gsvk.Space1D(kv, p)

        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).right_pad_inf(2)              # [∞, ∞) is 3
        p = pieces(self.rng, 4, 2, 2)
        p[2, :, 1:] = 0.0
        gsvk.Space1D(kv, p)
        kv = gsvk.KnotVector([0.0, 1.0, 2.0]).left_pad(2).right_pad(2)     # zero-width
        gsvk.Space1D(kv, pieces(self.rng, 6, 3, 3))

    def test_fall_through(self):
        """Layouts the kernel accepts and the space layer does not police
        (BASIS_LAYOUTS §6)."""
        self.make(shape=(6, 3, 3), table=[[-2, -1, 0]])                   # textbook labels
        self.make(shape=(1, 2, 2), stride=2, extent=12)                    # DG
        self.make(shape=(1, 4, 4), table=[[0, 2, 4, 6]])                   # dilated
        self.make(shape=(1, 2, 2), table=[[0, 3]], stride=0, extent=5)     # shared patch
        self.make(shape=(1, 2, 2), table=[[0, 1], [1, 0]])                 # period != coef_period
        self.make(shape=(3, 2, 2), stride=-1)


class Spaces(unittest.TestCase):

    def test_construct(self):
        rng = np.random.default_rng(1)
        a = gsvk.Space1D(KV6, pieces(rng, 6, 4, 4))
        b = gsvk.Space1D([0.0, 1.0, 3.0], pieces(rng, 1, 2, 3), stride=2, extent=4)
        s = gsvk.Space([a, b, a])
        self.assertEqual((s.ndim, len(s), s.shape), (3, 3, (6, 4, 6)))
        self.assertIs(s[1], b)
        self.assertEqual(list(s), [a, b, a])
        with self.assertRaises(AttributeError):
            s.dims = ()

    def test_ndim(self):
        a = gsvk.Space1D(KV6, np.ones((1, 1, 1)))
        gsvk.Space([a] * gsvk.MAX_NDIM)
        for n in (0, gsvk.MAX_NDIM + 1):
            with self.subTest(ndim=n), self.assertRaises(gsvk.ShapeError):
                gsvk.Space([a] * n)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.Space([a, np.ones((1, 1, 1))])


class Residency(unittest.TestCase):
    """space.on(dev): the uploads, kept per device and shared by content."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(3)

    def test_uploads(self):
        a = gsvk.Space1D(KV6.right_pad_inf(1), np.ones((7, 2, 1)))
        b = gsvk.Space1D(KV6, pieces(self.rng, 6, 3, 2), table=[[-1, 0, 1]], stride=2, extent=4)
        axes, tpb = gsvk.Space([a, b]).on(self.dev)
        for s, ax, bs in zip((a, b), axes, tpb):
            self.assertIsInstance(ax, gsvk.Axis)
            self.assertIsInstance(bs, gsvk.Basis1D)
            np.testing.assert_array_equal(ax.kv.numpy(), np.asarray(s.kv.base, np.float32))
            np.testing.assert_array_equal(bs.pieces.numpy(), s.pieces.astype(np.float32))
            if s.identity:
                self.assertIsNone(bs.table)               # the identity: no table
            else:
                np.testing.assert_array_equal(bs.table.numpy(), s.table)
                self.assertTrue(bs.table.read_only)
            self.assertEqual(bs.stride, s.stride)
            self.assertTrue(ax.kv.read_only and bs.pieces.read_only)
        self.assertTrue(tpb[0].identity)
        self.assertFalse(tpb[1].identity)
        with self.assertRaises(gsvk.InvalidError):
            tpb[1].pieces.write(np.zeros((6, 3, 2), np.float32))

    def test_interned(self):
        """The same Space1D gives the same tensors; equal contents share them;
        different contents do not."""
        p = pieces(self.rng, 6, 4, 4)
        a = gsvk.Space1D(KV6, p)
        a2 = gsvk.Space1D(gsvk.KnotVector(KV6.base), p.copy())
        c = gsvk.Space1D(KV6, p + 1.0)
        axes, tpb = gsvk.Space([a, a2, c]).on(self.dev)
        axes2, tpb2 = gsvk.Space([a]).on(self.dev)
        self.assertIs(tpb2[0], tpb[0])
        self.assertIs(axes2[0], axes[0])
        self.assertIs(tpb[1].pieces, tpb[0].pieces)
        self.assertIs(axes[1].kv, axes[0].kv)
        self.assertIs(axes[2].kv, axes[0].kv)
        self.assertIsNot(tpb[2].pieces, tpb[0].pieces)

    def test_weak(self):
        """The uploads go when the last space holding them does."""
        a = gsvk.Space1D(KV6, pieces(self.rng, 6, 3, 3))
        _, tpb = gsvk.Space([a]).on(self.dev)
        w = weakref.ref(tpb[0].pieces)
        del tpb
        gc.collect()
        self.assertIsNotNone(w())
        del a
        gc.collect()
        self.assertIsNone(w())

    def test_freed_upload_is_replaced(self):
        a = gsvk.Space1D(KV6, pieces(self.rng, 6, 2, 2))
        sp = gsvk.Space([a])
        _, tpb = sp.on(self.dev)
        tpb[0].pieces.free()
        _, tpb2 = sp.on(self.dev)
        self.assertIsNot(tpb2[0].pieces, tpb[0].pieces)
        np.testing.assert_array_equal(tpb2[0].pieces.numpy(), a.pieces.astype(np.float32))


def _ghost_pieces(rng, kv, coef_period, order, degp1):
    """Random pieces with only constant terms where an interval is unbounded."""
    p = pieces(rng, coef_period, order, degp1)
    b = np.asarray(kv.base)
    with np.errstate(invalid='ignore'):
        for I in np.flatnonzero(b[1:] - b[:-1] == INF):
            p[I % coef_period, :, 1:] = 0.0
    return p


class HandBuilt(unittest.TestCase):
    """Mixed hand-built spaces through on(dev), gsvk.encode and
    gsvk.interpolate, against KnotVector.encode and
    gsvk.reference.interpolate."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(11)

    def check(self, space, x_world, n_ch=3):
        dev = self.dev
        axes, tpb = space.on(dev)
        xw = dev.tensor(np.asarray(x_world, np.float32))
        xe = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, xw, xe)
        x = xe.numpy()
        assert_encodes_like(self, [s.kv for s in space], x_world, x)

        coefs = [s.pieces.astype(np.float32) for s in space]
        strides = [s.stride for s in space]
        tables = [s.table for s in space]
        primal = self.rng.standard_normal((*space.shape, n_ch)).astype(np.float32)
        dual = self.rng.standard_normal((len(x), n_ch)).astype(np.float32)

        out = dev.zeros(dual.shape)
        gsvk.interpolate(tpb, xe, dev.tensor(primal), out, accumulate=True)
        want = ref.interpolate(host_tpb(coefs, strides, tables), x, primal)
        self.assertLess(rel_err(out.numpy(), want), TOL)

        out = dev.zeros(primal.shape)
        gsvk.spread(tpb, xe, out, dev.tensor(dual))
        want = ref.spread(host_tpb(coefs, strides, tables), x, np.zeros_like(primal), dual)
        self.assertLess(rel_err(out.numpy(), want), TOL)

    def x_world(self, space, n):
        """Inside and well outside each knot vector's finite knots, ±∞ and NaN."""
        cols = []
        for s in space:
            b = [v for v in s.kv.base if math.isfinite(v)]
            lo, hi = b[0], b[-1]
            w = hi - lo
            c = self.rng.uniform(lo - 2 * w, hi + 2 * w, n)
            c[: n // 2] = self.rng.uniform(lo, hi, n // 2)
            if not s.kv.periodic:
                c[-3:] = [INF, -INF, hi]
            cols.append(c)
        x = np.stack(cols, 1)
        x[5, 0] = np.nan
        return x

    def test_mixed(self):
        """Order, degp1, knot vector and addressing differ per dim."""
        rng = self.rng
        kv_g = gsvk.KnotVector([0.0, 1.0, 1.5, 3.0]).left_pad(1).left_pad_inf(1).right_pad_inf(1)
        kv_c = gsvk.KnotVector([0.0, 0.5, 1.0, 1.5, 2.0])
        space = gsvk.Space([
            gsvk.Space1D(KV6, pieces(rng, 6, 4, 4)),                               # look-back
            gsvk.Space1D(kv_g, _ghost_pieces(rng, kv_g, 6, 3, 2)),                 # ghosts, padding
            gsvk.Space1D(kv_c, pieces(rng, 1, 3, 3), table=[[-2, -1, 0]]),         # cardinal, textbook
            gsvk.Space1D(kv_c, pieces(rng, 2, 2, 3), stride=2, extent=8),          # DG
            gsvk.Space1D(KV6, pieces(rng, 3, 2, 1), table=[[0, 3], [1, 2], [4, 0]],
                         stride=0, extent=5),                                      # shared patch
        ])
        self.check(space, self.x_world(space, 400))

    def test_dilated_negative_stride(self):
        rng = self.rng
        space = gsvk.Space([
            gsvk.Space1D(KV6, pieces(rng, 1, 4, 2), table=[[0, 2, 4, 6]]),
            gsvk.Space1D(KV6, pieces(rng, 6, 2, 2), stride=-1),
        ])
        self.check(space, self.x_world(space, 300), n_ch=1)


if __name__ == '__main__':
    unittest.main()
