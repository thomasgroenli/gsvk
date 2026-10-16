"""encode / histogram / permute and the sorted evaluate path."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import (assert_encodes_like, device_under_test, expected, knob_env,
                          oracle_encode, overwritten, random_problem, rel_err, tent_coefficients,
                          upload_tpb)


TOL = 2e-5


class Encode(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(3)

    def encode(self, kvs, x):
        E = self.dev.zeros(x.shape, gsvk.ENCODED)
        gsvk.encode([gsvk.upload_axis(self.dev, kv) for kv in kvs], self.dev.tensor(x), E)
        got = E.numpy()
        for d, kv in enumerate(kvs):   # what the walk relies on: in range, or a NaN fraction
            i, f = got['interval'][:, d], got['frac'][:, d]
            self.assertTrue(((i >= 0) & (i < len(kv) - 1)).all())
            self.assertTrue((np.isnan(f) | ((f >= 0) & (f <= 1))).all())
        return got

    def check(self, kvs, x):
        """The shader against the oracle, gsvk.KnotVector.encode."""
        assert_encodes_like(self, kvs, x, self.encode(kvs, x))

    def test_periodic_wrap(self):
        kv = np.array([0, 0.5, 1.25, 2, 3.5], np.float32)
        x = self.rng.uniform(-10, 10, (5000, 1)).astype(np.float32)
        self.check([kv], x)

    def test_multidim_nonuniform(self):
        kvs = [np.sort(self.rng.uniform(0, 10, n)).astype(np.float32) for n in (9, 5, 12)]
        x = np.stack([self.rng.uniform(-5, 15, 4000) for _ in kvs], 1).astype(np.float32)
        self.check(kvs, x)

    def test_max_ndim(self):
        """MAX_NDIM axes of different knot counts: every per-dim slot of the
        encode meta (n_knots, kv_offset) is read. Intervals of 0.5 to 1.5,
        so float32 rounding in the wrap stays well inside the fraction
        tolerance (a random knot pair can be 1e-3 apart)."""
        kvs = [np.cumsum(self.rng.uniform(0.5, 1.5, n)).astype(np.float32)
               for n in self.rng.integers(2, 9, gsvk.MAX_NDIM)]
        x = np.stack([self.rng.uniform(-5, 15, 3000) for _ in kvs], 1).astype(np.float32)
        self.check(kvs, x)

    def expect(self, kv, x, intervals, fracs):
        x = np.array(x, np.float32)[:, None]
        self.check([kv], x)
        got = self.encode([kv], x)[:, 0]
        nan = np.isnan(fracs)
        np.testing.assert_array_equal(np.isnan(got['frac']), nan)
        np.testing.assert_array_equal(got['interval'][~nan], np.array(intervals)[~nan])
        np.testing.assert_array_equal(got['frac'][~nan], np.float32(fracs)[~nan])

    def test_unbounded_ghosts(self):
        """Ghost intervals at both ends (two saturation coefficients): finite
        x lands in the ghost interval of its side at fraction 0, as
        genspline's KnotVector.encode (gs_encode_one). +-inf is asymptotic:
        +inf the end (fraction 1) of the interval large x lands in."""
        kv = np.array([-np.inf, 0, 1, 2, np.inf], np.float32)
        self.expect(kv, [-np.inf, -5, 0.25, 1.5, 7, 1e30, np.inf],
                    [0, 0, 1, 2, 3, 3, 3], [0, 0, 0.25, 0.5, 0, 0, 1])

    def test_one_sided_ghosts(self):
        """One ghost: the knot vector stays periodic with an infinite period,
        its seam inside the unbounded interval. x past either end lands
        there (one shared saturation coefficient), as KnotVector.encode;
        +-inf where x approaching it lands."""
        self.expect(np.array([0, 1, 2, 3, np.inf], np.float32),
                    [-np.inf, -1, 0, 0.5, 2.5, 4, np.inf],
                    [3, 3, 0, 0, 2, 3, 3], [0, 0, 0, 0.5, 0.5, 0, 1])
        self.expect(np.array([-np.inf, 0, 1, 2], np.float32),
                    [-np.inf, -5, 1.5, 2, 2.5, np.inf], [0, 0, 2, 0, 0, 0], [0, 0, 0.5, 0, 0, 0])
        self.expect(np.array([-np.inf, 0, 1, 2, 2, 2], np.float32),
                    [1.5, 2, 2.5], [2, 0, 0], [0.5, 0, 0])
        self.expect(np.array([0, 0, 0, 1, 2, 3, np.inf], np.float32),
                    [-1, 0, 0.5, 3, 9, np.inf], [5, 2, 2, 5, 5, 5], [0, 0, 0.5, 0, 0, 1])

    def test_several_ghosts(self):
        """Several ghost knots: the zero-width intervals [+-inf, +-inf) have
        no pieces. Finite x as KnotVector.encode: right ghosts only send x
        below kv_lo to the last of them (the I-spline-shaped B-spline reads
        nothing there). +-inf is asymptotic: the interval next to the finite
        knots on its side, where large x lands, not a zero-width one."""
        self.expect(np.array([0, 1, 2, np.inf, np.inf, np.inf], np.float32),
                    [-np.inf, -1, 0.5, 5, 1e30, np.inf], [4, 4, 0, 2, 2, 2], [0, 0, 0.5, 0, 0, 1])
        self.expect(np.array([-np.inf, -np.inf, 0, 1, np.inf, np.inf], np.float32),
                    [-np.inf, -1e30, -1, 0.5, 5, 1e30, np.inf],
                    [1, 1, 1, 2, 3, 3, 3], [0, 0, 0, 0.5, 0, 0, 1])

    def test_recipes_match_oracle(self):
        """genspline's boundary recipes, built with gsvk.KnotVector, over x
        inside, outside, far out, at every knot, at +-inf and NaN: the shader
        encodes as the oracle."""
        kv0 = gsvk.KnotVector(np.array([0, 0.7, 1.5, 2, 3.1, 4, 5.2, 6], np.float32))
        recipes = [kv0, kv0.right_pad(3), kv0.right_pad_inf(1), kv0.right_pad_inf(3),
                   kv0.left_pad_inf(1), kv0.left_pad_inf(2),
                   kv0.left_pad(3).right_pad(3).right_pad_inf(1),
                   kv0.left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1),
                   kv0.left_pad_inf(2).right_pad_inf(2)]
        x = np.concatenate([np.linspace(-9, 15, 481), kv0.base,
                            [np.inf, -np.inf, np.nan, 1e30, -1e30]]).astype(np.float32)[:, None]
        for kv in recipes:
            with self.subTest(base=kv.base):
                self.check([kv.base], x)

    def test_nan_and_inf_are_skipped(self):
        """NaN has no position, nor has +-inf on a periodic axis: NaN fraction.
        On an axis with an infinite end knot, +-inf is an ordinary position."""
        x = np.array([[np.nan], [np.inf], [-np.inf], [0.3]], np.float32)
        periodic = np.array([0, 0.5, 1.25, 2, 3.5], np.float32)
        got = self.encode([periodic], x)[:, 0]
        np.testing.assert_array_equal(np.isnan(got['frac']), [True, True, True, False])
        self.check([periodic], x)
        ghosts = np.array([-np.inf, 0, 1, np.inf], np.float32)
        got = self.encode([ghosts], x)[:, 0]
        np.testing.assert_array_equal(np.isnan(got['frac']), [True, False, False, False])
        self.check([ghosts], x)

    def test_wrap_lands_in_the_period(self):
        """Samples a few ulps either side of every seam, up to 1000 periods
        out: the fraction in [0, 1] and the position that of x modulo the
        period, to x's own precision."""
        kv = np.array([0, 0.5, 1.25, 2, 3.5], np.float32) - np.float32(0.75)
        lo, P = np.float64(kv[0]), np.float64(kv[-1] - kv[0])
        seams = (kv[0] + np.arange(-1000, 1001) * P).astype(np.float32)
        x = np.concatenate([seams, np.nextafter(seams, np.float32(-np.inf)),
                            np.nextafter(seams, np.float32(np.inf)),
                            np.nextafter(np.nextafter(seams, np.float32(np.inf)),
                                         np.float32(np.inf))])[:, None]
        got = self.encode([kv], x)[:, 0]
        k64 = kv.astype(np.float64)
        pos = k64[got['interval']] + got['frac'] * np.diff(k64)[got['interval']]
        want = lo + np.mod(x[:, 0].astype(np.float64) - lo, P)
        err = np.abs(pos - want)
        err = np.minimum(err, P - err)                  # periodic distance
        tol = 2 * np.spacing(np.abs(x[:, 0])).astype(np.float64) + np.spacing(np.float32(P))
        self.assertTrue((err <= tol).all(), err.max())

    def test_whole_period_shifts(self):
        """x and x + j * period (both exact in float32) encode identically."""
        kv = np.array([0, 0.5, 1.25, 2, 3.5, 4], np.float32)      # period 4
        base = np.array([0, 77, 128, 435, 512, 1021], np.float32) / 256   # exact up to +-2^15
        x = (base[None, :] + 4 * np.arange(-50, 51)[:, None]).astype(np.float32).reshape(-1, 1)
        got = self.encode([kv], x)[:, 0].reshape(101, len(base))
        self.assertTrue((got == got[50]).all())

    def test_fraction_at_large_index(self):
        """Samples near 0 on [-1, 1] with 2^20 intervals land in intervals
        near 2^19, where a float32 interval + frac keeps 4 bits of the
        fraction; the encoded fraction matches float64 to float32 rounding."""
        n = 1 << 20
        kv = np.linspace(-1, 1, n + 1).astype(np.float32)
        x = self.rng.uniform(-1e-3, 1e-3, (4000, 1)).astype(np.float32)
        self.check([kv], x)
        E = self.dev.zeros(x.shape, gsvk.ENCODED)
        gsvk.encode([gsvk.upload_axis(self.dev, kv)], self.dev.tensor(x), E)
        got = E.numpy()[:, 0]
        k64, x64 = kv.astype(np.float64), x[:, 0].astype(np.float64)
        i = np.searchsorted(k64, x64, side='right') - 1
        np.testing.assert_array_equal(got['interval'], i)
        np.testing.assert_allclose(got['frac'], (x64 - k64[i]) / (k64[i + 1] - k64[i]),
                                   rtol=0, atol=1e-6)


class Histogram(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(5)

    def run_histogram(self, kvs, x_encoded):
        axes = [gsvk.upload_axis(self.dev, kv) for kv in kvs]
        n = len(x_encoded)
        B = gsvk.bucket_count(axes)
        si = self.dev.zeros((n,), np.int32)
        bo = self.dev.zeros((B + 1,), np.int32)
        gsvk.histogram(axes, self.dev.tensor(x_encoded), si, bo)
        return si.numpy(), bo.numpy()

    def check(self, kvs, x):
        """``x`` in interval units, packed here."""
        x_encoded = gsvk.pack_encoded(x)
        si, bo = self.run_histogram(kvs, x_encoded)
        keys = ref.bucket_keys(kvs, x_encoded)
        counts = np.bincount(keys, minlength=len(bo) - 1)
        np.testing.assert_array_equal(bo, np.concatenate(([0], np.cumsum(counts))))
        np.testing.assert_array_equal(np.sort(si), np.arange(len(x_encoded)))
        # Order within a bucket is unspecified; the keys must be sorted.
        self.assertTrue((np.diff(keys[si]) >= 0).all())

    def test_golden_1d(self):
        """apply_cases.c encode_and_sort: [3.5, 0.5, 2.5, 1.5] → [1, 3, 2, 0]."""
        kv = np.arange(5, dtype=np.float32)
        si, bo = self.run_histogram([kv], gsvk.pack_encoded([[3.5], [0.5], [2.5], [1.5]]))
        np.testing.assert_array_equal(bo, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(si, [1, 3, 2, 0])

    def test_random_1d(self):
        kv = np.arange(101, dtype=np.float32)
        self.check([kv], self.rng.uniform(0, 100, (20000, 1)).astype(np.float32))

    def test_composite_key_multi_tile_scan(self):
        """B > SCAN_TILE exercises all three scan passes across workgroups."""
        kvs = [np.arange(n + 1, dtype=np.float32) for n in (40, 30, 11)]  # B = 13200
        x = np.stack([self.rng.uniform(0, len(kv) - 1, 30000) for kv in kvs], 1)
        self.check(kvs, x)

    def test_max_ndim(self):
        """The composite key over MAX_NDIM axes, most of one interval."""
        n = np.ones(gsvk.MAX_NDIM, int)
        n[self.rng.choice(gsvk.MAX_NDIM, 5, replace=False)] = (7, 5, 4, 3, 2)   # B = 840
        kvs = [np.arange(m + 1, dtype=np.float32) for m in n]
        x = np.stack([self.rng.uniform(-m, 2 * m, 20000) for m in n], 1)
        self.check(kvs, x)

    def test_negative_coordinates_non_pow2(self):
        """floor(x) < 0 wraps into [0, n) (count and indices used GLSL `%`,
        undefined for negative operands)."""
        kvs = [np.arange(n + 1, dtype=np.float32) for n in (5, 13)]
        x = np.stack([self.rng.uniform(-3 * (len(kv) - 1), len(kv) - 1, 5000) for kv in kvs], 1)
        self.check(kvs, x)

    def test_nan_goes_to_bucket_zero(self):
        kv = np.arange(9, dtype=np.float32)
        x = self.rng.uniform(0, 8, (500, 1)).astype(np.float32)
        x[::7] = np.nan
        self.check([kv], x)

    def test_modes(self):
        """Each count / indices strategy (shared-memory histogram, recorded
        ranks, cursor atomics) across the one-tile scan boundary (4096 /
        4097 buckets) and the shared-memory limit (8192 buckets at n = 64 B),
        with NaN rows and a partial last workgroup."""
        cases = ((4096, 64 * 4096 + 77), (4097, 30001), (8192, 64 * 8192), (100, 999))
        for mode in ('smem', 'rank', 'atomic'):
            for B, n in cases:
                with self.subTest(mode=mode, B=B, n=n), \
                        knob_env(self.dev, {'GSVK_HIST_MODE': mode}):
                    kv = np.arange(B + 1, dtype=np.float32)
                    x = self.rng.uniform(0, B, (n, 1)).astype(np.float32)
                    x[::97] = np.nan
                    self.check([kv], x)

    def test_scratch_regrow(self):
        """Kernel-wide scratch grows under cached recordings: a small call,
        a larger one (regrow), then the small one again (re-recorded
        against the new buffer, not replayed against the retired one)."""
        small = (np.arange(51, dtype=np.float32), self.rng.uniform(0, 50, (5000, 1)))
        large = (np.arange(20001, dtype=np.float32), self.rng.uniform(0, 20000, (300000, 1)))
        tensors = {}
        for kv, x in (small, large, small, large):
            key = len(kv)
            if key not in tensors:
                axes = [gsvk.upload_axis(self.dev, kv)]
                B = gsvk.bucket_count(axes)
                tensors[key] = (axes, self.dev.tensor(gsvk.pack_encoded(x)),
                                self.dev.zeros((len(x),), np.int32), self.dev.zeros((B + 1,), np.int32))
            axes, xe, si, bo = tensors[key]
            gsvk.histogram(axes, xe, si, bo)
            keys = ref.bucket_keys([kv], gsvk.pack_encoded(x))
            np.testing.assert_array_equal(bo.numpy(), np.concatenate(
                ([0], np.cumsum(np.bincount(keys, minlength=len(kv) - 1)))))
            self.assertTrue((np.diff(keys[si.numpy()]) >= 0).all())

    def test_oversized_sample_indices(self):
        axes = [gsvk.upload_axis(self.dev, np.arange(5, dtype=np.float32))]
        si = self.dev.zeros((10,), np.int32)
        bo = self.dev.zeros((5,), np.int32)
        gsvk.histogram(axes, self.dev.tensor(gsvk.pack_encoded([[3.5], [0.5]])), si, bo)
        np.testing.assert_array_equal(si.numpy()[:2], [1, 0])

    def test_validation(self):
        axes = [gsvk.upload_axis(self.dev, np.arange(5, dtype=np.float32))]
        xe = self.dev.zeros((4, 1), gsvk.ENCODED)
        with self.assertRaises(gsvk.InvalidError):   # float32: genspline's interval + frac
            gsvk.histogram(axes, self.dev.zeros((4, 1)), self.dev.zeros((4,), np.int32),
                           self.dev.zeros((5,), np.int32))
        with self.assertRaises(gsvk.ShapeError):
            gsvk.histogram(axes, xe, self.dev.zeros((4,), np.int32), self.dev.zeros((4,), np.int32))
        with self.assertRaises(gsvk.ShapeError):
            gsvk.histogram(axes, xe, self.dev.zeros((3,), np.int32), self.dev.zeros((5,), np.int32))


class Permute(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(9)

    def test_round_trip(self):
        for lanes in (1, 3, 4, 17):
            src = self.rng.standard_normal((3000, lanes)).astype(np.float32)
            perm = self.rng.permutation(3000).astype(np.int32)
            S, P = self.dev.tensor(src), self.dev.tensor(perm)
            mid, back = self.dev.zeros(src.shape), self.dev.zeros(src.shape)
            gsvk.permute(S, mid, P)
            np.testing.assert_array_equal(mid.numpy(), src[perm])
            gsvk.permute(mid, back, P, inverse=True)
            np.testing.assert_array_equal(back.numpy(), src)

    def test_alias_rejected(self):
        t = self.dev.zeros((4, 1))
        with self.assertRaises(gsvk.InvalidError):
            gsvk.permute(t, t, self.dev.zeros((4,), np.int32))

    def test_read_only_outputs(self):
        """encode, histogram and permute refuse a read-only output, as every
        kernel does."""
        d = self.dev
        axes = [gsvk.upload_axis(d, np.arange(5, dtype=np.float32))]
        x_world, x_enc = d.zeros((4, 1)), d.zeros((4, 1), gsvk.ENCODED)
        si, bo = d.zeros((4,), np.int32), d.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
        for t in (x_enc, si, bo):
            t.read_only = True
            with self.subTest(shape=t.shape), self.assertRaisesRegex(gsvk.InvalidError,
                                                                     'read-only'):
                if t is x_enc:
                    gsvk.encode(axes, x_world, x_enc)
                else:
                    gsvk.histogram(axes, x_enc, si, bo)
            t.read_only = False
        dst = d.zeros((4, 1), gsvk.ENCODED)
        dst.read_only = True
        with self.assertRaisesRegex(gsvk.InvalidError, 'read-only'):
            gsvk.permute(x_enc, dst, si)


    def test_rejects(self):
        d = self.dev
        si = d.tensor(np.arange(4, dtype=np.int32))
        freed = d.zeros((4, 2))
        freed.free()
        cases = {   # error class as the other validators: rank, shape, anything else
            'float sample_indices': (gsvk.InvalidError, d.zeros((4, 2)), d.zeros((4, 2)),
                                     d.zeros((4,))),
            'rank-0 src': (gsvk.ShapeError, d.zeros(()), d.zeros(()), si),
            'narrow dst': (gsvk.ShapeError, d.zeros((4, 4)), d.zeros((4, 1)), si),
            'dst dtype': (gsvk.InvalidError, d.zeros((4, 2)), d.zeros((4, 2), np.int32), si),
            'rank-2 sample_indices': (gsvk.ShapeError, d.zeros((4, 2)), d.zeros((4, 2)),
                                      d.zeros((4, 1), np.int32)),
            'short sample_indices': (gsvk.ShapeError, d.zeros((4, 2)), d.zeros((4, 2)),
                                     d.zeros((3,), np.int32)),
            'freed src': (gsvk.InvalidError, freed, d.zeros((4, 2)), si),
            'dst is sample_indices': (gsvk.InvalidError, d.zeros((4,), np.int32), si, si),
        }
        for name, (err, *args) in cases.items():
            with self.subTest(name), self.assertRaises(err):
                gsvk.permute(*args)

    def test_trailing_dims(self):
        """Rows are everything after axis 0 (the width used to be shape[1])."""
        src = self.rng.standard_normal((500, 2, 3)).astype(np.float32)
        perm = self.rng.permutation(500).astype(np.int32)
        S, P, D = self.dev.tensor(src), self.dev.tensor(perm), self.dev.zeros(src.shape)
        gsvk.permute(S, D, P)
        np.testing.assert_array_equal(D.numpy(), src[perm])
        B = self.dev.zeros(src.shape)
        gsvk.permute(D, B, P, inverse=True)
        np.testing.assert_array_equal(B.numpy(), src)


class SortedInterpolate(unittest.TestCase):
    """encode → histogram → permute → evaluate → inverse permute equals
    the unsorted evaluate."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(11)

    def test_golden_encode_and_sort(self):
        """apply_cases.c gs_test_encode_and_sort, end to end."""
        dev = self.dev
        axes = [gsvk.upload_axis(dev, np.arange(5, dtype=np.float32))]
        tpb = [gsvk.upload_basis(dev, tent_coefficients(4))]
        x = dev.tensor(np.array([[3.5], [0.5], [2.5], [1.5]], np.float32))
        xe, xs = dev.zeros((4, 1), gsvk.ENCODED), dev.zeros((4, 1), gsvk.ENCODED)
        primal = dev.tensor(np.array([[10], [20], [30], [40]], np.float32))
        dual, dual_s = dev.zeros((4, 1)), dev.zeros((4, 1))
        si, bo = dev.zeros((4,), np.int32), dev.zeros((5,), np.int32)
        gsvk.encode(axes, x, xe)
        np.testing.assert_allclose(gsvk.unpack_encoded(xe.numpy())[:, 0], [3.5, 0.5, 2.5, 1.5],
                                   atol=1e-6)
        gsvk.histogram(axes, xe, si, bo)
        gsvk.permute(xe, xs, si)
        gsvk.evaluate(tpb, xs, primal, dual_s, accumulate=True)
        gsvk.permute(dual_s, dual, si, inverse=True)
        np.testing.assert_allclose(dual.numpy()[:, 0], [25, 15, 35, 25], rtol=1e-6)

    def test_random_forward_and_adjoint(self):
        dev = self.dev
        extents = [12, 9, 6]
        coefs, strides, tables, _, primal, dual = random_problem(self.rng, extents, 4, 20000, 4)
        kvs = [np.sort(self.rng.uniform(-3, 3, e + 1)).astype(np.float32) for e in extents]
        xw = np.stack([self.rng.uniform(kv[0], kv[-1], 20000) for kv in kvs], 1).astype(np.float32)
        axes = [gsvk.upload_axis(dev, kv) for kv in kvs]
        tpb = upload_tpb(dev, coefs, strides, tables)
        n = len(xw)

        xe = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(xw), xe)
        si = dev.zeros((n,), np.int32)
        bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
        gsvk.histogram(axes, xe, si, bo)
        xs = dev.zeros(xw.shape, gsvk.ENCODED)
        gsvk.permute(xe, xs, si)
        x_enc = xe.numpy()

        # forward
        P, Ds, D = dev.tensor(primal), dev.zeros(dual.shape), dev.zeros(dual.shape)
        gsvk.evaluate(tpb, xs, P, Ds, accumulate=True)
        gsvk.permute(Ds, D, si, inverse=True)
        want = expected(coefs, strides, tables, x_enc, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), want), 2e-5)

        # adjoint: permute dual into sort order, no inverse afterwards
        Dd, Dds, Pa = dev.tensor(dual), dev.zeros(dual.shape), dev.zeros(primal.shape)
        gsvk.permute(Dd, Dds, si)
        gsvk.spread(tpb, xs, Pa, Dds)
        want = expected(coefs, strides, tables, x_enc, primal, dual, True)
        self.assertLess(rel_err(Pa.numpy(), want), 2e-5)


def through(plan, tpb, P, D, adjoint=False, accumulate=True):
    """One tpb on the plan's sorted positions with ``D`` in the caller's
    order: permute D in, evaluate or spread on x_sorted, permute back."""
    dev = plan.device
    Ds = dev.empty(D.shape)
    gsvk.permute(D, Ds, plan.sample_indices)
    if adjoint:
        gsvk.spread(tpb, plan.x_sorted, P, Ds, accumulate=accumulate)
        return
    gsvk.evaluate(tpb, plan.x_sorted, P, Ds, accumulate=accumulate)
    gsvk.permute(Ds, D, plan.sample_indices, inverse=True)


class SortPlanTests(unittest.TestCase):
    """gsvk.sort_plan: sort once; gathers and scatters on x_sorted, with
    per-sample tensors permuted in and out (through())."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(21)

    def problem(self, extents, n, nch):
        coefs, strides, tables, _, primal, dual = random_problem(self.rng, extents, 4, n, nch)
        kvs = [np.sort(self.rng.uniform(-2, 2, e + 1)).astype(np.float32) for e in extents]
        xw = np.stack([self.rng.uniform(kv[0], kv[-1], n) for kv in kvs], 1).astype(np.float32)
        axes = [gsvk.upload_axis(self.dev, kv) for kv in kvs]
        x_enc = oracle_encode(kvs, xw)
        return coefs, strides, tables, primal, dual, axes, xw, x_enc

    def test_masked_rows_kept(self):
        """NaN world coordinates mask their samples: interpolating on the
        sorted positions writes nothing to their dual rows, accumulate=False
        included."""
        dev = self.dev
        coefs, strides, tables, primal, dual, axes, xw, x_enc = self.problem([9, 7], 3000, 3)
        xw[::17, 1] = np.nan
        x_enc = oracle_encode([np.asarray(a.kv.numpy()) for a in axes], xw)
        tpb = upload_tpb(dev, coefs, strides, tables)
        plan = gsvk.sort_plan(axes, dev.tensor(xw))
        P = dev.tensor(primal)
        want = expected(coefs, strides, tables, x_enc, primal, dual, False)
        for accumulate in (True, False):
            with self.subTest(accumulate=accumulate):
                through(plan, tpb, P, dev.tensor(np.full_like(dual, 7.0)))
                D = dev.tensor(dual)
                through(plan, tpb, P, D, accumulate=accumulate)
                got = D.numpy()
                np.testing.assert_array_equal(got[::17], dual[::17])
                self.assertLess(rel_err(got, want + dual if accumulate
                                        else overwritten(want, dual, x_enc)), 2e-5)

    def test_forward_and_adjoint(self):
        dev = self.dev
        for extents in ([30], [9, 7], [6, 5, 4]):
            coefs, strides, tables, primal, dual, axes, xw, x_enc = self.problem(extents, 5000, 3)
            tpb = upload_tpb(dev, coefs, strides, tables)
            plan = gsvk.sort_plan(axes, dev.tensor(xw))
            P = dev.tensor(primal)
            want_f = expected(coefs, strides, tables, x_enc, primal, dual, False)
            want_a = expected(coefs, strides, tables, x_enc, primal, dual, True)
            for accumulate in (True, False):
                with self.subTest(ndim=len(extents), accumulate=accumulate):
                    D = dev.tensor(dual)
                    through(plan, tpb, P, D, accumulate=accumulate)
                    self.assertLess(rel_err(D.numpy(), want_f + dual if accumulate else want_f),
                                    TOL)
                    G = dev.tensor(primal)
                    through(plan, tpb, G, dev.tensor(dual), adjoint=True, accumulate=accumulate)
                    self.assertLess(rel_err(G.numpy(), want_a + primal if accumulate else want_a),
                                    TOL)

    def test_encoded_positions(self):
        """sort_plan and update take positions already encoded (copied) as
        well as world coordinates: the same sort."""
        dev = self.dev
        _, _, _, _, _, axes, xw, _ = self.problem([9, 7], 3000, 1)
        world = gsvk.sort_plan(axes, dev.tensor(xw))
        enc = dev.tensor(world.x_encoded.numpy())
        plan = gsvk.sort_plan(axes, enc)
        self.assertIsNot(plan.x_encoded, enc)
        for field in ('interval', 'frac'):
            np.testing.assert_array_equal(plan.x_encoded.numpy()[field], enc.numpy()[field])
        np.testing.assert_array_equal(plan.bucket_offsets.numpy(), world.bucket_offsets.numpy())
        keys = ref.bucket_keys([a.kv.numpy() for a in axes], plan.x_sorted.numpy())
        self.assertTrue((np.diff(keys) >= 0).all())
        xw2 = xw[::-1].copy()
        world.update(dev.tensor(xw2))
        plan.update(world.x_encoded)
        for field in ('interval', 'frac'):
            np.testing.assert_array_equal(plan.x_encoded.numpy()[field],
                                          world.x_encoded.numpy()[field])
        np.testing.assert_array_equal(plan.bucket_offsets.numpy(), world.bucket_offsets.numpy())

    def test_update_and_sorted_space_residual(self):
        """New positions through update(); the README's sorted-space residual
        recipe (r = A p - b and g = Aᵀ r without leaving sort order)."""
        dev = self.dev
        coefs, strides, tables, primal, dual, axes, xw, _ = self.problem([10, 8], 4000, 2)
        tpb = upload_tpb(dev, coefs, strides, tables)
        Xw = dev.tensor(xw)
        plan = gsvk.sort_plan(axes, Xw)
        kvs = [a.kv.numpy() for a in axes]
        xw2 = np.stack([self.rng.uniform(kv[0], kv[-1], 4000) for kv in kvs], 1).astype(np.float32)
        Xw.write(xw2)
        plan.update(Xw)
        x_enc = oracle_encode(kvs, xw2)
        b = dual
        r_s = dev.empty(b.shape)
        gsvk.permute(dev.tensor(-b), r_s, plan.sample_indices)   # -b, sorted
        gsvk.evaluate(tpb, plan.x_sorted, dev.tensor(primal), r_s, accumulate=True)    # r = A p - b, sorted
        g = dev.zeros(primal.shape)
        gsvk.spread(tpb, plan.x_sorted, g, r_s)       # g = Aᵀ r
        r = expected(coefs, strides, tables, x_enc, primal, b, False) - b
        want = expected(coefs, strides, tables, x_enc, primal, r, True)
        self.assertLess(rel_err(g.numpy(), want), 1e-4)

    def test_validation(self):
        dev = self.dev
        axes = [gsvk.upload_axis(dev, np.arange(5, dtype=np.float32))]
        with self.assertRaises(gsvk.InvalidError):
            gsvk.sort_plan(axes, dev.zeros((10, 2)))
        plan = gsvk.sort_plan(axes, dev.zeros((10, 1)))
        with self.assertRaises(gsvk.InvalidError):
            plan.update(dev.zeros((9, 1)))


if __name__ == '__main__':
    unittest.main()
