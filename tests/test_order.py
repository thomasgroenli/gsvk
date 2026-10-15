"""gsvk.order_stats: sample order statistics (docs/ORDER.md)."""

from __future__ import annotations

import itertools
import threading
import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import apply, device_under_test, knob_env, upload_tpb


def encoded(intervals, rng, nan_every=0):
    x = np.empty(intervals.shape, gsvk.ENCODED)
    x['interval'] = intervals
    x['frac'] = rng.uniform(0, 1, intervals.shape)
    if nan_every:
        x['frac'][::nan_every, 0] = np.nan
    return x


def row_major_sort(intervals, extents):
    key = np.zeros(len(intervals), np.int64)
    for d, e in enumerate(extents):
        key = key * e + np.mod(intervals[:, d], e)
    return intervals[np.argsort(key, kind='stable')]


class OrderStats(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(11)

    def basis(self, extents, orders, strides=None, periods=None):
        """Bases with random tables (entries may be negative or past the
        extent) where a period > 1 is given, identity tables otherwise."""
        strides = strides or [1] * len(extents)
        periods = periods or [1] * len(extents)
        tables = []
        for e, o, tp in zip(extents, orders, periods):
            tables.append(np.arange(o, dtype=np.int32)[None] if tp == 1
                          else self.rng.integers(-3, e + 3, (tp, o)).astype(np.int32))
        coefs = [np.ones((e, o, 1), np.float32) for e, o in zip(extents, orders)]
        return coefs, strides, tables

    def compare(self, x, extents, primal_extents, orders, strides, tables, windows, starts):
        coefs = [np.ones((e, o, 1), np.float32) for e, o in zip(extents, orders)]
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        got = gsvk.order_stats(tpb, self.dev.tensor(x), primal_extents, windows, starts)
        want = ref.order_stats(x, strides, tables, primal_extents, windows, starts)
        self.assertEqual((got.n_samples, got.pairs, got.changes, got.windows, got.starts),
                         (want.n_samples, want.pairs, want.changes, want.windows, want.starts))
        np.testing.assert_array_equal(got.distinct, want.distinct)
        np.testing.assert_array_equal(got.working_set, want.working_set)
        return got

    def test_against_reference(self):
        """Device equals the host reference: 1-4 and 6 dims, mixed orders
        (order-1 dims too), strides 1 / 2 / -1, random tables with periods
        2-3, primal extents above and below the interval counts, intervals
        outside them, NaN rows, sorted and unsorted, windows longer than the
        samples."""
        cases = [
            ((40,), (40,), (4,), None, None),
            ((9, 7), (12, 7), (4, 2), [2, 1], None),
            ((8, 6, 5), (8, 6, 5), (4, 4, 1), [1, -1, 1], [1, 3, 1]),
            ((6, 5, 4, 3), (7, 5, 4, 2), (3, 4, 2, 1), [1, 1, 2, 1], [2, 1, 1, 1]),
            ((3, 3, 2, 3, 2, 3), (3, 3, 2, 3, 2, 3), (2, 2, 2, 1, 2, 1), None, None),
        ]
        for (extents, pext, orders, strides, periods), srt, n in itertools.product(
                cases, (True, False), (1, 2, 700)):
            with self.subTest(extents=extents, sorted=srt, n=n):
                iv = self.rng.integers(-2, 1, (n, len(extents))) * np.array(extents) \
                    + self.rng.integers(0, extents, (n, len(extents)))
                if srt:
                    iv = row_major_sort(iv, extents)
                _, st, tb = self.basis(extents, orders, strides, periods)
                self.compare(encoded(iv.astype(np.int32), self.rng, 29), extents, pext,
                             orders, st, tb, (1, 7, 64, 250, 1000), 3)

    def test_working_set_is_what_the_adjoint_writes(self):
        """WS(L) counts exactly the primal cells the adjoint writes from the
        window's samples: all-ones coefficients, dual 1 on the window and 0
        elsewhere, so a primal cell is nonzero iff some sample's stencil
        touches it. Strides, tables and wraps as dim_factor addresses them."""
        for extents, pext, orders, strides, periods in (
                ((30, 20), (30, 20), (4, 4), None, None),
                ((9, 7, 5), (12, 7, 5), (4, 3, 2), [2, -1, 1], [1, 2, 1])):
            coefs, st, tb = self.basis(extents, orders, strides, periods)
            n = 3000
            iv = row_major_sort(self.rng.integers(-1, 2, (n, len(extents))) * np.array(extents)
                                + self.rng.integers(0, extents, (n, len(extents))), extents)
            x = encoded(iv.astype(np.int32), self.rng, 41)
            tpb = upload_tpb(self.dev, coefs, st, tb)
            X = self.dev.tensor(x)
            got = gsvk.order_stats(tpb, X, pext, (100, 900), starts=1)
            start = got.starts[0]
            for j, length in enumerate(got.windows):
                with self.subTest(extents=extents, window=length):
                    dual = np.zeros((n, 2), np.float32)
                    dual[start:start + length] = 1
                    P = self.dev.zeros(pext + (2,))
                    apply(tpb, X, P, self.dev.tensor(dual), adjoint=True)
                    touched = int((P.numpy() != 0).any(axis=-1).sum())
                    self.assertEqual(got.working_set[0, j], touched)

    def test_count_does_not_determine_working_set(self):
        """Two cells next to each other and two apart touch 5 and 8 primal
        cells at order 4: the same D, different WS (docs/ORDER.md §3)."""
        _, st, tb = self.basis((20,), (4,))
        for cells, ws in (((0, 1), 5), ((0, 10), 8)):
            x = encoded(np.array(cells, np.int32)[:, None], self.rng)
            got = self.compare(x, (20,), (20,), (4,), st, tb, (2,), 1)
            self.assertEqual((got.distinct[0, 0], got.working_set[0, 0]), (2, ws))

    def test_sorted_against_random_order(self):
        """The same samples: sorting lowers the change rate, the distinct
        cells per window and the working set."""
        extents = (16, 16, 16)
        iv = self.rng.integers(0, 16, (40000, 3)).astype(np.int32)
        _, st, tb = self.basis(extents, (4, 4, 4))
        tpb = upload_tpb(self.dev, [np.ones((16, 4, 1), np.float32)] * 3, st, tb)
        windows = (96, 96 * 8, 96 * 64)
        s = gsvk.order_stats(tpb, self.dev.tensor(encoded(row_major_sort(iv, extents), self.rng)),
                             extents, windows)
        r = gsvk.order_stats(tpb, self.dev.tensor(encoded(iv, self.rng)), extents, windows)
        self.assertLess(s.change_rate, 0.2)
        self.assertGreater(r.change_rate, 0.99)
        self.assertTrue((s.mean_distinct < r.mean_distinct).all())
        self.assertTrue((s.mean_working_set < r.mean_working_set).all())
        # WS within the bounds of docs/ORDER.md §3: at most the primal, at
        # most D disjoint stencils, at least one stencil per window.
        for st_ in (s, r):
            self.assertTrue((st_.working_set <= np.minimum(16 ** 3, 64 * st_.distinct)).all())
            self.assertTrue((st_.working_set >= 64).all())

    def test_without_push_descriptors(self):
        """Without VK_KHR_push_descriptor order_stats is unsupported, as every
        kernel (gsvk.reference.order_stats is the host fallback)."""
        extents, orders = (8, 6, 5), (4, 4, 1)
        iv = row_major_sort(self.rng.integers(0, 8, (700, 3)) % np.array(extents), extents)
        _, st, tb = self.basis(extents, orders, [1, -1, 1], [1, 3, 1])
        with knob_env(self.dev, {'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'}):
            self.assertIsNone(gsvk.kernel.kernel_for(self.dev).push_descriptor)
            tpb = upload_tpb(self.dev, [np.ones((e, o, 1), np.float32)
                                        for e, o in zip(extents, orders)], st, tb)
            X = self.dev.tensor(encoded(iv.astype(np.int32), self.rng, 29))
            with self.assertRaises(gsvk.UnsupportedError):
                gsvk.order_stats(tpb, X, extents, (1, 7, 64))

    def test_with_concurrent_transfers(self):
        """order_stats runs under the device lock and makes no Tensor
        transfer, which takes the transfer lock first: with one, a thread
        uploading at the same time deadlocked against it."""
        extents = (16, 16)
        _, st, tb = self.basis(extents, (4, 4))
        tpb = upload_tpb(self.dev, [np.ones((16, 4, 1), np.float32)] * 2, st, tb)
        X = self.dev.tensor(encoded(self.rng.integers(0, 16, (5000, 2)).astype(np.int32),
                                    self.rng))
        stop, errors = threading.Event(), []

        def upload():
            try:
                while not stop.is_set():
                    self.dev.tensor(np.ones(4096, np.float32)).numpy()
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)

        def measure():
            try:
                for _ in range(50):
                    gsvk.order_stats(tpb, X, extents, (96, 960))
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=upload, daemon=True) for _ in range(2)]
        threads.append(threading.Thread(target=measure, daemon=True))
        for t in threads:
            t.start()
        threads[-1].join(60)
        stop.set()
        for t in threads[:-1]:
            t.join(60)
        self.assertFalse(any(t.is_alive() for t in threads), 'deadlocked')
        self.assertEqual(errors, [])

    def test_adjoint_with_long_tables(self):
        """An adjoint whose tables' periods make Π table_period × extent pass
        int32 (here 2·65536 per dim, 2 dims): prepare's order statistics have
        no windows and no key map, so the key count is not written (it
        overflowed the int32 meta, as a transfer with full-period tables did)."""
        dev, rng = self.dev, self.rng
        period = 65536
        tables = [rng.integers(0, 2, (period, 2)).astype(np.int32) for _ in range(2)]
        coefs = [rng.standard_normal((1, 2, 1)).astype(np.float32) for _ in range(2)]
        x = np.zeros((500, 2), gsvk.ENCODED)
        x['interval'] = rng.integers(0, period, (500, 2))
        dual = rng.standard_normal((500, 3)).astype(np.float32)
        tpb = upload_tpb(dev, coefs, [0, 0], tables)
        primal = dev.zeros((2, 2, 3))
        apply(tpb, dev.tensor(x), primal, dev.tensor(dual), adjoint=True)
        want = ref.apply(coefs, [0, 0], tables, x, np.zeros((2, 2, 3), np.float32), dual, True)
        np.testing.assert_allclose(primal.numpy(), want, rtol=1e-5, atol=1e-4)

    def test_validation(self):
        _, st, tb = self.basis((8,), (4,))
        tpb = upload_tpb(self.dev, [np.ones((8, 4, 1), np.float32)], st, tb)
        X = self.dev.tensor(encoded(np.zeros((10, 1), np.int32), self.rng))
        for windows in ((), (4, 4), (8, 4), (0, 4), tuple(range(1, 18))):
            with self.subTest(windows=windows), self.assertRaises(gsvk.InvalidError):
                gsvk.order_stats(tpb, X, (8,), windows)
        with self.assertRaises(gsvk.ShapeError):
            gsvk.order_stats(tpb, X, (), (4,))
        with self.assertRaises(gsvk.NdimError):
            gsvk.order_stats(tpb * 2, X, (8, 8), (4,))
        with self.assertRaises(gsvk.InvalidError):
            gsvk.order_stats(tpb, self.dev.zeros((10, 1)), (8,), (4,))


if __name__ == '__main__':
    unittest.main()
