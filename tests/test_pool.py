"""The caching tensor allocator (gsvk._pool)."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import _pool
from tests.common import (device_under_test, expected, random_problem, rel_err, run_isolated,
                          upload_tpb)


class _FakeMem:
    pass


class Buddy(unittest.TestCase):
    """Sub-allocator invariants, without a device."""

    def setUp(self):
        pool = _pool.DevicePool.__new__(_pool.DevicePool)
        _pool.DevicePool.__init__(pool, None, 0)
        pool._allocate = lambda size, bits: (_FakeMem(), 0)
        pool._free_memory = lambda mem: None
        self.pool = pool

    def test_ranges_disjoint_aligned_and_merged(self):
        rng = np.random.default_rng(0)
        live = []
        for step in range(4000):
            if live and rng.random() < 0.45:
                self.pool._sub_free(live.pop(int(rng.integers(len(live)))))
                continue
            need = int(rng.integers(1, _pool.SUB_MAX + 1))
            a = self.pool._sub_alloc(need, 1)
            self.assertGreaterEqual(a.size, need)
            self.assertEqual(a.offset % a.size, 0)          # naturally aligned
            live.append(a)
        spans = sorted((a.block, a.offset, a.offset + a.size) for a in live)
        for (b0, _, e0), (b1, s1, _) in zip(spans, spans[1:]):
            self.assertTrue(b0 != b1 or e0 <= s1, 'overlapping ranges')
        for a in live:
            self.pool._sub_free(a)
        # Everything merged back: whole blocks only, at most one kept.
        self.assertTrue(all(not f for f in self.pool._free[:_pool.BLOCK_ORDER]))
        self.assertLessEqual(len(self.pool._free[_pool.BLOCK_ORDER]), 1)

    def test_size_classes(self):
        """Dedicated allocations (above SUB_MAX) waste at most 1/8."""
        for n in (_pool.SUB_MAX + 1, 3 << 20, (5 << 20) - 1, 3 << 24, (1 << 30) + 7):
            c = _pool._size_class(n)
            self.assertGreaterEqual(c, n)
            self.assertLessEqual(c, n + n // 8)


class Pool(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(3)

    def test_contents_across_recycling(self):
        """Mixed sizes, freed and reallocated: every tensor keeps its data."""
        live = {}
        for i in range(300):
            if live and self.rng.random() < 0.4:
                k = list(live)[int(self.rng.integers(len(live)))]
                t, a = live.pop(k)
                np.testing.assert_array_equal(t.numpy(), a)
                t.free()
                continue
            n = int(self.rng.choice([1, 17, 1000, 70000, 300000]))
            a = self.rng.standard_normal(n).astype(np.float32)
            live[i] = (self.dev.tensor(a), a)
        for t, a in live.values():
            np.testing.assert_array_equal(t.numpy(), a)

    def test_recycled_under_queued_work(self):
        """Tensors freed while queued work still writes them, and same-size
        tensors made right after: the new ones hold their own data. (Ranges
        return to the pool only when the graveyard reaps them, since their
        VkBuffers must outlive the command buffers using them; VVL checks
        that part.)"""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [40, 30], 4, 200000, 4)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P = self.dev.tensor(x), self.dev.tensor(primal)
        for _ in range(3):
            D = self.dev.zeros(dual.shape)
            gsvk.interpolate(tpb, X, P, D, accumulate=True)           # queued (async); writes D
            D.free()
            fresh = self.dev.tensor(np.full(dual.shape, 7.0, np.float32))
            np.testing.assert_array_equal(fresh.numpy(), 7.0)
        out = self.dev.zeros(dual.shape)
        gsvk.interpolate(tpb, X, P, out, accumulate=True)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(out.numpy(), want), 2e-5)

    def test_trim(self):
        pool = self.dev._pool
        if pool is None:
            self.skipTest('pool disabled')
        big = [self.dev.zeros((2 << 20,)) for _ in range(3)]    # dedicated (8 MiB each)
        for t in big:
            t.free()
        gsvk.wait_idle(self.dev)
        self.dev.trim()
        self.assertEqual(pool._cached_bytes, 0)
        t = self.dev.tensor(np.arange(10, dtype=np.float32))
        np.testing.assert_array_equal(t.numpy(), np.arange(10))

    def test_disabled(self):
        """GS_VK_TUNED_POOL=0 (read when the device is created): one
        allocation per tensor, as before the pool."""
        r = run_isolated('''
            import numpy as np, gsvk
            from tests.common import device_under_test
            dev = device_under_test()
            assert dev._pool is None
            ts = [dev.tensor(np.full(n, n, np.float32)) for n in (1, 1000, 300000)]
            for t, n in zip(ts, (1, 1000, 300000)):
                assert (t.numpy() == n).all()
            print('ok')
        ''', {'GS_VK_TUNED_POOL': '0'})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)

if __name__ == '__main__':
    unittest.main()
