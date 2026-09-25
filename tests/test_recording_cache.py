"""Recording-cache and variant-cache behaviour, observed through existing
kernel state (no production counters): a recording is one call to
gsvk.kernel._begin from Kernel.apply; the variant count is
len(kernel_for(dev).apply_slot.variants)."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import gsvk
import gsvk.kernel as K
from tests.common import device_under_test, expected, random_problem, rel_err, upload_tpb


def recordings(fn) -> int:
    with mock.patch.object(K, '_begin', wraps=K._begin) as m:
        fn()
    return m.call_count


class RecordingCacheHits(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(11)
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 500, 3)
        self.tpb = upload_tpb(self.dev, coefs, strides, tables)
        self.X, self.P = self.dev.tensor(x), self.dev.tensor(primal)
        self.D = self.dev.zeros(dual.shape)
        self.problem = (coefs, strides, tables, x, primal, dual)

    def run_n(self, n, D=None):
        for _ in range(n):
            gsvk.apply(self.tpb, self.X, self.P, D or self.D)

    def test_steady_state_resubmits(self):
        """Fresh tensors: at most one recording per ring slot, then pure resubmits."""
        self.assertLessEqual(recordings(lambda: self.run_n(3 * K.RING_SIZE + 1)), K.RING_SIZE)
        self.assertEqual(recordings(lambda: self.run_n(3 * K.RING_SIZE)), 0)

    def test_new_dual_rerecords_one_slot(self):
        self.run_n(K.RING_SIZE)
        D2 = self.dev.zeros(self.D.shape)
        self.assertEqual(recordings(lambda: self.run_n(1, D2)), 1)

    def test_wait_idle_keeps_recordings(self):
        self.run_n(K.RING_SIZE)
        gsvk.wait_idle(self.dev)
        self.assertEqual(recordings(lambda: self.run_n(K.RING_SIZE)), 0)

    def test_free_after_wait_idle_is_safe(self):
        """Recordings that outlive wait_idle may reference freed tensors;
        the uid key must force a re-record and correct results."""
        coefs, strides, tables, x, primal, dual = self.problem
        self.run_n(K.RING_SIZE)
        gsvk.wait_idle(self.dev)
        self.D.free()
        self.P.free()
        self.P = self.dev.tensor(primal)
        D = self.dev.zeros(dual.shape)
        n = recordings(lambda: self.run_n(2 * K.RING_SIZE, D))
        self.assertTrue(1 <= n <= K.RING_SIZE, n)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), 2 * K.RING_SIZE * want), 2e-5)


class VariantCount(unittest.TestCase):
    """n_samples / n_channels ride the meta UBO (TUNING §1.8, §1.9): they
    must not add pipeline variants within one MAX_CACHED_CH tier."""

    def test_forward_variants_bounded(self):
        dev = device_under_test()
        rng = np.random.default_rng(3)
        coefs, strides, tables, *_ = random_problem(rng, [6, 5], 4, 10, 1)
        tpb = upload_tpb(dev, coefs, strides, tables)
        variants = K.kernel_for(dev).apply_slot.variants
        before = None
        for n_samples in (100, 257, 1001):
            for nch in (1, 2, 3, 4):   # one MAX_CACHED_CH tier
                x = rng.uniform(0, 5, (n_samples, 2)).astype(np.float32)
                P = dev.zeros((6, 5, nch))
                gsvk.apply(tpb, dev.tensor(x), P, dev.zeros((n_samples, nch)))
                if before is None:
                    before = len(variants)
        self.assertEqual(len(variants), before)


if __name__ == '__main__':
    unittest.main()
