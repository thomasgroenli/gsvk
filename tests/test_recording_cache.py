"""Recording-cache and variant-cache behaviour, observed through existing
kernel state (no production counters): a recording is one call to
gsvk._ring._begin from RingSlot.begin (the gather / scatter ring); the
variant count is the identity forward's pipeline variants."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import gsvk
import gsvk._kernel as K
from gsvk._progkernel import PROG_RECORDINGS
import gsvk._ring as R
from tests.common import device_under_test, expected, random_problem, rel_err, upload_tpb


def recordings(fn) -> int:
    with mock.patch.object(R, '_begin', wraps=R._begin) as m:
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
            gsvk.interpolate(self.tpb, self.X, self.P, D or self.D, accumulate=True)

    def test_steady_state_resubmits(self):
        """Fresh tensors: at most one recording per ring slot, then pure resubmits."""
        self.assertLessEqual(recordings(lambda: self.run_n(3 * PROG_RECORDINGS + 1)), PROG_RECORDINGS)
        self.assertEqual(recordings(lambda: self.run_n(3 * PROG_RECORDINGS)), 0)

    def test_new_dual_rerecords_one_slot(self):
        self.run_n(PROG_RECORDINGS)
        D2 = self.dev.zeros(self.D.shape)
        self.assertEqual(recordings(lambda: self.run_n(1, D2)), 1)

    def test_wait_idle_keeps_recordings(self):
        self.run_n(PROG_RECORDINGS)
        gsvk.wait_idle(self.dev)
        self.assertEqual(recordings(lambda: self.run_n(PROG_RECORDINGS)), 0)

    def test_free_after_wait_idle_is_safe(self):
        """Recordings that outlive wait_idle may reference freed tensors;
        the uid key must force a re-record and correct results."""
        coefs, strides, tables, x, primal, dual = self.problem
        self.run_n(PROG_RECORDINGS)
        gsvk.wait_idle(self.dev)
        self.D.free()
        self.P.free()
        self.P = self.dev.tensor(primal)
        D = self.dev.zeros(dual.shape)
        n = recordings(lambda: self.run_n(2 * PROG_RECORDINGS, D))
        self.assertTrue(1 <= n <= PROG_RECORDINGS, n)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), 2 * PROG_RECORDINGS * want), 2e-5)


    def test_period_five_pattern_hits(self):
        """A call pattern cycling through 5 signatures re-recorded every call
        with a round-robin ring of 4; the key-indexed cache holds it."""
        duals = [self.dev.zeros(self.D.shape) for _ in range(5)]
        self.run_all(duals)   # one recording per signature
        self.assertEqual(recordings(lambda: [self.run_all(duals) for _ in range(3)]), 0)

    def test_concat_refilled_only_on_change(self):
        """ndim > 1 concatenates the per-dim bases once; the fill is resubmitted
        only when a source tensor is written (used to run on every call)."""
        dev = self.dev
        fills = []
        real = type(dev)._enqueue

        def spy(self_, cmd, op, *a, **kw):
            if op.endswith('concat fill'):
                fills.append(op)
            return real(self_, cmd, op, *a, **kw)
        coefs, strides, tables, x, primal, dual = self.problem
        with mock.patch.object(type(dev), '_enqueue', spy):
            self.run_n(6)
            self.assertEqual(len(fills), 1)
            new = coefs[0] * 2
            self.tpb[0].pieces.write(new)
            self.run_n(3)
            self.assertEqual(len(fills), 2)
        self.D.zero()
        self.run_n(1)
        want = expected([new] + coefs[1:], strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(self.D.numpy(), want), 2e-5)

    def test_mutable_inputs_are_seen(self):
        """Cached calls (validated preparation, recording, concat) must follow
        every mutable input with the same tensors: Basis1D.stride and
        in-place writes to a table."""
        dev = self.dev
        rng = np.random.default_rng(5)
        for ndim in (1, 2):
            coefs, strides, tables, x, primal, dual = random_problem(
                rng, [5, 4][:ndim], 3, 300, 2,
                tables=[np.array([[0, 1, 2], [2, 0, 1]], np.int32) for _ in range(ndim)])
            tpb = upload_tpb(dev, coefs, strides, tables)
            X, P, D = dev.tensor(x), dev.tensor(primal), dev.zeros(dual.shape)
            for step, change in enumerate(('stride', 'table', 'stride', 'none')):
                if change == 'stride':
                    tpb[0].stride = strides[0] = (2, -1)[step // 2]
                elif change == 'table':
                    tables[0] = tables[0][::-1].copy()
                    tpb[0].table.write(tables[0])
                D.zero()
                gsvk.interpolate(tpb, X, P, D, accumulate=True)
                want = expected(coefs, strides, tables, x, primal, dual, False)
                with self.subTest(ndim=ndim, step=step, change=change):
                    self.assertLess(rel_err(D.numpy(), want), 2e-5)

    def run_all(self, duals):
        for d in duals:
            gsvk.interpolate(self.tpb, self.X, self.P, d, accumulate=True)

    def test_sort_iteration_replays(self):
        """encode -> histogram -> permute -> interpolate -> inverse permute, repeated with
        the same tensors, records nothing after the first iteration."""
        dev = self.dev
        if K.kernel_for(dev).push_descriptor is None:
            self.skipTest('encode family needs VK_KHR_push_descriptor')
        axes = [gsvk.upload_axis(dev, np.linspace(0, 1, n + 1, dtype=np.float32)) for n in (6, 5)]
        xw = dev.tensor(self.rng.uniform(0, 1, (500, 2)).astype(np.float32))
        xe, xs = dev.zeros((500, 2), gsvk.ENCODED), dev.zeros((500, 2), gsvk.ENCODED)
        si = dev.zeros((500,), np.int32)
        bo = dev.zeros((gsvk.bucket_count(axes) + 1,), np.int32)
        ds, d = dev.zeros(self.D.shape), dev.zeros(self.D.shape)

        def iteration():
            gsvk.encode(axes, xw, xe)
            gsvk.histogram(axes, xe, si, bo)
            gsvk.permute(xe, xs, si)
            gsvk.interpolate(self.tpb, xs, self.P, ds, accumulate=True)
            gsvk.permute(ds, d, si, inverse=True)
        iteration()
        self.assertEqual(recordings(lambda: [iteration() for _ in range(3)]), 0)


class VariantCount(unittest.TestCase):
    """n_samples / n_channels ride the meta UBO (TUNING §1.8, §1.9): they
    must not add pipeline variants within one MAX_CACHED_CH tier."""

    def test_forward_variants_bounded(self):
        dev = device_under_test()
        rng = np.random.default_rng(3)
        coefs, strides, tables, *_ = random_problem(rng, [6, 5], 4, 10, 1)
        tpb = upload_tpb(dev, coefs, strides, tables)
        from gsvk import identity
        from gsvk._progkernel import prog_kernel_for
        variants = identity._ADD._slot(prog_kernel_for(K.kernel_for(dev))).variants
        before = None
        for n_samples in (100, 257, 1001):
            for nch in (1, 2, 3, 4):   # one MAX_CACHED_CH tier
                x = gsvk.pack_encoded(rng.uniform(0, 5, (n_samples, 2)))
                P = dev.zeros((6, 5, nch))
                gsvk.interpolate(tpb, dev.tensor(x), P, dev.zeros((n_samples, nch)), accumulate=True)
                if before is None:
                    before = len(variants)
        self.assertEqual(len(variants), before)


if __name__ == '__main__':
    unittest.main()
