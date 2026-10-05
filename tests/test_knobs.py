"""Env-knob paths. Knobs are read once per process (functools.cache), so
each in-process case sets the env, clears the knob caches and drops the
device's kernel (some knobs are read when it is built). One subprocess
case keeps the read-once / atexit-save contract honest."""

from __future__ import annotations

import contextlib
import io
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import gsvk
import gsvk._abi
import gsvk._kernel
import gsvk._pipeline
from gsvk import knobs
from tests.common import (device_under_test, expected, knob_env, random_problem, rel_err,
                          reset_knobs, run_isolated, upload_tpb)


class Knobs(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()

    def knob_env(self, env):
        return knob_env(self.dev, env)

    def probe(self):
        dev = self.dev
        rng = np.random.default_rng(0)
        coefs, strides, tables, x, primal, dual = random_problem(rng, [6, 5], 4, 4000, 4)
        tpb = upload_tpb(dev, coefs, strides, tables)
        X = dev.tensor(x)
        D = dev.zeros(dual.shape)
        gsvk.apply(tpb, X, dev.tensor(primal), D)
        P = dev.zeros(primal.shape)
        gsvk.apply(tpb, X, P, dev.tensor(dual), adjoint=True)
        gsvk.wait_idle()
        self.assertLess(rel_err(D.numpy(), expected(coefs, strides, tables, x, primal, dual, False)), 2e-5)
        self.assertLess(rel_err(P.numpy(), expected(coefs, strides, tables, x, primal, dual, True)), 2e-5)
        return tpb, X, coefs, strides, tables, x, primal, dual

    def test_tuning_overrides(self):
        for env in ({'GS_VK_TUNED_TILE_K': '4'}, {'GS_VK_TUNED_WG_SIZE': '128'},
                    {'GS_VK_TUNED_MAX_CACHED_CH': '2', 'GS_VK_TUNED_MAX_REGISTER_CH': '1'},
                    {'GS_VK_TUNED_MAX_REGISTER_CH': '0'}, {'GS_VK_TUNED_MAX_WGS': '3'},
                    {'GS_VK_TUNED_SMEM_CAP': '4096'}, {'GS_VK_TUNED_CA_MAX_NCH': '100000'},
                    {'GS_VK_TUNED_CA_MAX_NCH': '0'}, {'GS_VK_TUNED_CA_MAX_CHANGE': '1'},
                    {'GS_VK_TUNED_GROUP_REDUCE': '0', 'GS_VK_TUNED_CA_MAX_CHANGE': '1'},
                    {'GS_VK_TUNED_COALESCE_DUAL': '1'}, {'GS_VK_TUNED_COALESCE_DUAL': '0'},
                    {'GS_VK_TUNED_RESIDENCY': '1', 'GS_VK_TUNED_CA_MAX_NCH': '0'},
                    {'GS_VK_TUNED_RESIDENCY': '2', 'GS_VK_TUNED_L2_BYTES': '1'}):
            with self.subTest(env=env), self.knob_env(env):
                self.probe()

    def test_dim0_cache_policy(self):
        f = knobs.dim0_cache       # (ndim, order0, combo_split0, tile_k, adjoint, max_cached_ch)
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_DIM0_CACHE', None)      # defaults, whatever the caller set
            reset_knobs()
            try:
                self.assertEqual(f(1, 4, 1, 2, False, 4), 0)   # 1D: each factor is evaluated once
                self.assertEqual(f(3, 4, 1, 1, False, 16), 4)
                self.assertEqual(f(3, 4, 2, 1, False, 16), 2)  # combo split: this lane's share
                self.assertEqual(f(3, 4, 1, 1, True, 8), 4)
                self.assertEqual(f(3, 4, 1, 1, True, 16), 0)   # adjoint, 16-channel chunks
                self.assertEqual(f(2, 12, 1, 2, False, 4), 0)  # more than DIM0_CACHE_MAX
            finally:
                reset_knobs()
        with self.knob_env({'GS_VK_TUNED_DIM0_CACHE': '1'}):
            self.assertEqual(f(3, 4, 1, 1, True, 16), 4)
        with self.knob_env({'GS_VK_TUNED_DIM0_CACHE': '0'}):
            self.assertEqual(f(3, 4, 1, 1, False, 4), 0)

    def test_tile_k_policy(self):
        f = knobs.tile_k_value     # (ndim, grouped_scatter, n_channels, samples_per_cell, span)
        dense = 65                 # past a K=2 subgroup's default span, 2 x 32
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_TILE_K', None)
            reset_knobs()
            try:
                self.assertEqual([f(d) for d in (1, 2, 3, 4)], [2, 2, 1, 1])
                self.assertEqual([f(d, True, 4, dense) for d in (1, 2, 3, 4)], [2, 2, 2, 2])
                # Sparser, a K=2 subgroup spans too many cells: K=1 in every ndim.
                self.assertEqual([f(d, True, 4, dense - 1) for d in (1, 2, 3, 4)], [1, 1, 1, 1])
                # The span follows the subgroup: 64-lane subgroups span 128 samples.
                self.assertEqual((f(3, True, 4, 100, 2 * 32), f(3, True, 4, 100, 2 * 64)), (2, 1))
                m = knobs.GROUPED_TILE_K2_FEW_CH_MAX_NDIM
                self.assertEqual([f(d, True, 4, dense) for d in (m, m + 1, 32)], [2, 1, 1])
                self.assertEqual([f(d, True, 5, dense) for d in (m + 1, 32)], [2, 2])
                self.assertEqual(f(32, False, 32, dense), 1)
            finally:
                reset_knobs()
        with self.knob_env({'GS_VK_TUNED_TILE_K': '3'}):
            self.assertEqual(f(4, True, 4, 1.0), 3)

    def test_cluster_add_policy(self):
        f = knobs.cluster_add_default   # (n_channels, change_rate, grouped, subgroup)
        thr = knobs.CA_MAX_CHANGE_RATE
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_CA_MAX_CHANGE', None)
            reset_knobs()
            try:
                self.assertEqual((f(4, thr, True), f(4, thr + 0.01, True)), (1, 0))
                self.assertEqual((f(4, 0.0, True), f(4, 1.0, True)), (1, 0))   # sorted dense; random
                # Sorted uniform input at 0.5 samples per cell sits at the threshold.
                self.assertAlmostEqual(thr, (1 - math.exp(-0.5)) / 0.5, places=2)
                self.assertEqual((f(4, 1 / 64, True, 64), f(4, 1 / 32, True, 64)), (1, 0))
                p = knobs.CA_MAX_CHANGE_RATE_PLAIN
                self.assertEqual((f(4, p), f(4, p * 1.01)), (1, 0))
                self.assertEqual(f(257, 0.0, True), 0)
            finally:
                reset_knobs()
        for env, want in (('1', (1, 1)), ('0.5', (1, 0)), ('0', (0, 0))):
            with self.subTest(env=env), self.knob_env({'GS_VK_TUNED_CA_MAX_CHANGE': env}):
                self.assertEqual((f(4, 0.4, True), f(4, 0.6, True)), want)

    def test_runs_policy(self):
        f = knobs.runs_scatter   # (cluster_add, grouped, tile_k, samples_per_cell, subgroup)
        self.assertEqual([f(1, True, 1, s, 32) for s in (0.5, 32, 33)], [1, 1, 0])
        self.assertEqual(f(1, True, 1, 16, 8), 0)      # past an 8-lane subgroup's worth
        self.assertEqual((f(0, True, 1, 4, 32), f(1, False, 1, 4, 32), f(1, True, 2, 4, 32)),
                         (0, 0, 0))

    def test_max_workgroups_policy(self):
        """The device's limit, or GS_VK_TUNED_MAX_WGS below it."""
        f = knobs.max_workgroups    # (device_max)
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_MAX_WGS', None)
            reset_knobs()
            try:
                self.assertEqual(f(2 ** 31 - 1), 2 ** 31 - 1)
                self.assertEqual(f(65535), 65535)
            finally:
                reset_knobs()
        with self.knob_env({'GS_VK_TUNED_MAX_WGS': '3'}):
            self.assertEqual((f(2 ** 31 - 1), f(2)), (3, 2))

    def test_adjoint_residency_policy(self):
        f = knobs.adjoint_residency   # (working_set {k: bytes}, stencil, l2, per_lane)
        mib = 1 << 20
        steps = knobs.residency_steps(96)
        self.assertEqual(steps, (1, 2, 3, 4, 6, 8, 12))
        self.assertEqual(knobs.residency_steps(64)[-1], 16)
        ws = {k: k * mib for k in steps}                  # 1 MiB per workgroup per SM
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_RESIDENCY', None)
            reset_knobs()
            try:
                self.assertEqual(f(ws, 64, 6 * mib, False), 6)     # the most that fits L2
                self.assertEqual(f(ws, 64, 100 * mib, False), 0)   # all fit: the natural grid
                self.assertEqual(f(ws, 64, mib // 2, False), 1)    # none fit: the fewest
                # A bigger stencil tolerates more: 256 combos, L2 x 4 ** 0.25.
                self.assertEqual(f(ws, 256, 6 * mib, False), 8)
                # Per-lane atomics take at most PER_LANE_MAX_WGS_PER_SM once capped.
                self.assertEqual(f(ws, 64, 11 * mib, True), knobs.PER_LANE_MAX_WGS_PER_SM)
                self.assertEqual(f(ws, 64, 100 * mib, True), 0)
                self.assertEqual(knobs.l2_bytes('NVIDIA GeForce RTX 3090'), 6 * mib)
                self.assertEqual(knobs.l2_bytes('llvmpipe (LLVM 21.1.8, 256 bits)'), 0)
            finally:
                reset_knobs()
        with self.knob_env({'GS_VK_TUNED_RESIDENCY': '2'}):
            self.assertEqual(f(ws, 64, 6 * mib, False), 2)
        with self.knob_env({'GS_VK_TUNED_RESIDENCY': '0'}):
            self.assertEqual(f(ws, 64, 6 * mib, False), 0)       # the natural grid
        with self.knob_env({'GS_VK_TUNED_L2_BYTES': str(64 * mib)}):
            self.assertEqual(knobs.l2_bytes('llvmpipe'), 64 * mib)

    def test_full_subgroups_policy(self):
        f = knobs.full_subgroups   # (wg_size, subgroup_size, cluster_add, grouped)
        self.assertEqual(f(96, 32, 1, True), 1)
        self.assertEqual(f(48, 32, 1, True), 0)    # a partial last subgroup
        self.assertEqual(f(96, 32, 0, True), 0)    # no grouped scatter to specialize
        self.assertEqual(f(96, 32, 1, False), 0)
        self.assertEqual(f(96, 4, 1, True), 0)     # too narrow for the two-cell tree
        self.assertEqual(f(64, 64, 1, True), 1)

    def test_fallbacks(self):
        for env in ({'GS_VK_TUNED_FORCE_CAS': '1'}, {'GS_VK_TUNED_FORCE_NO_SUBGROUP': '1'},
                    {'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'}):
            with self.subTest(env=env), self.knob_env(env):
                self.probe()

    def test_no_subgroup_fallback_module(self):
        """SPIR-V capabilities are module-wide: CLUSTER_ADD=0 alone would still
        load a module declaring GroupNonUniform* on a device without them."""
        with self.knob_env({'GS_VK_TUNED_FORCE_NO_SUBGROUP': '1'}):
            self.probe()
            k = gsvk.kernel.kernel_for(self.dev)
            self.assertTrue(k.adj_slot.name.endswith('_nosg'), k.adj_slot.name)
            for slot in (k.adj_slot, k.fwd_slot):
                self.assertEqual(gsvk._pipeline.required_subgroup_ops(
                    gsvk._pipeline._load_spv(slot.name)), 0)
            ca = gsvk._abi.ADJ_SPEC_FIELDS.index('cluster_add')
            self.assertTrue(all(spec[ca] == 0 for spec in k.adj_slot.variants))

    def test_shared_memory_budget(self):
        """Overrides that need more shared memory than the device has are
        refused before a pipeline is built (MCC=64, WG=256 hung the 3090)."""
        k = gsvk.kernel.kernel_for(self.dev)
        with self.assertRaises(gsvk.InvalidError):
            k._check_apply_resources(dict(max_cached_ch=64, tile_k=2, wg_size=256,
                                          smem_floats=1, max_register_ch=4))
        with self.knob_env({'GS_VK_TUNED_MAX_CACHED_CH': '64', 'GS_VK_TUNED_MAX_REGISTER_CH': '4',
                            'GS_VK_TUNED_WG_SIZE': '256'}):
            with self.assertRaises(gsvk.InvalidError):
                self.probe()

    def test_no_push_descriptor_disables_encode(self):
        with self.knob_env({'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'}):
            self.probe()
            axes = [gsvk.upload_axis(self.dev, np.arange(5, dtype=np.float32))]
            with self.assertRaises(gsvk.UnsupportedError):
                gsvk.encode(axes, self.dev.zeros((3, 1)), self.dev.zeros((3, 1), gsvk.ENCODED))

    def test_async(self):
        with self.knob_env({'GS_VK_TUNED_ASYNC': '1'}):
            tpb, X, coefs, strides, tables, x, primal, dual = self.probe()
            D2 = self.dev.zeros(dual.shape)
            for _ in range(9):
                gsvk.apply(tpb, X, self.dev.tensor(primal), D2)
            gsvk.wait_idle()
            want = 9 * expected(coefs, strides, tables, x, primal, dual, False)
            self.assertLess(rel_err(D2.numpy(), want), 2e-5)

    def test_async_frees_are_reclaimed(self):
        """Under async, tensors freed while work is in flight are destroyed
        as the timeline passes them, not only when the queue fully drains
        (one leaked allocation per iteration before)."""
        with self.knob_env({'GS_VK_TUNED_ASYNC': '1'}):
            dev = self.dev
            tpb, X, *_ , dual = self.probe()
            P = dev.tensor(np.ones((6, 5, 4), np.float32))
            n = gsvk._kernel.APPLY_RECORDINGS  # each call misses: up to n in flight
            for _ in range(10 * n):
                d = dev.empty(dual.shape)
                gsvk.apply(tpb, X, P, d)
                del d
            self.assertLessEqual(len(dev._graveyard), n + 2)
            gsvk.wait_idle()
            self.assertEqual(len(dev._graveyard), 0)

    def test_sync_mode(self):
        """GS_VK_TUNED_ASYNC=0: every kernel call waits for the GPU."""
        with self.knob_env({'GS_VK_TUNED_ASYNC': '0'}):
            tpb, X, *_, primal, dual = self.probe()
            D = self.dev.zeros(dual.shape)
            gsvk.apply(tpb, X, self.dev.tensor(primal), D)
            self.assertEqual(self.dev.completed_value(), self.dev.last_signal)

    def test_wait_modes(self):
        """Every host-wait strategy (timed or polled, any spin budget, with
        and without a long-wait estimate) returns correct results."""
        dev = self.dev
        saved = dev._timed_wait, dev._spin_ns, dev._wait_ema
        with mock.patch.dict(os.environ, {'GS_VK_TUNED_WAIT_MODE': 'poll'}):
            reset_knobs()
            self.assertFalse(dev._probe_timed_wait())
        reset_knobs()
        try:
            with self.knob_env({'GS_VK_TUNED_ASYNC': '0'}):
                for timed in (True, False):
                    for spin in (0, 64_000, 500_000):
                        for ema in (0.0, 5e6):
                            dev._timed_wait, dev._spin_ns, dev._wait_ema = timed, spin, ema
                            with self.subTest(timed=timed, spin=spin, ema=ema):
                                self.probe()
        finally:
            dev._timed_wait, dev._spin_ns, dev._wait_ema = saved

    def test_debug_timestamps(self):
        err = io.StringIO()
        with self.knob_env({'GS_VK_TUNED_DEBUG': '1'}), contextlib.redirect_stderr(err):
            self.probe()
        if 'GPU=' not in err.getvalue():
            self.skipTest('device exposes no timestamp support')

    def test_perf_query_is_harmless(self):
        with self.knob_env({'GS_VK_TUNED_PERF': '1'}), contextlib.redirect_stderr(io.StringIO()):
            self.probe()

    def test_profiled_dispatch_is_the_call(self):
        """GS_VK_TUNED_PERF: when the profiler reports it dispatched the call,
        apply must not dispatch again (it used to accumulate twice). The
        extension is rare, so the profiler is faked."""
        dev = self.dev
        rng = np.random.default_rng(0)
        coefs, strides, tables, x, primal, dual = random_problem(rng, [6], 3, 200, 2)
        tpb = upload_tpb(dev, coefs, strides, tables)
        X, P = dev.tensor(x), dev.tensor(primal)
        k = gsvk.kernel.kernel_for(dev)
        for handled, factor in ((True, 0), (False, 1)):
            with self.subTest(handled=handled):
                D = dev.zeros(dual.shape)
                k.perf = mock.Mock(maybe_profile=mock.Mock(return_value=handled))
                try:
                    gsvk.apply(tpb, X, P, D)
                finally:
                    k.perf = None
                want = factor * expected(coefs, strides, tables, x, primal, dual, False)
                np.testing.assert_allclose(D.numpy(), want, rtol=2e-5, atol=1e-6)

    def test_pipeline_disk_cache(self):
        with tempfile.TemporaryDirectory() as d:
            with self.knob_env({'GS_VK_TUNED_CACHE_DIR': d}):
                self.probe()
            files = os.listdir(d)
            self.assertEqual(len(files), 1, files)
            self.assertTrue(files[0].startswith('gs_vk_pipeline_cache_v'))
            with self.knob_env({'GS_VK_TUNED_CACHE_DIR': d}):
                self.probe()  # reload the blob


class KnobsFreshProcess(unittest.TestCase):
    """Read-once-per-process and the atexit blob save, in a real subprocess."""

    def test_async_and_cache_dir_from_env(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_isolated('''
import numpy as np, gsvk
from gsvk import knobs
from tests.common import device_under_test
assert knobs.async_dispatch()
dev = device_under_test()
t = dev.tensor(np.arange(8, dtype=np.float32))
gsvk.permute(t, dev.zeros((8,)), dev.tensor(np.arange(8, dtype=np.int32)))
print('OK')
''', {'GS_VK_TUNED_ASYNC': '1', 'GS_VK_TUNED_CACHE_DIR': d})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('OK', r.stdout)
            self.assertEqual(len(os.listdir(d)), 1)


if __name__ == '__main__':
    unittest.main()
