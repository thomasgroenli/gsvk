"""Env-knob paths. Knobs are cached per process, so each case runs in a
fresh interpreter via run_isolated()."""

from __future__ import annotations

import os
import tempfile
import unittest

from common import run_isolated

# A small end-to-end check shared by the knob cases: forward + adjoint on
# a 2-D problem against the oracle; prints OK or raises.
PROBE = '''
import os, numpy as np, gsvk
from common import random_problem, upload_tpb, expected, rel_err, test_device
dev = test_device()
rng = np.random.default_rng(0)
coefs, strides, tables, x, primal, dual = random_problem(rng, [6, 5], 4, 4000, 4)
tpb = upload_tpb(dev, coefs, strides, tables)
X = dev.tensor(x)
D = dev.zeros(dual.shape)
gsvk.apply(tpb, X, dev.tensor(primal), D)
P = dev.zeros(primal.shape)
gsvk.apply(tpb, X, P, dev.tensor(dual), adjoint=True)
gsvk.wait_idle()
assert rel_err(D.numpy(), expected(coefs, strides, tables, x, primal, dual, False)) < 2e-5
assert rel_err(P.numpy(), expected(coefs, strides, tables, x, primal, dual, True)) < 2e-5
print('OK')
'''

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))


def probe(env, extra=''):
    code = f'import sys; sys.path.insert(0, {TESTS_DIR!r})\n' + PROBE + extra
    return run_isolated(code, env)


class Knobs(unittest.TestCase):
    def assertProbe(self, env, extra=''):
        r = probe(env, extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('OK', r.stdout)
        return r

    def test_tuning_overrides(self):
        for env in ({'GS_VK_TUNED_TILE_K': '4'}, {'GS_VK_TUNED_WG_SIZE': '128'},
                    {'GS_VK_TUNED_MAX_CACHED_CH': '2', 'GS_VK_TUNED_MAX_REGISTER_CH': '1'},
                    {'GS_VK_TUNED_MAX_REGISTER_CH': '0'}, {'GS_VK_TUNED_MAX_WGS': '3'},
                    {'GS_VK_TUNED_SMEM_CAP': '4096'}, {'GS_VK_TUNED_CA_MAX_NCH': '100000'},
                    {'GS_VK_TUNED_CA_MAX_NCH': '0'}):
            with self.subTest(env=env):
                self.assertProbe(env)

    def test_fallbacks(self):
        for env in ({'GS_VK_TUNED_FORCE_CAS': '1'}, {'GS_VK_TUNED_FORCE_NO_SUBGROUP': '1'},
                    {'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'}):
            with self.subTest(env=env):
                self.assertProbe(env)

    def test_no_push_descriptor_disables_encode(self):
        extra = '''
axes = [gsvk.upload_axis(dev, np.arange(5, dtype=np.float32))]
try:
    gsvk.encode(axes, dev.zeros((3, 1)), dev.zeros((3, 1)))
except NotImplementedError:
    print('NOENCODE')
'''
        r = self.assertProbe({'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'}, extra)
        self.assertIn('NOENCODE', r.stdout)

    def test_async(self):
        extra = '''
D2 = dev.zeros(dual.shape)
for _ in range(9):
    gsvk.apply(tpb, X, dev.tensor(primal), D2)
gsvk.wait_idle()
assert rel_err(D2.numpy(), 9 * expected(coefs, strides, tables, x, primal, dual, False)) < 2e-5
print('ASYNC')
'''
        r = self.assertProbe({'GS_VK_TUNED_ASYNC': '1'}, extra)
        self.assertIn('ASYNC', r.stdout)

    def test_debug_timestamps(self):
        r = self.assertProbe({'GS_VK_TUNED_DEBUG': '1'})
        # Devices without timestamp support print nothing; don't fail there.
        if 'GPU=' not in r.stderr:
            self.skipTest('device exposes no timestamp support')

    def test_perf_query_is_harmless(self):
        self.assertProbe({'GS_VK_TUNED_PERF': '1'})

    def test_pipeline_disk_cache(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertProbe({'GS_VK_TUNED_CACHE_DIR': d})
            files = os.listdir(d)
            self.assertEqual(len(files), 1, files)
            self.assertTrue(files[0].startswith('gs_vk_pipeline_cache_v'))
            self.assertProbe({'GS_VK_TUNED_CACHE_DIR': d})  # reload the blob


if __name__ == '__main__':
    unittest.main()
