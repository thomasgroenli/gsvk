"""Adjoint scatter across subgroup shapes.

The grouped (_grp) adjoint classifies each subgroup's samples as one cell,
two cells or mixed, and reduces one- and two-cell groups with shuffle
trees sized by gl_SubgroupSize; partial subgroups and channels outside a
full group of four take per-channel reductions. Sorted input puts most
subgroups in one cell and the rest across one sort boundary, NaN rows
mask lanes inside them, and the channel counts reach the four-channel
trees, leftover channels, the shared-memory tier and the epilogue.
CLUSTER_ADD and the grouped module (a GPU default) are forced on so every
case takes the grouped path, on llvmpipe too.

On the device under test this runs at the default workgroup size and at
WG=48 (a partial last subgroup on 32-lane devices). SG_FULL, the host's
promise of whole subgroups of at least 8 lanes, is also forced on where it
does not hold: the shader must scatter those subgroups per lane.
llvmpipe's subgroup size follows LP_NATIVE_VECTOR_WIDTH (128/256/512 bits
-> 4/8/16 lanes), read once per process, so with an llvmpipe device
present each width runs in a fresh interpreter.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

import gsvk
from gsvk import knobs
from gsvk import _identity
from gsvk._abi import PROG_SPEC_FIELDS
from gsvk.gather import prog_kernel_for
from tests.common import (apply, device_under_test, expected, knob_env, last_variant,
                          random_problem, rel_err, reset_knobs, run_isolated, upload_tpb)

TOL = 2e-5


def scatter_variants(k):
    """The spec tuples the identity scatter (tests.common.apply's adjoint)
    has built on kernel ``k``."""
    return _identity._T._slot(prog_kernel_for(k)).variants

# (ndim, extent, order, n_channels, layout). 'sort': cell-sorted, so most
# subgroups hold one cell and the rest two; 'sparse' is sorted at ~7 samples
# per cell, so most subgroups span three or more cells; 'wrap' adds whole
# periods to coordinates (aliased cells, sorted by the unwrapped key).
# Default GPU tiers are register-only chunks of 4 (<= 4 channels), 8 (ndim
# <= 2) or 16, so 5 and 7 channels run one 8-wide epilogue, 8 one full chunk
# and 17 two full chunks plus a one-channel tail (16 + 1 on CPU devices);
# KNOB_GRID adds shared-memory tiers.
CASES = (
    (1, 50, 4, 4, 'sort'),
    (1, 6, 4, 2, 'sort'),
    (1, 20, 4, 17, 'sort'),
    (2, 9, 3, 4, 'sort'),
    (2, 7, 4, 5, 'sort'),
    (2, 6, 2, 8, 'sort'),
    (3, 5, 2, 4, 'sort'),
    (3, 4, 3, 3, 'sort'),
    (2, 9, 3, 4, 'unsorted'),
    (2, 30, 3, 4, 'sparse'),
    (1, 30, 4, 7, 'wrap'),
)
FORCE_CA = {'GS_VK_TUNED_CA_MAX_CHANGE': '1', 'GS_VK_TUNED_GROUP_REDUCE': '1'}
# Knob shapes beyond the defaults: TILE_K 2 at WG 128 (the largest tile
# CLUSTER_ADD is trusted with) and past it (TILE_K 3-5, WG 256), where NVIDIA
# miscompiles the scatter and the host turns CLUSTER_ADD off; register tiers
# of 0 (shared memory only), 5 (not a multiple of 4), 8 and 16 (several
# four-channel trees); the compare-and-swap scatter.
M, R, T, W = ('GS_VK_TUNED_MAX_CACHED_CH', 'GS_VK_TUNED_MAX_REGISTER_CH',
              'GS_VK_TUNED_TILE_K', 'GS_VK_TUNED_WG_SIZE')
KNOB_GRID = (
    {W: '128', T: '2', M: '16', R: '4'},
    {W: '256', T: '2', M: '16', R: '4'},
    {W: '128', T: '5', M: '8', R: '4'},
    {W: '64', T: '5', M: '8', R: '5'},
    {W: '48', T: '3', M: '16', R: '12'},
    {T: '3', M: '16', R: '8'},
    {M: '16', R: '16'},
    {M: '16', R: '0'},
    {'GS_VK_TUNED_FORCE_CAS': '1'},
)


def sorted_problem(rng, ndim, ext, order, n_channels, n_samples=6000, nan_frac=0.02,
                   layout='sort'):
    """x in the given layout (see CASES) with NaN rows."""
    if layout == 'sparse':
        n_samples = 7 * ext ** ndim
    coefs, strides, tables, x, primal, dual = random_problem(
        rng, [ext] * ndim, order, n_samples, n_channels)
    if layout == 'wrap':
        x['interval'] += rng.integers(-2, 3, x.shape) * ext
    if layout != 'unsorted':
        key = np.zeros(n_samples, np.int64)
        for d in range(ndim):
            key = key * (5 * ext) + x['interval'][:, d].astype(np.int64) + 2 * ext
        x = x[np.argsort(key, kind='stable')]
    rows = rng.choice(n_samples, size=int(n_samples * nan_frac), replace=False)
    x['frac'][rows, rng.integers(0, ndim, len(rows))] = np.nan
    return coefs, strides, tables, x, primal, dual


def run_cases(dev, cases=CASES, before=None) -> list[tuple[tuple, float]]:
    """Every case's relative error against the reference adjoint;
    ``before(case)`` ahead of each."""
    rng = np.random.default_rng(11)
    out = []
    for case in cases:
        if before is not None:
            before(case)
        ndim, ext, order, nch, layout = case
        coefs, strides, tables, x, primal, dual = sorted_problem(
            rng, ndim, ext, order, nch, layout=layout)
        tpb = upload_tpb(dev, coefs, strides, tables)
        p = dev.zeros(primal.shape)
        apply(tpb, dev.tensor(x), p, dev.tensor(dual), adjoint=True)
        out.append((case, rel_err(p.numpy(), expected(coefs, strides, tables, x, primal,
                                                      dual, True))))
    return out


class GroupedAdjoint(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()

    def check(self, env, cases=CASES):
        with knob_env(self.dev, {**FORCE_CA, **env}):
            results = run_cases(self.dev, cases)
            k = gsvk.kernel.kernel_for(self.dev)
            for s in scatter_variants(k):   # forced on, unless the module refuses it
                v = dict(zip(PROG_SPEC_FIELDS, s))
                self.assertEqual(v['cluster_add'], int(k.cluster_add_ok), v)
        for case, err in results:
            with self.subTest(env=env, case=case):
                self.assertLess(err, TOL)
        return k

    def test_default_workgroup(self):
        k = self.check({})
        if k.subgroup_caps_ok and k.group_reduce:
            self.assertTrue(k.scatter_spv_name.endswith('_grp'), k.scatter_spv_name)

    def test_module_default(self):
        """The grouped module is a GPU default; CPU devices keep the plain one."""
        with mock.patch.dict(os.environ):
            os.environ.pop('GS_VK_TUNED_GROUP_REDUCE', None)
            reset_knobs()
            self.assertTrue(knobs.group_reduce('discrete'))
            self.assertFalse(knobs.group_reduce('cpu'))
        reset_knobs()

    def test_partial_subgroups(self):
        """48 lanes: on 32-lane devices the second subgroup is half full."""
        self.check({'GS_VK_TUNED_WG_SIZE': '48'})

    def test_full_subgroups(self):
        """SG_FULL is on for whole subgroups of at least 8 lanes. Forced on
        over partial ones (WG 48 and 20 on 32-lane devices), the shader's
        own check scatters them per lane and stays exact."""
        for wg in (96, 48, 20):
            env = {**FORCE_CA, 'GS_VK_TUNED_WG_SIZE': str(wg)}
            for forced in (False, True):
                with self.subTest(wg=wg, forced=forced), knob_env(self.dev, env), \
                        mock.patch.object(knobs, 'full_subgroups',
                                          (lambda *a: 1) if forced else knobs.full_subgroups):
                    k = gsvk.kernel.kernel_for(self.dev)
                    lanes = k.subgroup_size
                    want = int(forced or (k.group_reduce and k.cluster_add_ok and lanes >= 8
                                          and wg % lanes == 0))
                    for case, err in run_cases(self.dev):
                        with self.subTest(case=case):
                            self.assertLess(err, TOL)
                    for s in scatter_variants(k):
                        self.assertEqual(dict(zip(PROG_SPEC_FIELDS, s))['sg_full'], want)

    def test_plain_module(self):
        k = self.check({'GS_VK_TUNED_GROUP_REDUCE': '0'})
        self.assertFalse(k.scatter_spv_name.endswith('_grp'), k.scatter_spv_name)

    def test_boundary_group_across_slots(self):
        """Three cells in one subgroup: the leader's only sample in slot 1, a
        slot-0 sample on a higher lane. NVIDIA 595.91 once classified this as
        two cells (a stale bool inB[0]) and moved the slot-0 sample."""
        rng = np.random.default_rng(3)
        ext, order, nch = 30, 4, 7
        coefs = [rng.standard_normal((ext, order, order)).astype(np.float32)]
        tables = [np.arange(order, dtype=np.int32)[None]]
        for wg in ('96', '64', '128', '48'):
            env = {**FORCE_CA, 'GS_VK_TUNED_WG_SIZE': wg, 'GS_VK_TUNED_TILE_K': '2'}
            with self.subTest(wg=wg), knob_env(self.dev, env):
                lanes = gsvk.kernel.kernel_for(self.dev).subgroup_size
                w = int(wg)
                if lanes < 4 or lanes > w:
                    continue
                xf = np.full((2 * w, 1), np.nan)
                xf[w + lanes - 3] = -55.19   # leader: slot 1, cell -56
                xf[w + lanes - 2] = -54.79   # slot 1, cell -55
                xf[lanes - 1] = -57.45       # slot 0, highest lane, cell -58
                x = gsvk.pack_encoded(xf)
                dual = rng.standard_normal((2 * w, nch)).astype(np.float32)
                primal = np.zeros((ext, nch), np.float32)
                tpb = upload_tpb(self.dev, coefs, [1], tables)
                p = self.dev.zeros(primal.shape)
                apply(tpb, self.dev.tensor(x), p, self.dev.tensor(dual), adjoint=True)
                want = expected(coefs, [1], tables, x, primal, dual, True)
                self.assertLess(rel_err(p.numpy(), want), TOL)

    def test_runs(self):
        """GRP_RUNS: a sorted group spanning three or more cells (TILE_K 1)
        scatters one atomic per run of equal cells, summed by a segmented
        scan. From about one cell per lane to a few runs per subgroup;
        register-only, channel-tail and shared-memory tiers; NaN rows (an
        invalid lane is a run of its own); unsorted and wrapped input (runs
        of one lane); both modules."""
        rng = np.random.default_rng(12)
        # (ndim, extent, order, n_channels, samples per cell, layout)
        cases = [(1, 900, 4, 4, 1, 'sort'), (1, 400, 3, 5, 3, 'sort'), (2, 30, 4, 4, 8, 'sort'),
                 (2, 24, 2, 17, 20, 'sort'), (3, 9, 3, 4, 6, 'sort'), (3, 8, 4, 7, 3, 'wrap'),
                 (2, 30, 4, 4, 8, 'unsorted'), (4, 5, 2, 4, 5, 'sort')]
        problems = []
        for ndim, ext, order, nch, spc, layout in cases:
            n = spc * ext ** ndim
            problems.append(((ndim, ext, order, nch, spc, layout),
                             sorted_problem(rng, ndim, ext, order, nch, n, layout=layout)))
        for env in ({}, {M: '16', R: '4'}):
            for group in ('1', '0'):
                with knob_env(self.dev, {**FORCE_CA, **env, 'GS_VK_TUNED_GROUP_REDUCE': group}):
                    for case, (coefs, strides, tables, x, primal, dual) in problems:
                        with self.subTest(env=env, group=group, case=case):
                            tpb = upload_tpb(self.dev, coefs, strides, tables)
                            p = self.dev.zeros(primal.shape)
                            apply(tpb, self.dev.tensor(x), p, self.dev.tensor(dual),
                                  adjoint=True)
                            k = gsvk.kernel.kernel_for(self.dev)
                            if k.group_reduce and case[4] <= 2 * k.subgroup_size:
                                # K=1 up to a K=2 subgroup's span: GRP_RUNS applies
                                self.assertEqual(last_variant(self.dev)['tile_k'], 1)
                            want = expected(coefs, strides, tables, x, primal, dual, True)
                            self.assertLess(rel_err(p.numpy(), want), TOL)

    def test_adjacent_samples(self):
        """With CLUSTER_ADD a lane's TILE_K samples are adjacent, so K=2
        groups from about 64 samples per cell: 1D-3D at 70-110 per cell,
        sorted, with NaN rows and a channel tail; K=3 and 5 forced too."""
        rng = np.random.default_rng(13)
        problems = [((ndim, ext, nch), sorted_problem(rng, ndim, ext, 4, nch, n))
                    for ndim, ext, nch, n in ((1, 300, 4, 30000), (2, 20, 5, 30000),
                                              (3, 7, 9, 30000))]
        for tk in (None, '3', '5'):
            env = {**FORCE_CA, **({T: tk} if tk else {})}
            with knob_env(self.dev, env):
                for case, (coefs, strides, tables, x, primal, dual) in problems:
                    with self.subTest(tile_k=tk, case=case):
                        tpb = upload_tpb(self.dev, coefs, strides, tables)
                        p = self.dev.zeros(primal.shape)
                        apply(tpb, self.dev.tensor(x), p, self.dev.tensor(dual), adjoint=True)
                        v = last_variant(self.dev)
                        if tk is None and gsvk.kernel.kernel_for(self.dev).group_reduce:
                            self.assertEqual(v['tile_k'], 2)
                        want = expected(coefs, strides, tables, x, primal, dual, True)
                        self.assertLess(rel_err(p.numpy(), want), TOL)

    def test_order_one_dims(self):
        """Order-1 dims are folded as they load, and the classification
        compares them through their combined offset. Six active cells, so
        most subgroups are grouped; within a cell the order-1 intervals are
        random: dims of extent 1 wrap them all to one offset (one group),
        the extent-3 dim keeps three apart (a classification that ignored
        it scatters to the leader's addresses). Order-1 dims first in the
        caller's order, so the dim sort moves them; NaN rows; TILE_K 1 and
        2, both modules."""
        rng = np.random.default_rng(8)
        orders, extents, nch, n = (1, 3, 1, 2, 1), (1, 6, 3, 5, 1), 5, 6000
        coefs = [rng.standard_normal((e, o, 3)).astype(np.float32) for o, e in zip(orders, extents)]
        tables = [np.arange(o, dtype=np.int32)[None] for o in orders]
        strides = [1] * len(orders)
        x = np.empty((n, len(orders)), gsvk.ENCODED)
        x['interval'] = np.stack([rng.integers(-3, 2 * e + 3, n) for e in extents], 1)
        x['interval'][:, 1] = rng.integers(-1, 2, n)    # six active cells, so most
        x['interval'][:, 3] = rng.integers(0, 2, n)     # subgroups hold one or two
        x['frac'] = rng.uniform(0, 1, x.shape)
        x = x[np.lexsort((x['interval'][:, 3], x['interval'][:, 1]))]
        x['frac'][rng.choice(n, 90, replace=False), rng.integers(0, len(orders), 90)] = np.nan
        dual = rng.standard_normal((n, nch)).astype(np.float32)
        primal = np.zeros((*extents, nch), np.float32)
        want = expected(coefs, strides, tables, x, primal, dual, True)
        for tk in ('1', '2'):
            for group in ('1', '0'):
                env = {**FORCE_CA, 'GS_VK_TUNED_TILE_K': tk, 'GS_VK_TUNED_GROUP_REDUCE': group}
                with self.subTest(tile_k=tk, group=group), knob_env(self.dev, env):
                    tpb = upload_tpb(self.dev, coefs, strides, tables)
                    p = self.dev.zeros(primal.shape)
                    apply(tpb, self.dev.tensor(x), p, self.dev.tensor(dual), adjoint=True)
                    self.assertEqual(last_variant(self.dev)['nact'], 2)
                    self.assertLess(rel_err(p.numpy(), want), TOL)

    def test_knob_grid(self):
        """Both modules across non-default workgroup, TILE_K and tier shapes."""
        cases = [CASES[i] for i in (2, 4, 7, 9, 10)]
        for env in KNOB_GRID:
            for group in ('1', '0'):
                self.check({**env, 'GS_VK_TUNED_GROUP_REDUCE': group}, cases)

    def test_knob_grid_dim0_cache(self):
        """The dim-0 factor cache forced on at the largest trusted tile
        (TILE_K 2, WG 128), 8- and 16-channel chunks. Its per-sample arrays
        live across the scatter; with some combo-loop shapes NVIDIA 595 got
        the grouped scatter wrong here (2D 'sparse', TUNING §2.5)."""
        cases = [CASES[i] for i in (2, 4, 7, 9, 10)]
        for env in ({W: '128', T: '2', M: '16', R: '4'}, {W: '128', T: '2', M: '8', R: '8'}):
            for group in ('1', '0'):
                self.check({**env, 'GS_VK_TUNED_GROUP_REDUCE': group,
                            'GS_VK_TUNED_DIM0_CACHE': '1'}, cases)


_WORKER = '''
import os
import gsvk
from tests.common import device_under_test
from tests.test_subgroups import run_cases
dev = device_under_test()
print('S', gsvk.kernel.kernel_for(dev).subgroup_size, flush=True)

def run(*tag):   # 'C' before each case: a driver abort shows where it was
    for case, err in run_cases(dev, before=lambda c: print('C', *c, *tag, flush=True)):
        print('E', *case, err, *tag, flush=True)

run()
if os.environ.get('PARTIAL'):   # 20 lanes: a partial last subgroup at 8 and 16 lanes
    from tests.common import knob_env
    from tests.test_subgroups import FORCE_CA
    with knob_env(dev, {**FORCE_CA, 'GS_VK_TUNED_WG_SIZE': '20'}):
        run('wg20')
from unittest import mock   # SG_FULL forced on: 4 lanes are too narrow for it
from gsvk import knobs
with mock.patch.object(knobs, 'full_subgroups', lambda *a: 1):
    run('sg_full')
'''


class LlvmpipeWidths(unittest.TestCase):
    """Subgroup sizes 4, 8 and 16 on llvmpipe (it defaults to 8)."""

    def test_widths(self):
        lp = [i for i, name, _ in gsvk.devices() if 'llvmpipe' in name]
        if not lp:
            self.skipTest('no llvmpipe device')
        for bits, lanes in ((128, 4), (256, 8), (512, 16)):
            env = {**FORCE_CA, 'LP_NATIVE_VECTOR_WIDTH': str(bits),
                   'GSVK_TEST_DEVICE': str(lp[0]), 'PARTIAL': '1' if bits > 128 else ''}
            with self.subTest(width=bits):
                r = run_isolated(_WORKER, env)
                self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr)
                lines = [ln.split() for ln in r.stdout.splitlines()]
                self.assertIn(['S', str(lanes)], lines)
                for ln in lines:
                    if ln[0] == 'E':
                        self.assertLess(float(ln[6]), TOL, ln)


if __name__ == '__main__':
    unittest.main()
