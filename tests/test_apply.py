"""apply(): the C apply_cases golden tests plus randomized oracle comparisons."""

from __future__ import annotations

import contextlib
import importlib
import itertools
import unittest
from unittest import mock

import numpy as np
import volkano as vk

import gsvk
import gsvk._kernel
from tests.common import (device_under_test, expected, knob_env, overwritten, random_problem,
                          rel_err, tent_coefficients, upload_tpb)

TOL = 2e-5


class GoldenCases(unittest.TestCase):
    """Port of gs/tests/common/apply_cases.c (tent basis, 4 intervals)."""

    def setUp(self):
        self.dev = device_under_test()
        self.x = self.dev.tensor(gsvk.pack_encoded([[0.5], [1.5], [2.5], [3.5]]))

    def forward(self, basis, primal):
        p = self.dev.tensor(np.asarray(primal, np.float32).reshape(-1, 1))
        d = self.dev.zeros((4, 1))
        gsvk.apply([basis], self.x, p, d)
        return d.numpy()[:, 0]

    def test_forward(self):
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        np.testing.assert_allclose(self.forward(b, [10, 20, 30, 40]), [15, 25, 35, 25], rtol=1e-6)

    def test_adjoint(self):
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        p = self.dev.zeros((4, 1))
        d = self.dev.tensor(np.ones((4, 1), np.float32))
        gsvk.apply([b], self.x, p, d, adjoint=True)
        # Each sample splits 0.5/0.5 between its two cells; every cell gets 1.
        np.testing.assert_allclose(p.numpy()[:, 0], [1, 1, 1, 1], rtol=1e-6)

    def test_cardinal(self):
        """coef_period = 1: one row of pieces shared by every interval."""
        b = gsvk.upload_basis(self.dev, tent_coefficients(1))
        np.testing.assert_allclose(self.forward(b, [10, 20, 30, 40]), [15, 25, 35, 25], rtol=1e-6)

    def test_dg(self):
        """stride = order, primal extent = intervals * order."""
        b = gsvk.upload_basis(self.dev, tent_coefficients(4), stride=2)
        np.testing.assert_allclose(self.forward(b, [10 * (k + 1) for k in range(8)]),
                                   [15, 35, 55, 75], rtol=1e-6)

    def test_textbook(self):
        """Negative table offsets: textbook N_c labeling, table = [[-1, 0]]."""
        b = gsvk.upload_basis(self.dev, tent_coefficients(4), table=[[-1, 0]])
        np.testing.assert_allclose(self.forward(b, [10, 20, 30, 40]), [25, 15, 25, 35], rtol=1e-6)

    def test_accumulates(self):
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        p = self.dev.tensor(np.array([[10], [20], [30], [40]], np.float32))
        d = self.dev.tensor(np.full((4, 1), 100, np.float32))
        gsvk.apply([b], self.x, p, d)
        np.testing.assert_allclose(d.numpy()[:, 0], [115, 125, 135, 125], rtol=1e-6)

    def test_overwrite(self):
        """accumulate=False replaces the output instead of adding to it."""
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        p = self.dev.tensor(np.array([[10], [20], [30], [40]], np.float32))
        d = self.dev.tensor(np.full((4, 1), 100, np.float32))
        for _ in range(2):
            gsvk.apply([b], self.x, p, d, accumulate=False)
            np.testing.assert_allclose(d.numpy()[:, 0], [15, 25, 35, 25], rtol=1e-6)
        dual = self.dev.tensor(np.ones((4, 1), np.float32))
        for _ in range(2):
            gsvk.apply([b], self.x, p, dual, adjoint=True, accumulate=False)
            np.testing.assert_allclose(p.numpy()[:, 0], [1, 1, 1, 1], rtol=1e-6)
        # A NaN sample is masked: nothing is written for it, so its row keeps
        # what it held.
        x = self.dev.tensor(gsvk.pack_encoded([[0.5], [np.nan], [2.5], [3.5]]))
        pp = self.dev.tensor(np.array([[10], [20], [30], [40]], np.float32))
        d = self.dev.tensor(np.full((4, 1), 100, np.float32))
        gsvk.apply([b], x, pp, d, accumulate=False)
        np.testing.assert_allclose(d.numpy()[:, 0], [15, 100, 35, 25], rtol=1e-6)

    def test_nan_skips_sample(self):
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        x = self.dev.tensor(gsvk.pack_encoded([[0.5], [np.nan], [2.5], [3.5]]))
        p = self.dev.tensor(np.array([[10], [20], [30], [40]], np.float32))
        d = self.dev.zeros((4, 1))
        gsvk.apply([b], x, p, d)
        np.testing.assert_allclose(d.numpy()[:, 0], [15, 0, 35, 25], rtol=1e-6)


class Validation(unittest.TestCase):
    """Error classes stand in for the C validator's status codes."""

    def setUp(self):
        self.dev = dev = device_under_test()
        self.b = gsvk.upload_basis(dev, tent_coefficients(4))
        self.x = dev.zeros((4, 1), gsvk.ENCODED)
        self.p = dev.zeros((4, 1))
        self.d = dev.zeros((4, 1))

    def test_ok(self):
        gsvk.apply([self.b], self.x, self.p, self.d)

    def test_fast_validator_is_a_subset(self):
        """The fast validator accepts nothing the detailed one rejects."""
        from gsvk import validate as V
        dev, b = self.dev, self.b
        freed = dev.zeros((4, 1))
        freed.free()
        enc = gsvk.ENCODED
        mismatched = gsvk.Basis1D(dev.tensor(tent_coefficients(4)), 1,
                                  dev.tensor(np.zeros((1, 3), np.int32)))  # width 3 != order 2
        bad = {
            'x dtype': ([b], dev.zeros((4, 1), np.int32), self.p, self.d),
            'x float32': ([b], dev.zeros((4, 1)), self.p, self.d),
            'x ndim': ([b], dev.zeros((4,), enc), self.p, self.d),
            'x width': ([b], dev.zeros((4, 2), enc), self.p, self.d),
            'rows': ([b], self.x, self.p, dev.zeros((5, 1))),
            'channels': ([b], self.x, dev.zeros((4, 2)), self.d),
            'primal rank': ([b], self.x, dev.zeros((4,)), self.d),
            'freed dual': ([b], self.x, self.p, freed),
            'empty tpb': ([], self.x, self.p, self.d),
            'table width': ([mismatched], self.x, self.p, self.d),
            'second basis': ([b, mismatched], dev.zeros((4, 2), enc), dev.zeros((4, 4, 1)),
                             self.d),
            'not a tensor': ([b], np.zeros((4, 1), np.float32), self.p, self.d),
            'combos': self.orders_call([4] * 15 + [2]),
        }
        for name, args in bad.items():
            with self.subTest(name):
                with self.assertRaises(gsvk.GsError):
                    V._validate_apply_inputs_detailed(*args)
                try:
                    fast = V._apply_fast(*args)
                except Exception:
                    fast = None
                self.assertIsNone(fast)
        limit = dev.max_ssbo_bytes
        dev.max_ssbo_bytes = 8
        try:
            self.assertIsNone(V._apply_fast([b], self.x, self.p, self.d))
        finally:
            dev.max_ssbo_bytes = limit
        self.assertIs(V._apply_fast([b], self.x, self.p, self.d), dev)

    def test_empty_tpb(self):
        with self.assertRaises(gsvk.NdimError):
            gsvk.apply([], self.x, self.p, self.d)

    def test_primal_rank(self):
        with self.assertRaises(gsvk.NdimError):
            gsvk.apply([self.b], self.x, self.dev.zeros((4,)), self.d)

    def test_sample_count_mismatch(self):
        with self.assertRaises(gsvk.ShapeError):
            gsvk.apply([self.b], self.dev.zeros((5, 1), gsvk.ENCODED), self.p, self.d)

    def test_x_width(self):
        with self.assertRaises(gsvk.ShapeError):
            gsvk.apply([self.b], self.dev.zeros((4, 2), gsvk.ENCODED), self.p, self.d)

    def test_channel_mismatch(self):
        with self.assertRaises(gsvk.ShapeError):
            gsvk.apply([self.b], self.x, self.dev.zeros((4, 2)), self.d)

    def test_table_width(self):
        bad = gsvk.upload_basis(self.dev, tent_coefficients(4), table=[[0, 1, 2]])
        with self.assertRaises(gsvk.ShapeError):
            gsvk.apply([bad], self.x, self.p, self.d)

    def test_dtype(self):
        for dt in (np.int32, np.float32):   # float32: genspline's interval + frac
            with self.assertRaises(gsvk.InvalidError):
                gsvk.apply([self.b], self.dev.zeros((4, 1), dt), self.p, self.d)

    def test_freed(self):
        x = self.dev.zeros((4, 1), gsvk.ENCODED)
        x.free()
        with self.assertRaises(gsvk.InvalidError):
            gsvk.apply([self.b], x, self.p, self.d)

    def test_too_many_dims(self):
        tpb = [self.b] * (gsvk.MAX_NDIM + 1)
        with self.assertRaises(gsvk.NdimError):
            gsvk.apply(tpb, self.x, self.p, self.d)

    def orders_call(self, orders):
        """Apply arguments with one basis per order, on a one-cell primal."""
        dev, n = self.dev, len(orders)
        tpb = [gsvk.upload_basis(dev, np.ones((1, o, 1), np.float32)) for o in orders]
        return tpb, dev.zeros((4, n), gsvk.ENCODED), dev.zeros((1,) * n + (1,)), self.d

    def test_combo_count(self):
        """Π order, the combos per sample, is an int32 on the device: 2^30
        passes, 2^31 is refused (it overflowed the meta)."""
        from gsvk import validate as V
        fits = self.orders_call([4] * 15 + [1])
        self.assertIs(V._apply_fast(*fits), self.dev)
        self.assertIs(V._validate_apply_inputs_detailed(*fits), self.dev)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.apply(*self.orders_call([4] * 15 + [2]))


class Randomized(unittest.TestCase):
    """GPU vs gsvk.reference across ndim, order, channel tiers and addressing."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(1234)

    def check(self, extents, order, n_samples, n_channels, **kw):
        coefs, strides, tables, x, primal, dual = random_problem(
            self.rng, extents, order, n_samples, n_channels, **kw)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X = self.dev.tensor(x)
        for adjoint in (False, True):
            with self.subTest(extents=extents, order=order, n_channels=n_channels,
                              adjoint=adjoint, **{k: str(v) for k, v in kw.items()}):
                if adjoint:
                    out, other = self.dev.zeros(primal.shape), self.dev.tensor(dual)
                    gsvk.apply(tpb, X, out, other, adjoint=True)
                else:
                    other, out = self.dev.tensor(primal), self.dev.zeros(dual.shape)
                    gsvk.apply(tpb, X, other, out)
                want = expected(coefs, strides, tables, x, primal, dual, adjoint)
                self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_wide_forward_rows(self):
        """Forward at 16-40 channels (a staged, coalesced write-back on GPUs):
        NaN rows keep their dual (accumulate and overwrite), a partial last
        chunk of rows, a channel tail."""
        for ndim, n_channels in ((1, 16), (1, 40), (2, 17), (3, 33)):
            coefs, strides, tables, x, primal, dual = random_problem(
                self.rng, [9, 7, 5][:ndim], 4, 2999, n_channels)
            x['frac'][self.rng.choice(len(x), 60, replace=False), 0] = np.nan
            tpb = upload_tpb(self.dev, coefs, strides, tables)
            X, P = self.dev.tensor(x), self.dev.tensor(primal)
            for accumulate in (True, False):
                with self.subTest(ndim=ndim, n_channels=n_channels, accumulate=accumulate):
                    D = self.dev.tensor(dual)
                    gsvk.apply(tpb, X, P, D, accumulate=accumulate)
                    want = expected(coefs, strides, tables, x, primal, dual, False)
                    want = want + dual if accumulate else overwritten(want, dual, x)
                    self.assertLess(rel_err(D.numpy(), want), TOL)

    def test_chunk_split(self):
        """Channel chunks across gl_WorkGroupID.y: forced y of 1-3 moves the
        tail chunk between workgroup rows; both directions, overwrite too."""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [9, 7], 3, 700, 37)
        x['frac'][::41, 1] = np.nan
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X = self.dev.tensor(x)
        for split in ('1', '2', '3'):
            with self.subTest(split=split), knob_env(self.dev, {'GS_VK_TUNED_CHUNK_SPLIT': split}):
                for accumulate in (True, False):
                    D = self.dev.tensor(dual)
                    gsvk.apply(tpb, X, self.dev.tensor(primal), D, accumulate=accumulate)
                    want = expected(coefs, strides, tables, x, primal, dual, False)
                    self.assertLess(rel_err(D.numpy(), want + dual if accumulate
                                            else overwritten(want, dual, x)), TOL)
                    P = self.dev.tensor(primal)
                    gsvk.apply(tpb, X, P, self.dev.tensor(dual), adjoint=True, accumulate=accumulate)
                    want = expected(coefs, strides, tables, x, primal, dual, True)
                    self.assertLess(rel_err(P.numpy(), want + primal if accumulate else want), TOL)

    def test_residency(self):
        """The adjoint's residency from the measured working set: a one-byte
        L2 leaves one workgroup per SM (x times y), which take every chunk
        from the queue, and the result stays exact with CLUSTER_ADD on or
        off and with the samples sorted or not. An SM count is stood in so
        any device takes the path; 40 channels give three channel chunks over
        y."""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [9, 7], 3, 3001, 40)
        x['frac'][::53, 0] = np.nan
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        order = np.lexsort((x['interval'][:, 1], x['interval'][:, 0]))
        want = expected(coefs, strides, tables, x, primal, dual, True)
        want_sorted = expected(coefs, strides, tables, x[order], primal, dual[order], True)
        for ca, sms, srt in itertools.product(('0', '1'), (5, 1), (False, True)):
            env = {'GS_VK_TUNED_L2_BYTES': '1', 'GS_VK_TUNED_CA_MAX_NCH': '0' if ca == '0' else '100'}
            xs, ds = (x[order], dual[order]) if srt else (x, dual)
            with self.subTest(cluster_add=ca, sms=sms, sorted=srt), knob_env(self.dev, env), \
                    mock.patch.object(self.dev, 'sm_count', sms):
                P = self.dev.tensor(primal)
                gsvk.apply(tpb, self.dev.tensor(xs), P, self.dev.tensor(ds), adjoint=True,
                           accumulate=False)
                k = gsvk._kernel.kernel_for(self.dev)
                preps = [p for p in k.preps.values() if p.adjoint]
                self.assertEqual(len(preps), 1)
                gx, gy = preps[0].groups
                self.assertLessEqual(gx * gy, max(sms, gy))
                self.assertEqual(k.last_apply_variant['queue'], 1)
                self.assertLess(rel_err(P.numpy(), want_sorted if srt else want), TOL)

    def test_queue(self):
        """The chunk queue in both directions: grids capped below the chunks
        (GS_VK_TUNED_RESIDENCY over a stand-in SM count) take every chunk
        from it, one counter per grid row; exact with channel chunks over y
        and NaN rows."""
        for extents, order, nch in (([40], 4, 4), ([9, 7], 3, 40), ([6, 5, 4], 4, 5)):
            coefs, strides, tables, x, primal, dual = random_problem(self.rng, extents, order, 5001, nch)
            x['frac'][::31, 0] = np.nan
            tpb, X = upload_tpb(self.dev, coefs, strides, tables), self.dev.tensor(x)
            for adjoint, sms in itertools.product((False, True), (1, 7)):
                with self.subTest(extents=extents, adjoint=adjoint, sms=sms), \
                        knob_env(self.dev, {'GS_VK_TUNED_RESIDENCY': '1'}), \
                        mock.patch.object(self.dev, 'sm_count', sms):
                    want = expected(coefs, strides, tables, x, primal, dual, adjoint)
                    out = self.dev.tensor(primal if adjoint else dual)
                    if adjoint:
                        gsvk.apply(tpb, X, out, self.dev.tensor(dual), adjoint=True, accumulate=False)
                    else:
                        gsvk.apply(tpb, X, self.dev.tensor(primal), out, accumulate=False)
                        want = overwritten(want, dual, x)
                    self.assertEqual(gsvk._kernel.kernel_for(self.dev).last_apply_variant['queue'], 1)
                    self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_combo_split(self):
        """Forward with CS = 1..16 invocations per sample (dims 0 and 1 split):
        partial sums meet in the staging tile. Mixed orders, a channel tail,
        NaN rows, accumulate and overwrite."""
        for extents, orders, n_channels in (([9, 7], (4, 4), 5), ([6, 5, 4], (4, 2, 4), 16)):
            coefs, strides, tables, x, primal, dual = random_problem(
                self.rng, extents, 4, 777, n_channels)
            coefs = [c[:, :o] for c, o in zip(coefs, orders)]
            tables = [np.arange(o, dtype=np.int32)[None] for o in orders]
            x['frac'][::23, 0] = np.nan
            tpb = upload_tpb(self.dev, coefs, strides, tables)
            X, P = self.dev.tensor(x), self.dev.tensor(primal)
            want = expected(coefs, strides, tables, x, primal, dual, False)
            for split in ('1', '2', '4', '8', '16'):
                with self.subTest(ndim=len(extents), split=split), \
                        knob_env(self.dev, {'GS_VK_TUNED_COMBO_SPLIT': split}):
                    for accumulate in (True, False):
                        D = self.dev.tensor(dual)
                        gsvk.apply(tpb, X, P, D, accumulate=accumulate)
                        self.assertLess(rel_err(D.numpy(), want + dual if accumulate
                                                else overwritten(want, dual, x)), TOL)

    def test_dim0_cache(self):
        """The dim-0 factor cache (spec constant 17) forced off and on, both
        directions: TILE_K 2 (2D), mixed orders and degrees, NaN rows, and
        16-channel adjoint chunks (off there by default)."""
        for extents, orders, n_channels, degp1 in (([9, 7], (4, 4), 3, None),
                                                   ([6, 5, 4], (3, 4, 2), 17, [2, 4, 3]),
                                                   ([5, 4, 3, 3], (2, 3, 2, 2), 2, None)):
            coefs, strides, tables, x, primal, dual = random_problem(
                self.rng, extents, 4, 1500, n_channels, degp1=degp1)
            coefs = [c[:, :o] for c, o in zip(coefs, orders)]
            tables = [np.arange(o, dtype=np.int32)[None] for o in orders]
            x['frac'][::29, 1] = np.nan
            tpb = upload_tpb(self.dev, coefs, strides, tables)
            X = self.dev.tensor(x)
            for cache in ('0', '1'):
                with self.subTest(ndim=len(extents), cache=cache), \
                        knob_env(self.dev, {'GS_VK_TUNED_DIM0_CACHE': cache}):
                    for adjoint in (False, True):
                        if adjoint:
                            out = self.dev.zeros(primal.shape)
                            gsvk.apply(tpb, X, out, self.dev.tensor(dual), adjoint=True)
                        else:
                            out = self.dev.zeros(dual.shape)
                            gsvk.apply(tpb, X, self.dev.tensor(primal), out)
                        variant = gsvk._kernel.kernel_for(self.dev).last_apply_variant
                        self.assertEqual(variant['dim0_cache'] > 0, cache == '1')
                        want = expected(coefs, strides, tables, x, primal, dual, adjoint)
                        self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_ndim_sweep(self):
        for ndim, order in ((1, 4), (2, 4), (3, 4), (4, 4), (2, 2), (3, 3), (1, 6)):
            self.check([9, 7, 5, 4][:ndim], order, 3001, 4)

    def test_channel_tiers(self):
        # Straddles the channel tiers (4 / 8 / 16 on GPUs) and tail chunks.
        for nch in (1, 3, 4, 5, 16, 17, 64, 70, 300):
            self.check([8, 6], 3, 1500, nch)

    def test_degree_differs_from_order(self):
        self.check([11], 3, 2000, 2, degp1=5)

    def test_dim_order_independent(self):
        """The host runs the dims in descending order of basis order, so a
        problem gets the same pipeline up to x's column map (spec ids 18,
        19, 24-27), and a bit-identical forward, whatever order its axes come in.
        Orders 4 / 2 / 1 with different degrees, in all six axis orders; the
        adjoint against the reference."""
        orders, degp1 = (4, 2, 1), [3, 2, 4]
        coefs, strides, tables, x, primal, dual = random_problem(
            self.rng, [6, 5, 4], 4, 1200, 3, degp1=degp1)
        coefs = [c[:, :o] for c, o in zip(coefs, orders)]
        tables = [np.arange(o, dtype=np.int32)[None] for o in orders]
        x['frac'][::31, 2] = np.nan
        variants, forwards = set(), []
        for perm in itertools.permutations(range(3)):
            with self.subTest(perm=perm):
                pc = [coefs[d] for d in perm]
                ps = [strides[d] for d in perm]
                pt = [tables[d] for d in perm]
                px = np.ascontiguousarray(x[:, perm])
                pp = np.ascontiguousarray(primal.transpose(*perm, 3))
                tpb, X = upload_tpb(self.dev, pc, ps, pt), self.dev.tensor(px)
                D = self.dev.zeros(dual.shape)
                gsvk.apply(tpb, X, self.dev.tensor(pp), D)
                k = gsvk._kernel.kernel_for(self.dev)
                v = dict(k.last_apply_variant)
                self.assertEqual([((v['x_col_0'] >> (5 * d)) & 31) for d in range(3)],
                                 [perm.index(c) for c in (0, 1, 2)])
                variants.add(tuple(sorted((f, x) for f, x in v.items() if not f.startswith('x_col'))))
                forwards.append(D.numpy())
                self.assertLess(rel_err(forwards[-1], expected(pc, ps, pt, px, pp, dual, False)), TOL)
                P = self.dev.zeros(pp.shape)
                gsvk.apply(tpb, X, P, self.dev.tensor(dual), adjoint=True)
                self.assertLess(rel_err(P.numpy(), expected(pc, ps, pt, px, pp, dual, True)), TOL)
        self.assertEqual(len(variants), 1, variants)
        for f in forwards[1:]:
            np.testing.assert_array_equal(f, forwards[0])

    def test_order_one_dims(self):
        """Dims with order 1 sort last and are evaluated once, outside the
        combo loop's odometer (spec id 20): some, all but one, and all dims."""
        for extents, orders in (([5, 4, 3, 4], (4, 1, 1, 2)), ([4, 5, 3], (1, 1, 3)),
                                ([3, 4, 5], (1, 1, 1))):
            coefs, strides, tables, x, primal, dual = random_problem(
                self.rng, extents, 4, 900, 3)
            coefs = [c[:, :o] for c, o in zip(coefs, orders)]
            tables = [np.arange(o, dtype=np.int32)[None] for o in orders]
            tpb, X = upload_tpb(self.dev, coefs, strides, tables), self.dev.tensor(x)
            for adjoint in (False, True):
                with self.subTest(orders=orders, adjoint=adjoint):
                    if adjoint:
                        out = self.dev.zeros(primal.shape)
                        gsvk.apply(tpb, X, out, self.dev.tensor(dual), adjoint=True)
                    else:
                        out = self.dev.zeros(dual.shape)
                        gsvk.apply(tpb, X, self.dev.tensor(primal), out)
                    want = expected(coefs, strides, tables, x, primal, dual, adjoint)
                    self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_mixed_degrees(self):
        """degp1 differing per dim: each dim's Horner unrolls on its own
        (spec ids 9, 16, 22, 23), degp1 > 15 falls back to the loop, and dims
        8+ read the second word (test_many_dims: the others)."""
        self.check([9, 7], 3, 2000, 3, degp1=[4, 2])
        self.check([6, 5, 4], 3, 2000, 5, degp1=[2, 4, 3])
        self.check([7, 6], 3, 1500, 2, degp1=[16, 2])
        self.check([2] * 9, 2, 600, 2, degp1=[2, 3, 1, 2, 3, 1, 2, 3, 4])

    def test_many_dims(self):
        """17 to MAX_NDIM dims, four with order > 1 in random places, so the
        dim sort moves columns through every word of the column map (spec
        ids 18, 19, 24-27). Degrees differ per dim up to the last degp1 word,
        the last dim's > 15 (the loop path); identity and explicit tables
        and strides 1 / 2 alternate, and the last dim, identity, takes the
        identity mask's sign bit at 32 dims. NaN rows; both directions."""
        rng = self.rng
        for nd in (17, 24, gsvk.MAX_NDIM):
            orders = np.ones(nd, int)
            orders[rng.choice(nd - 1, 4, replace=False)] = (4, 3, 2, 2)
            degp1 = [int(g) for g in rng.integers(1, 6, nd)]
            degp1[-1] = 17
            identity = [d % 2 == 0 or d == nd - 1 for d in range(nd)]
            coefs = [rng.standard_normal((int(rng.integers(1, 4)), o, g)).astype(np.float32)
                     for o, g in zip(orders, degp1)]
            tables = [np.arange(o, dtype=np.int32)[None] if i
                      else rng.integers(-2, 3, (2, o)).astype(np.int32)
                      for o, i in zip(orders, identity)]
            strides = [1 if i else int(rng.integers(1, 3)) for i in identity]
            ones = np.cumsum(orders == 1)
            extents = [3 if o > 1 else 2 if n <= 8 else 1 for o, n in zip(orders, ones)]
            x = np.empty((1500, nd), gsvk.ENCODED)
            x['interval'] = np.stack([rng.integers(-2 * e, 2 * e + 1, len(x)) for e in extents], 1)
            x['frac'] = rng.uniform(0, 1, x.shape)
            x['frac'][::37, nd // 2] = np.nan
            primal = rng.standard_normal((*extents, 3)).astype(np.float32)
            dual = rng.standard_normal((len(x), 3)).astype(np.float32)
            tpb = [gsvk.upload_basis(self.dev, c, s, None if i else t)
                   for c, s, t, i in zip(coefs, strides, tables, identity)]
            X = self.dev.tensor(x)
            for adjoint in (False, True):
                with self.subTest(ndim=nd, adjoint=adjoint):
                    if adjoint:
                        out = self.dev.zeros(primal.shape)
                        gsvk.apply(tpb, X, out, self.dev.tensor(dual), adjoint=True)
                    else:
                        out = self.dev.zeros(dual.shape)
                        gsvk.apply(tpb, X, self.dev.tensor(primal), out)
                    v = gsvk._kernel.kernel_for(self.dev).last_apply_variant
                    self.assertEqual(v['nact'], 4)
                    if nd == 32:
                        self.assertLess(v['identity_mask'], 0)
                    want = expected(coefs, strides, tables, x, primal, dual, adjoint)
                    self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_anisotropic_addressing(self):
        """Mixed stride / table period → the general (non-folded) spec path."""
        tables = [np.arange(3, dtype=np.int32)[None],
                  np.array([[0, 1, 2], [-2, -1, 0]], np.int32)]
        self.check([10, 12], 3, 2500, 3, strides=[1, 2], tables=tables)

    def test_odd_concat_sizes(self):
        """ndim > 1 with coef totals that aren't 16-byte multiples (63 and
        99 floats), so the table sub-range start needs rounding up to
        minStorageBufferOffsetAlignment. The C kernel bound it unaligned —
        a spec violation current NVIDIA / llvmpipe drivers tolerate."""
        self.check([5, 2], 3, 800, 2)
        self.check([7, 3, 1], 3, 800, 2)

    def test_negative_addressing_non_pow2(self):
        """Negative table entries and strides on extents that are not powers
        of two. GLSL `%` on a negative operand is undefined in SPIR-V, and
        NVIDIA used to land these samples in the wrong cells."""
        for extent in (5, 13):
            for table in ([[-1, 0]], [[-3, -2, -1, 0]], [[-2, 0, 1], [1, -1, 0]]):
                t = np.array(table, np.int32)
                self.check([extent], t.shape[1], 300, 2, tables=[t])
            for stride in (-1, -2, 3):
                self.check([extent, 3], 3, 300, 2, strides=[stride, 1])

    def test_negative_x(self):
        """x_encoded < 0 wraps periodically: interval floor(x), frac x - floor(x)."""
        for extents in ([5], [13, 3], [4, 5, 3]):
            self.check(extents, 3, 400, 2, x_lo=-2.0)

    def test_dense_adjoint_cluster_add(self):
        """≥ 32 samples per cell turns CLUSTER_ADD on by default."""
        self.check([4, 4], 4, 32 * 16 * 3, 4)

    def test_sorted_adjoint(self):
        """Sorted samples: warp-uniform addresses hit the CLUSTER_ADD fast path."""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6], 4, 6000, 2)
        x = x[np.argsort(gsvk.unpack_encoded(x)[:, 0])]
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        out = self.dev.zeros(primal.shape)
        gsvk.apply(tpb, self.dev.tensor(x), out, self.dev.tensor(dual), adjoint=True)
        want = expected(coefs, strides, tables, x, primal, dual, True)
        self.assertLess(rel_err(out.numpy(), want), TOL)


class LargeIntervals(unittest.TestCase):
    """The fraction keeps float32 precision at any interval index. A float32
    interval + frac keeps 24 - log2(interval) bits of it: at 3·2^20 cells a
    cubic's value would be off by ~0.1 here."""

    # Uniform cubic B-spline pieces, low to high; slot j weights cell interval + j.
    CUBIC = np.array([[1, -3, 3, -1], [4, 0, -6, 3], [1, 3, 3, -3], [0, 0, 0, 1]]) / 6

    def test_forward_and_adjoint_near_3m_cells(self):
        dev = device_under_test()
        rng = np.random.default_rng(8)
        n_cells, nch = 3 << 20, 2
        coefs = self.CUBIC.astype(np.float32)[None]           # cardinal: one row, every cell
        cell = np.concatenate([n_cells - 1 - rng.integers(0, 64, 1024),   # the far end
                               rng.integers(0, n_cells, 2048),
                               rng.integers(-n_cells, 0, 1024)])          # wraps
        x64 = cell + rng.uniform(0, 1, cell.size)
        x = gsvk.pack_encoded(x64[:, None])
        primal = rng.standard_normal((n_cells, nch)).astype(np.float32)
        dual = rng.standard_normal((cell.size, nch)).astype(np.float32)

        # float64 truth at the float64 positions
        f = x64 - np.floor(x64)
        w = np.stack([np.polynomial.polynomial.polyval(f, c) for c in coefs[0].astype(np.float64)], 1)
        cells = np.mod(np.floor(x64).astype(np.int64)[:, None] + np.arange(4), n_cells)
        want_f = (w[:, :, None] * primal[cells].astype(np.float64)).sum(1)
        want_a = np.zeros((n_cells, nch))
        np.add.at(want_a, cells.ravel(), (w[:, :, None] * dual[:, None, :]).reshape(-1, nch))

        tpb = [gsvk.upload_basis(dev, coefs)]
        X = dev.tensor(x)
        D = dev.zeros(dual.shape)
        gsvk.apply(tpb, X, dev.tensor(primal), D)
        self.assertLess(rel_err(D.numpy(), want_f), 1e-5)
        P = dev.zeros(primal.shape)
        gsvk.apply(tpb, X, P, dev.tensor(dual), adjoint=True)
        self.assertLess(rel_err(P.numpy(), want_a), 1e-5)


class RecordingCache(unittest.TestCase):
    """The resubmit-on-signature-match path."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(7)

    def test_resubmit_matches(self):
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 900, 3)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, D = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        record = mock.patch.object(gsvk._kernel.Kernel, '_record_apply_body', autospec=True,
                                   side_effect=gsvk._kernel.Kernel._record_apply_body)
        with record as rec:
            for _ in range(3 * 4 + 1):  # cycle every ring slot several times
                gsvk.apply(tpb, X, P, D)
        # Identical calls replay recordings: at most one recording per slot.
        self.assertLessEqual(rec.call_count, gsvk._kernel.RING_SIZE)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), 13 * want), TOL)

    def test_failed_recording_is_not_replayed(self):
        """An exception while re-recording a slot must drop the slot's old
        signature; a later matching call would replay a half-recorded buffer."""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 900, 3)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, A = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        n = gsvk._kernel.RING_SIZE
        for _ in range(n):   # every slot records the call on A
            gsvk.apply(tpb, X, P, A)
        B = self.dev.zeros(dual.shape)
        with mock.patch.object(gsvk._kernel.Kernel, '_record_apply_body',
                               side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):
                gsvk.apply(tpb, X, P, B)
        A.zero()
        for _ in range(n):
            gsvk.apply(tpb, X, P, A)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(A.numpy(), n * want), TOL)

    def test_failed_submit_gives_back_its_timeline_value(self):
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6], 3, 200, 2)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, D = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        before = self.dev.last_signal
        oom = int(vk.VK_ERROR_OUT_OF_DEVICE_MEMORY)
        with mock.patch.object(self.dev, '_raw_submit', return_value=oom):
            with self.assertRaises(gsvk.VulkanError):
                gsvk.apply(tpb, X, P, D)   # submitted now if the GPU is idle,
                gsvk.flush(self.dev)       # else deferred until this flush
        self.assertEqual(self.dev.last_signal, before)
        gsvk.apply(tpb, X, P, D)  # would wait forever on the lost value
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), want), TOL)

    def test_reads_are_ordered_without_wait_idle(self):
        """Calls return once submitted; a read waits for the work before it."""
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 900, 3)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, D = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        for _ in range(3 * gsvk._kernel.RING_SIZE):
            gsvk.apply(tpb, X, P, D)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), 3 * gsvk._kernel.RING_SIZE * want), TOL)

    @contextlib.contextmanager
    def _busy_gpu(self):
        """Async dispatch with a GPU that looks busy: enqueued work is
        deferred instead of flushed at once."""
        dev = self.dev

        def nothing_done(device, timeline, ref):
            dev._counter.value = 0
            return 0
        with mock.patch.object(gsvk.knobs, 'async_dispatch', return_value=True), \
                mock.patch.object(dev, '_raw_counter', nothing_done), \
                mock.patch.object(type(dev), 'completed_value', return_value=0):
            yield

    def test_deferred_submissions_flush(self):
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 900, 3)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, D = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        with self._busy_gpu():
            gsvk.apply(tpb, X, P, D)   # may also queue a concat fill (ndim > 1)
            n = self.dev._b_n
            gsvk.apply(tpb, X, P, D)
            self.assertEqual(self.dev._b_n, n + 1)
            gsvk.flush(self.dev)
            self.assertEqual(self.dev._b_n, 0)
            gsvk.apply(tpb, X, P, D)   # deferred, then flushed by the read's wait
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), 3 * want), TOL)

    def test_refused_batch_gives_back_every_value(self):
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6], 3, 200, 2)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P, D = self.dev.tensor(x), self.dev.tensor(primal), self.dev.zeros(dual.shape)
        gdev = importlib.import_module('gsvk.device')
        before = self.dev.last_signal
        oom = int(vk.VK_ERROR_OUT_OF_DEVICE_MEMORY)
        with self._busy_gpu(), mock.patch.object(self.dev, '_raw_submit', return_value=oom):
            with self.assertRaises(gsvk.VulkanError):
                for _ in range(gdev.BATCH_MAX):
                    gsvk.apply(tpb, X, P, D)
        self.assertEqual(self.dev.last_signal, before)
        self.assertEqual(self.dev._b_n, 0)
        gsvk.apply(tpb, X, P, D)
        want = expected(coefs, strides, tables, x, primal, dual, False)
        self.assertLess(rel_err(D.numpy(), want), TOL)

    def test_input_contents_are_reread(self):
        coefs, strides, tables, x, primal, dual = random_problem(self.rng, [6, 5], 4, 900, 3)
        tpb = upload_tpb(self.dev, coefs, strides, tables)
        X, P = self.dev.tensor(x), self.dev.tensor(primal)
        for scale in (1.0, 3.0):
            for b, c in zip(tpb, coefs):
                b.coefficients.write(c * scale)
            D = self.dev.zeros(dual.shape)
            for _ in range(4):  # warm every slot's recording, then reuse it
                D.zero()
                gsvk.apply(tpb, X, P, D)
            want = expected([c * scale for c in coefs], strides, tables, x, primal, dual, False)
            self.assertLess(rel_err(D.numpy(), want), TOL)

    def test_swapped_basis_tensors_rerecord(self):
        """ndim > 1: same shapes, different coefficient tensors. The C
        kernel's signature missed the per-dim sources and replayed stale
        copies; the port keys on them."""
        a = random_problem(self.rng, [6, 5], 4, 900, 3)
        coefs_b = [c * -2 for c in a[0]]
        tpb_a = upload_tpb(self.dev, a[0], a[1], a[2])
        tpb_b = upload_tpb(self.dev, coefs_b, a[1], a[2])
        # Same x / primal / dual tensors throughout, so only the basis
        # sources distinguish the two recordings.
        X, P, D = self.dev.tensor(a[3]), self.dev.tensor(a[4]), self.dev.zeros(a[5].shape)
        for tpb, coefs in ((tpb_a, a[0]), (tpb_b, coefs_b)) * 3:
            for _ in range(4):
                D.zero()
                gsvk.apply(tpb, X, P, D)
            want = expected(coefs, a[1], a[2], a[3], a[4], a[5], False)
            self.assertLess(rel_err(D.numpy(), want), TOL)


if __name__ == '__main__':
    unittest.main()
