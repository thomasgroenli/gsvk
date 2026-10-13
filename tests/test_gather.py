"""gsvk.Gather and gsvk.Scatter: against the float64 oracles
(gsvk.reference.gather / scatter), a least-squares pass composed from them
with gsvk.Derivatives, semantics (masking, inputs and outputs, scalars,
merging, capture), validation and the forced-knob builds. Device under
test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import unittest
import zlib

import numpy as np

import gsvk
from gsvk import reference as ref
from gsvk.errors import InvalidError, NdimError, ShapeError, UnsupportedError
from tests.cases import CASES, make_case, scalars
from tests.common import device_under_test, rel_err, run_isolated, transfer_lock_order

TOL = 5e-6


def case(dev, name, **kw):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    cfg = {**CASES[name], **kw}
    tol = cfg.pop('tol', TOL)
    return make_case(dev, rng, **cfg), tol, rng


def program_gather(c, names):
    """The case's residual program as a Gather with a second output: the
    residuals, then E[0][0]^2."""
    prog = c.program
    if c.P:
        return gsvk.Gather(lambda E, p, k: (prog(E, p, k), [E[0][0] * E[0][0]]),
                           components=c.C, k=names)
    return gsvk.Gather(lambda E, k: (prog(E, None, k), [E[0][0] * E[0][0]]),
                       components=c.C, k=names)


def oracle_args(c):
    return c.coefs, c.strides, c.tables, c.x_np


class Oracle(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def test_gather_and_scatter(self):
        """Every case: a two-output gather of the residual program; a scatter
        with the default tap of a G read from the gather's output; a scatter
        with a tap that squares each component's sum (not linear in w: taps
        that share a coefficient merge first, '1d_wrap' and '2d_dup_table')."""
        dev = self.dev
        for name in CASES:
            with self.subTest(name):
                c, tol, rng = case(dev, name)
                names, kw = scalars(dev, c)
                g = program_gather(c, names)
                M = g.widths[0]
                r, sq = dev.zeros((c.n, M)), dev.zeros((c.n, 1))
                ins = [c.payload] if c.P else []
                g(c.tpbs, c.x, dev.tensor(c.primal), [r, sq], ins=ins, **kw)
                want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np] if c.P else [],
                                  k=c.consts)
                self.assertLess(rel_err(r.numpy(), want[0]), tol)
                self.assertLess(rel_err(sq.numpy(), want[1]), tol)
                jet = g.jet
                lin = gsvk.Scatter(lambda r_, k: {e: r_[i % M] * (1 + 0.1 * (i % 7))
                                                  for i, e in enumerate(jet)}, components=c.C)
                out = dev.zeros(c.primal.shape)
                lin(c.tpbs, c.x, out, ins=[r], accumulate=False)
                ins_np = [want[0].astype(np.float32)]
                self.assertTrue(lin.linear)
                self.assertLess(rel_err(out.numpy(), ref.scatter(lin, *oracle_args(c),
                                                                 c.primal.shape, ins=ins_np)), tol)
                C = c.C
                sqr = gsvk.Scatter(
                    lambda r_, k: [r_[i % M] for i in range(len(jet))], components=C,
                    tap=lambda G, w, k: {cc: sum((G[i] * w[j] for i, (j, ce) in enumerate(jet)
                                                  if ce == cc), 0.0) ** 2 for cc in range(C)})
                self.assertFalse(sqr.linear)
                sqr(c.tpbs, c.x, out, ins=[r], accumulate=False)
                self.assertLess(rel_err(out.numpy(), ref.scatter(sqr, *oracle_args(c),
                                                                 c.primal.shape, ins=ins_np)), tol)


class LeastSquares(unittest.TestCase):
    """A client's least-squares passes from the core alone: the forward
    gather stores the residuals and Derivatives' saved entries, the scatter
    of D.vjp seeded with r is the gradient of 1/2 sum r^2, a tangent gather
    and a scatter seeded with y the Gauss-Newton product, and a scatter of
    D.jacobian with a squaring tap the diagonal: against reference.fit_term."""

    def test_passes(self):
        dev = device_under_test()
        for name in ('2d_nonlinear', '3d_ns', '2d_piecewise', '1d_wrap', '2d_dup_table',
                     '2d_tables_nan'):
            with self.subTest(name):
                c, tol, rng = case(dev, name)
                names, kw = scalars(dev, c)
                prog = c.program
                D = gsvk.Derivatives(prog)
                M, ns = D.n_outputs, len(D.saved)
                fwd = gsvk.Gather(lambda E, p, k: [*prog(E, p, k), *[E[j][ch] for j, ch in D.saved]],
                                  components=c.C, k=names)
                bwd = gsvk.Scatter(lambda s, p, k: D.vjp([s[M + i] for i in range(ns)],
                                                         [s[m] for m in range(M)], p, k=k),
                                   components=c.C, k=names)
                tan = gsvk.Gather(lambda E, s, p, k: D.jvp([s[M + i] for i in range(ns)], E, p,
                                                           k=k), components=c.C, k=names)
                hvp = gsvk.Scatter(lambda s, y, p, k: D.vjp([s[M + i] for i in range(ns)],
                                                            [y[m] for m in range(M)], p, k=k),
                                   components=c.C, k=names)
                groups = []                                  # (residual, channel) -> entries

                def jac(s, p, k):
                    vals = []
                    for m, row in enumerate(D.jacobian([s[M + i] for i in range(ns)], p, k=k)):
                        for ch in range(c.C):
                            ent = [(e, v) for e, v in row.items() if e[1] == ch]
                            if ent:
                                groups.append((ch, [e for e, _ in ent]))
                                vals += [v for _, v in ent]
                    return vals

                def square(G, w, k):
                    out, i = {}, 0
                    for ch, ents in groups:
                        t = sum((G[i + q] * w[e[0]] for q, e in enumerate(ents)), 0.0)
                        out[ch] = t * t if ch not in out else out[ch] + t * t
                        i += len(ents)
                    return out
                diag = gsvk.Scatter(jac, components=c.C, tap=square, k=names)
                S, y = dev.zeros((c.n, M + ns)), dev.zeros((c.n, M))
                P = dev.tensor(c.primal)
                fwd(c.tpbs, c.x, P, [S], ins=[c.payload], **kw)
                g = dev.zeros(c.primal.shape)
                bwd(c.tpbs, c.x, g, ins=[S, c.payload], accumulate=False, **kw)
                v = rng.standard_normal(c.primal.shape).astype(np.float32)
                tan(c.tpbs, c.x, dev.tensor(v), [y], ins=[S, c.payload], **kw)
                hv = dev.zeros(c.primal.shape)
                hvp(c.tpbs, c.x, hv, ins=[S, y, c.payload], accumulate=False, **kw)
                dg = dev.zeros(c.primal.shape)
                diag(c.tpbs, c.x, dg, ins=[S, c.payload], accumulate=False, **kw)
                want = ref.fit_term(*oracle_args(c), c.primal, prog, c.pay_np, c.consts, v=v,
                                    diagonal=True)
                self.assertLess(rel_err(g.numpy(), want['gradient']), tol)
                self.assertLess(rel_err(hv.numpy(), want['hvp']), tol)
                self.assertLess(rel_err(dg.numpy(), want['diagonal']), tol)


class Semantics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def test_masked_samples(self):
        """A masked sample's output rows are zeros (whatever they held), and
        the scatter skips it even when its G would be NaN."""
        dev = self.dev
        c, _, _ = case(dev, '2d_tables_nan')
        nan = np.isnan(gsvk.unpack_encoded(c.x_np)).any(axis=1)
        self.assertTrue(nan.any())
        g = gsvk.Gather(lambda E, p, k: [E[0][0] + p[0]], components=c.C)
        out = dev.tensor(np.full((c.n, 1), 7.0, np.float32))
        g(c.tpbs, c.x, dev.tensor(c.primal), [out], ins=[c.payload])
        got = out.numpy()[:, 0]
        np.testing.assert_array_equal(got[nan], 0.0)
        self.assertTrue((got[~nan] != 7.0).all())
        pay = c.pay_np.copy()
        pay[nan, 0] = np.nan
        s = gsvk.Scatter(lambda p, k: {(0, 0): p[0]}, components=c.C)
        o = dev.zeros(c.primal.shape)
        s(c.tpbs, c.x, o, ins=[dev.tensor(pay)], accumulate=False)
        self.assertTrue(np.isfinite(o.numpy()).all())
        want = ref.scatter(s, *oracle_args(c), c.primal.shape, ins=[np.nan_to_num(pay)])
        self.assertLess(rel_err(o.numpy(), want), TOL)

    def test_three_inputs_two_outputs_and_aliasing(self):
        """Three inputs of different widths, two outputs; an output that is
        also an input (each row read before it is written)."""
        dev = self.dev
        c, _, rng = case(dev, '2d_nonlinear')
        a = rng.standard_normal((c.n, 3)).astype(np.float32)
        b = rng.standard_normal((c.n, 1)).astype(np.float32)
        d = rng.standard_normal((c.n, 2)).astype(np.float32)
        g = gsvk.Gather(lambda E, a, b, d, k: ([E[0][1] * a[2] + b[0], d[1] - E[1][0]],
                                               [a[0] * d[0]]), components=c.C)
        ta, tb, td = dev.tensor(a), dev.tensor(b), dev.tensor(d)
        o0 = dev.tensor(d)                                  # out0 starts as a copy of d
        o1 = dev.zeros((c.n, 1))
        g(c.tpbs, c.x, dev.tensor(c.primal), [o0, o1], ins=[ta, tb, o0])
        want = ref.gather(g, *oracle_args(c), c.primal, ins=[a, b, d])
        self.assertLess(rel_err(o0.numpy(), want[0]), TOL)
        self.assertLess(rel_err(o1.numpy(), want[1]), TOL)
        s = gsvk.Scatter(lambda a, b, d, k: {(0, 0): a[1] * d[0], (1, 1): b[0], (2, 0): a[2]},
                         components=c.C)
        out = dev.zeros(c.primal.shape)
        s(c.tpbs, c.x, out, ins=[ta, tb, td])
        s(c.tpbs, c.x, out, ins=[ta, tb, td])               # accumulates
        want = 2 * ref.scatter(s, *oracle_args(c), c.primal.shape, ins=[a, b, d])
        self.assertLess(rel_err(out.numpy(), want), TOL)

    def test_scalar_slots(self):
        """Scalars are read on the GPU through the call's slot map: values
        and slots change without a new pipeline."""
        dev = self.dev
        c, _, _ = case(dev, '1d_data')
        g = gsvk.Gather(lambda E, p, k: [k.a * E[0][0] + k.b * p[1]], components=c.C,
                        k=('a', 'b'))
        S = dev.tensor(np.array([2.0, -1.0, 0.5, 3.0], np.float32))
        out = dev.zeros((c.n, 1))
        P = dev.tensor(c.primal)
        fk = gsvk.gather.fit_kernel_for(gsvk._kernel.kernel_for(dev))
        for at in ({'a': 0, 'b': 1}, {'a': 3, 'b': 2}, {'a': 1, 'b': 1}):
            g(c.tpbs, c.x, P, [out], ins=[c.payload], k=S, at=at)
            vals = S.numpy()
            want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np],
                              k={'a': vals[at['a']], 'b': vals[at['b']]})
            self.assertLess(rel_err(out.numpy(), want[0]), TOL)
        self.assertEqual(len(g._slots[fk].variants), 1)

    def test_tables_change_the_merge(self):
        """A nonlinear tap follows the tables: a table rewritten so that two
        taps share a coefficient merges them on the next call."""
        dev = self.dev
        c, _, _ = case(dev, '1d_data', extents=(5,), n=300, variants=[[0]])
        tab = dev.tensor(np.array([[0, 1, 2, 3]], np.int32))
        tpbs = [[gsvk.Basis1D(c.tpbs[0][0].coefficients, 1, tab)]]
        s = gsvk.Scatter(lambda p, k: [p[0], p[1]], components=2,
                         tap=lambda G, w, k: [(G[0] * w[0]) ** 2, G[1] * w[0] * w[0]])
        out = dev.zeros((5, 2))
        for rows in ([[0, 1, 2, 3]], [[0, 1, 0, 2]], [[4, 4, 4, 4]]):
            tab.write(np.array(rows, np.int32))
            s(tpbs, c.x, out, ins=[c.payload], accumulate=False)
            want = ref.scatter(s, [[c.coefs[0][0]]], [1], [np.array(rows, np.int32)], c.x_np,
                               (5, 2), ins=[c.pay_np])
            self.assertLess(rel_err(out.numpy(), want), TOL, rows)

    def test_capture_and_replay(self):
        """Gathers and scatters in a capture replay as issuing them again:
        the primal moved between replays, a basis rewritten."""
        dev = self.dev
        c, _, rng = case(dev, '2d_nonlinear')
        names, kw = scalars(dev, c)
        g = program_gather(c, names)
        M = g.widths[0]
        jet = g.jet
        s = gsvk.Scatter(lambda r_, k: {e: r_[i % M] for i, e in enumerate(jet)}, components=c.C)
        P = dev.tensor(c.primal)
        r, sq, out = dev.zeros((c.n, M)), dev.zeros((c.n, 1)), dev.zeros(c.primal.shape)
        with dev.capture() as cg:
            g(c.tpbs, c.x, P, [r, sq], ins=[c.payload], **kw)
            s(c.tpbs, c.x, out, ins=[r], accumulate=False)
        for step in range(3):
            prim = P.numpy()
            want = ref.gather(g, *oracle_args(c), prim, ins=[c.pay_np], k=c.consts)[0]
            self.assertLess(rel_err(r.numpy(), want), TOL)
            self.assertLess(rel_err(out.numpy(), ref.scatter(
                s, *oracle_args(c), prim.shape, ins=[want.astype(np.float32)])), TOL)
            P.write((prim * 0.9).astype(np.float32))
            if step == 1:
                new = rng.standard_normal(c.coefs[1][0].shape).astype(np.float32)
                c.tpbs[1][0].coefficients.write(new)
                c.coefs[1][0][...] = new
            cg.replay()

    def test_no_samples(self):
        dev = self.dev
        c, _, _ = case(dev, '1d_data', n=0)
        g = gsvk.Gather(lambda E, p, k: [E[0][0] - p[0]], components=c.C)
        g(c.tpbs, c.x, dev.tensor(c.primal), [dev.zeros((0, 1))], ins=[dev.zeros((0, 2))])
        s = gsvk.Scatter(lambda p, k: {(0, 0): p[0]}, components=c.C)
        out = dev.tensor(np.ones(c.primal.shape, np.float32))
        s(c.tpbs, c.x, out, ins=[dev.zeros((0, 2))])
        np.testing.assert_array_equal(out.numpy(), 1.0)
        s(c.tpbs, c.x, out, ins=[dev.zeros((0, 2))], accumulate=False)
        np.testing.assert_array_equal(out.numpy(), 0.0)

    def test_no_transfer_under_device_lock(self):
        """No Device transfer starts under the device lock, from the first
        call to a table read back for a nonlinear tap's merge."""
        dev = self.dev
        c, _, _ = case(dev, '2d_dup_table')
        g = gsvk.Gather(lambda E, p, k: [E[0][0] * E[1][0] - p[0]], components=1)
        s = gsvk.Scatter(lambda r, k: [r[0]], components=1,
                         tap=lambda G, w, k: [(G[0] * w[0]) ** 2])
        r, out = dev.zeros((c.n, 1)), dev.zeros(c.primal.shape)
        bad = []
        with transfer_lock_order(dev, bad):
            g(c.tpbs, c.x, dev.tensor(c.primal), [r], ins=[c.payload])
            s(c.tpbs, c.x, out, ins=[r], accumulate=False)
            c.tpbs[0][0].table.write(np.array([[1, 2, 0], [0, 0, 1]], np.int32))
            s(c.tpbs, c.x, out, ins=[r], accumulate=False)
        self.assertEqual(bad, [], '\n'.join(bad))


class Validation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def test_programs(self):
        with self.assertRaisesRegex(InvalidError, 'components'):
            gsvk.Gather(lambda E, k: [E[0][0]], components=17)
        with self.assertRaisesRegex(InvalidError, 'components'):
            gsvk.Gather(lambda E, k: [E[0][2]], components=2)
        with self.assertRaisesRegex(InvalidError, 'no E'):
            gsvk.Gather(lambda E, p, k: [p[0]], components=1)
        with self.assertRaisesRegex(InvalidError, 'return a list'):
            gsvk.Gather(lambda E, k: E[0][0], components=1)
        with self.assertRaisesRegex(InvalidError, 'at most 3'):
            gsvk.Gather(lambda E, a, b, c, d, k: [E[0][0]], components=1)
        with self.assertRaisesRegex(InvalidError, 'not among the scalars'):
            gsvk.Gather(lambda E, k: [k.nu * E[0][0]], components=1)
        with self.assertRaisesRegex(InvalidError, 'dict'):
            gsvk.Scatter(lambda p, k: [p[0]], components=1)
        with self.assertRaisesRegex(InvalidError, 'components'):
            gsvk.Scatter(lambda p, k: {(0, 3): p[0]}, components=2)
        with self.assertRaisesRegex(InvalidError, 'list of values'):
            gsvk.Scatter(lambda p, k: {(0, 0): p[0]}, components=1, tap=lambda G, w, k: [G[0]])
        with self.assertRaisesRegex(InvalidError, 'no w'):
            gsvk.Scatter(lambda p, k: [p[0]], components=1, tap=lambda G, w, k: [G[0]])
        with self.assertRaisesRegex(InvalidError, '2 values for 1'):
            gsvk.Scatter(lambda p, k: [p[0]], components=1, tap=lambda G, w, k: [w[0], w[1]])
        with self.assertRaisesRegex(InvalidError, 'at most 128'):
            gsvk.Scatter(lambda p, k: [p[i] for i in range(129)], components=1,
                         tap=lambda G, w, k: [G[0] * w[0]])

    def test_calls(self):
        dev = self.dev
        c, _, _ = case(dev, '2d_nonlinear')
        g = gsvk.Gather(lambda E, p, k: [E[0][0] + p[1]], components=2)
        P, out = dev.tensor(c.primal), dev.zeros((c.n, 1))
        ok = dict(ins=[c.payload])
        with self.assertRaisesRegex(InvalidError, 'program writes 1'):
            g(c.tpbs, c.x, P, [], **ok)
        with self.assertRaisesRegex(ShapeError, 'outs'):
            g(c.tpbs, c.x, P, [dev.zeros((c.n, 2))], **ok)
        with self.assertRaisesRegex(ShapeError, 'column 1'):
            g(c.tpbs, c.x, P, [out], ins=[dev.zeros((c.n, 1))])
        with self.assertRaisesRegex(InvalidError, '0 inputs'):
            g(c.tpbs, c.x, P, [out])
        with self.assertRaisesRegex(UnsupportedError, 'groups'):
            g(c.tpbs, c.x, dev.zeros((9, 7, 4)), [out], **ok)
        with self.assertRaisesRegex(ShapeError, 'multiple'):
            g(c.tpbs, c.x, dev.zeros((9, 7, 3)), [out], **ok)
        with self.assertRaisesRegex(UnsupportedError, 'ndim'):
            g([[b] * 9 for b in [c.tpbs[0][0]]], dev.zeros((c.n, 9), gsvk.ENCODED),
              dev.zeros((2,) * 9 + (2,)), [out], **ok)
        with self.assertRaisesRegex(NdimError, 'dims'):
            g([c.tpbs[0][:1]], c.x, P, [out], **ok)
        bad = [[c.tpbs[0][0], gsvk.Basis1D(c.tpbs[0][1].coefficients, 1,
                                           dev.tensor(np.arange(3, dtype=np.int32)[None]))]]
        g2 = gsvk.Gather(lambda E, p, k: [E[0][0] + E[1][0]], components=2)
        with self.assertRaisesRegex(InvalidError, 'share their addressing'):
            g2([c.tpbs[0], bad[0]], c.x, P, [out], ins=[c.payload])
        with self.assertRaisesRegex(InvalidError, 'tpb 1'):
            g2(c.tpbs[:1], c.x, P, [out], ins=[c.payload])
        gk = gsvk.Gather(lambda E, k: [k.a * E[0][0]], components=2, k=('a',))
        with self.assertRaisesRegex(InvalidError, 'pass k'):
            gk(c.tpbs, c.x, P, [out])
        S = dev.zeros((2,))
        with self.assertRaisesRegex(InvalidError, 'at names'):
            gk(c.tpbs, c.x, P, [out], k=S, at={'b': 0})
        with self.assertRaisesRegex(InvalidError, 'element of k'):
            gk(c.tpbs, c.x, P, [out], k=S, at={'a': 2})
        s = gsvk.Scatter(lambda p, k: {(0, 0): p[0]}, components=2)
        with self.assertRaisesRegex(InvalidError, 'read-only'):
            ro = dev.zeros(c.primal.shape)
            ro.read_only = True
            s(c.tpbs, c.x, ro, ins=[c.payload])


class Knobs(unittest.TestCase):
    """Every build and path under forced knobs, in fresh processes."""

    CODE = '''
        import numpy as np, gsvk, sys, zlib
        sys.path.insert(0, {repo!r})
        from tests.test_gather import case, program_gather, oracle_args
        from tests.cases import scalars
        from tests.common import device_under_test, rel_err
        from gsvk import reference as ref
        dev = device_under_test()
        worst = 0.0
        for name in ('2d_nonlinear', '3d_ns', '2d_tables_nan', '2d_16ch_jet64', '2d_dup_table'):
            c, tol, rng = case(dev, name)
            names, kw = scalars(dev, c)
            g = program_gather(c, names)
            M = g.widths[0]
            r, sq = dev.zeros((c.n, M)), dev.zeros((c.n, 1))
            g(c.tpbs, c.x, dev.tensor(c.primal), [r, sq], ins=[c.payload], **kw)
            want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np], k=c.consts)
            jet, C = g.jet, c.C
            lin = gsvk.Scatter(lambda r_, k: {{e: r_[i % M] for i, e in enumerate(jet)}},
                               components=C)
            sqr = gsvk.Scatter(lambda r_, k: [r_[i % M] for i in range(len(jet))], components=C,
                               tap=lambda G, w, k: {{cc: sum((G[i] * w[j] for i, (j, ce)
                                                             in enumerate(jet) if ce == cc), 0.0)
                                                    ** 2 for cc in range(C)}})
            out = dev.zeros(c.primal.shape)
            ins_np = [want[0].astype(np.float32)]
            errs = [rel_err(r.numpy(), want[0]), rel_err(sq.numpy(), want[1])]
            for s in (lin, sqr):
                s(c.tpbs, c.x, out, ins=[r], accumulate=False)
                errs.append(rel_err(out.numpy(), ref.scatter(s, *oracle_args(c), c.primal.shape,
                                                             ins=ins_np)))
            worst = max([worst] + errs)
        print('WORST', worst)
    '''

    def test_knob_grid(self):
        from tests.common import REPO
        grid = [
            {'GS_VK_TUNED_TILE_K': '1'},
            {'GS_VK_TUNED_TILE_K': '2'},
            {'GS_VK_TUNED_TILE_K': '2', 'GS_VK_TUNED_CA_MAX_NCH': '256'},
            {'GS_VK_TUNED_TILE_K': '1', 'GS_VK_TUNED_CA_MAX_NCH': '0'},
            {'GS_VK_TUNED_WG_SIZE': '64'},
            {'GS_VK_TUNED_WG_SIZE': '128', 'GS_VK_TUNED_TILE_K': '2'},
            {'GS_VK_TUNED_FORCE_CAS': '1'},
            {'GS_VK_TUNED_FORCE_NO_SUBGROUP': '1'},
            {'GS_VK_TUNED_GROUP_REDUCE': '0'},
            {'GS_VK_TUNED_SMEM_CAP': '0'},
        ]
        for env in grid:
            with self.subTest(**env):
                r = run_isolated(self.CODE.format(repo=str(REPO)), env)
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                line = [ln for ln in r.stdout.splitlines() if ln.startswith('WORST')][-1]
                self.assertLess(float(line.split()[1]), TOL, line)


if __name__ == '__main__':
    unittest.main()
