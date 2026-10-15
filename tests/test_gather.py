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
from gsvk import ops
from gsvk import reference as ref
from gsvk.errors import InvalidError, NdimError, ShapeError
from tests.cases import CASES, grouped, make_case, scalars
from tests.common import device_under_test, rel_err, run_isolated, transfer_lock_order

TOL = 5e-6
# A scatter's float atomics add in an order that changes from run to run:
# the knob grid's 3d_ns squared tap (~1600 terms a coefficient) measured
# 2.4-4.7e-6 on lavapipe and 5.2e-6 on CI at WG_SIZE 64.
SCATTER_TOL = 2e-5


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
    D.jacobian with a squaring tap the diagonal. Against central
    differences of the residuals (reference.gather, float64), not the AD:
    g.u = dL/du, u.Hv = (J u).(J v); the diagonal against the host
    evaluation of its program."""

    def test_passes(self):
        dev = device_under_test()
        for name in ('2d_nonlinear', '3d_ns', '1d_wrap', '2d_dup_table', '2d_tables_nan'):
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
                groups = []                                  # (channel, entries) per group

                def jac(s, p, k):
                    vals = []
                    groups.clear()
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
                fwd(c.tpbs, c.x, dev.tensor(c.primal), [S], ins=[c.payload], **kw)
                g = dev.zeros(c.primal.shape)
                bwd(c.tpbs, c.x, g, ins=[S, c.payload], accumulate=False, **kw)
                v = rng.standard_normal(c.primal.shape).astype(np.float32)
                tan(c.tpbs, c.x, dev.tensor(v), [y], ins=[S, c.payload], **kw)
                hv = dev.zeros(c.primal.shape)
                hvp(c.tpbs, c.x, hv, ins=[S, y, c.payload], accumulate=False, **kw)
                dg = dev.zeros(c.primal.shape)
                diag(c.tpbs, c.x, dg, ins=[S, c.payload], accumulate=False, **kw)

                plain = gsvk.Gather(prog, components=c.C, k=names)
                res = lambda prim: ref.gather(plain, *oracle_args(c), prim, ins=[c.pay_np],
                                              k=c.consts)[0]
                c64 = c.primal.astype(np.float64)
                u = rng.standard_normal(c.primal.shape)
                h = 1e-4
                L = lambda prim: 0.5 * np.square(res(prim)).sum()
                dL = (L(c64 + h * u) - L(c64 - h * u)) / (2 * h)
                gu = float((g.numpy().astype(np.float64) * u).sum())
                self.assertLess(abs(gu - dL), 1e-4 * np.abs(g.numpy()).sum() * np.abs(u).max())
                Ju = (res(c64 + h * u) - res(c64 - h * u)) / (2 * h)
                Jv = (res(c64 + h * v) - res(c64 - h * v)) / (2 * h)
                uHv = float((hv.numpy().astype(np.float64) * u).sum())
                self.assertLess(abs(uHv - float((Ju * Jv).sum())),
                                1e-4 * np.abs(hv.numpy()).sum() * np.abs(u).max())
                Sh = ref.gather(fwd, *oracle_args(c), c.primal, ins=[c.pay_np], k=c.consts)[0]
                want = ref.scatter(diag, *oracle_args(c), c.primal.shape,
                                   ins=[Sh, c.pay_np], k=c.consts)
                self.assertLess(rel_err(dg.numpy(), want), tol)
                self.assertTrue((dg.numpy() >= 0).all())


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
        pk = gsvk.gather.prog_kernel_for(gsvk._kernel.kernel_for(dev))
        for at in ({'a': 0, 'b': 1}, {'a': 3, 'b': 2}, {'a': 1, 'b': 1}):
            g(c.tpbs, c.x, P, [out], ins=[c.payload], k=S, at=at)
            vals = S.numpy()
            want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np],
                              k={'a': vals[at['a']], 'b': vals[at['b']]})
            self.assertLess(rel_err(out.numpy(), want[0]), TOL)
        self.assertEqual(len(g._slots[pk].variants), 1)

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


class Groups(unittest.TestCase):
    """B groups of K components: the primal's channels are B x K, a
    per-group input and every output B x width columns, a shared input its
    own; the channel loop (chunks, tiers, tails) runs over the groups."""

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def test_oracle(self):
        """Every path of Oracle.test_gather_and_scatter with groups: few,
        a chunk and a tail, many (several chunks over grid y)."""
        dev = self.dev
        for name, B in (('1d_data', 3), ('2d_nonlinear', 5), ('3d_ns', 2), ('2d_tables_nan', 7),
                        ('2d_16ch_jet64', 3), ('1d_wrap', 4), ('2d_dup_table', 37),
                        ('3d_order1', 70), ('32d_order1', 3), ('8d', 9)):
            with self.subTest(name, B=B):
                c, tol, rng = case(dev, name)
                grouped(dev, c, B, rng)
                names, kw = scalars(dev, c)
                g = program_gather(c, names)
                M = g.widths[0]
                r, sq = dev.zeros((c.n, B * M)), dev.zeros((c.n, B))
                g(c.tpbs, c.x, dev.tensor(c.primal), [r, sq], ins=[c.payload], **kw)
                want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np], k=c.consts)
                self.assertLess(rel_err(r.numpy(), want[0]), tol)
                self.assertLess(rel_err(sq.numpy(), want[1]), tol)
                jet, C = g.jet, c.C
                ins_np = [want[0].astype(np.float32)]
                lin = gsvk.Scatter(lambda r_, k: {e: r_[i % M] * (1 + 0.1 * (i % 7))
                                                  for i, e in enumerate(jet)}, components=C)
                sqr = gsvk.Scatter(
                    lambda r_, k: [r_[i % M] for i in range(len(jet))], components=C,
                    tap=lambda G, w, k: {cc: sum((G[i] * w[j] for i, (j, ce) in enumerate(jet)
                                                  if ce == cc), 0.0) ** 2 for cc in range(C)})
                out = dev.zeros(c.primal.shape)
                for sc in (lin, sqr):
                    sc(c.tpbs, c.x, out, ins=[r], accumulate=False)
                    self.assertLess(rel_err(out.numpy(), ref.scatter(
                        sc, *oracle_args(c), c.primal.shape, ins=ins_np)), tol)

    def test_shared_inputs(self):
        """An input the groups share is (n, w): read by every group's row."""
        dev = self.dev
        B = 6
        c, tol, rng = case(dev, '2d_nonlinear')
        grouped(dev, c, B, rng)
        q_np = rng.standard_normal((c.n, 3)).astype(np.float32)
        q = dev.tensor(q_np)
        g = gsvk.Gather(lambda E, p, q, k: [E[0][1] * q[2] - p[0], E[1][0] + q[0] * p[1]],
                        components=c.C)
        out = dev.zeros((c.n, 2 * B))
        g(c.tpbs, c.x, dev.tensor(c.primal), [out], ins=[c.payload, q], shared=[1])
        want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np, q_np], shared=[1])[0]
        self.assertLess(rel_err(out.numpy(), want), TOL)
        # Every input shared: the groups differ only through the primal.
        g1 = gsvk.Gather(lambda E, q, k: [E[0][0] * q[1]], components=c.C)
        o1 = dev.zeros((c.n, B))
        g1(c.tpbs, c.x, dev.tensor(c.primal), [o1], ins=[q], shared=[0])
        want = ref.gather(g1, *oracle_args(c), c.primal, ins=[q_np], shared=[0])[0]
        self.assertLess(rel_err(o1.numpy(), want), TOL)
        for tap in (None, lambda G, w, k: [G[0] * w[0] * w[2], G[1] * w[1]]):
            if tap is None:
                s = gsvk.Scatter(lambda p, q, k: {(0, 0): p[0] * q[1], (0, 1): q[2] - p[1]},
                                 components=c.C)
            else:
                s = gsvk.Scatter(lambda p, q, k: [p[0] * q[1], q[2] - p[1]], components=c.C,
                                 tap=tap)
            o = dev.zeros(c.primal.shape)
            s(c.tpbs, c.x, o, ins=[c.payload, q], shared=[1], accumulate=False)
            want = ref.scatter(s, *oracle_args(c), c.primal.shape, ins=[c.pay_np, q_np],
                               shared=[1])
            self.assertLess(rel_err(o.numpy(), want), TOL)

    def test_masked_keep(self):
        """masked='keep': a masked sample's rows keep what they held."""
        dev = self.dev
        B = 11
        c, _, rng = case(dev, '2d_tables_nan')
        grouped(dev, c, B, rng)
        nan = np.isnan(gsvk.unpack_encoded(c.x_np)).any(axis=1)
        g = gsvk.Gather(lambda E, p, k: [E[0][0] + p[0], E[1][2]], components=c.C)
        out = dev.tensor(np.full((c.n, 2 * B), 7.0, np.float32))
        g(c.tpbs, c.x, dev.tensor(c.primal), [out], ins=[c.payload], masked='keep')
        got = out.numpy()
        want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np])[0]
        np.testing.assert_array_equal(got[nan], 7.0)
        self.assertLess(rel_err(got[~nan], want[~nan]), TOL)


class Identity(unittest.TestCase):
    """The identity programs (gsvk/_identity.py), what the spline layer, Kron
    and SortPlan run: the gather of E plus the output row (masked rows kept)
    accumulating, of E alone overwriting, the default-tap scatter of the row
    the transpose; against the float64 oracle of A(x)."""

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def test_against_oracle(self):
        from gsvk import _identity
        dev = self.dev
        for name, C in (('1d_data', 1), ('1d_data', 37), ('2d_nonlinear', 4), ('3d_ns', 32),
                        ('2d_tables_nan', 19), ('2d_unsorted', 3), ('1d_wrap', 5),
                        ('3d_order1', 8), ('32d_order1', 6), ('8d', 2)):
            with self.subTest(name, C=C):
                c, tol, rng = case(dev, name, variants=[CASES[name]['variants'][0]])
                tpb, coefs = c.tpbs[0], c.coefs[0]
                p0 = (0.5 * rng.standard_normal((*c.primal.shape[:-1], C))).astype(np.float32)
                d0 = rng.standard_normal((c.n, C)).astype(np.float32)
                fwd = ref.apply(coefs, c.strides, c.tables, c.x_np, p0, np.zeros_like(d0), False)
                adj = ref.apply(coefs, c.strides, c.tables, c.x_np, np.zeros_like(p0), d0, True)
                nan = np.isnan(gsvk.unpack_encoded(c.x_np)).any(axis=1)
                P = dev.tensor(p0)
                for accumulate in (True, False):
                    d = dev.tensor(d0)
                    _identity.forward(tpb, c.x, P, d, accumulate=accumulate)
                    want = d0 + fwd if accumulate else np.where(nan[:, None], d0, fwd)
                    self.assertLess(rel_err(d.numpy(), want), tol, ('fwd', accumulate))
                    p = dev.tensor(p0)
                    _identity.transpose(tpb, c.x, p, dev.tensor(d0), accumulate=accumulate)
                    want = p0 + adj if accumulate else adj
                    self.assertLess(rel_err(p.numpy(), want), tol, ('adj', accumulate))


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
        # Two groups: a per-group input has B w columns, a shared one w; the
        # outputs B w.
        P2, out2 = dev.zeros((9, 7, 4)), dev.zeros((c.n, 2))
        with self.assertRaisesRegex(ShapeError, 'column 1'):
            g(c.tpbs, c.x, P2, [out2], **ok)
        with self.assertRaisesRegex(ShapeError, 'multiple of the 2 groups'):
            g(c.tpbs, c.x, P2, [out2], ins=[dev.zeros((c.n, 3))])
        with self.assertRaisesRegex(ShapeError, r'outs\[0\].*2 groups of 1'):
            g(c.tpbs, c.x, P2, [out], ins=[c.payload], shared=[0])
        with self.assertRaisesRegex(InvalidError, 'index into ins'):
            g(c.tpbs, c.x, P2, [out2], ins=[c.payload], shared=[1])
        with self.assertRaisesRegex(InvalidError, "'zero' or 'keep'"):
            g(c.tpbs, c.x, P, [out], masked='nan', **ok)
        # An output that is an input: with its shape, read per group (a
        # shared row is every group's).
        acc = gsvk.Gather(lambda E, d, k: [E[0][0] + d[0]], components=2)
        d2 = dev.zeros((c.n, 2))
        acc(c.tpbs, c.x, P2, [d2], ins=[d2])
        acc(c.tpbs, c.x, P2, [d2], ins=[d2.view((c.n, 2))])
        with self.assertRaisesRegex(InvalidError, 'overlaps ins'):
            acc(c.tpbs, c.x, P2, [d2], ins=[d2], shared=[0])
        with self.assertRaisesRegex(ShapeError, 'multiple'):
            g(c.tpbs, c.x, dev.zeros((9, 7, 3)), [out], **ok)
        n33 = gsvk.MAX_NDIM + 1
        with self.assertRaisesRegex(NdimError, f'{n33} dims, at most'):
            g([[c.tpbs[0][0]] * n33], dev.zeros((c.n, n33), gsvk.ENCODED),
              dev.zeros((1,) * n33 + (2,)), [out], **ok)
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
    """Every build and path under forced knobs, in fresh processes: the
    oracle cases with and without groups, masked rows kept, and the
    identity programs. Each forced
    path must show in the calls' variants (FEATURES)."""

    CODE = '''
        import numpy as np, gsvk, sys, zlib
        sys.path.insert(0, {repo!r})
        from tests.test_gather import case, program_gather, oracle_args
        from tests.cases import CASES, grouped, scalars
        from tests.common import device_under_test, rel_err
        from gsvk import reference as ref
        from gsvk._kernel import kernel_for
        from gsvk.gather import prog_kernel_for
        dev = device_under_test()
        worst, worst_s, feats = (0.0, ''), (0.0, ''), set()

        def keep(w, errs, at):   # the worst (error, where); a NaN error is inf
            return max([w] + [(e if e == e else float('inf'), at) for e in errs])

        def note():
            for p in prog_kernel_for(kernel_for(dev)).preps.values():
                v = p.variant
                feats.update(f for f, on in (
                    ('smem', v['max_register_ch'] < v['max_cached_ch']),
                    ('coalesce', v['coalesce_dual']),
                    ('split', v['combo_split0'] * v['combo_split1'] > 1),
                    ('dim0', v['dim0_cache']), ('queue', p.queue), ('grid_y', p.groups[1] > 1),
                    ('fold', v['nact'] < v['ndim'])) if on)
        for name, B in (('2d_nonlinear', 1), ('3d_ns', 1), ('2d_tables_nan', 1),
                        ('2d_16ch_jet64', 1), ('2d_dup_table', 1), ('2d_nonlinear', 5),
                        ('2d_tables_nan', 19), ('1d_data', 37), ('32d_order1', 3)):
            c, tol, rng = case(dev, name)
            grouped(dev, c, B, rng)
            names, kw = scalars(dev, c)
            g = program_gather(c, names)
            M = g.widths[0]
            r, sq = dev.zeros((c.n, B * M)), dev.zeros((c.n, B))
            P = dev.tensor(c.primal)
            g(c.tpbs, c.x, P, [r, sq], ins=[c.payload], **kw)
            want = ref.gather(g, *oracle_args(c), c.primal, ins=[c.pay_np], k=c.consts)
            errs = [rel_err(r.numpy(), want[0]), rel_err(sq.numpy(), want[1])]
            nan = np.isnan(gsvk.unpack_encoded(c.x_np)).any(axis=1)
            kr = dev.tensor(np.full((c.n, B * M), 7.0, np.float32))
            g(c.tpbs, c.x, P, [kr, sq], ins=[c.payload], masked='keep', **kw)
            got = kr.numpy()
            errs += [float(np.abs(got[nan] - 7.0).max(initial=0.0)),
                     rel_err(got[~nan], want[0][~nan])]
            jet, C = g.jet, c.C
            lin = gsvk.Scatter(lambda r_, k: {{e: r_[i % M] for i, e in enumerate(jet)}},
                               components=C)
            sqr = gsvk.Scatter(lambda r_, k: [r_[i % M] for i in range(len(jet))], components=C,
                               tap=lambda G, w, k: {{cc: sum((G[i] * w[j] for i, (j, ce)
                                                             in enumerate(jet) if ce == cc), 0.0)
                                                    ** 2 for cc in range(C)}})
            out = dev.zeros(c.primal.shape)
            ins_np = [want[0].astype(np.float32)]
            errs_s = []
            for s in (lin, sqr):
                s(c.tpbs, c.x, out, ins=[r], accumulate=False)
                errs_s.append(rel_err(out.numpy(), ref.scatter(s, *oracle_args(c),
                                                               c.primal.shape, ins=ins_np)))
            note()
            worst = keep(worst, errs, f'{{name}}/{{B}}')
            worst_s = keep(worst_s, errs_s, f'{{name}}/{{B}}')
        from gsvk import _identity
        for name, C in (('2d_tables_nan', 57), ('3d_ns', 8), ('32d_order1', 5)):
            c, _, rng = case(dev, name, variants=[CASES[name]['variants'][0]])
            tpb, coefs = c.tpbs[0], c.coefs[0]
            p0 = (0.5 * rng.standard_normal((*c.primal.shape[:-1], C))).astype(np.float32)
            d0 = rng.standard_normal((c.n, C)).astype(np.float32)
            gd, pg = dev.tensor(d0), dev.zeros(p0.shape)
            _identity.forward(tpb, c.x, dev.tensor(p0), gd)
            _identity.transpose(tpb, c.x, pg, dev.tensor(d0))
            note()
            fwd = ref.apply(coefs, c.strides, c.tables, c.x_np, p0, np.zeros_like(d0), False)
            adj = ref.apply(coefs, c.strides, c.tables, c.x_np, np.zeros_like(p0), d0, True)
            worst = keep(worst, [rel_err(gd.numpy(), d0 + fwd)], f'{{name}}/identity')
            worst_s = keep(worst_s, [rel_err(pg.numpy(), adj)], f'{{name}}/identity')
        print('WORST', *worst)
        print('WORST_SCATTER', *worst_s)
        print('FEATURES', dev.sm_count, *sorted(feats))
    '''

    def test_knob_grid(self):
        from tests.common import REPO
        T = 'GS_VK_TUNED_'
        grid = [                                    # (knobs, the paths they must take)
            ({}, ()),
            ({T + 'TILE_K': '1'}, ()),
            ({T + 'TILE_K': '2'}, ()),
            ({T + 'TILE_K': '2', T + 'CA_MAX_NCH': '256'}, ()),
            ({T + 'TILE_K': '1', T + 'CA_MAX_NCH': '0'}, ()),
            ({T + 'WG_SIZE': '64'}, ()),
            ({T + 'WG_SIZE': '128', T + 'TILE_K': '2'}, ()),
            ({T + 'FORCE_CAS': '1'}, ()),
            ({T + 'FORCE_NO_SUBGROUP': '1'}, ()),
            ({T + 'GROUP_REDUCE': '0'}, ()),
            ({T + 'SMEM_CAP': '0'}, ()),
            ({T + 'MAX_CACHED_CH': '6', T + 'MAX_REGISTER_CH': '2', T + 'WG_SIZE': '64'},
             ('smem',)),
            # WG 32: the jet-64 case's tier (one group in shared memory) is
            # 16 KiB, inside lavapipe's 32 (at WG 64 it needed 32 KiB + 12 B).
            ({T + 'MAX_CACHED_CH': '3', T + 'MAX_REGISTER_CH': '1', T + 'TILE_K': '2',
              T + 'WG_SIZE': '32'}, ('smem',)),
            ({T + 'MAX_CACHED_CH': '3'}, ()),
            ({T + 'CHUNK_SPLIT': '3', T + 'MAX_CACHED_CH': '2'}, ('grid_y',)),
            ({T + 'COALESCE_DUAL': '1'}, ('coalesce',)),
            ({T + 'COALESCE_DUAL': '0', T + 'COMBO_SPLIT': '1'}, ()),
            ({T + 'COMBO_SPLIT': '4'}, ('split',)),
            ({T + 'COMBO_SPLIT': '16', T + 'COALESCE_DUAL': '1'}, ('split', 'coalesce')),
            ({T + 'DIM0_CACHE': '1'}, ('dim0',)),
            ({T + 'DIM0_CACHE': '0'}, ()),
            ({T + 'RESIDENCY': '1', T + 'WG_SIZE': '32', T + 'TILE_K': '1'}, ('queue',)),
        ]
        for env, paths in grid:
            with self.subTest(**env):
                r = run_isolated(self.CODE.format(repo=str(REPO)), env)
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                for key, tol in (('WORST', TOL), ('WORST_SCATTER', SCATTER_TOL)):
                    line = [ln for ln in r.stdout.splitlines() if ln.split()[:1] == [key]][-1]
                    self.assertLess(float(line.split()[1]), tol, line)
                feats = [ln for ln in r.stdout.splitlines() if ln.startswith('FEATURES')][-1]
                sm, got = int(feats.split()[1]), set(feats.split()[2:])
                want = {'fold', *paths} - ({'queue'} if sm == 0 else set())
                self.assertEqual(want - got, set(), feats)


class Abi(unittest.TestCase):
    """Host constants vs the committed gather / scatter SPIR-V (no GPU)."""

    FWD = ('gather',)
    ADJ = ('scatter', 'scatter_af', 'scatter_nosg', 'scatter_af_nosg',
           'scatter_grp', 'scatter_af_grp')

    @staticmethod
    def glsl_name(field: str) -> str:
        from tests.test_abi import SPEC_GLSL
        return SPEC_GLSL.get(field) or field.upper()

    def test_bindings(self):
        from gsvk import _abi as A
        from tests.test_abi import _kinds, reflect
        kinds = _kinds(A._PROG_BINDINGS)
        self.assertEqual(len(kinds), A.PROG_QUEUE_BINDING + 1)
        for spv in self.FWD + self.ADJ:
            with self.subTest(spv):
                # The gather declares every binding; the scatter not the
                # gather's out1 (10) nor its in2 (11): the scatter's in2 is
                # binding 2.
                want = (kinds if spv in self.FWD
                        else {i: t for i, t in kinds.items() if i not in (10, 11)})
                self.assertEqual(reflect(spv)['bindings'], want)

    def test_spec_ids(self):
        """Every spec id a module declares is the host's field at that id;
        the gather declares all but the scatter's (cluster add, full
        subgroups, runs, the linear tap), the scatter all but the gather's
        staging (coalesce, combo split, the inputs' count)."""
        from gsvk import _abi as A
        from tests.test_abi import reflect
        self.assertEqual(len(set(A.PROG_SPEC_IDS)), len(A.PROG_SPEC_IDS))
        want = {i: self.glsl_name(f) for f, i in A.PROG_SPEC}
        want[3] = '?'                       # WG_SIZE: the WorkgroupSize builtin, unnamed
        for spv in self.FWD + self.ADJ:
            with self.subTest(spv):
                r = reflect(spv)
                self.assertEqual(r['local_size'], ('spec', 3))
                spec = r['spec']
                self.assertEqual({i: n for i, n in spec.items()}, {i: want[i] for i in spec})
                missing = set(want) - set(spec)
                self.assertEqual(missing, {13, 14, 15, 281} if spv in self.ADJ
                                 else {6, 21, 28, 212})

    def test_nan_preserve_strip(self):
        """The gather and scatter modules declare the IEEE-exact mode, and strip_nan_preserve
        removes exactly its capability and execution-mode instructions."""
        import struct
        from gsvk._pipeline import _load_spv, strip_nan_preserve

        def marks(spv):
            w = struct.unpack(f'<{len(spv) // 4}I', spv)
            i, found = 5, []
            while i < len(w):
                n, op = w[i] >> 16, w[i] & 0xFFFF
                if (op == 17 and w[i + 1] == 4466) or (op == 16 and w[i + 2] == 4461):
                    found.append(op)
                i += n
            return found
        for name in ('gather', 'scatter', 'scatter_af_grp',
                     'scatter_nosg'):
            spv = _load_spv(name)
            self.assertEqual(sorted(marks(spv)), [16, 17], name)
            out = strip_nan_preserve(spv)
            self.assertEqual(marks(out), [], name)
            self.assertEqual(len(spv) - len(out), 24, name)        # 2 + 4 words

    def test_spirv_emission(self):
        """Every arithmetic opcode has its SPIR-V (gsvk/_spirv.py), and the
        spliced modules validate (spirv-val, when on PATH or next to the
        interpreter): a gather of every op, a scatter of its vjp through the
        default tap and through a squaring tap with a scalar."""
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        from gsvk import _spirv, _trace
        from gsvk._pipeline import _load_spv

        def every_op(E, p, k):
            a, b = E[0][0], E[1][0]
            return [ops.exp(a) + ops.log(b * b + 1.0) + ops.sin(a) * ops.cos(b) + ops.tanh(a)
                    + ops.log1p(b * b) + ops.expm1(a) + ops.pow(b * b + 0.5, a) + ops.atan2(a, b)
                    + ops.min(a, b) + ops.max(a, b) + ops.sign(a) * abs(b) + round(a)
                    + ops.wrap(a, 0.7) + ops.where(a > b, ops.sqrt(a * a + 1.0), 1.0 / (b * b + 1))
                    + ops.rsqrt(a * a + 2.0) + a / (b * b + 1.0) - p[0] * k.w
                    + ops.where(a <= b, a, b)]
        D = gsvk.Derivatives(every_op)
        g = gsvk.Gather(lambda E, p, k: [*every_op(E, p, k), *[E[j][c] for j, c in D.saved]],
                        components=1, k=('w',))
        ns = len(D.saved)
        s = gsvk.Scatter(lambda sv, p, k: D.vjp([sv[1 + i] for i in range(ns)], [sv[0]], p, k=k),
                         components=1, k=('w',))
        sq = gsvk.Scatter(lambda sv, p, k: [sv[0], sv[1]], components=1, k=('w',),
                          tap=lambda G, w, k: [k.w * (G[0] * w[0] + G[1] * w[1]) ** 2])
        used = {i[0] for t in (g.tape, s.tape, s.tap_tape, sq.tap_tape) for i in t.instrs}
        arith = {v for v in _trace._ARITH.values()}
        self.assertEqual(arith - used, set())                      # every op is exercised
        mods = {'gather': _spirv.splice(_load_spv('gather'),
                                        gather=(g.tape.instrs, g.tape.literals))}
        for name, prog in (('scatter', s), ('square', sq)):
            mods[name] = _spirv.splice(_load_spv('scatter_af_grp'),
                                       scatter=(prog.tape.instrs, prog.tape.literals),
                                       tap=(prog.tap_tape.instrs, prog.tap_tape.literals))
        val = shutil.which('spirv-val') or os.path.join(os.path.dirname(sys.executable), 'spirv-val')
        if not os.path.exists(val):
            self.skipTest('spirv-val not found')
        for name, spv in mods.items():
            with tempfile.NamedTemporaryFile(suffix='.spv') as f:
                f.write(spv)
                f.flush()
                r = subprocess.run([val, '--target-env', 'vulkan1.2',
                                    '--uniform-buffer-standard-layout', f.name],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f'{name}: {r.stdout}{r.stderr}')

    def test_pack_prog_tables(self):
        """The decode below is the shader's prog_opvar / prog_vdeg / prog_nvar /
        prog_jop / prog_jch, over every dim (MAX_NDIM) and op."""
        from gsvk import _abi as A
        rng = np.random.default_rng(0)
        ndim, n_ops = A.MAX_NDIM, A.PROG_MAX_OPS
        vdeg = [list(rng.integers(1, 20, rng.integers(1, 5))) for _ in range(ndim)]
        opvar = [[int(rng.integers(0, len(vdeg[d]))) for d in range(ndim)] for _ in range(n_ops)]
        jet = [(int(rng.integers(0, 16)), int(rng.integers(0, 16))) for _ in range(A.PROG_MAX_JET)]
        w = A.pack_prog_tables(opvar, vdeg, jet)
        self.assertEqual(set(w), {f for f, _ in A.PROG_SPEC if f.startswith(
            ('prog_nvar_', 'prog_opvar_', 'prog_vdeg_', 'prog_jetw_'))})
        for j in range(n_ops):
            for d in range(ndim):
                e = j * 32 + d
                self.assertEqual((w[f'prog_opvar_{e // 16}'] >> (2 * (e & 15))) & 3, opvar[j][d])
        for d in range(ndim):
            self.assertEqual(((w[f'prog_nvar_{d // 16}'] >> (2 * (d & 15))) & 3) + 1, len(vdeg[d]))
            for v, g in enumerate(vdeg[d]):
                e = d * 4 + v
                self.assertEqual((w[f'prog_vdeg_{e // 8}'] >> (4 * (e & 7))) & 15,
                                 g if g <= 15 else 0)     # past 15: the program meta's
        for e, (op, ch) in enumerate(jet):
            b = (w[f'prog_jetw_{e >> 2}'] >> (8 * (e & 3))) & 255
            self.assertEqual((b & 15, b >> 4), (op, ch))
        for v in w.values():
            self.assertTrue(-2 ** 31 <= v < 2 ** 31)

    def test_grouped_builds_have_no_integer_reductions(self):
        """The grouped scatter classifies with ballots, shuffles and votes
        only: no integer subgroup reductions, the source of the NVIDIA 595
        REDUX fault (TUNING §1.11)."""
        from importlib.resources import files
        integer_reductions = {349, 351, 353, 354, 356, 357, 359, 360, 361}
        for spv in ('scatter_grp', 'scatter_af_grp'):
            data = (files('gsvk') / 'shaders' / 'spirv' / f'{spv}.spv').read_bytes()
            words = memoryview(data).cast('I')
            found, i = set(), 5
            while i < len(words):
                n, op = words[i] >> 16, words[i] & 0xFFFF
                if op in integer_reductions:
                    found.add(op)
                i += max(n, 1)
            with self.subTest(spv):
                self.assertEqual(found, set())


class NoPushDescriptor(unittest.TestCase):
    def test_unsupported(self):
        """The programmable kernels use push descriptors only; without them a
        call says so."""
        code = '''
            import numpy as np, gsvk, sys
            sys.path.insert(0, {repo!r})
            from tests.test_gather import case
            from tests.common import device_under_test
            dev = device_under_test()
            c, _, _ = case(dev, '1d_data')
            g = gsvk.Gather(lambda E, p, k: [E[0][0] - p[0]], components=2)
            try:
                g(c.tpbs, c.x, dev.tensor(c.primal), [dev.zeros((c.n, 1))], ins=[c.payload])
            except gsvk.UnsupportedError as e:
                print('UNSUPPORTED', e)
        '''
        from tests.common import REPO
        r = run_isolated(code.format(repo=str(REPO)), {'GS_VK_TUNED_FORCE_NO_PUSH_DESCRIPTOR': '1'})
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn('UNSUPPORTED', r.stdout)


if __name__ == '__main__':
    unittest.main()
