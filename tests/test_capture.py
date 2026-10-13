"""gsvk capture: a captured block, run at the block's exit and replayed, gives
what issuing the same calls again gives; replay redoes the calls' host-side
work (concat refills, versions, a nonlinear tap's merge check, the client's
hooks); what a capture refuses. Device under test: $GSVK_TEST_DEVICE
(default 0)."""

from __future__ import annotations

import threading
import types
import unittest

import numpy as np

import gsvk
from gsvk.errors import InvalidError
from tests.cases import CASES, make_case
from tests.common import device_under_test, rel_err, transfer_lock_order

TABLES = [np.array([[0, 1, 2, 3]], np.int32), np.array([[0, 1, 2]], np.int32)]
_MOVE = gsvk.Map(lambda c, k: [0.9 * c + 0.01])


def move(p):
    _MOVE([p], [p])


def build(dev, seed: int = 0):
    """Everything one body uses, identical for the same seed: a nonlinear
    gather (tables that are not the identity), a scatter through the
    default tap and one through a squaring tap (merged taps), a Map moving
    the primal, a 2D apply (concat), a sort (encode, histogram, permute)
    and copies."""
    rng = np.random.default_rng(seed)
    w = types.SimpleNamespace()
    c = make_case(dev, rng, **dict(CASES['2d_nonlinear'], tables=TABLES))
    w.case = c
    prog = c.program
    w.gather = gsvk.Gather(lambda E, p, k: (prog(E, p, k), [E[0][0] * E[1][1]]), components=2,
                           k=('a',))
    M = w.gather.widths[0]
    jet = w.gather.jet
    w.lin = gsvk.Scatter(lambda r, k: {e: r[i % M] for i, e in enumerate(jet)}, components=2)
    w.square = gsvk.Scatter(lambda r, k: [r[i % M] for i in range(len(jet))], components=2,
                            tap=lambda G, wt, k: {cc: sum((G[i] * wt[j] for i, (j, ce)
                                                           in enumerate(jet) if ce == cc), 0.0)
                                                  ** 2 for cc in range(2)})
    w.K = dev.tensor(np.array([c.consts['a']], np.float32))
    w.P = dev.tensor(c.primal)
    shape = c.primal.shape
    w.r, w.r2 = dev.zeros((c.n, M)), dev.zeros((c.n, M))
    w.sq = dev.zeros((c.n, 1))
    w.g, w.dg = dev.zeros(shape), dev.zeros(shape)
    w.S = dev.tensor(np.array([1e-6, 0, 0, 0], np.float32))
    w.upd = gsvk.Map(lambda p, g, k: [p - k.lr * g], k='lr')
    ext, order, n = (9, 8), 4, 3000
    w.tpb = [gsvk.upload_basis(dev, rng.standard_normal((e, order, order)).astype(np.float32))
             for e in ext]
    w.x = dev.tensor(gsvk.pack_encoded(np.stack([rng.uniform(0, e, n) for e in ext], 1)))
    w.pa = dev.tensor(rng.standard_normal((*ext, 2)).astype(np.float32))
    w.pb = dev.zeros((*ext, 2))
    w.da = dev.zeros((n, 2))
    w.axes = [gsvk.upload_axis(dev, np.linspace(0, 1, 9).astype(np.float32)) for _ in range(2)]
    w.xw = dev.tensor(rng.uniform(0, 1, (n, 2)).astype(np.float32))
    w.xe = dev.zeros((n, 2), gsvk.ENCODED)
    w.xs = dev.zeros((n, 2), gsvk.ENCODED)
    w.si = dev.zeros((n,), np.int32)
    w.bo = dev.zeros((gsvk.bucket_count(w.axes) + 1,), np.int32)
    w.c = dev.zeros((n, 2))
    return w


def body(w):
    c = w.case
    w.gather(c.tpbs, c.x, w.P, [w.r, w.sq], ins=[c.payload], k=w.K, at={'a': 0})
    w.lin(c.tpbs, c.x, w.g, ins=[w.r], accumulate=False)
    w.square(c.tpbs, c.x, w.dg, ins=[w.r], accumulate=False)
    w.upd([w.P], [w.P, w.g], k=w.S, at={'lr': 0})          # the primal moves
    w.gather(c.tpbs, c.x, w.P, [w.r2, w.sq], ins=[c.payload], k=w.K, at={'a': 0})
    gsvk.apply(w.tpb, w.x, w.pa, w.da, accumulate=False)
    gsvk.apply(w.tpb, w.x, w.pb, w.da, adjoint=True, accumulate=False)
    gsvk.encode(w.axes, w.xw, w.xe)
    gsvk.histogram(w.axes, w.xe, w.si, w.bo)
    gsvk.permute(w.xe, w.xs, w.si)
    w.c.zero()
    w.c.copy_(w.da)


FLOATS = ('P', 'r', 'r2', 'sq', 'g', 'dg', 'pb', 'da', 'c')


class CaptureReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def assert_same(self, a, b, what=''):
        """b (captured) against a (issued): floats to the atomics' order,
        the sort's buckets exactly, versions exactly."""
        for name in FLOATS:
            ga, gb = getattr(a, name).numpy(), getattr(b, name).numpy()
            self.assertLess(rel_err(gb, ga), 2e-5, f'{what}{name}')
        np.testing.assert_array_equal(b.xe.numpy(), a.xe.numpy())
        bo = a.bo.numpy()
        np.testing.assert_array_equal(b.bo.numpy(), bo)
        sa, sb = a.si.numpy(), b.si.numpy()
        for lo, hi in zip(bo[:-1], bo[1:]):                # order within a bucket is free
            np.testing.assert_array_equal(np.sort(sb[lo:hi]), np.sort(sa[lo:hi]))
        for name in vars(a):
            ta, tb = getattr(a, name), getattr(b, name)
            if isinstance(ta, gsvk.Tensor):
                self.assertEqual(tb.version - b.v0[name], ta.version - a.v0[name],
                                 f'{what}{name}.version')

    @staticmethod
    def versions(w):
        w.v0 = {n: t.version for n, t in vars(w).items() if isinstance(t, gsvk.Tensor)}

    def test_replay_is_reissue(self):
        """Every capturable op in one block: run at the exit and replayed
        twice, as the same calls issued three times."""
        a, b = build(self.dev), build(self.dev)
        self.versions(a)
        self.versions(b)
        for _ in range(3):
            body(a)
        with self.dev.capture() as cg:
            body(b)
        self.assertGreaterEqual(cg.n_ops, 12)
        cg.replay()
        cg.replay()
        self.assert_same(a, b)

    def test_concat_refresh(self):
        """Bases written between replays reach the next replay (the concat is
        refilled before it); bases the block writes are copied in place, after
        that write."""
        dev = self.dev
        a, b = build(dev, 2), build(dev, 2)
        scale = gsvk.Map(lambda c, k: [2.0 * c])

        def run(w):
            scale([w.tpb[1].coefficients], [w.tpb[1].coefficients])
            gsvk.apply(w.tpb, w.x, w.pa, w.da, accumulate=False)
        run(a)
        with dev.capture() as cg:
            run(b)
        np.testing.assert_array_equal(b.da.numpy(), a.da.numpy())
        new = np.random.default_rng(9).standard_normal(a.tpb[0].coefficients.shape)
        for w in (a, b):
            w.tpb[0].coefficients.write(new.astype(np.float32))
        run(a)
        cg.replay()
        np.testing.assert_array_equal(b.da.numpy(), a.da.numpy())

    def test_pinned_resources(self):
        """A capture keeps what its commands bind: its concat entry through
        nine other 2D applies (the cache holds eight), and the histogram's
        scratch through a larger histogram."""
        dev = self.dev
        a, b = build(dev, 3), build(dev, 3)

        def run(w):
            gsvk.apply(w.tpb, w.x, w.pa, w.da, accumulate=False)
            gsvk.histogram(w.axes, w.xe, w.si, w.bo)
        for w in (a, b):
            gsvk.encode(w.axes, w.xw, w.xe)
        run(a)
        with dev.capture() as cg:
            run(b)
        rng = np.random.default_rng(4)
        for _ in range(9):
            tpb = [gsvk.upload_basis(dev, rng.standard_normal((e, 4, 4)).astype(np.float32))
                   for e in (9, 8)]
            gsvk.apply(tpb, a.x, a.pa, dev.zeros(a.da.shape))
        n = 50_000
        big = dev.tensor(gsvk.pack_encoded(rng.uniform(0, 8, (n, 2))))
        gsvk.histogram(a.axes, big, dev.zeros((n,), np.int32), dev.zeros(a.bo.shape, np.int32))
        b.da.zero()
        b.bo.zero()
        cg.replay()
        np.testing.assert_array_equal(b.da.numpy(), a.da.numpy())
        np.testing.assert_array_equal(b.bo.numpy(), a.bo.numpy())

    def test_merge_tables_changed(self):
        """A table change that would pick another pipeline for a nonlinear
        tap (other dims merged) makes the replay raise; one that would not
        is read and passes."""
        dev = self.dev
        w = build(dev, 5)
        c = w.case
        w.gather(c.tpbs, c.x, w.P, [w.r, w.sq], ins=[c.payload], k=w.K, at={'a': 0})
        with dev.capture() as cg:
            w.square(c.tpbs, c.x, w.dg, ins=[w.r], accumulate=False)
        tb = c.tpbs[0][0].table
        tb.write(np.array([[1, 2, 3, 0]], np.int32))       # still no two taps alike
        cg.replay()
        tb.write(np.array([[0, 1, 1, 2]], np.int32))       # two taps on one coefficient
        with self.assertRaisesRegex(InvalidError, 'share a coefficient'):
            cg.replay()

    def test_replay_hooks(self):
        """before_replay runs before each replay is queued, and a gsvk call it
        issues runs ahead of the replayed commands; after_replay runs after.
        Neither runs for the block's own run."""
        dev = self.dev
        add = gsvk.Map(lambda a, k: [a + k.s], k=('s',))
        double = gsvk.Map(lambda a, k: [2.0 * a])
        a = dev.tensor(np.zeros(5, np.float32))
        S = dev.tensor(np.ones(1, np.float32))
        log = []
        with dev.capture() as cg:
            double([a], [a])
            cg.before_replay(lambda: (log.append('before'), add([a], [a], k=S, at={'s': 0})))
            cg.after_replay(lambda: log.append('after'))
        np.testing.assert_array_equal(a.numpy(), 0.0)
        self.assertEqual(log, [])
        cg.replay()
        np.testing.assert_array_equal(a.numpy(), 2.0)          # (0 + 1) * 2
        cg.replay()
        np.testing.assert_array_equal(a.numpy(), 6.0)          # (2 + 1) * 2
        self.assertEqual(log, ['before', 'after'] * 2)
        with self.assertRaises(InvalidError):
            cg.before_replay(None)
        with self.assertRaises(InvalidError):
            cg.after_replay(3)

    def test_refused(self):
        dev = self.dev
        w = build(dev, 6)
        refused = [
            (lambda: w.g.numpy(), 'host transfer'),
            (lambda: w.g.write(np.zeros(w.g.shape, np.float32)), 'host transfer'),
            (lambda: w.K.write(np.ones(1, np.float32)), 'host transfer'),
            (lambda: gsvk.order_stats(w.tpb, w.x, w.pa.shape, [64]), 'host transfer'),
            (lambda: dev.capture().__enter__(), 'do not nest'),
        ]
        for f, msg in refused:
            with self.assertRaisesRegex(InvalidError, msg):
                with dev.capture():
                    f()
        with dev.capture() as cg:
            move(w.P)
            with self.assertRaisesRegex(InvalidError, 'inside its own block'):
                cg.replay()
        with self.assertRaisesRegex(InvalidError, 'the block raised'):
            cg2 = dev.capture()
            try:
                with cg2:
                    move(w.P)
                    raise KeyError('x')
            except KeyError:
                pass
            cg2.replay()
        with self.assertRaisesRegex(InvalidError, 'records one block'):
            with cg:
                pass

    def test_ran_once_when_block_raised(self):
        """The calls before an exception were issued, so they run."""
        dev = self.dev
        x = dev.zeros((100,))
        one = gsvk.Map(lambda a, k: [a + 1.0])
        try:
            with dev.capture():
                one([x], [x])
                raise KeyError('x')
        except KeyError:
            pass
        np.testing.assert_array_equal(x.numpy(), 1.0)

    def test_freed_and_released(self):
        dev = self.dev
        x, y = dev.zeros((100,)), dev.zeros((100,))
        one = gsvk.Map(lambda a, k: [a + 1.0])
        with dev.capture() as cg:
            one([y], [x])
        x.free()
        with self.assertRaisesRegex(InvalidError, 'freed'):
            cg.replay()
        x = dev.zeros((100,))
        with dev.capture() as cg:
            one([y], [x])
        gsvk.release(dev)
        with self.assertRaisesRegex(InvalidError, 'kernel was released'):
            cg.replay()

    def test_other_threads_run(self):
        """A capture is the recording thread's: another thread's calls run
        (and read back) while the block is open."""
        dev = self.dev
        x, y = dev.zeros((1000,)), dev.zeros((1000,))
        one = gsvk.Map(lambda a, k: [a + 1.0])
        seen = []
        with dev.capture():
            one([x], [x])
            t = threading.Thread(target=lambda: (one([y], [y]), seen.append(y.numpy()[0])))
            t.start()
            t.join()
        self.assertEqual(seen, [1.0])
        self.assertEqual(x.numpy()[0], 1.0)

    def test_no_transfer_under_device_lock(self):
        """Capturing and replaying start no Device transfer under the device
        lock (tests/common.py transfer_lock_order)."""
        dev = self.dev
        w = build(dev, 7)
        bad = []
        with transfer_lock_order(dev, bad):
            with dev.capture() as cg:
                body(w)
            w.case.tpbs[0][0].table.write(np.array([[1, 2, 3, 0]], np.int32))
            move(w.P)
            cg.replay()
        self.assertEqual(bad, [], '\n'.join(bad))


if __name__ == '__main__':
    unittest.main()
