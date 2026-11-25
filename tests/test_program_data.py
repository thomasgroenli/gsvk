"""gsvk.Program and the spaces' data form (docs/PROGRAM.md, docs/SPACES.md
§3.5): a traced program kept as arrays, saved and loaded, replayed into
other programs' traces as the function it came from, evaluated on numbers,
and checked against the tapes' limits; a Space as arrays and back. Host
only, except TestOnDevice (GSVK_TEST_DEVICE, default 0)."""

from __future__ import annotations

import io
import unittest

import numpy as np

import gsvk
from gsvk import ops
from gsvk.errors import InvalidError
from gsvk.program import ISA
from tests.common import device_under_test

KV = gsvk.KnotVector


def residual(E, p, k):
    """A residual-like program: two slots, payload, scalars, a where."""
    r = p[1] * (E[0][1] - p[0])
    d = E[1][0] + 0.5 * E[0][0]
    return [r, ops.where(r > 0, ops.sqrt(r), k.m * r) + d * d]


def loss(r, p, k):
    """A loss-like program: one value, a row, a single output."""
    rr = ops.wrap(r, k.m)
    return 0.5 * rr * rr + 0.25 * p[0]


def saved(arrays) -> dict:
    """The arrays through an npz file, loaded without pickle."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def same_arrays(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                    and np.array_equal(a[k], b[k]) for k in a)


class AsData(unittest.TestCase):

    def test_round_trip(self):
        """arrays -> npz -> from_arrays gives the same arrays and digest; the
        parameters, scalars and what each parameter reads survive."""
        for fn, kinds in ((residual, ('basis', 'row')), (loss, ('value', 'row'))):
            P = gsvk.Program(fn, kinds)
            Q = gsvk.Program.from_arrays(saved(P.arrays()))
            self.assertTrue(same_arrays(P.arrays(), Q.arrays()))
            self.assertEqual(P.digest(), Q.digest())
            self.assertEqual(P, Q)
            self.assertEqual((Q.params, Q.names, Q.scalars, Q.single),
                             (P.params, P.names, P.scalars, P.single))
        R = gsvk.Program(residual, ('basis', 'row'))
        self.assertEqual(R.reads(0), [(0, 0), (0, 1), (1, 0)])
        self.assertEqual(R.reads(1), [0, 1])
        self.assertEqual(R.scalars, ('m',))
        L = gsvk.Program(loss, ('value', 'row'))
        self.assertTrue(L.reads(0))
        self.assertTrue(L.single)

    def test_digest_is_the_program(self):
        """Another literal, op or scalar is another digest; the same
        function traced twice is the same."""
        a = gsvk.Program(lambda r, k: 0.5 * r * r, ('value',))
        self.assertEqual(a.digest(), gsvk.Program(lambda r, k: 0.5 * r * r, ('value',)).digest())
        for other in (lambda r, k: 0.25 * r * r, lambda r, k: 0.5 * r + r,
                      lambda r, k: k.w * r * r):
            self.assertNotEqual(a.digest(), gsvk.Program(other, ('value',)).digest())

    def test_literal_bits(self):
        """Literals keep their float32 bits: -0.0 and 0.0 stay apart, and a
        Python float is rounded to float32 as a trace rounds it."""
        P = gsvk.Program(lambda r, k: [r + 0.0, r * 0.1, r * -0.0], ('value',))
        Q = gsvk.Program.from_arrays(saved(P.arrays()))
        bits = set(Q.arrays()['lits'].tolist())
        self.assertEqual(bits, {np.float32(v).view(np.uint32).item() for v in (0.0, 0.1, -0.0)})
        self.assertTrue(same_arrays(P.arrays(), Q.arrays()))
        folded = gsvk.Program(lambda r, k: [r + (-0.0), r - 0.0], ('value',))   # identities
        self.assertNotIn('lit', folded.arrays()['opnames'].tolist())

    def test_refusals(self):
        """from_arrays refuses an op this gsvk does not know, a newer
        instruction set, an operand after its user, a wrong arity, a leaf
        that names no parameter, and keys it does not expect."""
        good = gsvk.Program(residual, ('basis', 'row')).arrays()

        def broken(**change):
            a = {k: v.copy() for k, v in good.items()}
            a.update(change)
            return a
        names = good['opnames'].tolist()
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays(broken(opnames=np.array(['frobnicate' if n == 'sqrt' else n
                                                              for n in names])))
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays(broken(isa=np.array(ISA + 1, np.int64)))
        args = good['args'].copy()
        sub = names.index('sub')
        r = int(np.flatnonzero(good['op'] == sub)[0])
        args[r, 0] = r                                         # an operand at its own node
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays(broken(args=args))
        args = good['args'].copy()
        args[r, 2] = 0                                         # a third operand on a binary op
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays(broken(args=args))
        args = good['args'].copy()
        arg = names.index('arg')
        r = int(np.flatnonzero(good['op'] == arg)[0])
        args[r, 0] = 5                                         # parameter 5 of 2
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays(broken(args=args))
        with self.assertRaises(InvalidError):
            gsvk.Program.from_arrays({**good, 'extra': np.zeros(1)})

    def test_trace_refusals(self):
        """A parameter count that doesn't match the kinds, or an unknown kind."""
        with self.assertRaises(InvalidError):
            gsvk.Program(lambda E, p, k: [E[0][0]], ('basis',))
        with self.assertRaises(InvalidError):
            gsvk.Program(lambda E, k: [E[0][0]], ('tensor',))

    def test_pretty(self):
        """The printer shows the signature, the leaves by name and each op."""
        text = str(gsvk.Program(residual, ('basis', 'row')))
        self.assertTrue(text.startswith('program(E: basis, p: row, k) -> ['))
        for part in ('E[0][1]', 'p[1]', 'k.m', 'sqrt', 'sel', '0.5'):
            self.assertIn(part, text)


class AsFunction(unittest.TestCase):

    def test_gather_tapes(self):
        """A Gather of the Program compiles the tape of a Gather of the
        function, instruction for instruction."""
        P = gsvk.Program.from_arrays(saved(gsvk.Program(residual, ('basis', 'row')).arrays()))
        a = gsvk.Gather(residual, components=2, k=('m',))
        b = gsvk.Gather(P, components=2, k=('m',))
        self.assertEqual(a._tape.instrs, b._tape.instrs)
        self.assertEqual(a._tape.literals, b._tape.literals)
        self.assertEqual(a.jet, b.jet)

    def test_composition(self):
        """A program that calls a Program, and differentiates through it,
        compiles as the one calling the function: a forward with the loss
        times a weight, and its reverse seed in a Scatter."""
        L = gsvk.Program.from_arrays(saved(gsvk.Program(loss, ('value', 'row')).arrays()))

        def with_fn(inner):
            def fwd(E, p, k):
                r = E[0][0] - p[0]
                return [p[1] * inner(r, p, k)]

            def bwd(s, p, k):
                _, pb = gsvk.vjp(lambda r: p[1] * inner(r, p, k), s[0])
                return {(0, 0): pb(1.0)[0]}
            return fwd, bwd
        (fa, ba), (fb, bb) = with_fn(loss), with_fn(L)
        self.assertEqual(gsvk.Gather(fa, components=1, k=('m',))._tape.instrs,
                         gsvk.Gather(fb, components=1, k=('m',))._tape.instrs)
        sa, sb = gsvk.Scatter(ba, components=1, k=('m',)), gsvk.Scatter(bb, components=1, k=('m',))
        self.assertEqual(repr(sa), repr(sb))

    def test_derivatives(self):
        """gsvk.Derivatives of the Program finds the function's jet and saved
        entries."""
        P = gsvk.Program(residual, ('basis', 'row'))
        a, b = gsvk.Derivatives(residual), gsvk.Derivatives(P)
        self.assertEqual((a.jet, a.saved, a.n_outputs), (b.jet, b.saved, b.n_outputs))

    def test_map(self):
        """A Program of values is a Map's fn (a Map's input is its element)."""
        P = gsvk.Program(lambda x, y, k: [x * y + k.c], ('value', 'value'))
        m = gsvk.Map(P, k=('c',))
        out = gsvk.reference.map(m, [np.zeros((4, 1))], [np.arange(4.0)[:, None],
                                                         np.full((4, 1), 2.0)], k=[1.5], at={'c': 0})
        np.testing.assert_array_equal(out[0][0][:, 0], 2 * np.arange(4.0) + 1.5)

    def test_numbers(self):
        """On numpy arrays a Program evaluates as the function does on them
        (literals here are exact in float32)."""
        rng = np.random.default_rng(0)
        E = [[rng.normal(size=7), rng.normal(size=7)], [rng.normal(size=7)]]
        p = [rng.normal(size=7), rng.normal(size=7)]
        k = {'m': 1.25}
        got = gsvk.Program(residual, ('basis', 'row'))(E, p, k)

        class K:
            m = 1.25
        want = residual(E, p, K)
        for g, w in zip(got, want):
            np.testing.assert_allclose(g, w, rtol=1e-15, atol=0)
        L = gsvk.Program(loss, ('value', 'row'))
        r = rng.normal(size=5)
        np.testing.assert_allclose(L(r, [np.ones(5)], k), 0.5 * ops.wrap(r, 1.25) ** 2 + 0.25,
                                   rtol=1e-15)


class Limits(unittest.TestCase):

    def test_check(self):
        """check() compiles the forward, vjp, jvp and Jacobian tapes and
        returns their sizes; a program past the tape limit raises."""
        got = gsvk.Program(residual, ('basis', 'row')).check()
        self.assertEqual(set(got), {'forward', 'vjp', 'jvp', 'jacobian'})
        self.assertTrue(all(n > 0 for n, _, _ in got.values()))
        self.assertEqual(set(gsvk.Program(lambda p, k: [p[0] * 2.0], ('row',)).check()),
                         {'forward'})

        def long(r, k):
            for _ in range(600):
                r = ops.sin(r)
            return r
        with self.assertRaises(InvalidError):
            gsvk.Program(long, ('value',)).check()


class SpaceData(unittest.TestCase):

    def spaces(self):
        a = gsvk.bspline(KV(np.linspace(0, 1, 7)), 4)                            # periodic
        b = gsvk.bspline(KV(np.linspace(-1, 2, 5)).left_pad(3).right_pad(3), 4)  # clamped
        c = gsvk.bspline(KV(np.linspace(0, 3, 4)).left_pad(1).right_pad_inf(1), 2)  # a ghost
        s = gsvk.Space([a, b, c])
        return [s, s.dx(1), s.dx(0).dx(1)]

    def test_round_trip(self):
        """Space.arrays -> npz -> from_arrays keeps every field of every dim,
        the knot vectors' pads and ±∞ ghosts included."""
        for s in self.spaces():
            t = gsvk.Space.from_arrays(saved(s.arrays()))
            self.assertTrue(same_arrays(s.arrays(), t.arrays()))
            self.assertEqual(t.shape, s.shape)
        self.assertTrue(np.isinf(self.spaces()[0].arrays()['2/kv'][-1]))

    def test_refusals(self):
        """Missing or extra keys, a newer version, and a field that breaks
        Space1D's invariants are refused."""
        a = self.spaces()[0].arrays()
        with self.assertRaises(InvalidError):
            gsvk.Space.from_arrays({k: v for k, v in a.items() if k != '1/table'})
        with self.assertRaises(InvalidError):
            gsvk.Space.from_arrays({**a, 'version': np.array(99, np.int64)})
        with self.assertRaises(InvalidError):
            gsvk.Space.from_arrays({**a, '0/extent': np.array(5, np.int64)})     # 5 ∤ 6


class TestOnDevice(unittest.TestCase):

    def test_gather_results(self):
        """On the GPU, a Gather of the loaded Program writes what a Gather of
        the function writes, bit for bit."""
        dev = device_under_test()
        rng = np.random.default_rng(1)
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 9)).left_pad(3).right_pad(3), 4),
                            gsvk.bspline(KV(np.linspace(0, 2, 7)).left_pad(3).right_pad(3), 4)])
        axes, tpb0 = space.on(dev)
        _, tpb1 = space.dx(1).on(dev)
        n = 4000
        xw = np.column_stack([rng.uniform(0, 1, n), rng.uniform(0, 2, n)]).astype(np.float32)
        x = dev.empty(xw.shape, gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(xw), x)
        primal = dev.tensor(rng.normal(size=space.shape + (2,)).astype(np.float32))
        pay = dev.tensor(rng.normal(size=(n, 2)).astype(np.float32))
        K = dev.tensor(np.array([1.5], np.float32))
        P = gsvk.Program.from_arrays(saved(gsvk.Program(residual, ('basis', 'row')).arrays()))
        outs = []
        for fn in (residual, P):
            o = dev.zeros((n, 2))
            gsvk.Gather(fn, components=2, k=('m',))([tpb0, tpb1], x, primal, [o], ins=[pay],
                                                    k=K, at={'m': 0})
            outs.append(o.numpy())
        np.testing.assert_array_equal(outs[0], outs[1])
        self.assertTrue(np.isfinite(outs[0]).all())


if __name__ == '__main__':
    unittest.main()
