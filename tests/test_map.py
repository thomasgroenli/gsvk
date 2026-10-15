"""gsvk.Map: tracing, the map kernel against the float64 host evaluation of
the same tape, aliasing, scalar slots, the reductions (double-float sum,
NaN-propagating max / min), validation. Device under test:
$GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import ops
from gsvk.errors import InvalidError, ShapeError
from tests.common import REPO, device_under_test, run_isolated, transfer_lock_order


def host(m: gsvk.Map, ins, kvals=()):
    """The Map's outputs (n, n_out) and per-element reduced values (n,) in
    float64, from its graph (gsvk/_trace.py evaluate)."""
    from gsvk._trace import evaluate
    ins = [np.asarray(a, np.float64).reshape(-1) for a in ins]
    n = len(ins[0]) if ins else 0
    tp = m._tape
    vals = evaluate(tp.g, [o[2] for o in tp.outs],
                    lambda t: ins[t[1]] if t[0] == 'in' else float(kvals[t[1]]), n)
    outs = [v for (kind, _, _), v in zip(tp.outs, vals) if kind == 'sts']
    red = [v for (kind, _, _), v in zip(tp.outs, vals) if kind == 'stg']
    return (np.stack(outs, 1) if outs else np.zeros((n, 0))), (red[0] if red else np.zeros(n))


def every_op(a, b, k):
    """Every function of the instruction set, on arguments inside their domains."""
    return [ops.exp(0.5 * a) * ops.sin(b) + ops.cos(a * k.w) + ops.log(a * a + 0.5)
            + ops.sqrt(b * b + 1.0) - ops.tanh(b) + ops.atan2(a, b + 3.0)
            + ops.pow(b * b + 0.5, 0.7 + 0.1 * a) + ops.rsqrt(a * a + 2.0) + a / (b * b + 1.5)
            + ops.log1p(0.1 * b) + ops.expm1(0.2 * a) + 2.0 / (a * a + 1.0),
            ops.min(a, b) * ops.max(b, -0.2) + ops.wrap(a - b, 1.5) + ops.sign(a) * abs(b)
            + ops.where((a > 0.1) | ~(b >= 0.0), b ** 2, -a) + ops.round(2 * a) * 0.5 - k.v]


class MapTracer(unittest.TestCase):
    def test_shapes(self):
        m = gsvk.Map(every_op, k=('w', 'v'))
        self.assertEqual((m.n_in, m.n_out, m.names, m.reduce), (2, 2, ('w', 'v'), None))
        d = gsvk.Map(lambda x, y, k: ([], x * y), k='s', sum='s')
        self.assertEqual((d.n_in, d.n_out, d.reduce), (2, 0, ('sum', 's')))
        f = gsvk.Map(lambda k: [0.0])                         # a fill: no inputs
        self.assertEqual((f.n_in, f.n_out), (0, 1))
        self.assertIn('2 in, 0 out', repr(d))

    def test_host_semantics(self):
        """The tape's host evaluation is the program on numpy (gsvk.ops on arrays)."""
        rng = np.random.default_rng(0)
        a, b = rng.standard_normal(500), rng.standard_normal(500)

        class K:
            w, v = 0.7, -1.25
        out, _ = host(gsvk.Map(every_op, k=('w', 'v')), [a, b], [K.w, K.v])
        want = np.stack([np.asarray(r, np.float64) for r in every_op(a, b, K)], 1)
        np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6)

    def test_errors(self):
        cases = [
            (lambda: gsvk.Map(3), 'callable'),
            (lambda: gsvk.Map(lambda x, k: [x], k=('a b',)), 'identifier'),
            (lambda: gsvk.Map(lambda x, k: [x], k=('_a',)), 'identifier'),
            (lambda: gsvk.Map(lambda x, k: [x], k=('a', 'a')), 'repeat'),
            (lambda: gsvk.Map(lambda x, k: [x], k=tuple(f'a{i}' for i in range(17))), 'at most'),
            (lambda: gsvk.Map(lambda x, k: ([], x), k=('a', 'b'), sum='a', max='b'), 'one reduction'),
            (lambda: gsvk.Map(lambda x, k: ([], x), k=('a',), sum='b'), 'not among'),
            (lambda: gsvk.Map(lambda *xs: [xs[0]]), 'positional'),
            (lambda: gsvk.Map(lambda x, *, k: [x]), 'positional'),
            (lambda: gsvk.Map(lambda x, k: x), 'list of outputs'),
            (lambda: gsvk.Map(lambda x, k: [x], k='s', sum='s'), '(outputs, value)'),
            (lambda: gsvk.Map(lambda x, k: [x * k.nope], k='s'), 'k.nope'),
            (lambda: gsvk.Map(lambda x, k: [x + setattr(k, 's', 1)], k='s'), 'read-only'),
            (lambda: gsvk.Map(lambda x, k: [True]), 'output 0 is a bool'),
            (lambda: gsvk.Map(lambda k: []), 'no inputs and no outputs'),
            (lambda: gsvk.Map(lambda x, k: []), 'no outputs'),
            (lambda: gsvk.Map(lambda x, k: [x if x > 0 else -x]), 'map program: a traced comparison'),
            (lambda: gsvk.Map(lambda x, k: [x * np.float32(2) if float(x) else x]), 'map program'),
        ]
        for f, msg in cases:
            with self.assertRaises(InvalidError, msg=msg) as cm:
                f()
            self.assertIn(msg, str(cm.exception))


class MapKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def S(self, *vals):
        return self.dev.tensor(np.array(vals + (0.0,) * (8 - len(vals)), np.float32))

    def test_every_op(self):
        """Every op on the GPU against the float64 tape, n not a multiple of
        the workgroup; hardware sin / cos / log (GATHER.md §2: accuracy)."""
        rng = np.random.default_rng(1)
        n = 100_003
        a, b = (rng.standard_normal(n).astype(np.float32) for _ in range(2))
        m = gsvk.Map(every_op, k=('w', 'v'))
        S = self.S(0.0, 0.7, 0.0, -1.25)
        o0, o1 = self.dev.zeros((n,)), self.dev.zeros((n,))
        m([o0, o1], [self.dev.tensor(a), self.dev.tensor(b)], k=S, at={'w': 1, 'v': 3})
        want, _ = host(m, [a, b], [np.float32(0.7), np.float32(-1.25)])
        for got, w in ((o0, want[:, 0]), (o1, want[:, 1])):
            np.testing.assert_allclose(got.numpy(), w, rtol=2e-5, atol=2e-5)

    def test_nan_semantics(self):
        """min / max / sign propagate NaN, comparisons with NaN are false,
        isnan is true for NaN only (not ±inf), elementwise as on the host
        (map runs IEEE-exact)."""
        rng = np.random.default_rng(2)
        n = 1000
        x = rng.standard_normal(n).astype(np.float32)
        p = rng.standard_normal(n).astype(np.float32)
        p[::5] = np.nan
        p[1::7], p[2::7] = np.inf, -np.inf
        m = gsvk.Map(lambda x, p, k: [ops.min(x, p), ops.min(p, x), ops.max(x, p),
                                      ops.max(p, x), ops.sign(p) + x,
                                      ops.where(p > x, 1.0, 2.0) + x,
                                      ops.where(p <= x, 1.0, 2.0) + x,
                                      ops.where(ops.isnan(p), 1.0, 2.0) + x,
                                      ops.where(~ops.isnan(p), x - p, 0.0)])
        outs = [self.dev.zeros((n,)) for _ in range(9)]
        m(outs, [self.dev.tensor(x), self.dev.tensor(p)])
        want, _ = host(m, [x, p])
        for j, o in enumerate(outs):
            got = o.numpy()
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want[:, j]), str(j))
            ok = ~np.isnan(want[:, j])
            np.testing.assert_allclose(got[ok], want[ok, j], rtol=1e-6, atol=1e-6)

    def test_aliasing(self):
        """An output that is an input is read before it is written, element
        by element: in-place updates, a swap, one tensor as two inputs."""
        rng = np.random.default_rng(3)
        n = 70_001
        xh, yh = (rng.standard_normal(n).astype(np.float32) for _ in range(2))
        x, y = self.dev.tensor(xh), self.dev.tensor(yh)
        S = self.S(2.5)
        gsvk.Map(lambda x, y, k: [y + k.a * x], k='a')([y], [x, y], k=S, at={'a': 0})
        y_want = (yh.astype(np.float64) + 2.5 * xh).astype(np.float32)
        np.testing.assert_allclose(y.numpy(), y_want, rtol=0, atol=2e-6)
        y.write(yh)
        gsvk.Map(lambda a, b, k: [b, a])([x, y], [x, y])       # swap in place
        np.testing.assert_array_equal(x.numpy(), yh)
        np.testing.assert_array_equal(y.numpy(), xh)
        gsvk.Map(lambda a, b, k: [a * b])([x], [y, y])          # one tensor, two inputs
        np.testing.assert_array_equal(x.numpy(), xh * xh)
        gsvk.Map(lambda a, b, k: [a - b, b + a])([y, x], [y, x])  # outputs in another order
        x2 = xh * xh
        np.testing.assert_array_equal(y.numpy(), xh - x2)
        np.testing.assert_array_equal(x.numpy(), x2 + xh)

    def test_shapes_flat(self):
        """Tensors pair up in memory order whatever their shapes."""
        a = np.arange(12, dtype=np.float32).reshape(4, 3)
        out = self.dev.zeros((12,))
        gsvk.Map(lambda x, k: [2.0 * x])([out], [self.dev.tensor(a)])
        np.testing.assert_array_equal(out.numpy(), 2 * a.reshape(-1))

    def test_scalar_slots(self):
        """Scalars are read on the GPU when the call runs: a recorded call sees
        S's new values, and another at= mapping reuses the pipeline."""
        from gsvk._kernel import kernel_for
        n = 5000
        x = self.dev.tensor(np.ones(n, np.float32))
        y = self.dev.zeros((n,))
        S = self.S(1.0, 2.0, 3.0)
        m = gsvk.Map(lambda x, k: [k.a * x + k.b], k=('a', 'b'))
        m([y], [x], k=S, at={'a': 0, 'b': 1})
        np.testing.assert_array_equal(y.numpy(), 3.0)
        mk = kernel_for(self.dev).map
        programs = len(mk.programs)
        m([y], [x], k=S, at={'a': 2, 'b': 0})
        np.testing.assert_array_equal(y.numpy(), 4.0)
        S.write(np.array([10, 20, 30, 0, 0, 0, 0, 0], np.float32))
        m([y], [x], k=S, at={'a': 0, 'b': 1})                   # the recorded call again
        np.testing.assert_array_equal(y.numpy(), 30.0)
        self.assertEqual(len(mk.programs), programs)

    def test_sum(self):
        """Double-float: within about one float32 rounding of the exact sum of
        the float32 values, including heavy cancellation; the same bits on
        every run; sizes around the workgroup and the grid cap."""
        rng = np.random.default_rng(4)
        S = self.S()
        dot = gsvk.Map(lambda a, b, k: ([], a * b), k='s', sum='s')
        for n in (0, 1, 255, 256, 257, 4096, 1024 * 256 * 3 + 7):
            a = rng.standard_normal(n).astype(np.float32)
            b = rng.standard_normal(n).astype(np.float32)
            ta, tb = self.dev.tensor(a), self.dev.tensor(b)
            dot([], [ta, tb], k=S, at={'s': 5})
            got = S.numpy()[5]
            prods = (a * b).astype(np.float64)       # the GPU's float32 products
            exact = float(np.sum(np.sort(prods)))     # float64; ~1e-16 relative
            self.assertLessEqual(abs(got - exact), 2 * np.spacing(np.float32(abs(exact))) + 1e-30,
                                 f'n={n}: {got} vs {exact}')
            bits = {S.numpy()[5].tobytes()}
            for _ in range(3):
                dot([], [ta, tb], k=S, at={'s': 5})
                bits.add(S.numpy()[5].tobytes())
            self.assertEqual(len(bits), 1, f'n={n}')
        # Cancellation: +-1e8 pairs around small values. A float32 sum loses
        # the small values; double-float keeps them.
        n = 300_001
        v = rng.standard_normal(n).astype(np.float32)
        big = np.where(np.arange(n) % 2 == 0, 1e8, -1e8).astype(np.float32)
        big[-1] = 0.0
        x = np.empty(2 * n, np.float32)
        x[0::2], x[1::2] = big, v
        one = self.dev.tensor(np.ones(2 * n, np.float32))
        dot([], [self.dev.tensor(x), one], k=S, at={'s': 1})
        exact = float(np.sum(v.astype(np.float64)))
        self.assertLessEqual(abs(S.numpy()[1] - exact), 2 * np.spacing(np.float32(abs(exact))))

    def test_sum_pair(self):
        """sum=('hi', 'lo') writes the double-float pair: hi is what sum='hi'
        writes, and hi + lo is the float32 values' sum to about float64's
        accuracy, cancellation included."""
        rng = np.random.default_rng(8)
        S = self.S()
        one = gsvk.Map(lambda a, k: ([], a), k='s', sum='s')
        pair = gsvk.Map(lambda a, k: ([], a), k=('hi', 'lo'), sum=('hi', 'lo'))
        n = 300_001
        v = (rng.standard_normal(n) * 1e-3).astype(np.float32)
        big = np.where(np.arange(n) % 2 == 0, 1e8, -1e8).astype(np.float32)
        big[-1] = 1.0
        x = np.empty(2 * n, np.float32)
        x[0::2], x[1::2] = big, v
        for vals in (x, rng.standard_normal(4097).astype(np.float32), np.zeros(0, np.float32)):
            t = self.dev.tensor(vals)
            one([], [t], k=S, at={'s': 0})
            pair([], [t], k=S, at={'hi': 3, 'lo': 6})
            got = S.numpy()
            exact = float(np.sum(np.sort(vals.astype(np.float64))))
            self.assertEqual(got[3].tobytes(), got[0].tobytes())
            self.assertLessEqual(abs(float(got[3]) + float(got[6]) - exact),
                                 1e-15 * max(1.0, float(np.abs(vals).sum())))
        with self.assertRaises(InvalidError):
            gsvk.Map(lambda a, k: ([], a), k=('hi',), sum=('hi', 'lo'))
        with self.assertRaises(InvalidError):
            gsvk.Map(lambda a, k: ([], a), k=('hi',), sum=('hi', 'hi'))
        with self.assertRaises(InvalidError):
            gsvk.Map(lambda a, k: ([], a), k=('hi', 'lo'), max=('hi', 'lo'))

    def test_max_min(self):
        """NaN propagates; inf counts; no elements give -inf / +inf; a
        reduction shares its pass with outputs."""
        rng = np.random.default_rng(5)
        n = 300_000
        x = rng.standard_normal(n).astype(np.float32)
        tx = self.dev.tensor(x)
        S = self.S()
        mx = gsvk.Map(lambda a, k: ([], abs(a)), k='m', max='m')
        mn = gsvk.Map(lambda a, k: ([2.0 * a], a), k='m', min='m')
        o = self.dev.zeros((n,))
        mx([], [tx], k=S, at={'m': 0})
        mn([o], [tx], k=S, at={'m': 1})
        self.assertEqual(S.numpy()[0], np.abs(x).max())
        self.assertEqual(S.numpy()[1], x.min())
        np.testing.assert_array_equal(o.numpy(), 2 * x)
        x[[7, n - 3]] = (np.inf, -np.inf)
        tx.write(x)
        mx([], [tx], k=S, at={'m': 0})
        mn([o], [tx], k=S, at={'m': 1})
        self.assertEqual(tuple(S.numpy()[:2]), (np.inf, -np.inf))
        x[n // 2] = np.nan
        tx.write(x)
        mx([], [tx], k=S, at={'m': 0})
        mn([o], [tx], k=S, at={'m': 1})
        self.assertTrue(np.isnan(S.numpy()[:2]).all())
        e = self.dev.zeros((0,))
        mx([], [e], k=S, at={'m': 0})
        mn([e], [e], k=S, at={'m': 1})
        self.assertEqual(tuple(S.numpy()[:2]), (-np.inf, np.inf))

    def test_fused_step(self):
        """A preconditioned CG update in one pass: r -= alpha Ap, z = r / (d + mu),
        rz = sum r z, the program reading rz's old value too."""
        rng = np.random.default_rng(6)
        n = 200_000
        r, ap = (rng.standard_normal(n).astype(np.float32) for _ in range(2))
        d = (rng.random(n) + 0.5).astype(np.float32)

        def fn(r, ap, d, k):
            r1 = r - k.alpha * ap
            z = r1 / (d + k.mu)
            return [r1, z, z * k.rz], r1 * z
        step = gsvk.Map(fn, k=('alpha', 'mu', 'rz'), sum='rz')
        tr, tz, tw = self.dev.tensor(r), self.dev.zeros((n,)), self.dev.zeros((n,))
        S = self.S(0.0, 4.0, 0.0, 0.25, 0.5)
        step([tr, tz, tw], [tr, self.dev.tensor(ap), self.dev.tensor(d)], k=S,
             at={'alpha': 3, 'mu': 4, 'rz': 1})
        out, val = host(step, [r, ap, d], [0.25, 0.5, 4.0])
        np.testing.assert_allclose(tr.numpy(), out[:, 0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(tz.numpy(), out[:, 1], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(tw.numpy(), out[:, 2], rtol=1e-5, atol=1e-6)
        self.assertLess(abs(S.numpy()[1] - val.sum()) / val.sum(), 1e-6)

    def test_versions(self):
        """Writes bump the outputs' versions (and k's with a reduction), so
        caches keyed on (uid, version), the fit's linearisation, see them."""
        x, y = self.dev.zeros((10,)), self.dev.zeros((10,))
        S = self.S()
        vx, vy, vs = x.version, y.version, S.version
        gsvk.Map(lambda a, k: [a + 1.0])([y], [x])
        self.assertEqual((x.version, y.version, S.version), (vx, vy + 1, vs))
        gsvk.Map(lambda a, k: ([], a), k='s', sum='s')([], [y], k=S, at={'s': 0})
        self.assertEqual(S.version, vs + 1)
        self.assertEqual(S.numpy()[0], 10.0)

    def test_no_transfer_under_device_lock(self):
        """Map's calls, from the device's first (map.comp.glsl's partials are
        zeroed there): no Device transfer starts under the device lock
        (tests/common.py transfer_lock_order)."""
        gsvk.release(self.dev)                   # the next call builds the map kernel again
        x, y, S = self.dev.zeros((1000,)), self.dev.zeros((1000,)), self.S()
        bad = []
        with transfer_lock_order(self.dev, bad):
            gsvk.Map(lambda a, k: ([a + 1.0], a), k='s', sum='s')([y], [x], k=S, at={'s': 0})
            gsvk.Map(lambda a, b, k: [a * b])([x], [x, y])
        self.assertEqual(bad, [], '\n'.join(bad))
        self.assertEqual(S.numpy()[0], 0.0)

    def test_call_errors(self):
        dev = self.dev
        x, y, z = dev.zeros((10,)), dev.zeros((10,)), dev.zeros((11,))
        S = self.S()
        axpy = gsvk.Map(lambda x, y, k: [y + k.a * x], k='a')
        dot = gsvk.Map(lambda a, b, k: ([], a * b), k='s', sum='s')
        plain = gsvk.Map(lambda a, k: [a])
        freed = dev.zeros((10,))
        freed.free()
        many = gsvk.Map(eval('lambda ' + ', '.join(f'x{i}' for i in range(17)) + ', k: [x0]'))
        cases = [
            (lambda: axpy(y, [x, y], k=S, at={'a': 0}), 'list of tensors', InvalidError),
            (lambda: axpy([y], [x], k=S, at={'a': 0}), '1 inputs', InvalidError),
            (lambda: axpy([y, x], [x, y], k=S, at={'a': 0}), '2 outputs', InvalidError),
            (lambda: axpy([y], [x, z], k=S, at={'a': 0}), 'elements', ShapeError),
            (lambda: axpy([y], [x, dev.zeros((10,), np.int32)], k=S, at={'a': 0}), 'float32',
             InvalidError),
            (lambda: axpy([y], [x, freed], k=S, at={'a': 0}), 'freed', InvalidError),
            (lambda: gsvk.Map(lambda a, b, k: [a, b])([y, y], [x, x]), 'twice', InvalidError),
            (lambda: axpy([y], [x, y]), 'pass k', InvalidError),
            (lambda: axpy([S], [S, S], k=S, at={'a': 0}), 'not be an output', InvalidError),
            (lambda: axpy([y], [x, y], k=S), 'at names', InvalidError),
            (lambda: axpy([y], [x, y], k=S, at={'a': 0, 'b': 1}), 'at names', InvalidError),
            (lambda: axpy([y], [x, y], k=S, at={'a': 8}), 'element of k', InvalidError),
            (lambda: axpy([y], [x, y], k=S, at={'a': True}), 'element of k', InvalidError),
            (lambda: axpy([y], [x, y], k=dev.zeros((8,), np.int32), at={'a': 0}), 'float32',
             InvalidError),
            (lambda: plain([y], [x], k=S), 'reads no scalars', InvalidError),
            (lambda: dot([], [x, y], k=S, at={'s': -1}), 'element of k', InvalidError),
            (lambda: many([y], [dev.zeros((10,)) for _ in range(17)]), 'distinct tensors',
             InvalidError),
        ]
        for f, msg, exc in cases:
            with self.assertRaises(exc, msg=msg) as cm:
                f()
            self.assertIn(msg, str(cm.exception))

    def test_spirv(self):
        """The spliced modules validate (spirv-val, when on PATH or next to the
        interpreter), with and without aliased bindings."""
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        from gsvk import _spirv
        from gsvk._pipeline import _load_spv
        val = shutil.which('spirv-val') or os.path.join(os.path.dirname(sys.executable), 'spirv-val')
        if not os.path.exists(val):
            self.skipTest('spirv-val not found')
        m = gsvk.Map(lambda a, b, k: ([*every_op(a, b, k), a], a * b), k=('w', 'v', 's'), sum='s')
        base = _load_spv('map')
        for slots_in, slots_out in (((0, 1), (2, 3, 4)), ((0, 1), (1, 0, 2)), ((0, 0), (0, 1, 2))):
            spv = _spirv.splice_map(base, m._tape.instrs, m._tape.literals, slots_in, slots_out)
            with tempfile.NamedTemporaryFile(suffix='.spv') as f:
                f.write(spv)
                f.flush()
                r = subprocess.run([val, '--target-env', 'vulkan1.2',
                                    '--uniform-buffer-standard-layout', f.name],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f'{slots_in} {slots_out}: {r.stdout}{r.stderr}')


class MapNoPushDescriptor(unittest.TestCase):
    def test_unsupported(self):
        """Map pipelines use push descriptors only; without them Map says so."""
        code = '''
            import sys
            sys.path.insert(0, {repo!r})
            import gsvk
            from tests.common import device_under_test
            dev = device_under_test()
            x = dev.zeros((4,))
            try:
                gsvk.Map(lambda a, k: [a])([x], [x])
            except gsvk.UnsupportedError as e:
                print('UNSUPPORTED', e)
        '''
        r = run_isolated(code.format(repo=str(REPO)), {'GSVK_FORCE_NO_PUSH_DESCRIPTOR': '1'})
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn('UNSUPPORTED', r.stdout)


if __name__ == '__main__':
    unittest.main()
