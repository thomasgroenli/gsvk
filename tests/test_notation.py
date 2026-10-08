"""The x @ A @ c notation: SpaceMatrix, its adjoint, Spline
(docs/SPACES.md §2, §3.4)."""

from __future__ import annotations

import contextlib
import math
import unittest
from unittest import mock

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import assert_encodes_like, device_under_test, rel_err

KV = gsvk.KnotVector
TOL = 2e-5


def reference_forward(space, x_encoded, c):
    """f(x) from gsvk.reference.apply, NaN where a position is masked."""
    want = ref.apply([s.pieces.astype(np.float32) for s in space], [s.stride for s in space],
                     [s.table for s in space], x_encoded, c.copy(),
                     np.zeros((len(x_encoded), c.shape[-1]), np.float32))
    want[np.isnan(x_encoded['frac']).any(axis=1)] = np.nan
    return want


def reference_adjoint(space, x_encoded, r):
    return ref.apply([s.pieces.astype(np.float32) for s in space], [s.stride for s in space],
                     [s.table for s in space], x_encoded,
                     np.zeros((*space.shape, r.shape[-1]), np.float32), r.copy(), True)


@contextlib.contextmanager
def dirty_empty():
    """Device.empty hands out float32 tensors full of 123.0, so a result
    cannot depend on fresh memory being zero."""
    real = gsvk.Device.empty

    def empty(self, shape, dtype=np.float32):
        t = real(self, shape, dtype)
        return t.fill_(123.0) if np.dtype(dtype) == np.float32 else t

    with mock.patch.object(gsvk.Device, 'empty', empty):
        yield


class Notation(unittest.TestCase):

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(41)
        b = np.sort(self.rng.uniform(0.0, 6.0, 9))
        self.b = b
        self.A = gsvk.Space([
            gsvk.bspline(KV(b).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1), 4),
            gsvk.ispline(KV(b).right_pad_inf(1), 4),
            gsvk.Space1D(KV(b), self.rng.standard_normal((1, 2, 3)), stride=2, extent=16),  # DG
        ])
        n = 400
        x = np.stack([self.rng.uniform(b[0] - 3, b[-1] + 3, n) for _ in range(3)], 1)
        x[:3, 0] = [math.inf, -math.inf, b[-1]]
        x[3:5, 1] = [math.inf, -math.inf]
        x[5, 2] = math.nan
        x[6, 2] = math.inf                            # periodic axis: masked
        self.x = x.astype(np.float32)
        self.X = self.dev.tensor(self.x)
        self.c = self.rng.standard_normal((*self.A.shape, 2)).astype(np.float32)
        self.C = self.dev.tensor(self.c)

    def test_forward(self):
        M = self.X @ self.A
        self.assertIsInstance(M, gsvk.SpaceMatrix)
        self.assertEqual(M.n_samples, len(self.x))
        enc = M.x_encoded.numpy()
        assert_encodes_like(self, [s.kv for s in self.A], self.x, enc)
        with dirty_empty():
            got = (M @ self.C).numpy()
        want = reference_forward(self.A, enc, self.c)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        self.assertTrue(np.isnan(got[[5, 6]]).all())
        self.assertLess(rel_err(got, want), TOL)

    def test_brackets(self):
        """(x @ A) @ c and x @ (A @ c) are the same computation."""
        f = self.A @ self.C
        self.assertIsInstance(f, gsvk.Spline)
        a = ((self.X @ self.A) @ self.C).numpy()
        with dirty_empty():
            np.testing.assert_array_equal(a, (self.X @ f).numpy())
        np.testing.assert_array_equal(a, (self.x @ f).numpy())        # numpy on the left

    def test_adjoint(self):
        M = self.X @ self.A
        r = self.rng.standard_normal((len(self.x), 3)).astype(np.float32)
        R = self.dev.tensor(r)
        want = reference_adjoint(self.A, M.x_encoded.numpy(), r)
        with dirty_empty():
            got = M.T @ R
        self.assertEqual(got.shape, (*self.A.shape, 3))
        self.assertLess(rel_err(got.numpy(), want), TOL)
        self.assertIs(M.T.T, M)
        out = self.dev.empty(got.shape).fill_(7.0)    # overwritten, not added to
        M.T.apply(R, out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), want), TOL)
        M.T.apply(R, out)
        self.assertLess(rel_err(out.numpy(), 2 * want), TOL)

    def test_apply_accumulates(self):
        M = self.X @ self.A
        want = reference_forward(self.A, M.x_encoded.numpy(), self.c)
        masked = np.isnan(want).any(axis=1)
        d = self.dev.empty((len(self.x), 2)).fill_(1.0)
        M.apply(self.C, d)
        got = d.numpy()
        self.assertLess(rel_err(got[~masked], want[~masked] + 1), TOL)
        np.testing.assert_array_equal(got[masked], 1.0)
        M.apply(self.C, d, accumulate=False)
        got = d.numpy()
        self.assertLess(rel_err(got[~masked], want[~masked]), TOL)
        np.testing.assert_array_equal(got[masked], 1.0)   # a masked row keeps what it held

    def test_new_tensors(self):
        M = self.X @ self.A
        a, b = M @ self.C, M @ self.C
        self.assertIsNot(a, b)
        self.assertNotEqual(a.uid, b.uid)

    def test_update_and_derivatives(self):
        """M.dx shares the encoded positions; update moves the bundle."""
        M = self.X @ self.A
        D = M.dx(1)
        self.assertIs(D.x_encoded, M.x_encoded)
        f = self.A @ self.C
        np.testing.assert_array_equal((D @ self.C).numpy(), (self.X @ f.dx(1)).numpy())
        x2 = self.x[::-1].copy()
        X2 = self.dev.tensor(x2)
        M.update(X2)
        np.testing.assert_array_equal((M @ self.C).numpy(), (X2 @ f).numpy())
        np.testing.assert_array_equal((D @ self.C).numpy(), (X2 @ f.dx(1)).numpy())
        want = reference_forward(self.A.dx(1), D.x_encoded.numpy(), self.c)
        self.assertLess(rel_err((D @ self.C).numpy(), want), TOL)
        with self.assertRaises(gsvk.ShapeError):
            M.update(self.dev.tensor(x2[:-1]))

    def test_validation(self):
        A, C = self.A, self.C
        with self.assertRaises(TypeError):
            self.x @ A                                 # a space has no device
        with self.assertRaises(TypeError):
            A @ self.c                                 # coefficients must be a Tensor
        with self.assertRaises(gsvk.ShapeError):
            A @ self.dev.tensor(self.c[..., 0])        # no channel axis
        with self.assertRaises(gsvk.ShapeError):
            A @ self.dev.tensor(self.c[:-1])
        with self.assertRaises(gsvk.ShapeError):
            self.dev.tensor(self.x[:, :2]) @ A
        with self.assertRaises(gsvk.ShapeError):
            self.dev.tensor(np.zeros(self.x.shape, np.int32)) @ A
        M = self.X @ A
        with self.assertRaises(gsvk.ShapeError):
            M @ self.dev.tensor(self.c[:, :, :-1])

    def test_capture(self):
        """M @ c, M.apply and M.T.apply record into a capture and replay."""
        dev = self.dev
        M = self.X @ self.A
        r = self.dev.tensor(self.rng.standard_normal((len(self.x), 2)).astype(np.float32))
        g = dev.zeros((*self.A.shape, 2))
        with dev.capture() as cg:
            y = M @ self.C
            M.T.apply(r, g, accumulate=False)
        enc = M.x_encoded.numpy()
        self.assertLess(rel_err(y.numpy(), reference_forward(self.A, enc, self.c)), TOL)
        c2 = (2 * self.c - 1).astype(np.float32)
        self.C.write(c2)
        r.write(np.ones((len(self.x), 2), np.float32))
        cg.replay()
        self.assertLess(rel_err(y.numpy(), reference_forward(self.A, enc, c2)), TOL)
        self.assertLess(rel_err(g.numpy(), reference_adjoint(
            self.A, enc, np.ones((len(self.x), 2), np.float32))), TOL)


class Fill(unittest.TestCase):

    def test_fill(self):
        dev = device_under_test()
        t = dev.empty((5, 3)).fill_(math.nan)
        self.assertTrue(np.isnan(t.numpy()).all())
        i = dev.empty((4,), np.int32).fill_(-7)
        np.testing.assert_array_equal(i.numpy(), -7)
        with self.assertRaises(gsvk.InvalidError):
            dev.empty((2, 1), gsvk.ENCODED).fill_(0)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.identity_table(dev, 3).fill_(1)       # read-only
        with dev.capture():
            u = dev.empty((3,))
            u.fill_(1.5)
        np.testing.assert_array_equal(u.numpy(), 1.5)


if __name__ == '__main__':
    unittest.main()
