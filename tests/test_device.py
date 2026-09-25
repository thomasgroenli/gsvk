"""Device / Tensor plumbing and the numpy oracle itself."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import device_under_test, tent_coefficients


class Tensors(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()

    def test_round_trip(self):
        for dtype in (np.float32, np.int32):
            a = (np.arange(3 * 5 * 7) - 50).astype(dtype).reshape(3, 5, 7)
            t = self.dev.tensor(a)
            self.assertEqual(t.dtype, dtype)
            self.assertEqual(t.strides, (35, 7, 1))
            np.testing.assert_array_equal(t.numpy(), a)

    def test_zero_and_copy(self):
        a = np.random.default_rng(0).standard_normal((100, 3)).astype(np.float32)
        t = self.dev.tensor(a)
        u = self.dev.empty(a.shape).copy_(t)
        np.testing.assert_array_equal(u.numpy(), a)
        t.zero()
        self.assertEqual(float(np.abs(t.numpy()).sum()), 0.0)

    def test_empty_tensor(self):
        t = self.dev.zeros((0, 4))
        self.assertEqual(t.numpy().shape, (0, 4))

    def test_bad_dtype(self):
        with self.assertRaises(gsvk.InvalidError):
            self.dev.empty((4,), np.float64)

    def test_shape_mismatch_on_write(self):
        with self.assertRaises(gsvk.InvalidError):
            self.dev.zeros((4,)).write(np.zeros(5, np.float32))

    def test_free_is_idempotent(self):
        t = self.dev.zeros((4,))
        t.free()
        t.free()
        self.assertIn('freed', repr(t))

    def test_devices_listing(self):
        listing = gsvk.devices()
        self.assertTrue(listing)
        self.assertEqual(listing[self.dev.index][1], self.dev.name)


class Reference(unittest.TestCase):
    """Sanity of the oracle against the C golden values."""

    def test_tent_forward(self):
        c = tent_coefficients(4)
        x = np.array([[0.5], [1.5], [2.5], [3.5]], np.float32)
        p = np.array([[10], [20], [30], [40]], np.float32)
        out = ref.apply([c], [1], [np.array([[0, 1]], np.int32)], x, p, np.zeros((4, 1), np.float32))
        np.testing.assert_allclose(out[:, 0], [15, 25, 35, 25])

    def test_adjoint_is_transpose(self):
        rng = np.random.default_rng(0)
        coefs = [rng.standard_normal((e, 3, 3)).astype(np.float32) for e in (5, 4)]
        tables = [np.arange(3, dtype=np.int32)[None]] * 2
        x = np.stack([rng.uniform(0, 5, 200), rng.uniform(0, 4, 200)], 1).astype(np.float32)
        p = rng.standard_normal((5, 4, 2)).astype(np.float32)
        d = rng.standard_normal((200, 2)).astype(np.float32)
        Ap = ref.apply(coefs, [1, 1], tables, x, p, np.zeros_like(d))
        Atd = ref.apply(coefs, [1, 1], tables, x, np.zeros_like(p), d, adjoint=True)
        self.assertAlmostEqual(float((Ap * d).sum()), float((p * Atd).sum()), places=2)


if __name__ == '__main__':
    unittest.main()
