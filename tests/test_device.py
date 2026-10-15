"""Device / Tensor plumbing and the numpy oracle itself."""

from __future__ import annotations

import importlib
import unittest
from unittest import mock

import numpy as np
import volkano as vk

import gsvk
from gsvk import reference as ref
from tests.common import device_under_test, host_tpb, run_isolated, tent_coefficients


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

    def test_readback_uses_cached_memory(self):
        """Reading back from write-combined memory runs at ~0.25 GB/s; the
        readback staging must use a host-cached type whenever one exists."""
        if getattr(self.dev, '_uma', False):
            self.skipTest('UMA tensors skip the staging copies')
        a = np.arange(1000, dtype=np.float32)
        np.testing.assert_array_equal(self.dev.tensor(a).numpy(), a)
        mp = self.dev._mem_props
        cached = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        if any(int(mp.memoryTypes[i].propertyFlags) & cached == cached
               for i in range(mp.memoryTypeCount)):
            self.assertTrue(self.dev._readback[4] & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT)

    def test_zero_and_copy(self):
        a = np.random.default_rng(0).standard_normal((100, 3)).astype(np.float32)
        t = self.dev.tensor(a)
        u = self.dev.empty(a.shape).copy_from(t)
        np.testing.assert_array_equal(u.numpy(), a)
        t.zero()
        self.assertEqual(float(np.abs(t.numpy()).sum()), 0.0)

    def test_write_casts_and_reorders(self):
        """Non-float32 or non-contiguous input is cast straight into staging."""
        a = np.arange(60, dtype=np.float64).reshape(3, 4, 5)
        for src in (a, np.asfortranarray(a), a[::-1], a.astype(np.int64)):
            t = self.dev.empty(a.shape)
            t.write(src)
            np.testing.assert_array_equal(t.numpy(), src.astype(np.float32))
        t = self.dev.empty((1,))
        t.write(np.float32(7))  # 0-d promotes to (1,)
        np.testing.assert_array_equal(t.numpy(), [7])

    def test_chunked_transfers(self):
        """Tensors larger than the staging cap move in chunks."""
        gdev = importlib.import_module('gsvk.device')
        rng = np.random.default_rng(0)
        a = rng.standard_normal((1000, 7)).astype(np.float32)   # 28000 bytes
        with mock.patch.object(gdev, 'STAGING_CAP', 4096):
            t = self.dev.tensor(a)
            np.testing.assert_array_equal(t.numpy(), a)
            t.write(a.T.T[::-1])                                 # non-contiguous path
            np.testing.assert_array_equal(t.numpy(), a[::-1])
            t.write(a.astype(np.float64))                        # cast path, chunked
            np.testing.assert_array_equal(t.numpy(), a)

    def test_transfer_queue(self):
        """GSVK_TRANSFER_QUEUE=1 (read at device creation): write /
        numpy on the copy-engine queue stay in timeline order with kernel
        calls and compute-queue transfers, chunked ones included."""
        r = run_isolated('''
            import importlib
            import numpy as np, gsvk
            from tests.common import device_under_test, random_problem, upload_tpb, expected
            D = importlib.import_module('gsvk.device')
            dev = device_under_test()
            print('family', dev._xfer_family)
            rng = np.random.default_rng(0)
            coefs, strides, tables, x, primal, dual = random_problem(rng, [9, 7], 4, 5000, 3)
            tpb = upload_tpb(dev, coefs, strides, tables)
            X, P, Dt = dev.tensor(x), dev.tensor(primal), dev.zeros(dual.shape)
            for i in range(3):
                Dt.write(dual)                       # copy engine
                gsvk.interpolate(tpb, X, P, Dt, accumulate=True)   # compute, after the write
                got = Dt.numpy()                     # copy engine, after the interpolate
                want = expected(coefs, strides, tables, x, primal, dual, False) + dual
                assert np.abs(got - want).max() <= 2e-5 * np.abs(want).max(), i
                Dt.zero()                            # compute queue
                assert not Dt.numpy().any()
            D.STAGING_CAP = 1 << 16                  # force chunked transfers
            a = rng.standard_normal(100000).astype(np.float32)
            t = dev.tensor(a)
            assert (t.numpy() == a).all()
            print('ok')
        ''', {'GSVK_TRANSFER_QUEUE': '1'})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)

    def test_shutdown(self):
        """gsvk.shutdown closes every open device (fresh process); a device
        opens again afterwards."""
        r = run_isolated('''
            import numpy as np, gsvk
            from tests.common import device_under_test
            dev = device_under_test()
            t = dev.tensor(np.arange(4, dtype=np.float32))
            gsvk.shutdown()
            assert dev.closed and not t.alive
            again = gsvk.device(dev.index)
            assert again is not dev and not again.closed
            assert (again.tensor(np.ones(3, np.float32)).numpy() == 1).all()
            print('ok')
        ''', {})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)

    def test_device_mismatch(self):
        """Tensors of one call on two devices: DeviceMismatchError, from the
        kernels and from the encode family."""
        others = [i for i, *_ in gsvk.devices() if i != self.dev.index]
        if not others:
            self.skipTest('one device only')
        other = gsvk.device(others[0])
        b = gsvk.upload_basis(self.dev, tent_coefficients(4))
        x = other.tensor(gsvk.pack_encoded(np.array([[0.5]])))
        with self.assertRaises(gsvk.DeviceMismatchError):
            gsvk.interpolate([b], x, self.dev.zeros((4, 1)), other.zeros((1, 1)))
        with self.assertRaises(gsvk.DeviceMismatchError):
            gsvk.permute(self.dev.zeros((4, 1)), other.zeros((4, 1)),
                         self.dev.zeros((4,), np.int32))

    def test_identity_tables_close_with_the_device(self):
        """The identity tables the kernels bind for table=None live on their
        device (fresh process: closes it)."""
        r = run_isolated('''
            import gsvk
            from gsvk.basis import _identity_table
            from tests.common import device_under_test
            dev = device_under_test()
            t = _identity_table(dev, 4)
            assert _identity_table(dev, 4) is t
            dev.close()
            assert not dev._identity_tables
            dev2 = gsvk.device(dev.index)
            assert _identity_table(dev2, 4) is not t
            print('ok')
        ''', {})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)

    def test_identity_table_is_read_only(self):
        from gsvk.basis import _identity_table
        t = _identity_table(self.dev, 4)
        for op in (lambda: t.write(np.zeros((1, 4), np.int32)), t.zero,
                   lambda: t.copy_from(self.dev.zeros((1, 4), np.int32))):
            with self.assertRaises(gsvk.InvalidError):
                op()
        np.testing.assert_array_equal(t.numpy(), [[0, 1, 2, 3]])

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


class FreedTensors(unittest.TestCase):
    """The driver recycles VkBuffer handles: a freed tensor must never reach one."""

    def setUp(self):
        self.dev = device_under_test()

    def test_transfers_refuse_freed(self):
        live = self.dev.zeros((16,))
        for op in ('write', 'numpy', 'zero', 'copy_ src', 'copy_ dst'):
            t = self.dev.zeros((16,))
            t.free()
            with self.subTest(op), self.assertRaises(gsvk.InvalidError):
                if op == 'write':
                    t.write(np.ones(16, np.float32))
                elif op == 'numpy':
                    t.numpy()
                elif op == 'zero':
                    t.zero()
                elif op == 'copy_ src':
                    live.copy_from(t)
                else:
                    t.copy_from(live)

    def test_handles_dropped(self):
        t = self.dev.zeros((16,))
        t.free()
        with self.assertRaises(gsvk.InvalidError):
            t.buffer
        self.assertIn('freed', repr(t))

    def test_free_does_not_wait_for_the_device_lock(self):
        """Dropping a tensor must not wait for another thread's GPU work
        (the finalizer used to take the device lock)."""
        import threading
        import time
        dev = self.dev
        t = dev.zeros((16,))
        held, release = threading.Event(), threading.Event()

        def hold():
            with dev._lock:
                held.set()
                release.wait(5)
        th = threading.Thread(target=hold)
        th.start()
        held.wait(5)
        try:
            t0 = time.perf_counter()
            t.free()
            self.assertLess(time.perf_counter() - t0, 0.2)
        finally:
            release.set()
            th.join()
        dev.wait_idle()
        self.assertEqual(len(dev._graveyard), 0)

    def test_storage_range(self):
        """Tensors larger than maxStorageBufferRange are refused, not truncated."""
        dev = self.dev
        b = gsvk.upload_basis(dev, tent_coefficients(4))
        x = dev.tensor(gsvk.pack_encoded(np.full((256, 1), 0.5)))
        p, d = dev.zeros((4, 1)), dev.zeros((256, 1))
        limit = dev.max_ssbo_bytes
        dev.max_ssbo_bytes = 512  # x is 2048 bytes, dual 1024
        try:
            with self.assertRaises(gsvk.InvalidError):
                gsvk.interpolate([b], x, p, d, accumulate=True)
        finally:
            dev.max_ssbo_bytes = limit
        gsvk.interpolate([b], x, p, d, accumulate=True)


class Views(unittest.TestCase):
    """Tensor.view: one allocation, another shape."""

    def setUp(self):
        self.dev = device_under_test()

    def test_shape(self):
        t = self.dev.tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        v = t.view((6, 4))
        self.assertEqual((v.shape, v.strides, v.nbytes), ((6, 4), (4, 1), t.nbytes))
        np.testing.assert_array_equal(v.numpy(), np.arange(24).reshape(6, 4))
        self.assertEqual(t.view(24).shape, (24,))
        self.assertNotEqual(v.uid, t.uid)
        for bad in ((5, 4), (24, 2), (-24, -1)):
            with self.subTest(shape=bad), self.assertRaises(gsvk.ShapeError):
                t.view(bad)

    def test_shared_writes_and_versions(self):
        t = self.dev.tensor(np.ones((4, 3), np.float32))
        v = t.view((12,))
        before = t.version
        v.write(np.arange(12, dtype=np.float32))
        np.testing.assert_array_equal(t.numpy(), np.arange(12).reshape(4, 3))
        self.assertGreater(t.version, before)
        self.assertEqual(t.version, v.version)
        t.zero()
        self.assertEqual(t.version, v.version)
        self.assertFalse(v.numpy().any())

    def test_chained_calls(self):
        """An interpolate's output, viewed as the next one's primal (Kron's passes),
        and caches that see a write through the other name."""
        dev = self.dev
        rng = np.random.default_rng(5)
        tent = gsvk.upload_basis(dev, tent_coefficients(4))
        x = dev.tensor(gsvk.pack_encoded(rng.uniform(0, 4, (16, 1))))
        primal = dev.tensor(rng.standard_normal((4, 1)).astype(np.float32))
        mid = dev.zeros((16, 1))
        gsvk.interpolate([tent], x, primal, mid, accumulate=True)
        x2 = dev.tensor(gsvk.pack_encoded(rng.uniform(0, 16, (5, 1))))
        cells = gsvk.upload_basis(dev, tent_coefficients(16))
        out = dev.zeros((5, 1))
        gsvk.interpolate([cells], x2, mid.view((16, 1)), out)
        want = ref.interpolate([gsvk.Basis1D(tent_coefficients(16))], x2.numpy(), mid.numpy())
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-6)
        mid.view((16,)).fill(1.0)                      # a write the next call must see
        gsvk.interpolate([cells], x2, mid.view((16, 1)), out)
        np.testing.assert_allclose(out.numpy(), 1.0, rtol=1e-6)

    def test_lifetime(self):
        t = self.dev.tensor(np.arange(6, dtype=np.float32))
        v = t.view((2, 3))
        del t
        import gc
        gc.collect()
        np.testing.assert_array_equal(v.numpy(), np.arange(6).reshape(2, 3))
        w = v.view((6,))
        v.free()                                        # one allocation: freed for all
        with self.assertRaises(gsvk.InvalidError):
            w.numpy()
        with self.assertRaises(gsvk.InvalidError):
            w.view((3, 2))

    def test_read_only(self):
        table = self.dev.tensor(np.arange(3, dtype=np.int32)[None])
        table.read_only = True
        v = table.view((3,))
        self.assertTrue(v.read_only)
        with self.assertRaises(gsvk.InvalidError):
            v.fill(1)

    def test_capture(self):
        dev = self.dev
        src = dev.tensor(np.arange(6, dtype=np.float32))
        dst = dev.zeros((2, 3))
        with dev.capture() as cg:
            dst.view((6,)).copy_from(src)
        np.testing.assert_array_equal(dst.numpy(), np.arange(6).reshape(2, 3))
        src.write(np.full(6, 4.0, np.float32))
        cg.replay()
        np.testing.assert_array_equal(dst.numpy(), 4.0)


class PublicState(unittest.TestCase):
    """Tensor.alive, Tensor.aliases and Device.capturing: what a layer on
    the core reads instead of the core's internals."""

    def test_alive_aliases_capturing(self):
        dev = device_under_test()
        a, b = dev.zeros((4, 3)), dev.zeros((12,))
        v = a.view((12,))
        self.assertTrue(a.alive and v.alive)
        self.assertTrue(a.aliases(v) and v.aliases(a) and a.aliases(a))
        self.assertFalse(a.aliases(b) or a.aliases(None))
        self.assertFalse(dev.capturing)
        self.assertIsNone(dev.current_capture)
        with dev.capture() as cg:
            self.assertTrue(dev.capturing)
            self.assertIs(dev.current_capture, cg)
        self.assertFalse(dev.capturing)
        self.assertIsNone(dev.current_capture)
        v.free()
        self.assertFalse(a.alive or v.alive)


class FailurePaths(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()

    def test_failed_transfer_submit_gives_back_its_timeline_value(self):
        t = self.dev.tensor(np.arange(8, dtype=np.float32))
        before = self.dev._last_signal
        oom = int(vk.VK_ERROR_OUT_OF_DEVICE_MEMORY)
        with mock.patch.object(self.dev, '_raw_submit', return_value=oom):
            with self.assertRaises(gsvk.VulkanError):
                t.zero()
        self.assertEqual(self.dev._last_signal, before)
        t.write(np.ones(8, np.float32))  # would wait forever on the lost value
        np.testing.assert_array_equal(t.numpy(), 1)

    def test_interrupted_transfer_wait(self):
        """A transfer whose wait is interrupted still owns staging and the
        transfer cmd buffer; the next transfer must wait for it first."""
        if getattr(self.dev, '_uma', False):
            self.skipTest('UMA tensors skip the staging copies')
        dev = self.dev
        a = dev.zeros((4096,))
        real = type(dev)._wait_value
        state = {'armed': True}

        def interrupt_once(self_, value, op, **kw):
            if state.pop('armed', False):
                raise KeyboardInterrupt
            return real(self_, value, op, **kw)
        with mock.patch.object(type(dev), '_wait_value', interrupt_once):
            with self.assertRaises(KeyboardInterrupt):
                a.write(np.full(4096, 1, np.float32))
        self.assertTrue(dev._xfer_pending)
        b = dev.tensor(np.full(4096, 2, np.float32))
        self.assertEqual(dev._xfer_pending, 0)
        np.testing.assert_array_equal(a.numpy(), 1)
        np.testing.assert_array_equal(b.numpy(), 2)


class Encoded(unittest.TestCase):
    """gsvk.ENCODED: host packing, tensor round trip, write guard."""

    def test_pack_unpack(self):
        x = np.array([-2.25, -0.5, 0.0, 0.75, 1e6 + 0.125, np.nan])
        e = gsvk.pack_encoded(x)
        np.testing.assert_array_equal(e['interval'], [-3, -1, 0, 0, 1000000, 0])
        np.testing.assert_array_equal(e['frac'], np.float32([0.75, 0.5, 0, 0.75, 0.125, np.nan]))
        np.testing.assert_array_equal(gsvk.unpack_encoded(e), x)
        with self.assertRaises(gsvk.InvalidError):
            gsvk.pack_encoded([2.0 ** 31])

    def test_tensor(self):
        dev = device_under_test()
        e = gsvk.pack_encoded(np.random.default_rng(0).uniform(-50, 50, (100, 3)))
        t = dev.tensor(e)
        self.assertIs(t.dtype, gsvk.ENCODED)
        self.assertEqual(t.nbytes, 100 * 3 * 8)
        np.testing.assert_array_equal(t.numpy(), e)
        # an equal dtype built elsewhere is the canonical object (validators test `is`)
        u = dev.zeros((4, 1), np.dtype([('frac', '<f4'), ('interval', '<i4')]))
        self.assertIs(u.dtype, gsvk.ENCODED)
        with self.assertRaises(gsvk.InvalidError):   # numpy would cast 1.5 to (1.5, 1)
            t.write(np.zeros((100, 3), np.float32))
        with self.assertRaises(gsvk.InvalidError):
            dev.zeros((100, 3)).write(e)


class Reference(unittest.TestCase):
    """Sanity of the oracle against the C golden values."""

    def test_tent_forward(self):
        c = tent_coefficients(4)
        x = gsvk.pack_encoded([[0.5], [1.5], [2.5], [3.5]])
        p = np.array([[10], [20], [30], [40]], np.float32)
        out = ref.interpolate(host_tpb([c], [1], [np.array([[0, 1]], np.int32)]), x, p)
        np.testing.assert_allclose(out[:, 0], [15, 25, 35, 25])

    def test_adjoint_is_transpose(self):
        rng = np.random.default_rng(0)
        coefs = [rng.standard_normal((e, 3, 3)).astype(np.float32) for e in (5, 4)]
        tables = [np.arange(3, dtype=np.int32)[None]] * 2
        x = gsvk.pack_encoded(np.stack([rng.uniform(0, 5, 200), rng.uniform(0, 4, 200)], 1))
        p = rng.standard_normal((5, 4, 2)).astype(np.float32)
        d = rng.standard_normal((200, 2)).astype(np.float32)
        Ap = ref.interpolate(host_tpb(coefs, [1, 1], tables), x, p)
        Atd = ref.spread(host_tpb(coefs, [1, 1], tables), x, np.zeros_like(p), d)
        self.assertAlmostEqual(float((Ap * d).sum()), float((p * Atd).sum()), places=2)


if __name__ == '__main__':
    unittest.main()
