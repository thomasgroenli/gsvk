"""Threads sharing one Device.

Kernel calls, transfers and frees from several threads on one device must
give each thread its own correct results, and transfer and wait_idle waits
must not hold the device lock, or other threads' calls stall behind them.
"""

from __future__ import annotations

import threading
import unittest
from unittest import mock

import numpy as np

import gsvk
from gsvk import reference as ref
from tests.common import device_under_test, host_tpb, knob_env, run_isolated

THREADS = 10     # 2 recordings each, more than the 16 cached: evictions interleave with waits


def _worker(dev, tpb, coefs, primal, primal_np, seed, iters, errors):
    rng = np.random.default_rng(seed)
    n = 1500 + 97 * seed
    x_np = gsvk.pack_encoded(rng.uniform(0, 12, (n, 2)))
    d_np = rng.standard_normal((n, 3)).astype(np.float32)
    tables = [np.arange(4, dtype=np.int32)[None]] * 2
    want_f = ref.interpolate(host_tpb(coefs, [1, 1], tables), x_np, primal_np)
    want_a = ref.spread(host_tpb(coefs, [1, 1], tables), x_np, np.zeros_like(primal_np), d_np)
    try:
        X, D = dev.tensor(x_np), dev.zeros(d_np.shape)
        Dual, G = dev.tensor(d_np), dev.zeros(primal_np.shape)
        for _ in range(iters):
            D.zero()
            gsvk.interpolate(tpb, X, primal, D, accumulate=True)
            gsvk.interpolate(tpb, X, primal, D, accumulate=True)
            f = D.numpy()
            G.zero()
            gsvk.spread(tpb, X, G, Dual)
            a = G.numpy()
            errors.append(max(np.abs(f - 2 * want_f).max() / np.abs(want_f).max(),
                              np.abs(a - want_a).max() / np.abs(want_a).max()))
    except Exception as e:  # noqa: BLE001 - reported by the test
        errors.append(e)


class SharedDevice(unittest.TestCase):
    def setUp(self):
        self.dev = device_under_test()

    def run_threads(self, iters=4):
        dev = self.dev
        rng = np.random.default_rng(1)
        coefs = [rng.standard_normal((12, 4, 4)).astype(np.float32) for _ in range(2)]
        tpb = [gsvk.upload_basis(dev, c) for c in coefs]
        primal_np = rng.standard_normal((12, 12, 3)).astype(np.float32)
        primal = dev.tensor(primal_np)
        errors, stop = [], threading.Event()

        def dropper():  # temporaries freed from another thread throughout
            while not stop.is_set():
                t = dev.zeros((1000,))
                del t

        ts = [threading.Thread(target=_worker,
                               args=(dev, tpb, coefs, primal, primal_np, i, iters, errors))
              for i in range(THREADS)]
        dt = threading.Thread(target=dropper)
        dt.start()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        stop.set()
        dt.join()
        bad = [e for e in errors if isinstance(e, Exception) or not e < 2e-5]
        self.assertFalse(bad, bad[:3])
        self.assertEqual(len(errors), THREADS * iters)

    def test_async(self):
        self.run_threads()

    def test_sync(self):
        with knob_env(self.dev, {'GS_VK_TUNED_ASYNC': '0'}):
            self.run_threads()


class WaitsReleaseTheLock(unittest.TestCase):
    """While one thread waits, another can take the device lock."""

    def setUp(self):
        self.dev = device_under_test()

    def parked_wait(self, call):
        """Run ``call`` in a thread whose first timeline wait parks until the
        main thread has checked the device lock."""
        dev = self.dev
        real = type(dev).wait_value
        parked, go = threading.Event(), threading.Event()
        worker = {}

        def wait_value(self_, value, op, **kw):
            if threading.get_ident() == worker.get('id') and not parked.is_set():
                parked.set()
                go.wait(10)
            return real(self_, value, op, **kw)

        def target():
            worker['id'] = threading.get_ident()
            call()

        with mock.patch.object(type(dev), 'wait_value', wait_value):
            t = threading.Thread(target=target)
            t.start()
            self.assertTrue(parked.wait(10), 'the call never waited')
            free = dev._lock.acquire(blocking=False)
            if free:
                dev._lock.release()
            go.set()
            t.join()
        return free

    def test_numpy(self):
        t = self.dev.tensor(np.arange(100000, dtype=np.float32))
        self.assertTrue(self.parked_wait(t.numpy))

    def test_wait_idle(self):
        self.assertTrue(self.parked_wait(lambda: gsvk.wait_idle(self.dev)))


class Close(unittest.TestCase):
    def test_close_waits_for_outside_waiters(self):
        """close() lets a thread waiting outside the lock finish before it
        destroys the timeline semaphore (fresh process: closes the device)."""
        r = run_isolated('''
            import threading, time
            import numpy as np, gsvk
            from tests.common import device_under_test
            dev = device_under_test()
            real = type(dev).wait_value
            parked = threading.Event()
            def slow(self_, value, op, **kw):
                if threading.current_thread().name == 'w' and not parked.is_set():
                    parked.set()
                    time.sleep(0.3)
                return real(self_, value, op, **kw)
            type(dev).wait_value = slow
            t = dev.tensor(np.arange(10, dtype=np.float32))
            w = threading.Thread(target=lambda: gsvk.wait_idle(dev), name='w')
            w.start()
            parked.wait(10)
            t0 = time.perf_counter()
            dev.close()
            waited = time.perf_counter() - t0
            w.join()
            print('waited', round(waited, 3))
            assert waited > 0.15, waited
            print('ok')
        ''', {})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)


if __name__ == '__main__':
    unittest.main()
