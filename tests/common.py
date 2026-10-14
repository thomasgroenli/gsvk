"""Shared test helpers. Device under test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import contextlib
import math
import os
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path
from unittest import mock

import numpy as np

import gsvk
from gsvk import _identity, knobs
from gsvk import reference as ref

REPO = Path(__file__).resolve().parent.parent


def device_under_test() -> gsvk.Device:
    return gsvk.device(int(os.environ.get('GSVK_TEST_DEVICE', '0')))


def tent_coefficients(coef_period: int) -> np.ndarray:
    """Order-2 linear pieces: slot 0 = 1 - f, slot 1 = f (LOOKBACK tent)."""
    c = np.zeros((coef_period, 2, 2), np.float32)
    c[:, 0] = (1.0, -1.0)
    c[:, 1] = (0.0, 1.0)
    return c


def random_problem(rng, extents, order, n_samples, n_channels, degp1=None,
                   strides=None, tables=None, x_lo=0.0):
    """Random coefficients / x / primal / dual for a given primal grid.

    x is uniform in [x_lo * e, e) per dim, packed (gsvk.ENCODED); x_lo < 0
    exercises the periodic wrap of negative intervals. degp1: one value for
    every dim, or one per dim (default: order).
    """
    ndim = len(extents)
    degp1 = degp1 or order
    degp1s = list(degp1) if isinstance(degp1, (list, tuple)) else [degp1] * ndim
    coefs = [rng.standard_normal((e, order, g)).astype(np.float32)
             for e, g in zip(extents, degp1s)]
    tables = tables or [np.arange(order, dtype=np.int32)[None] for _ in extents]
    strides = strides or [1] * ndim
    x = gsvk.pack_encoded(np.stack([rng.uniform(x_lo * e, e, n_samples) for e in extents], 1))
    primal = rng.standard_normal((*extents, n_channels)).astype(np.float32)
    dual = rng.standard_normal((n_samples, n_channels)).astype(np.float32)
    return coefs, strides, tables, x, primal, dual


def upload_tpb(dev, coefs, strides, tables):
    return [gsvk.upload_basis(dev, c, s, t) for c, s, t in zip(coefs, strides, tables)]


def apply(tpb, x, primal, dual, adjoint: bool = False, accumulate: bool = True) -> None:
    """One tpb through the identity programs (gsvk/_identity.py), with the
    signature gsvk.apply had: forward ``dual (+)= A(x) primal``, adjoint
    ``primal (+)= A(x)^T dual``. Tests of the walk and the scatter keep their
    cases through it."""
    if adjoint:
        _identity.transpose(tpb, x, primal, dual, accumulate=accumulate)
    else:
        _identity.forward(tpb, x, primal, dual, accumulate=accumulate)


def last_prep(dev):
    """The device's latest gather or scatter call's prep: ``.variant`` (spec
    constants by name), ``.groups`` (the grid)."""
    from gsvk._kernel import kernel_for
    from gsvk._progkernel import prog_kernel_for
    return prog_kernel_for(kernel_for(dev)).last_prep


def last_variant(dev) -> dict:
    """The variant of the device's latest gather or scatter call."""
    return last_prep(dev).variant


def expected(coefs, strides, tables, x, primal, dual, adjoint):
    """Oracle result of one apply starting from zeroed output."""
    if adjoint:
        return ref.apply(coefs, strides, tables, x, np.zeros_like(primal), dual.copy(), True)
    return ref.apply(coefs, strides, tables, x, primal.copy(), np.zeros_like(dual), False)


FRAC_TOL = 1e-6   # the encode shader's fraction against the oracle's: float32 rounding


def _kv(kv) -> gsvk.KnotVector:
    """The knot vector the GPU sees: the knots as float32."""
    if isinstance(kv, gsvk.KnotVector):
        kv = kv.base
    return gsvk.KnotVector(np.asarray(kv, np.float32))


def oracle_encode(kvs, x):
    """``x`` (n, ndim) encoded by the oracle, gsvk.KnotVector.encode, sample by
    sample, as a gsvk.ENCODED array (for expected applies and sorts)."""
    x = np.asarray(x, np.float32)
    out = np.empty(x.shape, gsvk.ENCODED)
    for d, kv in enumerate(kvs):
        k = _kv(kv)
        for s in range(x.shape[0]):
            out['interval'][s, d], out['frac'][s, d] = k.encode(float(x[s, d]))
    return out


def assert_encodes_like(tc, kvs, x, got):
    """The encode shader's ``got`` against the oracle (gsvk.KnotVector.encode),
    per sample and dim. The shader computes in float32, the oracle in float64:
    - masked (a NaN fraction) exactly where the oracle masks;
    - x located as given (inside a periodic knot vector's [lo, hi), or any x
      with ghost knots): bisection compares only, so the same interval, and
      the fraction to float32 rounding (FRAC_TOL);
    - x wrapped onto the period: x - k * period is rounded first, so the same
      position to x's own precision; another interval only when that
      position is that close to a knot ((i, 1) and (i + 1, 0) are one point).
    """
    x = np.asarray(x, np.float32)
    for d, kv in enumerate(kvs):
        k = _kv(kv)
        b = k.base
        for s in range(x.shape[0]):
            xv = float(x[s, d])
            i, f = k.encode(xv)
            gi, gf = int(got['interval'][s, d]), float(got['frac'][s, d])
            where = f'dim {d} x={xv!r}: oracle ({i}, {f!r}), shader ({gi}, {gf!r})'
            if math.isnan(f) or math.isnan(gf):
                tc.assertTrue(math.isnan(f) and math.isnan(gf), where)
                continue
            if not (k.periodic and not b[0] <= xv < b[-1]):
                tc.assertEqual(gi, i, where)
                tc.assertLessEqual(abs(gf - f), FRAC_TOL, where)
                continue
            period = b[-1] - b[0]
            tol = 4.0 * float(np.spacing(np.float32(abs(xv)))
                              + np.spacing(np.float32(max(abs(b[0]), abs(b[-1])))))
            pos, gpos = k[(i, f)], k[(gi, gf)]
            err = abs(gpos - pos)
            tc.assertLessEqual(min(err, period - err), tol, where)
            if gi != i:
                tc.assertLessEqual(min(abs(pos - b[i]), abs(b[i + 1] - pos)), tol, where)


def overwritten(want, dual, x):
    """A forward with accumulate=False into ``dual``: ``want`` (from zero),
    except that a masked sample (a NaN fraction) keeps its dual row."""
    masked = np.isnan(np.asarray(x)['frac']).any(axis=1)
    return np.where(masked[:, None], dual, want)


def rel_err(got, want) -> float:
    """max |got - want| / max |want| over the entries where want is not NaN;
    inf unless got is NaN exactly where want is."""
    got, want = np.asarray(got), np.asarray(want)
    nan = np.isnan(want)
    if nan.any() or np.isnan(got).any():
        if got.shape != want.shape or not np.array_equal(np.isnan(got), nan):
            return math.inf
        got, want = got[~nan], want[~nan]
        if want.size == 0:
            return 0.0
    scale = max(float(np.abs(want).max()), 1e-30)
    return float(np.abs(got - want).max()) / scale


def run_isolated(code: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter (env knobs are cached per process)."""
    full_env = {**os.environ, **env,
                'PYTHONPATH': os.pathsep.join([str(REPO), os.environ.get('PYTHONPATH', '')])}
    return subprocess.run([sys.executable, '-c', textwrap.dedent(code)], env=full_env,
                          capture_output=True, text=True, timeout=300)


def reset_knobs() -> None:
    for f in vars(knobs).values():
        if hasattr(f, 'cache_clear'):
            f.cache_clear()


@contextlib.contextmanager
def knob_env(dev, env: dict[str, str]):
    """Env knobs in-process: knobs are read once per process (functools.cache)
    and some when the kernel is built, so clear the caches and drop the
    device's kernel on the way in and out."""
    try:
        with mock.patch.dict(os.environ, env):
            reset_knobs()
            gsvk.release(dev)
            try:
                yield
            finally:
                gsvk.release(dev)   # also saves a GS_VK_TUNED_CACHE_DIR blob
    finally:
        reset_knobs()           # even when the body raised: no knob leaks out


@contextlib.contextmanager
def transfer_lock_order(dev, violations: list):
    """Record, in ``violations``, every Device transfer started under the
    device lock. A transfer takes ``_xfer_lock`` before ``_lock`` and holds it
    while it waits for the GPU outside ``_lock``; one started by a thread
    already holding ``_lock`` deadlocks against another thread's transfer
    (_kernel.py order_stats states the rule)."""
    real = dev._xfer_lock

    class Checked:
        def __enter__(self):
            if dev._lock._is_owned() and not real._is_owned():
                violations.append(''.join(traceback.format_stack(limit=8)[:-1]))
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    dev._xfer_lock = Checked()
    try:
        yield
    finally:
        dev._xfer_lock = real
