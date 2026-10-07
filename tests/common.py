"""Shared test helpers. Device under test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import numpy as np

import gsvk
from gsvk import knobs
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


def expected(coefs, strides, tables, x, primal, dual, adjoint):
    """Oracle result of one apply starting from zeroed output."""
    if adjoint:
        return ref.apply(coefs, strides, tables, x, np.zeros_like(primal), dual.copy(), True)
    return ref.apply(coefs, strides, tables, x, primal.copy(), np.zeros_like(dual), False)


def overwritten(want, dual, x):
    """A forward with accumulate=False into ``dual``: ``want`` (from zero),
    except that a masked sample (a NaN fraction) keeps its dual row."""
    masked = np.isnan(np.asarray(x)['frac']).any(axis=1)
    return np.where(masked[:, None], dual, want)


def rel_err(got, want) -> float:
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
