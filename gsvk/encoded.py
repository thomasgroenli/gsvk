"""Encoded sample coordinates: interval index and fraction, kept apart.

An encoded coordinate is the index of the knot interval a sample lies in
and its fraction ``f`` across that interval, stored side by side in one
8-byte element of dtype :data:`ENCODED`: a float32 ``frac`` in the low
word, an int32 ``interval`` in the high word (the same bytes as a
little-endian ``(interval << 32) | frac_bits``; the shaders read a
``uvec2``). A single float32 ``interval + frac`` would leave the fraction
the 24-bit significand minus the interval's bits, so B-spline weights
would lose accuracy as the interval index grows (about ulp(interval) / 4
rms in a cubic's value: 3e-5 at interval 1024, 2e-2 at 2^20); this way
the fraction keeps full float32 precision at every index.

``frac`` is used as given: [0, 1) from :func:`gsvk.encode`, and 1.0 (the
end of the interval) evaluates the interval's own piece there, which a
continuous spline matches with the next piece at 0. A NaN ``frac`` marks
a sample for the gather and scatter to skip. ``interval`` may be any int32;
the walk wraps it into each basis's periods.
"""

from __future__ import annotations

import numpy as np

from .errors import InvalidError

#: The dtype of an encoded coordinate (host arrays and gsvk tensors).
ENCODED = np.dtype([('frac', '<f4'), ('interval', '<i4')])

_I32_MIN, _I32_MAX = -2 ** 31, 2 ** 31 - 1


def pack_encoded(x) -> np.ndarray:
    """Float coordinates in interval units (``interval + frac``) →
    :data:`ENCODED`. The split happens in float64, so pass float64 to keep
    the fraction exact; NaN stays NaN (interval 0), the mask marker.
    A fraction that rounds to 1.0 in float32 stays 1.0 in its interval.
    """
    x = np.asarray(x, np.float64)
    nan = np.isnan(x)
    i = np.floor(np.where(nan, 0.0, x))
    if i.size and (i.min() < _I32_MIN or i.max() > _I32_MAX):
        raise InvalidError('pack_encoded: interval index outside int32')
    out = np.empty(x.shape, ENCODED)
    out['interval'] = i
    out['frac'] = x - i
    return out


def unpack_encoded(x_encoded) -> np.ndarray:
    """:data:`ENCODED` → ``interval + frac`` as float64 (exact for
    intervals below 2^29)."""
    x = np.asarray(x_encoded)
    if x.dtype != ENCODED:
        raise InvalidError(f'unpack_encoded: dtype {x.dtype}, expected gsvk.ENCODED')
    return x['interval'].astype(np.float64) + x['frac']
