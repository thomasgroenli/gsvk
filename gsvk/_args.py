"""Call arguments every program kernel validates alike (gsvk.Gather,
gsvk.Scatter, gsvk.Map): lists of tensors, and scalars read from a float32
tensor through a slot map."""

from __future__ import annotations

import numpy as np

from .device import Tensor
from .errors import InvalidError

_F32 = np.dtype(np.float32)


def tensors(ts, what: str, op: str) -> list:
    """``ts`` as a list of tensors."""
    if isinstance(ts, Tensor) or not hasattr(ts, '__iter__'):
        raise InvalidError(f'{op}: {what} is a list of tensors')
    ts = list(ts)
    for t in ts:
        if not isinstance(t, Tensor):
            raise InvalidError(f'{op}: {what} holds a {type(t).__name__}, expected gsvk.Tensor')
    return ts


def scalar_slots(names: tuple, k, at, written, op: str) -> tuple:
    """The element of ``k`` each scalar of ``names`` reads, from ``at``
    ({name: element}); () for a program without scalars, which takes no k
    or at. ``k`` is a float32 tensor that none of ``written`` is."""
    if not names:
        if k is not None or at:
            raise InvalidError(f'{op}: the program reads no scalars (k=() at construction); '
                               'pass no k or at')
        return ()
    if k is None:
        raise InvalidError(f'{op}: the program reads scalars {list(names)}: pass k (a float32 '
                           'tensor) and at')
    if not isinstance(k, Tensor):
        raise InvalidError(f'{op}: k is a {type(k).__name__}, expected gsvk.Tensor')
    if k.dtype != _F32:
        raise InvalidError(f'{op}: k: dtype {k.dtype}, expected float32')
    if any(t is k for t in written):
        raise InvalidError(f'{op}: k must not be an output')
    at = {} if at is None else dict(at)
    if set(at) != set(names):
        raise InvalidError(f'{op}: at names {list(at)}, the program\'s scalars are '
                           f'{list(names)}')
    size = k.nbytes // 4
    slots = []
    for nm in names:
        s = at[nm]
        if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) \
                or not 0 <= s < size:
            raise InvalidError(f'{op}: at[{nm!r}] = {s!r}: an element of k (0 to {size - 1})')
        slots.append(int(s))
    return tuple(slots)
