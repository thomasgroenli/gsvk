"""A tpb's operator at sample positions and its transpose: the identity programs.

    gsvk.evaluate(tpb, x, primal, dual)          # dual = A(x) primal
    gsvk.spread(tpb, x, primal, dual)               # primal += A(x)^T dual

``A(x)`` is the tpb at the encoded positions ``x`` (``(n, ndim)``,
gsvk.ENCODED): row s holds sample s's weight on each coefficient. Every
channel of ``primal`` (``(*extents, C)``) goes through on its own, against
the same channel of ``dual`` (``(n, C)``). They are gsvk.Gather and
gsvk.Scatter with one tpb, K = 1 and the identity program (docs/GATHER.md
§1), and take what those take: a tpb of any ndim and order, any channel
count, a capture.

A masked sample (a NaN fraction in x) leaves its dual row as it was and
adds nothing to the primal.
"""

from __future__ import annotations

from .gather import Gather, Scatter

__all__ = ['evaluate', 'spread']

_ADD = Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)
_PUT = Gather(lambda E, k: [E[0][0]], components=1)
_T = Scatter(lambda d, k: {(0, 0): d[0]}, components=1)


def evaluate(tpb, x, primal, dual, accumulate: bool = False) -> None:
    """``dual = A(x) primal`` (``dual += A(x) primal`` with ``accumulate``):
    ``dual[s, c]`` is channel ``c`` of ``primal`` expanded in the tpb's
    functions, at ``x[s]`` (a value, a derivative, ...: whatever the pieces
    are). A masked sample's row keeps what it held. Returns once
    queued."""
    if accumulate:
        _ADD([tpb], x, primal, [dual], ins=[dual], masked='keep')
    else:
        _PUT([tpb], x, primal, [dual], masked='keep')


def spread(tpb, x, primal, dual, accumulate: bool = True) -> None:
    """``primal += A(x)^T dual`` (``primal = A(x)^T dual`` with
    ``accumulate=False``): each sample's dual row added through the tpb's
    weights at its position. Returns once queued."""
    _T([tpb], x, primal, ins=[dual], accumulate=accumulate)
