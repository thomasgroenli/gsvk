"""The identity programs: one tpb applied to a primal, ``dual (+)= A(x)
primal``, and its transpose, ``primal (+)= A(x)^T dual``, as gsvk.Gather
and gsvk.Scatter with K = 1 (every channel a group). They replaced
gsvk.apply (docs/CORE.md §7.4); the spline layer, Kron and SortPlan call
them.

A masked sample (a NaN fraction in x) leaves its dual row as it was in the
forward, in either mode, and adds nothing in the transpose.
"""

from __future__ import annotations

from .gather import Gather, Scatter

_ADD = Gather(lambda E, d, k: [E[0][0] + d[0]], components=1)
_PUT = Gather(lambda E, k: [E[0][0]], components=1)
_T = Scatter(lambda d, k: {(0, 0): d[0]}, components=1)


def forward(tpb, x, primal, dual, accumulate: bool = True) -> None:
    """dual[s, c] (+)= (A_tpb primal[..., c])(x_s), for every channel c."""
    if accumulate:
        _ADD([tpb], x, primal, [dual], ins=[dual], masked='keep')
    else:
        _PUT([tpb], x, primal, [dual], masked='keep')


def transpose(tpb, x, primal, dual, accumulate: bool = True) -> None:
    """primal (+)= A_tpb(x)^T dual: each sample's dual row scattered through
    the tpb's weights."""
    _T([tpb], x, primal, ins=[dual], accumulate=accumulate)
