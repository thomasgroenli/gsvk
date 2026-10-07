"""The functions of gsvk programs (gsvk.Term, and later Map).

Python's operators work on traced values directly: ``+ - * /``, ``**``,
unary minus, ``abs``, ``round`` (half to even) and the comparisons, which
are conditions for :func:`where`, as is :func:`isnan`. Everything else in
the instruction set is a function here. On numbers and numpy arrays the same functions
evaluate with numpy, with the shaders' semantics (IEEE: a NaN operand
propagates through min, max and sign, and comparisons with NaN are false;
round is half to even), so a program can also run on the host.

The tracer (gsvk/_trace.py) differentiates each of them for the fit's
gradient, hvp and diagonal.
"""

from __future__ import annotations

import numpy as np

from ._trace import _EVAL, Cond, Sym
from .errors import InvalidError

__all__ = ['abs', 'atan2', 'cos', 'exp', 'expm1', 'isnan', 'log', 'log1p', 'max', 'min', 'pow',
           'round', 'rsqrt', 'sign', 'sin', 'sqrt', 'tanh', 'where', 'wrap']


def _apply(name: str, *xs):
    syms = [x for x in xs if isinstance(x, Sym)]
    if not syms:
        with np.errstate(all='ignore'):
            return _EVAL[name](*(np.asarray(x, np.float64) for x in xs))
    s = syms[0]
    return Sym(s._g, s._g.op(name, *(s._of(x) for x in xs)))


def exp(x):
    """e^x."""
    return _apply('exp', x)


def log(x):
    """The natural logarithm (NaN below 0, -inf at 0)."""
    return _apply('log', x)


def sqrt(x):
    """√x (NaN below 0)."""
    return _apply('sqrt', x)


def rsqrt(x):
    """1/√x."""
    return _apply('rsqrt', x)


def sin(x):
    return _apply('sin', x)


def cos(x):
    return _apply('cos', x)


def tanh(x):
    return _apply('tanh', x)


def log1p(x):
    """log(1 + x), accurate near 0."""
    return _apply('log1p', x)


def expm1(x):
    """e^x - 1, accurate near 0."""
    return _apply('expm1', x)


def pow(x, y):
    """x^y for x > 0 (x ** y on a traced value is the same, except that
    integer powers multiply out and 0.5 / -0.5 are sqrt / rsqrt)."""
    return _apply('pow', x, y)


def atan2(y, x):
    """The angle of (x, y), in [-π, π]; y first, as math.atan2."""
    return _apply('atan2', y, x)


def min(a, b):
    """The smaller of a and b; NaN if either is NaN (as np.minimum)."""
    return _apply('min', a, b)


def max(a, b):
    """The larger of a and b; NaN if either is NaN (as np.maximum)."""
    return _apply('max', a, b)


def sign(x):
    """1, -1 or 0; NaN for NaN."""
    return _apply('sign', x)


def abs(x):
    """|x|, the same as Python's abs on a traced value."""
    return _apply('abs', x)


def round(x):
    """x rounded to the nearest integer, ties to even (as Python's round)."""
    return _apply('round', x)


def wrap(x, m):
    """x - m·round(x / m): x wrapped into [-m/2, m/2], e.g. a phase or an
    aliased velocity with period m."""
    return _apply('wrap', x, m)


def isnan(x):
    """Whether x is NaN: a condition for :func:`where`, as a comparison is,
    e.g. ``where(isnan(p[0]), 0.0, r)`` for a residual whose observation is
    missing. On a traced value it is ``not (x >= x)``, which only NaN
    satisfies (a comparison with NaN is false)."""
    if isinstance(x, Sym):
        return Cond(x._g, ('not', ('ge', x._i, x._i)))
    return np.isnan(np.asarray(x, np.float64))


def where(cond, x, y):
    """x where cond holds, else y. On traced values cond is a comparison
    (``a < b``, ``a >= b``, ... combined with ``& | ~``). Only the chosen
    value reaches the result and its derivatives: a NaN or inf in the other
    branch (sqrt of a negative, say) does not."""
    if isinstance(cond, Cond):
        g = cond._g
        nodes = []
        for v in (x, y):
            if isinstance(v, Sym):
                if v._g is not g:
                    raise InvalidError('fit program: values from different traces mixed')
                nodes.append(v._i)
            elif isinstance(v, (int, float, np.integer, np.floating)) \
                    and not isinstance(v, (bool, np.bool_)):
                nodes.append(g.lit(float(v)))
            else:
                raise InvalidError(f'fit program: where() of a {type(v).__name__}')
        return Sym(g, cond.select(*nodes))
    if isinstance(cond, Sym):
        raise InvalidError('fit program: where() takes a comparison of traced values '
                           '(a < b, ..., isnan(a)), not a value')
    if isinstance(cond, (bool, np.bool_)):
        return x if cond else y                  # decided at trace time
    return np.where(cond, x, y)
