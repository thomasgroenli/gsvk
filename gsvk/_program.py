"""Tracing a program: what a program function sees while it runs once on
traced values, and its outputs as graph nodes. Shared by gsvk.Gather,
gsvk.Scatter (and its tap), gsvk.Map and gsvk.Derivatives.

A program's leaves are named for what they are, the same in every kernel:

- ``('in', i, c)``: column c of input i's row (a Map's input i is its
  element, column 0);
- ``('k', j)``: the program's scalar j (by name order), ``('k', name)``
  where the names are not fixed (gsvk.Derivatives' own trace);
- ``('E', j, c)``: tpb j applied to component c (a gather's jet entry);
- ``('w', j)``: tpb j's weight at the tap (a tap program);
- ``('G', i)``: the scatter program's value i (a tap program).

Each kernel maps them to its tape's opcodes when it compiles the program
(gsvk/_trace.py Tape's ``leaf``), and the oracles (gsvk.reference) evaluate
them on the call's arrays.
"""

from __future__ import annotations

import inspect

import numpy as np

from ._trace import _ARITH, Graph, Sym
from .errors import InvalidError

_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def index(v, what: str) -> int:
    """An index argument: an int >= 0 (not a bool)."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0:
        raise InvalidError(f'{what} must be an int >= 0, not {v!r}')
    return int(v)


def scalar_names(k, what: str, limit: int) -> tuple:
    """A program's scalar names: identifiers, distinct, at most ``limit``."""
    names = (k,) if isinstance(k, str) else tuple(k)
    for nm in names:
        if not isinstance(nm, str) or not nm.isidentifier() or nm.startswith('_'):
            raise InvalidError(f'{what}: scalar name {nm!r} is not an identifier')
    if len(set(names)) != len(names):
        raise InvalidError(f'{what}: scalar names {list(names)} repeat')
    if len(names) > limit:
        raise InvalidError(f'{what}: {len(names)} scalars, at most {limit}')
    return names


def n_inputs(fn, what: str, fixed: int, signature: str, limit: int | None = None) -> int:
    """The number of inputs of ``fn``: its positional parameters less the
    ``fixed`` ones (E for a gather, k for every program). ``signature``
    names the expected form for the error message."""
    if not callable(fn):
        raise InvalidError(f'{what}: fn must be callable, got {type(fn).__name__}')
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        raise InvalidError(f'{what}: fn has no inspectable signature') from None
    if len(params) < fixed or any(p.kind not in _POSITIONAL for p in params):
        raise InvalidError(f'{what}: fn takes positional parameters: {signature}')
    n = len(params) - fixed
    if limit is not None and n > limit:
        raise InvalidError(f'{what}: {n} inputs, at most {limit}')
    return n


def node(g: Graph, v, what: str) -> int:
    """A program value's node: a traced value of this trace, or a Python
    number (a literal)."""
    if isinstance(v, Sym):
        if v._g is not g:
            raise InvalidError(f'{what}: values from different traces mixed')
        return v._i
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        return g.lit(float(v))
    raise InvalidError(f'{what} is a {type(v).__name__}, not a traced value or a number')


def live(nodes, outs) -> list:
    """The nodes ``outs`` depend on, in creation order."""
    seen, stack = set(), list(outs)
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            if nodes[i][0] in _ARITH:
                stack.extend(nodes[i][1:])
    return sorted(seen)


class Row:
    """``t[c]``: a row of leaves, ``make(c)`` the node of column c."""
    __slots__ = ('_g', '_make', '_what')

    def __init__(self, g: Graph, make, what: str):
        self._g, self._make, self._what = g, make, what

    def __getitem__(self, c):
        return Sym(self._g, self._make(index(c, self._what)))


class Grid:
    """``E[j][c]``: rows of leaves, ``make(j, c)`` the node of entry (j, c)."""
    __slots__ = ('_g', '_make', '_what')

    def __init__(self, g: Graph, make, what: str):
        self._g, self._make, self._what = g, make, what

    def __getitem__(self, j):
        j = index(j, f'{self._what}[j]')
        return Row(self._g, lambda c: self._make(j, c), f'{self._what}[{j}][c]')


class Scalars:
    """``k``: the program's scalars by name, read-only. ``names`` None takes
    any name (a trace that only reads the program's structure)."""
    __slots__ = ('_g', '_names', '_what')

    def __init__(self, g: Graph, names: tuple | None, what: str):
        object.__setattr__(self, '_g', g)
        object.__setattr__(self, '_names', names)
        object.__setattr__(self, '_what', what)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if self._names is None:
            return Sym(self._g, self._g.node(('k', name)))
        if name not in self._names:
            raise InvalidError(f'{self._what}: k.{name} is not among the scalars '
                               f'{list(self._names)}')
        return Sym(self._g, self._g.node(('k', self._names.index(name))))

    def __setattr__(self, name, value):
        raise InvalidError(f'{self._what}: scalars are read-only')


def inputs(g: Graph, n: int, what: str) -> list:
    """The program's n input rows: input i's column c is ``('in', i, c)``."""
    return [Row(g, lambda c, i=i: g.node(('in', i, c)), f'{what}: input {i}[c]')
            for i in range(n)]


def in_cols(nodes, live_nodes, n_in: int) -> list:
    """Per input, the columns the program reads (the highest + 1)."""
    cols = [0] * n_in
    for i in live_nodes:
        t = nodes[i]
        if t[0] == 'in':
            cols[t[1]] = max(cols[t[1]], t[2] + 1)
    return cols
