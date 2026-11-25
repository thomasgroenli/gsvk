"""gsvk.Program: a program as data (docs/PROGRAM.md).

A program in the program language (gsvk/_trace.py), traced once and kept as
arrays: every node's op by name, its operands, the literals' float32 bits,
the outputs, and the program's parameters and scalars. The arrays save to
an npz file and load back to the same program; the digest is the hash of
the arrays.

A Program is called like the function it was traced from:
- inside another program's trace (a Gather's, Scatter's or Map's fn,
  gsvk.vjp / jvp, gsvk.Derivatives), it replays its graph into that trace,
  so it runs anywhere a program function does and composes with others;
- on numbers or numpy arrays, it evaluates in float64, the reference
  semantics the shaders match.

Parameters are positional, the last is the scalars ``k``. Each of the others
has a kind:

- ``'basis'``: read as ``E[j][c]``, basis slot j applied to component c (a
  gather's E);
- ``'row'``: read as ``p[c]``, column c of a per-sample row;
- ``'value'``: one value.

gsvk gives the parameters no other meaning: what a slot is, and what a
program's outputs are for, belong to the caller.
"""

from __future__ import annotations

import hashlib
import inspect
import struct

import numpy as np

from . import _program as P
from ._abi import PROG_MAX_JET, PROG_MAX_K
from ._trace import _BINARY, _EVAL, _TERNARY, _UNARY, OP_LDE, Graph, Sym, Tape
from .ad import _forward, _outputs, _reverse
from .errors import InvalidError

__all__ = ['ISA', 'KINDS', 'Program']

#: The instruction set's version. An op is identified by its name; a program
#: whose arrays name an op this gsvk does not know, or a newer ISA, is refused.
ISA = 1
KINDS = ('basis', 'row', 'value')
_ARITY = {**dict.fromkeys(_UNARY, 1), **dict.fromkeys(_BINARY, 2), **dict.fromkeys(_TERNARY, 3)}
_LEAVES = ('lit', 'arg', 'k')
_KEYS = ('isa', 'opnames', 'op', 'args', 'lits', 'outs', 'single', 'params', 'names', 'scalars')
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _bits(v: float) -> int:
    return struct.unpack('<I', struct.pack('<f', v))[0]


def _float(bits: int) -> float:
    return struct.unpack('<f', struct.pack('<I', int(bits)))[0]


def _unicode(values) -> np.ndarray:
    values = [str(v) for v in values]
    return np.array(values, dtype=f'<U{max([1] + [len(v) for v in values])}')


class Program:
    """A traced program as data (module docstring).

    fn     : the program, ``fn(*params, k)``, in the program language
    params : the kind of each parameter before ``k``: ``'basis'``, ``'row'``
             or ``'value'``
    """

    __slots__ = ('_nodes', '_lits', '_outs', '_single', '_params', '_names', '_scalars',
                 '_digest')

    def __init__(self, fn, params):
        if not callable(fn):
            raise InvalidError(f'Program: fn must be callable, got {type(fn).__name__}')
        kinds = tuple(params) if not isinstance(params, str) else (params,)
        for kd in kinds:
            if kd not in KINDS:
                raise InvalidError(f'Program: parameter kind {kd!r}: one of {list(KINDS)}')
        try:
            sig = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            raise InvalidError('Program: fn has no inspectable signature') from None
        if len(sig) != len(kinds) + 1 or any(p.kind not in _POSITIONAL for p in sig):
            raise InvalidError(f'Program: fn takes {len(kinds) + 1} positional parameters, '
                               f'one per kind {list(kinds)} and then k; it has '
                               f'{[p.name for p in sig]}')
        names = tuple(p.name for p in sig)
        g = Graph('program')
        args = []
        for i, kd in enumerate(kinds):
            if kd == 'basis':
                args.append(P.Grid(g, lambda j, c, i=i: g.node(('arg', i, j, c)),
                                   f'program: {names[i]}'))
            elif kd == 'row':
                args.append(P.Row(g, lambda c, i=i: g.node(('arg', i, c, -1)),
                                  f'program: {names[i]}'))
            else:
                args.append(Sym(g, g.node(('arg', i, -1, -1))))
        out = fn(*args, P.Scalars(g, None, 'program'))
        outs, single = _outputs(g, out, 'Program')
        live = P.live(g.nodes, outs)
        scalars = sorted({g.nodes[i][1] for i in live if g.nodes[i][0] == 'k'})
        index, nodes, lits = {}, [], {}
        for i in live:
            n = g.nodes[i]
            if n[0] == 'lit':
                b = _bits(n[1])
                node = ('lit', lits.setdefault(b, len(lits)))
            elif n[0] == 'arg':
                node = n
            elif n[0] == 'k':
                node = ('k', scalars.index(n[1]))
            else:
                node = (n[0],) + tuple(index[a] for a in n[1:])
            index[i] = len(nodes)
            nodes.append(node)
        self._set(nodes, [b for b, _ in sorted(lits.items(), key=lambda kv: kv[1])],
                  [index[o] for o in outs], single, kinds, names, tuple(scalars))

    def _set(self, nodes, lits, outs, single, params, names, scalars):
        self._nodes = tuple(nodes)
        self._lits = tuple(int(b) for b in lits)
        self._outs = tuple(int(o) for o in outs)
        self._single = bool(single)
        self._params = tuple(params)
        self._names = tuple(names)
        self._scalars = tuple(scalars)
        self._digest = None

    # ---- what the program is ----------------------------------------------------------------
    @property
    def params(self) -> tuple:
        """The kind of each parameter before k."""
        return self._params

    @property
    def names(self) -> tuple:
        """The parameters' names, k's last (as fn had them)."""
        return self._names

    @property
    def scalars(self) -> tuple:
        """The names of the scalars it reads, sorted."""
        return self._scalars

    @property
    def n_outputs(self) -> int:
        return len(self._outs)

    @property
    def single(self) -> bool:
        """fn returned one value (a call returns it bare), not a list."""
        return self._single

    @property
    def __signature__(self):
        return inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                                  for n in self._names])

    def reads(self, i: int):
        """What the program reads of parameter i: a basis parameter's
        (slot, component) entries, a row's columns (both sorted), or whether
        it reads a value."""
        i = P.index(i, 'Program.reads: i')
        if i >= len(self._params):
            raise InvalidError(f'Program.reads: parameter {i}; the program has '
                               f'{len(self._params)} before k')
        got = sorted({n[2:] if self._params[i] == 'basis' else n[2]
                      for n in self._nodes if n[0] == 'arg' and n[1] == i})
        if self._params[i] == 'basis':
            return [tuple(e) for e in got]
        if self._params[i] == 'row':
            return got
        return bool(got)

    # ---- as data ----------------------------------------------------------------------------
    def arrays(self) -> dict:
        """The program as numpy arrays (docs/PROGRAM.md §2): save them with
        np.savez, load them with :meth:`from_arrays`."""
        used = sorted({n[0] for n in self._nodes})
        code = {name: i for i, name in enumerate(used)}
        args = np.full((len(self._nodes), 3), -1, np.int32)
        for r, n in enumerate(self._nodes):
            v = n[1:]
            args[r, :len(v)] = v
        return {
            'isa': np.array(ISA, np.int64),
            'opnames': _unicode(used),
            'op': np.array([code[n[0]] for n in self._nodes], np.int16),
            'args': args,
            'lits': np.array(self._lits, np.uint32),
            'outs': np.array(self._outs, np.int32),
            'single': np.array(self._single),
            'params': _unicode(self._params),
            'names': _unicode(self._names),
            'scalars': _unicode(self._scalars),
        }

    @classmethod
    def from_arrays(cls, arrays) -> 'Program':
        """The program of :meth:`arrays`' dict (or an npz file's), checked:
        every op known to this gsvk, operands before their users, leaves
        that name a parameter or scalar of the program."""
        what = 'Program.from_arrays'
        keys = set(arrays.keys())
        if keys != set(_KEYS):
            raise InvalidError(f'{what}: keys {sorted(keys)}, expected {sorted(_KEYS)}')
        a = {key: np.asarray(arrays[key]) for key in _KEYS}
        isa = int(a['isa'])
        if not 1 <= isa <= ISA:
            raise InvalidError(f'{what}: instruction set {isa}; this gsvk knows 1 to {ISA}')
        opnames = [str(s) for s in a['opnames'].reshape(-1)]
        for name in opnames:
            if name not in _ARITY and name not in _LEAVES:
                raise InvalidError(f'{what}: op {name!r} is not in this gsvk\'s instruction set')
        params = tuple(str(s) for s in a['params'].reshape(-1))
        for kd in params:
            if kd not in KINDS:
                raise InvalidError(f'{what}: parameter kind {kd!r}')
        names = tuple(str(s) for s in a['names'].reshape(-1))
        scalars = tuple(str(s) for s in a['scalars'].reshape(-1))
        if len(names) != len(params) + 1:
            raise InvalidError(f'{what}: {len(names)} names for {len(params)} parameters and k')
        op, args = a['op'].reshape(-1), a['args']
        if args.shape != (len(op), 3):
            raise InvalidError(f'{what}: args has shape {args.shape}, expected ({len(op)}, 3)')
        lits = [int(b) for b in a['lits'].reshape(-1)]
        nodes = []
        for r, (o, row) in enumerate(zip(op.tolist(), args.tolist())):
            if not 0 <= o < len(opnames):
                raise InvalidError(f'{what}: node {r}: op index {o}')
            name = opnames[o]
            if name == 'lit':
                if not 0 <= row[0] < len(lits) or row[1:] != [-1, -1]:
                    raise InvalidError(f'{what}: node {r}: literal {row}')
                nodes.append(('lit', row[0]))
            elif name == 'k':
                if not 0 <= row[0] < len(scalars) or row[1:] != [-1, -1]:
                    raise InvalidError(f'{what}: node {r}: scalar {row}')
                nodes.append(('k', row[0]))
            elif name == 'arg':
                i, x, y = row
                if not 0 <= i < len(params):
                    raise InvalidError(f'{what}: node {r}: parameter {i}')
                ok = {'basis': x >= 0 and y >= 0, 'row': x >= 0 and y == -1,
                      'value': x == -1 and y == -1}[params[i]]
                if not ok:
                    raise InvalidError(f'{what}: node {r}: a {params[i]} parameter read as {row}')
                nodes.append(('arg', i, x, y))
            else:
                n = _ARITY[name]
                if any(not 0 <= v < r for v in row[:n]) or any(v != -1 for v in row[n:]):
                    raise InvalidError(f'{what}: node {r}: {name} of {row} (operands come before '
                                       'their users)')
                nodes.append((name,) + tuple(row[:n]))
        outs = [int(v) for v in a['outs'].reshape(-1)]
        if not outs or any(not 0 <= v < len(nodes) for v in outs):
            raise InvalidError(f'{what}: outputs {outs}')
        single = bool(a['single'])
        if single and len(outs) != 1:
            raise InvalidError(f'{what}: single with {len(outs)} outputs')
        prog = cls.__new__(cls)
        prog._set(nodes, lits, outs, single, params, names, scalars)
        return prog

    def digest(self) -> str:
        """SHA-256 of the arrays (each key's name, dtype, shape and bytes, in
        key order): the same program, the same digest."""
        if self._digest is None:
            h = hashlib.sha256()
            for key, v in sorted(self.arrays().items()):
                v = np.ascontiguousarray(v)
                h.update(key.encode())
                h.update(v.dtype.str.encode())
                h.update(repr(v.shape).encode())
                h.update(v.tobytes())
            self._digest = h.hexdigest()
        return self._digest

    def __eq__(self, other):
        return isinstance(other, Program) and other.digest() == self.digest()

    def __hash__(self):
        return hash(self.digest())

    # ---- running it -------------------------------------------------------------------------
    def __call__(self, *args):
        if len(args) != len(self._params) + 1:
            raise InvalidError(f'Program: {len(args)} arguments for parameters {list(self._names)}')
        *xs, k = args
        g = _trace_of(xs, k)
        return self._replay(xs, k, g) if g is not None else self._evaluate(xs, k)

    def _leaf(self, n, xs, k):
        if n[0] == 'arg':
            i, x, y = n[1:]
            kd = self._params[i]
            return xs[i][x][y] if kd == 'basis' else xs[i][x] if kd == 'row' else xs[i]
        name = self._scalars[n[1]]
        return k[name] if isinstance(k, dict) else getattr(k, name)

    def _replay(self, xs, k, g):
        val = []
        for n in self._nodes:
            if n[0] == 'lit':
                val.append(g.lit(_float(self._lits[n[1]])))
            elif n[0] in ('arg', 'k'):
                val.append(P.node(g, self._leaf(n, xs, k), f'program {self._names}: {_label(self, n)}'))
            else:
                val.append(g.op(n[0], *(val[a] for a in n[1:])))
        out = [Sym(g, val[o]) for o in self._outs]
        return out[0] if self._single else out

    def _evaluate(self, xs, k):
        val = []
        with np.errstate(all='ignore'):
            for n in self._nodes:
                if n[0] == 'lit':
                    val.append(np.float64(_float(self._lits[n[1]])))
                elif n[0] in ('arg', 'k'):
                    val.append(np.asarray(self._leaf(n, xs, k), np.float64))
                else:
                    val.append(np.asarray(_EVAL[n[0]](*(val[a] for a in n[1:])), np.float64))
        out = [val[o] for o in self._outs]
        return out[0] if self._single else out

    # ---- limits -----------------------------------------------------------------------------
    def check(self) -> dict:
        """Compile the program and its derivatives as gsvk's kernels compile
        tapes, and test the limits (docs/PROGRAM.md §4): the forward tape; for
        the variables (the basis entries and values it reads), the reverse
        (vjp), forward (jvp) and Jacobian tapes. Raises InvalidError past a
        limit; returns each tape's (instructions, registers, literals).
        A kernel adds its own operations around a program, so binding it
        can still fail where this passes."""
        g = Graph('program')
        leaves = {}
        val = []
        for n in self._nodes:
            if n[0] == 'lit':
                val.append(g.lit(_float(self._lits[n[1]])))
            elif n[0] in ('arg', 'k'):
                val.append(leaves.setdefault(n, g.node(n)))
            else:
                val.append(g.op(n[0], *(val[a] for a in n[1:])))
        outs = [val[o] for o in self._outs]
        basis = [e for i, kd in enumerate(self._params) if kd == 'basis' for e in self.reads(i)]
        if len(basis) > PROG_MAX_JET:
            raise InvalidError(f'program: {len(basis)} basis entries, at most {PROG_MAX_JET}')
        if len(self._scalars) > PROG_MAX_K:
            raise InvalidError(f'program: {len(self._scalars)} scalars, at most {PROG_MAX_K}')
        xs = sorted(i for n, i in leaves.items()
                    if n[0] == 'arg' and self._params[n[1]] in ('basis', 'value'))
        leaf = lambda t: (OP_LDE, 0)                                        # noqa: E731
        tapes = {'forward': [('sts', m, o) for m, o in enumerate(outs)]}
        if xs:
            seeds = [g.node(('seed', m)) for m in range(len(outs))]
            adj = _reverse(g, outs, seeds, set(xs))
            tapes['vjp'] = [('stg', q, adj[x]) for q, x in enumerate(xs) if x in adj]
            tans = _forward(g, outs, {x: g.node(('tan', x)) for x in xs})
            tapes['jvp'] = [('sts', m, t) for m, t in enumerate(tans)]
            jac = []
            for o in outs:
                jac += _reverse(g, [o], [g.lit(1.0)], set(xs)).values()
            tapes['jacobian'] = [('stg', q, v) for q, v in enumerate(jac)]
        out = {}
        for name, tape_outs in tapes.items():
            if not tape_outs:
                continue
            t = Tape(g, tape_outs, name, leaf)
            out[name] = (len(t.instrs), t.n_reg, len(t.literals))
        return out

    # ---- reading it -------------------------------------------------------------------------
    def __repr__(self):
        return (f'<gsvk.Program ({", ".join(self._names)}) -> {self.n_outputs} output'
                f'{"s" if self.n_outputs != 1 else ""}, {len(self._nodes)} nodes, '
                f'{self.digest()[:12]}>')

    def __str__(self):
        sig = ', '.join([f'{n}: {kd}' for n, kd in zip(self._names, self._params)]
                        + [self._names[-1]])
        ret = (f'%{self._outs[0]}' if self._single
               else '[' + ', '.join(f'%{o}' for o in self._outs) + ']')
        lines = [f'program({sig}) -> {ret}']
        for r, n in enumerate(self._nodes):
            if n[0] in ('lit', 'arg', 'k'):
                rhs = _label(self, n)
            else:
                rhs = n[0] + ' ' + ' '.join(f'%{a}' for a in n[1:])
            lines.append(f'  %{r} = {rhs}')
        return '\n'.join(lines)


def _label(prog: Program, n) -> str:
    if n[0] == 'lit':
        return repr(np.float32(_float(prog._lits[n[1]])).item())
    if n[0] == 'k':
        return f'{prog._names[-1]}.{prog._scalars[n[1]]}'
    i, x, y = n[1:]
    name, kd = prog._names[i], prog._params[i]
    return f'{name}[{x}][{y}]' if kd == 'basis' else f'{name}[{x}]' if kd == 'row' else name


def _trace_of(xs, k):
    """The program trace a call runs in: k's, or a traced argument's (None:
    no trace, the call evaluates on numbers)."""
    for v in [k, *xs]:
        g = getattr(v, '_g', None)
        if isinstance(g, Graph):
            return g
    return None
