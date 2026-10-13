"""Differentiation of programs (docs/CORE.md §3.2, decision 2): reverse and
forward mode over the program language's graph, each op's rules beside the
op set (gsvk/_trace.py).

Inside any program while it is traced (a Map's, a Gather's, a Scatter's):

    out, pullback = gsvk.vjp(f, *xs)       # out = f(*xs)
    gx = pullback(*seeds)                  # gx[i] = sum_m seeds[m] d out_m / d xs[i]
    out, dout = gsvk.jvp(f, xs, ts)        # dout_m = sum_i d out_m / d xs[i] ts[i]

``xs`` are traced values of the program, ``f`` a function of them in the
program language; the results are traced values of the same program,
compiled with it. f's other operands (the program's inputs, scalars,
values computed outside f) are constants of the derivative.

The derivative is the graph's own, with the rules' guards: a product below
a dropped branch of ``where``, ``min`` or ``max`` is a guarded product (0
times NaN or inf is 0), so a branch the program does not take never makes
the derivative NaN. The derivative's own arithmetic folds the chain rule's
zeros: a derivative that is 0 for every input stays 0 whatever it
multiplies.

Across passes, :class:`Derivatives`: a gather program's derivatives in a
later scatter (or tangent gather) that does not see the jet, only what the
gather stored for it::

    D = gsvk.Derivatives(fn)               # fn(E, *ins, k) -> [outputs]
    D.saved                                # the (tpb, channel) entries to store
    G = D.vjp(saved, seeds, *ins, k=k)     # {(j, c): cotangent}, in a Scatter program
    dy = D.jvp(saved, Ev, *ins, k=k)       # [tangent per output], in a Gather over v
    Jm = D.jacobian(saved, *ins, k=k)      # [{(j, c): d out_m / d E[j][c]}], nonzero only
"""

from __future__ import annotations

import inspect

import numpy as np

from ._trace import _ARITH, Graph, Sym
from .errors import InvalidError

__all__ = ['Derivatives', 'jvp', 'vjp']

_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


# ---- each op's rules -------------------------------------------------------------------------
# Reverse mode: _reverse_rule gives (operand, contribution) for each operand that
# depends on a variable, from the node's adjoint g; val(j) is program node j's
# value (the node itself: the rules build on the program's graph).
# The products of the non-polynomial rules are MULZ (0 x anything = 0): where a
# select drops a branch, that branch's adjoint is exactly 0, and its derivative
# there may be NaN or inf (sqrt of a negative, log of 0), which a plain product
# would carry into the gradient. So are a mul's products below a branch of a
# select, min or max (`gated`), where the other factor may be NaN or inf. Forward
# mode needs no MULZ: the select itself drops the dropped branch's tangent.

def _reverse_rule(t: Graph, n: tuple, g: int, val, i: int, dep, gated) -> list:
    op, args = n[0], n[1:]
    a = args[0]
    b = args[1] if len(args) > 1 else None
    Z = lambda f: t.op('mulz', g, f)
    y = lambda: val(i)
    out = []

    def put(j, v):
        if dep[j]:
            out.append((j, v))
    if op == 'add':
        put(a, g); put(b, g)
    elif op == 'sub':
        put(a, g); put(b, t.op('neg', g))
    elif op == 'neg':
        put(a, t.op('neg', g))
    elif op == 'mul':
        gm = lambda v: t.op('mulz' if gated[i] else 'mul', g, v)
        if a == b:
            put(a, t.op('mul', t.lit(2.0), gm(val(a))))
        else:
            if dep[a]: put(a, gm(val(b)))
            if dep[b]: put(b, gm(val(a)))
    elif op == 'div':
        if dep[a]: put(a, Z(t.op('rcp', val(b))))
        if dep[b]: put(b, t.op('neg', Z(t.op('div', y(), val(b)))))
    elif op == 'rcp':
        put(a, t.op('neg', Z(t.op('mul', y(), y()))))
    elif op == 'sqrt':
        put(a, Z(t.op('mul', t.lit(0.5), t.op('rcp', y()))))
    elif op == 'rsqrt':
        yy = y()
        put(a, Z(t.op('mul', t.lit(-0.5), t.op('mul', yy, t.op('mul', yy, yy)))))
    elif op == 'exp':
        put(a, Z(y()))
    elif op == 'expm1':
        put(a, Z(t.op('add', y(), t.lit(1.0))))
    elif op == 'log':
        put(a, Z(t.op('rcp', val(a))))
    elif op == 'log1p':
        put(a, Z(t.op('rcp', t.op('add', val(a), t.lit(1.0)))))
    elif op == 'sin':
        put(a, Z(t.op('cos', val(a))))
    elif op == 'cos':
        put(a, Z(t.op('neg', t.op('sin', val(a)))))
    elif op == 'tanh':
        yy = y()
        put(a, Z(t.op('sub', t.lit(1.0), t.op('mul', yy, yy))))
    elif op == 'abs':
        put(a, Z(t.op('sign', val(a))))
    elif op == 'pow':                                    # y = a^b
        if dep[a]: put(a, Z(t.op('div', t.op('mul', val(b), y()), val(a))))
        if dep[b]: put(b, Z(t.op('mul', y(), t.op('log', val(a)))))
    elif op == 'atan2':                                  # atan2(a, b), a the ordinate
        r2 = t.op('add', t.op('mul', val(a), val(a)), t.op('mul', val(b), val(b)))
        if dep[a]: put(a, Z(t.op('div', val(b), r2)))
        if dep[b]: put(b, t.op('neg', Z(t.op('div', val(a), r2))))
    elif op == 'wrap':                                   # a - b round(a / b)
        put(a, g)
        if dep[b]: put(b, t.op('neg', Z(t.op('round', t.op('div', val(a), val(b))))))
    elif op in ('min', 'max'):                           # a where a < b (min) / a > b (max), else b
        c = t.op('gt', val(b), val(a)) if op == 'min' else t.op('gt', val(a), val(b))
        zero = t.lit(0.0)
        put(a, t.op('sel', c, g, zero)); put(b, t.op('sel', c, zero, g))
    elif op == 'sel':
        c, x, yv = args
        zero = t.lit(0.0)
        cv = val(c)
        put(x, t.op('sel', cv, g, zero)); put(yv, t.op('sel', cv, zero, g))
    elif op in ('gt', 'ge', 'sign', 'round'):
        pass                                             # zero derivative
    else:
        raise AssertionError(f'no reverse rule for {op}')
    return out


def _tangent_rule(t: Graph, n: tuple, ta, val, i: int, dep) -> int:
    """Forward mode: the tangent of node i from its operands' tangents ta(j)
    (literal 0 off the jet's paths)."""
    op, args = n[0], n[1:]
    a = args[0]
    b = args[1] if len(args) > 1 else None
    y = lambda: val(i)
    m = lambda u, v: t.op('mul', u, v)
    if op == 'add':
        return t.op('add', ta(a), ta(b))
    if op == 'sub':
        return t.op('sub', ta(a), ta(b))
    if op == 'neg':
        return t.op('neg', ta(a))
    if op == 'mul':
        parts = []
        if dep[a]: parts.append(m(ta(a), val(b)))
        if dep[b]: parts.append(m(val(a), ta(b)))
        return parts[0] if len(parts) == 1 else t.op('add', *parts)
    if op == 'div':
        return t.op('div', t.op('sub', ta(a), m(y(), ta(b))), val(b))
    if op == 'rcp':
        return t.op('neg', m(m(y(), y()), ta(a)))
    if op == 'sqrt':
        return t.op('div', m(t.lit(0.5), ta(a)), y())
    if op == 'rsqrt':
        yy = y()
        return m(m(t.lit(-0.5), m(yy, m(yy, yy))), ta(a))
    if op == 'exp':
        return m(y(), ta(a))
    if op == 'expm1':
        return m(t.op('add', y(), t.lit(1.0)), ta(a))
    if op == 'log':
        return t.op('div', ta(a), val(a))
    if op == 'log1p':
        return t.op('div', ta(a), t.op('add', val(a), t.lit(1.0)))
    if op == 'sin':
        return m(t.op('cos', val(a)), ta(a))
    if op == 'cos':
        return t.op('neg', m(t.op('sin', val(a)), ta(a)))
    if op == 'tanh':
        yy = y()
        return m(t.op('sub', t.lit(1.0), m(yy, yy)), ta(a))
    if op == 'abs':
        return m(t.op('sign', val(a)), ta(a))
    if op == 'pow':
        parts = []
        if dep[a]: parts.append(t.op('div', m(m(val(b), y()), ta(a)), val(a)))
        if dep[b]: parts.append(m(m(y(), t.op('log', val(a))), ta(b)))
        return parts[0] if len(parts) == 1 else t.op('add', *parts)
    if op == 'atan2':
        r2 = t.op('add', m(val(a), val(a)), m(val(b), val(b)))
        return t.op('div', t.op('sub', m(val(b), ta(a)), m(val(a), ta(b))), r2)
    if op == 'wrap':
        return t.op('sub', ta(a), m(t.op('round', t.op('div', val(a), val(b))), ta(b)))
    if op in ('min', 'max'):
        c = t.op('gt', val(b), val(a)) if op == 'min' else t.op('gt', val(a), val(b))
        return t.op('sel', c, ta(a), ta(b))
    if op == 'sel':
        return t.op('sel', val(args[0]), ta(args[1]), ta(args[2]))
    if op in ('gt', 'ge', 'sign', 'round'):
        return t.lit(0.0)
    raise AssertionError(f'no tangent rule for {op}')


class _D:
    """The graph seen by the rules: derivative arithmetic (exact=False)."""
    __slots__ = ('g',)

    def __init__(self, g: Graph):
        self.g = g

    def op(self, name, *args, exact=None):
        return self.g.op(name, *args, exact=False if exact is None else exact)

    def lit(self, v):
        return self.g.lit(v)

    def litval(self, i):
        return self.g.litval(i)

    def node(self, key):
        return self.g.node(key)


def _graph_of(values, what: str) -> Graph:
    g = None
    for v in values:
        if isinstance(v, Sym):
            if g is None:
                g = v._g
            elif v._g is not g:
                raise InvalidError(f'{what}: values from different traces mixed')
    if g is None:
        raise InvalidError(f'{what}: needs traced values (call it inside a program)')
    return g


def _node(g: Graph, v, what: str) -> int:
    if isinstance(v, Sym):
        if v._g is not g:
            raise InvalidError(f'{what}: values from different traces mixed')
        return v._i
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        return g.lit(float(v))
    raise InvalidError(f'{what}: a {type(v).__name__} is not a traced value or a number')


def _outputs(g: Graph, out, what: str):
    """(node per output, whether f returned one value)."""
    if isinstance(out, (list, tuple)):
        if not out:
            raise InvalidError(f'{what}: f returned no values')
        return [_node(g, v, f'{what}: output {m}') for m, v in enumerate(out)], False
    return [_node(g, out, f'{what}: the output')], True


def _cone(nodes, outs, xset):
    """The nodes below ``outs`` down to (not into) the variables ``xset``, in
    creation order; which depend on a variable; which sit below a branch of
    a select, min or max (``gated``: the reverse rules guard their products)."""
    live, stack = set(), list(outs)
    while stack:
        i = stack.pop()
        if i not in live:
            live.add(i)
            if i not in xset and nodes[i][0] in _ARITH:
                stack.extend(nodes[i][1:])
    live = sorted(live)
    dep = {}
    for i in live:
        n = nodes[i]
        dep[i] = i in xset or (n[0] in _ARITH and any(dep[a] for a in n[1:]))
    gated = dict.fromkeys(live, False)
    for i in reversed(live):
        n = nodes[i]
        if i not in xset and n[0] in _ARITH:
            for k, a in enumerate(n[1:]):
                if gated[i] or n[0] in ('min', 'max') or (n[0] == 'sel' and k > 0):
                    gated[a] = True
    return live, dep, gated


def _reverse(g: Graph, outs, seeds, xset) -> dict:
    """Reverse accumulation from the output nodes, seeded with ``seeds``
    (nodes, None for 0), down to the variables: {variable node: adjoint}."""
    nodes = g.nodes
    live, dep, gated = _cone(nodes, outs, xset)
    D, adj = _D(g), {}
    for o, s in zip(outs, seeds):
        if s is None or not dep[o]:
            continue
        adj[o] = s if o not in adj else D.op('add', adj[o], s)
    for i in reversed(live):
        if i not in adj or i in xset or nodes[i][0] not in _ARITH:
            continue
        for a, v in _reverse_rule(D, nodes[i], adj[i], lambda j: j, i, dep, gated):
            adj[a] = v if a not in adj else D.op('add', adj[a], v)
    return {x: adj[x] for x in xset if x in adj}


def _forward(g: Graph, outs, tangents: dict) -> list:
    """Forward mode: the tangent of each output node from the variables'
    tangents ({variable node: tangent node})."""
    nodes = g.nodes
    live, dep, _ = _cone(nodes, outs, tangents.keys())
    D, tan = _D(g), {}
    zero = g.lit(0.0)
    for i in live:
        if not dep[i]:
            continue
        if i in tangents:
            tan[i] = tangents[i]
        else:
            tan[i] = _tangent_rule(D, nodes[i], lambda a: tan[a] if dep[a] else zero,
                                   lambda j: j, i, dep)
    return [tan[o] if dep[o] else zero for o in outs]


def _variables(g: Graph, xs, what: str) -> list:
    xi = [_node(g, x, f'{what}: variable {i}') for i, x in enumerate(xs)]
    if any(not isinstance(x, Sym) for x in xs):
        raise InvalidError(f'{what}: the variables must be traced values')
    if len(set(xi)) != len(xi):
        raise InvalidError(f'{what}: a variable is given twice')
    return xi


def vjp(f, *xs):
    """``(out, pullback)``: ``out = f(*xs)`` traced in the current program,
    and ``pullback(*seeds)``, one seed per output of f (a traced value, a
    number, or None for 0), returning a tuple with each variable's
    cotangent ``sum_m seeds[m] d out_m / d xs[i]`` (0 where out does not
    depend on it). Reverse mode; call pullback as often as needed."""
    if not xs:
        raise InvalidError('vjp: no variables')
    g = _graph_of(xs, 'vjp')
    xi = _variables(g, xs, 'vjp')
    out = f(*xs)
    outs, single = _outputs(g, out, 'vjp')

    def pullback(*seeds):
        if len(seeds) != len(outs):
            raise InvalidError(f'vjp: {len(seeds)} seeds for {len(outs)} outputs')
        sn = [None if s is None else _node(g, s, f'vjp: seed {m}') for m, s in enumerate(seeds)]
        adj = _reverse(g, outs, sn, set(xi))
        return tuple(Sym(g, adj.get(i, g.lit(0.0))) for i in xi)
    value = Sym(g, outs[0]) if single else [Sym(g, o) for o in outs]
    return value, pullback


def jvp(f, xs, tangents):
    """``(out, tangent)``: ``out = f(*xs)`` traced in the current program,
    and its tangent ``sum_i d out / d xs[i] tangents[i]`` (a value per
    output, as out). Forward mode."""
    xs, tangents = list(xs), list(tangents)
    if not xs:
        raise InvalidError('jvp: no variables')
    if len(tangents) != len(xs):
        raise InvalidError(f'jvp: {len(tangents)} tangents for {len(xs)} variables')
    g = _graph_of(xs, 'jvp')
    xi = _variables(g, xs, 'jvp')
    tn = {x: _node(g, t, f'jvp: tangent {i}') for i, (x, t) in enumerate(zip(xi, tangents))}
    out = f(*xs)
    outs, single = _outputs(g, out, 'jvp')
    tans = _forward(g, outs, tn)
    if single:
        return Sym(g, outs[0]), Sym(g, tans[0])
    return [Sym(g, o) for o in outs], [Sym(g, t) for t in tans]


# ---- across passes ------------------------------------------------------------------------

class _ScanE:
    """E while Derivatives traces fn on its own: any (tpb, channel) pair."""
    __slots__ = ('_g',)

    def __init__(self, g: Graph):
        self._g = g

    def __getitem__(self, j):
        _index(j, 'E[j]: the tpb')
        g = self._g

        class _Row:
            def __getitem__(self, c):
                _index(c, f'E[{j}][c]: the channel')
                return Sym(g, g.node(('E', int(j), int(c))))
        return _Row()


class _ScanIn:
    __slots__ = ('_g', '_i')

    def __init__(self, g: Graph, i: int):
        self._g, self._i = g, i

    def __getitem__(self, c):
        _index(c, f'input {self._i}[c]: the column')
        return Sym(self._g, self._g.node(('in', self._i, int(c))))


class _ScanK:
    __slots__ = ('_g',)

    def __init__(self, g: Graph):
        object.__setattr__(self, '_g', g)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return Sym(self._g, self._g.node(('k', name)))

    def __setattr__(self, name, value):
        raise InvalidError('program: scalars are read-only')


def _index(v, what: str) -> None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0:
        raise InvalidError(f'{what} must be an int >= 0, not {v!r}')


class _Proxy:
    """E inside another program's trace: the stored entries' values, and
    for the rest a placeholder that compilation refuses if the derivative
    ever reads it (it never does: Derivatives.saved holds what they read)."""
    __slots__ = ('_g', '_saved', '_nodes')

    def __init__(self, g: Graph, saved: dict):
        self._g, self._saved, self._nodes = g, saved, {}

    def __getitem__(self, j):
        proxy = self

        class _Row:
            def __getitem__(self, c):
                return Sym(proxy._g, proxy.node(int(j), int(c)))
        return _Row()

    def node(self, j: int, c: int) -> int:
        i = self._nodes.get((j, c))
        if i is None:
            s = self._saved.get((j, c))
            i = s._i if s is not None else self._g.node(('unsaved', j, c))
            self._nodes[(j, c)] = i
        return i


class Derivatives:
    """A gather program's derivatives, for a later pass that does not see
    its jet: a scatter of the cotangents (vjp), a tangent gather over v
    (jvp), the per-sample Jacobian (module docstring).

    fn : ``fn(E, *ins, k) -> [outputs]``, a Gather program. Traced once here
         to find ``jet`` (the (tpb, channel) pairs the outputs depend on)
         and ``saved``: the jet entries the derivatives read, the minimal
         state to store for them (none for a linear program).

    Each method runs inside another program's trace. ``saved`` are that
    program's values of the ``saved`` entries, in order (the columns it
    stored them in); ``ins`` and ``k`` its inputs and scalars, as fn reads
    them. fn is traced again there, on those values.
    """

    def __init__(self, fn):
        if not callable(fn):
            raise InvalidError(f'Derivatives: fn must be callable, got {type(fn).__name__}')
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            raise InvalidError('Derivatives: fn has no inspectable signature') from None
        if len(params) < 2 or any(p.kind not in _POSITIONAL for p in params):
            raise InvalidError('Derivatives: fn takes E, its inputs, then k, as positional '
                               'parameters: fn(E, *ins, k)')
        self.fn, self.n_ins = fn, len(params) - 2
        g = Graph('program')
        out = fn(_ScanE(g), *(_ScanIn(g, i) for i in range(self.n_ins)), _ScanK(g))
        if isinstance(out, Sym) or not isinstance(out, (list, tuple)) or not out:
            raise InvalidError('Derivatives: fn returns a list of outputs')
        outs = [_node(g, v, f'Derivatives: output {m}') for m, v in enumerate(out)]
        self.n_outputs = len(outs)
        nodes = g.nodes
        E = {i for i in range(len(nodes)) if nodes[i][0] == 'E'}
        live, dep, _ = _cone(nodes, outs, E)
        self.jet = sorted(nodes[i][1:] for i in live if i in E)
        evars = {nodes[i][1:]: i for i in live if i in E}
        # What the derivatives read: a dry run of each on symbolic seeds and
        # tangents, then the jet entries their results reach.
        results = []
        if evars:
            seeds = [g.node(('seed', m)) for m in range(len(outs))]
            results += _reverse(g, outs, seeds, set(evars.values())).values()
            results += _forward(g, outs, {i: g.node(('tan',) + e) for e, i in evars.items()})
            for o in outs:
                results += _reverse(g, [o], [g.lit(1.0)], set(evars.values())).values()
        reach, stack = set(), list(results)
        while stack:
            i = stack.pop()
            if i not in reach:
                reach.add(i)
                if nodes[i][0] in _ARITH:
                    stack.extend(nodes[i][1:])
        self.saved = [e for e in self.jet if evars[e] in reach]

    def __repr__(self):
        return (f'<gsvk.Derivatives {self.n_outputs} outputs: jet {len(self.jet)}, '
                f'saved {len(self.saved)}>')

    def _retrace(self, saved, ins, k, what: str):
        saved = list(saved)
        if len(saved) != len(self.saved):
            raise InvalidError(f'Derivatives.{what}: {len(saved)} saved values for '
                               f'{len(self.saved)} saved entries')
        if len(ins) != self.n_ins:
            raise InvalidError(f'Derivatives.{what}: {len(ins)} inputs, fn takes {self.n_ins}')
        g = getattr(k, '_g', None)
        if not isinstance(g, Graph):
            raise InvalidError(f'Derivatives.{what}: k must be the program\'s k (call it '
                               'inside a program)')
        for v in saved:
            if not isinstance(v, Sym) or v._g is not g:
                raise InvalidError(f'Derivatives.{what}: the saved values must be traced '
                                   'values of the program')
        if len({v._i for v in saved}) != len(saved):
            raise InvalidError(f'Derivatives.{what}: a saved value is given twice')
        E = _Proxy(g, dict(zip(self.saved, saved)))
        out = self.fn(E, *ins, k)
        if not isinstance(out, (list, tuple)) or len(out) != self.n_outputs:
            raise InvalidError(f'Derivatives.{what}: fn returned another number of outputs')
        outs = [_node(g, v, f'Derivatives.{what}: output {m}') for m, v in enumerate(out)]
        xs = {e: E.node(*e) for e in self.jet}
        if len(set(xs.values())) != len(xs):
            raise InvalidError(f'Derivatives.{what}: two jet entries read one value')
        return g, outs, xs

    def vjp(self, saved, seeds, *ins, k):
        """``{(j, c): sum_m seeds[m] d out_m / d E[j][c]}`` for every jet
        entry; seeds: one per output (traced value, number, or None for 0)."""
        g, outs, xs = self._retrace(saved, ins, k, 'vjp')
        seeds = list(seeds)
        if len(seeds) != len(outs):
            raise InvalidError(f'Derivatives.vjp: {len(seeds)} seeds for {len(outs)} outputs')
        sn = [None if s is None else _node(g, s, f'Derivatives.vjp: seed {m}')
              for m, s in enumerate(seeds)]
        adj = _reverse(g, outs, sn, set(xs.values()))
        zero = g.lit(0.0)
        return {e: Sym(g, adj.get(i, zero)) for e, i in xs.items()}

    def jvp(self, saved, tangents, *ins, k):
        """``[sum_(j, c) d out_m / d E[j][c] tangents[j][c]]`` per output;
        tangents: E-like (``tangents[j][c]``), the tangent gather's own E."""
        g, outs, xs = self._retrace(saved, ins, k, 'jvp')
        tn = {i: _node(g, tangents[e[0]][e[1]], f'Derivatives.jvp: tangent {e}')
              for e, i in xs.items()}
        return [Sym(g, t) for t in _forward(g, outs, tn)]

    def jacobian(self, saved, *ins, k):
        """Per output m, ``{(j, c): d out_m / d E[j][c]}`` over the entries
        where it is not 0 for every input (structural zeros left out)."""
        g, outs, xs = self._retrace(saved, ins, k, 'jacobian')
        rows = []
        for o in outs:
            adj = _reverse(g, [o], [g.lit(1.0)], set(xs.values()))
            rows.append({e: Sym(g, adj[i]) for e, i in xs.items()
                         if i in adj and g.litval(adj[i]) != 0.0})
        return rows
