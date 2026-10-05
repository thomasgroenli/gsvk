"""Fit programs: trace, differentiate, and compile to spec-constant tapes.

A fit term's program is a Python function ``fn(E, p, k) -> [r_0, ...]`` of

    E[j][c]   tpb j of the term applied to primal channel c at the sample
    p[i]      payload column i (per-sample data: targets, coefficients, ...)
    k.name    a constant, changeable between calls without recompiling

returning residuals; the loss is 1/2 sum_samples sum_m r_m^2. Tracing runs
``fn`` once on symbols. The first instruction set is polynomial: ``+ - *``,
unary minus, positive integer powers, and division by a Python number.
Python numbers are baked into the tape (changing one recompiles); ``k.``
values are not. Python control flow runs at trace time, so loops and helper
functions unroll; a data-dependent branch on a traced value raises.

From the trace:

    jet      the (tpb, channel) pairs read, which the fit forward accumulates
    saved    the per-sample state the forward stores for the adjoint: every
             residual, then the jet entries the backward reads (option B,
             minimal state: the backward recomputes what it needs from them)
    tapes    forward (jet -> saved), backward (saved -> G = J_R^T R),
             scaling (saved, X -> the absolute-row-sum cotangents behind the
             Jacobi D), and the Gauss-Newton product's two halves: tangent
             (saved, jet of v -> y = J_R v) and hvp (saved, y -> G = J_R^T y);
             jacobian (saved -> the nonzero dr_m/dE_e, grouped by residual and
             channel: the Gauss-Newton diagonal's); encoded for the fit
             shaders' spec constants
             (kernel_fit_tape.glsl), register-allocated
    host_*   float64 evaluators of the same graphs: the reference path.
"""

from __future__ import annotations

import struct

import numpy as np

from .errors import InvalidError

# Tape opcodes: kernel_fit_tape.glsl.
OP_LDE, OP_LDS, OP_LDP, OP_LDK, OP_LIT, OP_ADD, OP_SUB, OP_MUL, OP_NEG, OP_ABS, OP_LDX, \
    OP_STS, OP_STG, OP_LDA, OP_STQ, OP_ACC, OP_MAD = range(1, 18)
TAP_U, TAP_G = 64, 192   # tap-phase operands: U[0, 64), G[x - 64], then the tap's weights
MAX_TAPE, MAX_LIT, MAX_REG = 512, 32, 256
MAX_JAC = 128           # nonzero dr_m/dE_e a jacobian tape may store (registers)
_LEAVES = {'lde': OP_LDE, 'lds': OP_LDS, 'ldp': OP_LDP, 'ldk': OP_LDK, 'lit': OP_LIT,
           'ldx': OP_LDX, 'lda': OP_LDA}
_BINARY = {'add': OP_ADD, 'sub': OP_SUB, 'mul': OP_MUL}
_UNARY = {'neg': OP_NEG, 'abs': OP_ABS}


def encode(instrs) -> list[int]:
    """Tape words: op (6 bits) | dst (8) | a (10) | b (8, always a register),
    as signed 32-bit ints for the spec constants."""
    words = []
    for op, d, a, b in instrs:
        if a >= 1024 or b >= 256 or d >= 256:
            raise InvalidError(f'fit program: operand index {max(a, b, d)} out of range')
        w = op | (d << 6) | (a << 14) | (b << 24)
        words.append(w - (1 << 32) if w >= 1 << 31 else w)
    return words


def tap_phase(tape: 'Tape', kind: str, jet, n_ops: int) -> list:
    """The per-tap phase of an adjoint tape (kernel_fit_tape.glsl): per tap,
    ``linear`` adds G[e] w_op(e) to e's channel, ``abs`` the same with |w|,
    ``square`` each jacobian group's (sum J[nz] w_op(e))^2 to the group's
    channel."""
    G = lambda i: TAP_U + i
    W = lambda j: TAP_G + j
    if kind == 'linear':
        return [(OP_ACC, ch, G(e), W(op)) for e, (op, ch) in enumerate(jet)]
    if kind == 'abs':
        return [(OP_ABS, j, W(j), 0) for j in range(n_ops)] \
            + [(OP_ACC, ch, G(e), op) for e, (op, ch) in enumerate(jet)]
    ins, first = [], True
    for o in tape.outs:
        if o[0] == 'stj':
            ins.append((OP_MUL if first else OP_MAD, 0, G(o[1]), W(jet[o[3]][0])))
            first = False
        elif o[0] == 'stq':
            ins.append((OP_ACC, o[1], 0, 0))
            first = True
    return ins


def _f32(v: float) -> float:
    return float(np.float32(v))


class Graph:
    """Hash-consed expression graph: equal subexpressions are one node, and
    literals fold as nodes are made."""

    def __init__(self):
        self.nodes: list[tuple] = []
        self.memo: dict[tuple, int] = {}

    def node(self, key: tuple) -> int:
        i = self.memo.get(key)
        if i is None:
            i = self.memo[key] = len(self.nodes)
            self.nodes.append(key)
        return i

    def lit(self, v: float) -> int:
        return self.node(('lit', _f32(v)))

    def litval(self, i: int):
        n = self.nodes[i]
        return n[1] if n[0] == 'lit' else None

    def op(self, name: str, a: int, b: int | None = None) -> int:
        la, lb = self.litval(a), (None if b is None else self.litval(b))
        if name in _UNARY:
            if la is not None:
                return self.lit(-la if name == 'neg' else abs(la))
            if name == 'neg' and self.nodes[a][0] == 'neg':
                return self.nodes[a][1]
            return self.node((name, a))
        if la is not None and lb is not None:
            x, y = np.float32(la), np.float32(lb)
            return self.lit({'add': x + y, 'sub': x - y, 'mul': x * y}[name])
        if name == 'add':
            if la == 0.0: return b
            if lb == 0.0: return a
            a, b = min(a, b), max(a, b)
        elif name == 'sub':
            if lb == 0.0: return a
            if la == 0.0: return self.op('neg', b)
            if a == b: return self.lit(0.0)
        elif name == 'mul':
            if la == 0.0 or lb == 0.0: return self.lit(0.0)
            if la == 1.0: return b
            if lb == 1.0: return a
            if la == -1.0: return self.op('neg', b)
            if lb == -1.0: return self.op('neg', a)
            a, b = min(a, b), max(a, b)
        return self.node((name, a, b))


# ---- tracing ------------------------------------------------------------------------------

class Sym:
    """A traced value. Arithmetic builds the program's graph."""
    __slots__ = ('_g', '_i')

    def __init__(self, g: Graph, i: int):
        self._g, self._i = g, i

    def _of(self, o) -> int:
        if isinstance(o, Sym):
            if o._g is not self._g:
                raise InvalidError('fit program: values from different traces mixed')
            return o._i
        if isinstance(o, (bool, np.bool_)) or not isinstance(o, (int, float, np.integer, np.floating)):
            raise InvalidError(f'fit program: cannot combine a traced value with '
                               f'{type(o).__name__}')
        return self._g.lit(float(o))

    def _mk(self, i: int) -> 'Sym':
        return Sym(self._g, i)

    def __add__(self, o): return self._mk(self._g.op('add', self._i, self._of(o)))
    def __radd__(self, o): return self._mk(self._g.op('add', self._of(o), self._i))
    def __sub__(self, o): return self._mk(self._g.op('sub', self._i, self._of(o)))
    def __rsub__(self, o): return self._mk(self._g.op('sub', self._of(o), self._i))
    def __mul__(self, o): return self._mk(self._g.op('mul', self._i, self._of(o)))
    def __rmul__(self, o): return self._mk(self._g.op('mul', self._of(o), self._i))
    def __neg__(self): return self._mk(self._g.op('neg', self._i))
    def __pos__(self): return self

    def __truediv__(self, o):
        if isinstance(o, Sym):
            raise InvalidError('fit program: division by a traced value is not in the '
                               'instruction set; pass the reciprocal as payload or k.')
        self._of(o)                                  # type check: a Python number
        if float(o) == 0.0:
            raise InvalidError('fit program: division by zero')
        return self * (1.0 / float(o))

    def __rtruediv__(self, o):
        raise InvalidError('fit program: division by a traced value is not in the '
                           'instruction set; pass the reciprocal as payload or k.')

    def __pow__(self, n):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
            raise InvalidError('fit program: powers take a non-negative integer literal')
        n = int(n)
        if n == 0:
            return self._mk(self._g.lit(1.0))
        r, base = None, self
        while n:                                   # square and multiply
            if n & 1:
                r = base if r is None else r * base
            n >>= 1
            if n:
                base = base * base
        return r

    def __bool__(self):
        raise InvalidError('fit program: a traced value has no truth value; Python '
                           'control flow runs at trace time, and data-dependent '
                           'branching is not in the instruction set')

    def _cmp(self, o):
        raise InvalidError('fit program: comparisons of traced values are not in the '
                           'instruction set')
    __lt__ = __le__ = __gt__ = __ge__ = _cmp

    def __eq__(self, o):
        return self._cmp(o)

    def __ne__(self, o):
        return self._cmp(o)

    __hash__ = None

    def __float__(self):
        raise InvalidError('fit program: a traced value is not a number at trace time')

    __int__ = __index__ = __float__

    def __array__(self, *a, **kw):
        raise InvalidError('fit program: traced values do not convert to numpy arrays')

    def __repr__(self):
        return f'<traced value #{self._i}>'


class _ERow:
    __slots__ = ('_t', '_j')

    def __init__(self, t: 'Trace', j: int):
        self._t, self._j = t, j

    def __getitem__(self, c):
        t = self._t
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
            raise InvalidError(f'fit program: E[{self._j}][{c!r}]: channel must be an int')
        if not 0 <= c < t.n_channels:
            raise InvalidError(f'fit program: E[{self._j}][{c}]: {t.n_channels} channels')
        return Sym(t.g, t.g.node(('E', self._j, int(c))))


class _E:
    __slots__ = ('_t',)

    def __init__(self, t: 'Trace'):
        self._t = t

    def __getitem__(self, j):
        t = self._t
        if isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)):
            raise InvalidError(f'fit program: E[{j!r}]: tpb index must be an int '
                               '(channels are E[j][c])')
        if not 0 <= j < t.n_tpbs:
            raise InvalidError(f'fit program: E[{j}]: the term has {t.n_tpbs} tpbs')
        return _ERow(t, int(j))


class _P:
    __slots__ = ('_t',)

    def __init__(self, t: 'Trace'):
        self._t = t

    def __getitem__(self, i):
        t = self._t
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
            raise InvalidError(f'fit program: p[{i!r}]: payload column must be an int')
        if not 0 <= i < t.n_payload:
            raise InvalidError(f'fit program: p[{i}]: the payload has {t.n_payload} columns')
        return Sym(t.g, t.g.node(('p', int(i))))


class _K:
    __slots__ = ('_t',)

    def __init__(self, t: 'Trace'):
        object.__setattr__(self, '_t', t)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        t = self._t
        if name not in t.const_names:
            if t.allowed_consts is not None and name not in t.allowed_consts:
                raise InvalidError(f'fit program: k.{name} is not among the term\'s '
                                   f'constants {sorted(t.allowed_consts)}')
            t.const_names.append(name)
        return Sym(t.g, t.g.node(('k', t.const_names.index(name))))

    def __setattr__(self, name, value):
        raise InvalidError('fit program: constants are read-only')


class Trace:
    """One traced program: the graph, its residuals and everything derived."""

    def __init__(self, fn, n_tpbs: int, n_channels: int, n_payload: int, consts=None):
        self.n_tpbs, self.n_channels, self.n_payload = n_tpbs, n_channels, n_payload
        self.g = g = Graph()
        self.const_names: list[str] = []
        self.allowed_consts = None if consts is None else set(consts)
        out = fn(_E(self), _P(self), _K(self))
        if isinstance(out, Sym) or not hasattr(out, '__iter__'):
            raise InvalidError('fit program: return a list of residuals')
        R = []
        for m, r in enumerate(out):
            if isinstance(r, Sym):
                if r._g is not g:
                    raise InvalidError('fit program: residual from another trace')
                R.append(r._i)
            elif isinstance(r, (int, float, np.integer, np.floating)) \
                    and not isinstance(r, (bool, np.bool_)):
                R.append(g.lit(float(r)))
            else:
                raise InvalidError(f'fit program: residual {m} is a {type(r).__name__}')
        if not R:
            raise InvalidError('fit program: no residuals')
        self.R = R
        self.M = len(R)
        nodes = g.nodes

        # Live graph, dependence on the jet, the jet itself.
        live, stack = set(), list(R)
        while stack:
            i = stack.pop()
            if i not in live:
                live.add(i)
                if nodes[i][0] in _BINARY or nodes[i][0] in _UNARY:
                    stack.extend(nodes[i][1:])
        self.live = sorted(live)
        dep = {}
        for i in self.live:
            n = nodes[i]
            dep[i] = n[0] == 'E' or ((n[0] in _BINARY or n[0] in _UNARY)
                                     and any(dep[a] for a in n[1:]))
        self.dep = dep
        self.jet = sorted(nodes[i][1:] for i in self.live if nodes[i][0] == 'E')
        if not self.jet:
            raise InvalidError('fit program: the residuals do not depend on any E[j][c]')
        self.jet_index = {g.memo[('E', j, c)]: e for e, (j, c) in enumerate(self.jet)}
        self.J = len(self.jet)
        self.ops_used = sorted({j for j, _ in self.jet})

        # Values the adjoint rules read (the other operand of each product on a
        # path to the jet), and the jet entries they are recomputed from.
        need = set()
        for i in self.live:
            n = nodes[i]
            if n[0] == 'mul':
                if dep[n[1]]: need.add(n[2])
                if dep[n[2]]: need.add(n[1])
        closure, stack = set(), list(need)
        while stack:
            i = stack.pop()
            if i not in closure:
                closure.add(i)
                if nodes[i][0] in _BINARY or nodes[i][0] in _UNARY:
                    stack.extend(nodes[i][1:])
        self.saved_E = sorted((i for i in closure if nodes[i][0] == 'E'),
                              key=lambda i: self.jet_index[i])
        self.n_saved = self.M + len(self.saved_E)
        self._tapes = {}

    # ---- the graphs --------------------------------------------------------------------------
    def _copy(self, t: Graph, i: int, leaf, memo) -> int:
        """Rebuild program node i in tape graph t; leaf(i) maps E / p / k / lit."""
        if i in memo:
            return memo[i]
        n = self.g.nodes[i]
        if n[0] in _BINARY:
            r = t.op(n[0], self._copy(t, n[1], leaf, memo), self._copy(t, n[2], leaf, memo))
        elif n[0] in _UNARY:
            r = t.op(n[0], self._copy(t, n[1], leaf, memo))
        else:
            r = leaf(i)
        memo[i] = r
        return r

    def _leaf_common(self, t: Graph, i: int):
        n = self.g.nodes[i]
        if n[0] == 'p': return t.node(('ldp', n[1]))
        if n[0] == 'k': return t.node(('ldk', n[1]))
        if n[0] == 'lit': return t.lit(n[1])
        return None

    def forward_graph(self):
        """jet -> saved: every residual, then the saved jet entries."""
        t, memo = Graph(), {}

        def leaf(i):
            r = self._leaf_common(t, i)
            return r if r is not None else t.node(('lde', self.jet_index[i]))
        outs = [('sts', m, self._copy(t, r, leaf, memo)) for m, r in enumerate(self.R)]
        outs += [('sts', self.M + s, self._copy(t, i, leaf, memo))
                 for s, i in enumerate(self.saved_E)]
        return t, outs

    def _saved_leaf(self, t: Graph, op: str = 'lds'):
        slot = {i: self.M + s for s, i in enumerate(self.saved_E)}

        def leaf(i):
            r = self._leaf_common(t, i)
            if r is not None:
                return r
            return t.node((op, slot[i]))             # only saved jet entries are read
        return leaf

    def _reverse(self, t: Graph, seeds: dict, val) -> dict:
        """Reverse accumulation from ``seeds`` {program node: tape node};
        returns {jet index: tape node}."""
        nodes, dep, adj = self.g.nodes, self.dep, {}
        for i, s in seeds.items():
            adj[i] = s if i not in adj else t.op('add', adj[i], s)
        for i in reversed(self.live):
            if i not in adj:
                continue
            n, g_ = nodes[i], adj[i]

            def acc(a, v):
                adj[a] = v if a not in adj else t.op('add', adj[a], v)
            if n[0] == 'add':
                for a in n[1:]:
                    if dep[a]: acc(a, g_)
            elif n[0] == 'sub':
                if dep[n[1]]: acc(n[1], g_)
                if dep[n[2]]: acc(n[2], t.op('neg', g_))
            elif n[0] == 'neg':
                acc(n[1], t.op('neg', g_))
            elif n[0] == 'mul':
                a, b = n[1], n[2]
                if a == b:
                    if dep[a]: acc(a, t.op('mul', t.lit(2.0), t.op('mul', g_, val(a))))
                    continue
                if dep[a]: acc(a, t.op('mul', g_, val(b)))
                if dep[b]: acc(b, t.op('mul', g_, val(a)))
        return {self.jet_index[i]: v for i, v in adj.items() if i in self.jet_index}

    def backward_graph(self, seed: str = 'lds'):
        """saved -> G = J_R^T R per jet entry (dL/dE for L = 1/2 |R|^2). With
        seed 'lda' the residuals come from the aux buffer instead: G = J_R^T y
        for the tangent's y = J_R v, the Gauss-Newton product's second half."""
        t, memo = Graph(), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        seeds = {}
        for m, r in enumerate(self.R):
            if self.dep[r]:
                s = t.node((seed, m))
                seeds[r] = s if r not in seeds else t.op('add', seeds[r], s)
        G = self._reverse(t, seeds, val)
        return t, [('stg', e, G[e]) for e in sorted(G)]

    def tangent_graph(self):
        """(saved, jet of v) -> y_m = sum_e J_me Ev_e, J_me = dr_m/dE_e at the
        saved state: forward-mode, the Gauss-Newton product's first half. The
        tangent forward walks v, so its jet (lde) is v's; the linearisation
        point's jet entries come from the saved state in the aux buffer (lda).
        Every residual is written, a constant one as 0."""
        t, memo = Graph(), {}
        leaf = self._saved_leaf(t, 'lda')
        val = lambda i: self._copy(t, i, leaf, memo)
        nodes, dep, tan = self.g.nodes, self.dep, {}
        zero = t.lit(0.0)
        for i in self.live:
            if not dep[i]:
                continue
            n = nodes[i]
            ta = lambda a: tan[a] if dep[a] else zero
            if n[0] == 'E':
                tan[i] = t.node(('lde', self.jet_index[i]))
            elif n[0] == 'add':
                tan[i] = t.op('add', ta(n[1]), ta(n[2]))
            elif n[0] == 'sub':
                tan[i] = t.op('sub', ta(n[1]), ta(n[2]))
            elif n[0] == 'neg':
                tan[i] = t.op('neg', ta(n[1]))
            elif n[0] == 'mul':
                a, b = n[1], n[2]
                parts = []
                if dep[a]: parts.append(t.op('mul', tan[a], val(b)))
                if dep[b]: parts.append(t.op('mul', val(a), tan[b]))
                tan[i] = parts[0] if len(parts) == 1 else t.op('add', *parts)
        return t, [('sts', m, tan[r] if dep[r] else zero) for m, r in enumerate(self.R)]

    def jacobian_graph(self):
        """saved -> J_me = dr_m/dE_e, the nonzero ones, grouped by (residual,
        channel of e): per group its entries ('stj': J[nz], with e), then
        ('stq', channel). Per combo the diagonal kernel sums a group's
        J[nz] w_e and adds the square to the channel's coefficient."""
        t, memo = Graph(), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        outs, self.jac_entries = [], []
        for m, r in enumerate(self.R):
            if not self.dep[r]:
                continue
            groups = {}
            for e, v in sorted(self._reverse(t, {r: t.lit(1.0)}, val).items()):
                if t.litval(v) != 0.0:
                    groups.setdefault(self.jet[e][1], []).append((e, v))
            for c, entries in sorted(groups.items()):
                for e, v in entries:
                    outs.append(('stj', len(self.jac_entries), v, e))
                    self.jac_entries.append((m, e))
                outs.append(('stq', c, None))
        if len(self.jac_entries) > MAX_JAC:
            raise InvalidError(f'fit program: the Jacobian has {len(self.jac_entries)} nonzero '
                               f'dr/dE, more than {MAX_JAC} (diagonal)')
        return t, outs

    def scaling_graph(self):
        """(saved, X) -> Ghat_e = sum_m |J_me| a_m, a_m = sum_e |J_me| X_e, where
        J_me = dr_m/dE_e and X_e is the absolute row sum of entry e's weights.
        Scattered with |w|, this is the absolute row sum of the term's
        Gauss-Newton matrix: a D for which omega < 2 is stable."""
        t, memo = Graph(), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        rows = []
        for r in self.R:
            J = self._reverse(t, {r: t.lit(1.0)}, val) if self.dep[r] else {}
            rows.append({e: t.op('abs', v) for e, v in J.items()})
        a = []
        for row in rows:
            s = t.lit(0.0)
            for e, v in sorted(row.items()):
                s = t.op('add', s, t.op('mul', v, t.node(('ldx', e))))
            a.append(s)
        outs = []
        for e in range(self.J):
            s = t.lit(0.0)
            for m, row in enumerate(rows):
                if e in row:
                    s = t.op('add', s, t.op('mul', row[e], a[m]))
            if t.litval(s) != 0.0:
                outs.append(('stg', e, s))
        return t, outs

    # ---- compile ------------------------------------------------------------------------------
    def tape(self, which: str) -> 'Tape':
        tp = self._tapes.get(which)
        if tp is None:
            graph, outs = {'forward': self.forward_graph, 'backward': self.backward_graph,
                           'scaling': self.scaling_graph, 'tangent': self.tangent_graph,
                           'hvp': lambda: self.backward_graph('lda'),
                           'jacobian': self.jacobian_graph}[which]()
            tp = self._tapes[which] = Tape(graph, outs, which)
        return tp

    # ---- host float64 -------------------------------------------------------------------------
    def host_saved(self, E, P, K):
        return self.tape('forward').run(n=E.shape[0], lde=E, ldp=P, ldk=K)['sts']

    def host_backward(self, S, P, K):
        return self.tape('backward').run(n=S.shape[0], lds=S, ldp=P, ldk=K, out_width=self.J)['stg']

    def host_scaling(self, S, P, K, X):
        return self.tape('scaling').run(n=S.shape[0], lds=S, ldp=P, ldk=K, ldx=X,
                                        out_width=self.J)['stg']

    def host_tangent(self, S, Ev, P, K):
        """y = J_R v per residual, from the saved state and v's jet."""
        return self.tape('tangent').run(n=S.shape[0], lde=Ev, lda=S, ldp=P, ldk=K)['sts']

    def host_hvp(self, S, Y, P, K):
        """G = J_R^T y per jet entry."""
        return self.tape('hvp').run(n=S.shape[0], lds=S, lda=Y, ldp=P, ldk=K,
                                    out_width=self.J)['stg']

    def host_jacobian(self, S, P, K):
        """The nonzero J_me per sample, (n, len(jac_entries)), in jac_entries'
        (residual, jet entry) order."""
        tp = self.tape('jacobian')
        return tp.run(n=S.shape[0], lds=S, ldp=P, ldk=K, out_width=len(self.jac_entries))['stg']

    def summary(self) -> str:
        names = ('forward', 'backward', 'scaling', 'tangent', 'hvp', 'jacobian')
        tapes = [self.tape(w) for w in names]
        return (f'{self.n_tpbs} tpbs x {self.n_channels} ch, {self.n_payload} payload, '
                f'{self.M} residuals: jet {self.J}, saved {self.n_saved} '
                f'(R {self.M} + E {len(self.saved_E)}); tapes '
                + ' / '.join(f'{w} {len(tp.words)}' for w, tp in zip(names, tapes))
                + ' instructions, registers ' + ' / '.join(str(tp.n_reg) for tp in tapes))


class Tape:
    """A graph compiled to shader instructions: live nodes in creation order
    (operands first), linear-scan registers, literals deduplicated, then the
    outputs from instruction ``out0`` on. Outputs: ('sts' | 'stg', index,
    node); ('stj', nz, node, e), an STG with e in the dst field; ('stq',
    channel, None), the end of a jacobian group."""

    def __init__(self, g: Graph, outs, name: str):
        self.g, self.outs, self.name = g, outs, name
        nodes = g.nodes
        live, stack = set(), [o[2] for o in outs if o[2] is not None]
        while stack:
            i = stack.pop()
            if i not in live:
                live.add(i)
                if nodes[i][0] in _BINARY or nodes[i][0] in _UNARY:
                    stack.extend(nodes[i][1:])
        order = sorted(live)
        last = {}
        for pos, i in enumerate(order):
            n = nodes[i]
            if n[0] in _BINARY or n[0] in _UNARY:
                for a in n[1:]:
                    last[a] = pos
        end = len(order)
        for o in outs:
            if o[2] is not None:
                last[o[2]] = end
        lits, reg, free, n_reg, instrs = {}, {}, [], 0, []
        for pos, i in enumerate(order):
            n = nodes[i]
            if n[0] in _BINARY or n[0] in _UNARY:
                ops = [reg[a] for a in n[1:]]
                for a in set(n[1:]):
                    if last[a] == pos:
                        free.append(reg[a])
            if free:
                free.sort()
                r = free.pop(0)
            else:
                r, n_reg = n_reg, n_reg + 1
            reg[i] = r
            if n[0] == 'lit':
                bits = struct.unpack('<i', struct.pack('<f', n[1]))[0]
                a = lits.setdefault(bits, len(lits))
                instrs.append((OP_LIT, r, a, 0))
            elif n[0] in _LEAVES:
                instrs.append((_LEAVES[n[0]], r, n[1], 0))
            elif n[0] in _BINARY:
                instrs.append((_BINARY[n[0]], r, ops[0], ops[1]))
            else:
                instrs.append((_UNARY[n[0]], r, ops[0], 0))
            if last.get(i, -1) < pos:         # never read: a dead output of a fold
                free.append(r)
        self.out0 = len(instrs)
        for o in outs:
            kind, idx, i = o[:3]
            if kind == 'stq':
                instrs.append((OP_STQ, 0, idx, 0))
            else:
                instrs.append((OP_STS if kind == 'sts' else OP_STG, o[3] if kind == 'stj' else 0,
                               idx, reg[i]))
        if len(instrs) > MAX_TAPE:
            raise InvalidError(f'fit program: the {name} tape has {len(instrs)} instructions, '
                               f'more than {MAX_TAPE}')
        if len(lits) > MAX_LIT:
            raise InvalidError(f'fit program: {len(lits)} distinct literals, more than {MAX_LIT}')
        if n_reg > MAX_REG:
            raise InvalidError(f'fit program: the {name} tape needs {n_reg} registers, '
                               f'more than {MAX_REG}')
        self.instrs = instrs
        self.words = encode(instrs)
        self.literals = [b for b, _ in sorted(lits.items(), key=lambda kv: kv[1])]
        self.n_reg = max(n_reg, 1)

    def run(self, n: int, out_width: int | None = None, **inputs):
        """Evaluate the graph in float64 over n samples. inputs: lde / lds / lda
        / ldp / ldx as (n, w) arrays, ldk as a sequence of floats."""
        nodes, val = self.g.nodes, {}
        live = sorted({i for i in range(len(nodes))} & self._reach())
        for i in live:
            t = nodes[i]
            if t[0] == 'lit':
                val[i] = np.full(n, t[1])
            elif t[0] == 'ldk':
                val[i] = np.full(n, float(inputs['ldk'][t[1]]))
            elif t[0] in _LEAVES:
                val[i] = np.asarray(inputs[t[0]], np.float64)[:, t[1]]
            elif t[0] == 'add': val[i] = val[t[1]] + val[t[2]]
            elif t[0] == 'sub': val[i] = val[t[1]] - val[t[2]]
            elif t[0] == 'mul': val[i] = val[t[1]] * val[t[2]]
            elif t[0] == 'neg': val[i] = -val[t[1]]
            elif t[0] == 'abs': val[i] = np.abs(val[t[1]])
        out = {}
        for kind, idx, i in (o[:3] for o in self.outs if o[0] != 'stq'):
            out.setdefault('stg' if kind == 'stj' else kind, {})[idx] = val[i]
        res = {}
        for kind, cols in out.items():
            w = out_width if out_width is not None else max(cols) + 1
            a = np.zeros((n, w))
            for idx, v in cols.items():
                a[:, idx] = v
            res[kind] = a
        if out_width is not None:
            res.setdefault('stg', np.zeros((n, out_width)))
        return res

    def _reach(self):
        nodes, live, stack = self.g.nodes, set(), [o[2] for o in self.outs if o[2] is not None]
        while stack:
            i = stack.pop()
            if i not in live:
                live.add(i)
                if nodes[i][0] in _BINARY or nodes[i][0] in _UNARY:
                    stack.extend(nodes[i][1:])
        return live
