"""Programs: the graph a program is traced into, its float64 semantics, and
its compilation to a tape (gsvk/_spirv.py writes a tape as straight-line
SPIR-V into a kernel's program stub).

A program is a Python function in the program language, run once on traced
values (Sym). The instruction set: ``+ - * /``, unary minus, ``**``
(integer powers multiply out; 0.5 and -0.5 are sqrt and rsqrt; any other
exponent is pow), ``abs`` and ``round`` (half to even), and the functions of
gsvk.ops (exp, log, sqrt, rsqrt, sin, cos, tanh, log1p, expm1, pow, atan2,
min, max, sign, wrap, where). Comparisons of traced values (``< <= > >=``)
and ops.isnan, combined with ``& | ~``, are conditions for ops.where only.
Python numbers are baked into the tape (changing one recompiles); a
program's scalars (``k.name``) are not. Python control flow runs at trace
time, so loops and helper functions unroll; a data-dependent branch on a
traced value raises.

The kernels' programs (gsvk/gather.py, gsvk/map.py) name their leaves:
``E`` (a gather's jet entry), ``ldp`` / ``lda`` / ``lds`` (input 0 / 1 / 2,
a column of the sample's row; Map's ``ldp`` is input j), ``ldk`` (scalar
j), ``lit``; their outputs ``sts`` / ``st1`` (output 0 / 1, a column),
``stg`` (a scatter's G entry, or the value a Map reduces). Derivatives of
programs are gsvk/ad.py's, on the same graph. ``evaluate`` is the float64
reference of a graph; the shaders match it (IEEE NaN: the kernels run
SignedZeroInfNanPreserve).
"""

from __future__ import annotations

import struct

import numpy as np

from .errors import InvalidError

# Tape opcodes (gsvk/_spirv.py writes each as SPIR-V).
OP_LDE, OP_LDS, OP_LDP, OP_LDK, OP_LIT, OP_ADD, OP_SUB, OP_MUL, OP_NEG, OP_ABS, OP_ST1, \
    OP_STS, OP_STG, OP_LDA, OP_STQ, OP_ACC, OP_MAD = range(1, 18)
OP_DIV, OP_RCP, OP_SQRT, OP_RSQRT, OP_EXP, OP_LOG, OP_SIN, OP_COS, OP_TANH, OP_LOG1P, \
    OP_EXPM1, OP_POW, OP_ATAN2, OP_MIN, OP_MAX, OP_SIGN, OP_ROUND, OP_WRAP, OP_GT, OP_GE, \
    OP_SEL, OP_MOV, OP_MULZ = range(18, 41)
MAX_TAPE, MAX_LIT, MAX_REG = 512, 32, 256
MAX_G = 128             # a scatter program's G values (registers per sample)
_LEAVES = {'lde': OP_LDE, 'lds': OP_LDS, 'ldp': OP_LDP, 'ldk': OP_LDK, 'lit': OP_LIT,
           'lda': OP_LDA}
_BINARY = {'add': OP_ADD, 'sub': OP_SUB, 'mul': OP_MUL, 'div': OP_DIV, 'pow': OP_POW,
           'atan2': OP_ATAN2, 'min': OP_MIN, 'max': OP_MAX, 'wrap': OP_WRAP, 'gt': OP_GT,
           'ge': OP_GE, 'mulz': OP_MULZ}
_UNARY = {'neg': OP_NEG, 'abs': OP_ABS, 'rcp': OP_RCP, 'sqrt': OP_SQRT, 'rsqrt': OP_RSQRT,
          'exp': OP_EXP, 'log': OP_LOG, 'sin': OP_SIN, 'cos': OP_COS, 'tanh': OP_TANH,
          'log1p': OP_LOG1P, 'expm1': OP_EXPM1, 'sign': OP_SIGN, 'round': OP_ROUND}
_TERNARY = {'sel': OP_SEL}           # sel(c, x, y) = x where c > 0, else y (c: a gt / ge)
_ARITH = {**_UNARY, **_BINARY, **_TERNARY}


# Each op's value, on numpy scalars or arrays: the float64 reference and the
# trace-time folding of literals (in float32). The semantics are the shaders'
# (gsvk/_spirv.py writes them; the fit modules run IEEE-exact, SignedZeroInfNanPreserve):
# a NaN operand propagates through min, max and sign as through arithmetic,
# comparisons with NaN are false, round is half to even, and wrap is
# a - b round(a / b), into [-b/2, b/2].
_EVAL = {
    'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'mul': lambda a, b: a * b,
    'neg': lambda a: -a, 'abs': np.abs, 'div': lambda a, b: a / b, 'rcp': lambda a: 1 / a,
    'sqrt': np.sqrt, 'rsqrt': lambda a: 1 / np.sqrt(a), 'exp': np.exp, 'log': np.log,
    'sin': np.sin, 'cos': np.cos, 'tanh': np.tanh, 'log1p': np.log1p, 'expm1': np.expm1,
    'pow': np.power, 'atan2': np.arctan2,
    'min': np.minimum, 'max': np.maximum, 'sign': np.sign, 'round': np.rint, 'wrap': lambda a, b: a - b * np.rint(a / b),
    'gt': lambda a, b: np.where(a > b, 1.0, 0.0), 'ge': lambda a, b: np.where(a >= b, 1.0, 0.0),
    'sel': lambda c, x, y: np.where(c > 0, x, y),
    'mulz': lambda a, b: np.where(a == 0, 0.0, a * b),
}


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


def _f32(v: float) -> float:
    return float(np.float32(v))


def _neg0(v) -> bool:
    return v == 0.0 and np.signbit(v)


class Graph:
    """Hash-consed expression graph: equal subexpressions are one node, and
    literals fold as nodes are made.

    Values (a program, and the program values a derivative tape recomputes)
    fold only identities that hold for every input, IEEE special values and
    signed zeros included: x * 1, x * -1, x / 1, x + (-0), x - 0, (-0) - x,
    min(x, x), max(x, x), --x. So 0 * x and x - x are computed: NaN or inf
    in x gives NaN. Derivative arithmetic (``exact=False``, the derivative
    tapes) also folds the chain rule's zeros: a derivative that is 0 for
    every input stays 0 whatever it multiplies, and x - x is 0."""

    def __init__(self, what: str = 'fit program', exact: bool = True):
        self.what = what                   # the program's kind, for error messages
        self.nodes: list[tuple] = []
        self.memo: dict[tuple, int] = {}
        self.exact = exact

    def node(self, key: tuple) -> int:
        i = self.memo.get(key)
        if i is None:
            i = self.memo[key] = len(self.nodes)
            self.nodes.append(key)
        return i

    def lit(self, v: float) -> int:
        """Literals are keyed by their bits: 0.0 and -0.0 compare equal, and
        NaN unequal to itself."""
        v = _f32(v)
        key = ('lit', struct.pack('<f', v))
        i = self.memo.get(key)
        if i is None:
            i = self.memo[key] = len(self.nodes)
            self.nodes.append(('lit', v))
        return i

    def litval(self, i: int):
        n = self.nodes[i]
        return n[1] if n[0] == 'lit' else None

    def op(self, name: str, *args: int, exact: bool | None = None) -> int:
        exact = self.exact if exact is None else exact
        lits = [self.litval(i) for i in args]
        if all(v is not None for v in lits):
            with np.errstate(all='ignore'):
                v = _EVAL[name](*(np.float32(x) for x in lits))
            return self.lit(float(np.float32(v)))
        a = args[0]
        b = args[1] if len(args) > 1 else None
        la, lb = lits[0], (lits[1] if len(args) > 1 else None)
        if name in _UNARY:
            if name == 'neg' and self.nodes[a][0] == 'neg':
                return self.nodes[a][1]
            return self.node((name, a))
        if name == 'sel':
            if la is not None:
                return args[1] if la > 0 else args[2]
            if args[1] == args[2]:
                return args[1]
            return self.node(('sel',) + tuple(args))
        if name == 'mulz':
            if la == 0.0 or lb == 0.0: return self.lit(0.0)
            if lb == 1.0: return a
        elif name == 'div':
            if lb == 1.0: return a
        elif name in ('min', 'max'):
            if a == b: return a
        elif name == 'add':                          # +0 + -0 is +0: -0 is the identity
            if la == 0.0 and (not exact or _neg0(la)): return b
            if lb == 0.0 and (not exact or _neg0(lb)): return a
            a, b = min(a, b), max(a, b)
        elif name == 'sub':                          # -0 - +0 is -0, +0 - +0 is +0
            if lb == 0.0 and (not exact or not _neg0(lb)): return a
            if la == 0.0 and (not exact or _neg0(la)): return self.op('neg', b)
            if a == b and not exact: return self.lit(0.0)
        elif name == 'mul':
            if (la == 0.0 or lb == 0.0) and not exact: return self.lit(0.0)
            if la == 1.0: return b
            if lb == 1.0: return a
            if la == -1.0: return self.op('neg', b)
            if lb == -1.0: return self.op('neg', a)
            a, b = min(a, b), max(a, b)
        return self.node((name, a, b))


def evaluate(g: Graph, outs, leaf, n: int) -> list:
    """Float64 values of graph nodes ``outs`` over n samples: ``leaf(node)``
    gives a leaf's (n,) values (a literal is its value). The reference
    semantics of every op (_EVAL); the shaders match them."""
    nodes, val, stack = g.nodes, {}, list(outs)
    order, seen = [], set()
    while stack:
        i = stack[-1]
        if i in seen:
            stack.pop()
            continue
        n_ = nodes[i]
        if n_[0] in _ARITH:
            pending = [a for a in n_[1:] if a not in seen]
            if pending:
                stack.extend(pending)
                continue
        seen.add(i)
        order.append(i)
        stack.pop()
    for i in order:
        t = nodes[i]
        if t[0] == 'lit':
            val[i] = np.full(n, t[1])
        elif t[0] in _ARITH:
            with np.errstate(all='ignore'):
                val[i] = np.broadcast_to(_EVAL[t[0]](*(val[a] for a in t[1:])), (n,))
        else:
            val[i] = np.broadcast_to(np.asarray(leaf(t), np.float64), (n,))
    return [val[i] for i in outs]


# ---- tracing ------------------------------------------------------------------------------

class Sym:
    """A traced value. Arithmetic builds the program's graph."""
    __slots__ = ('_g', '_i')

    def __init__(self, g: Graph, i: int):
        self._g, self._i = g, i

    def _of(self, o) -> int:
        if isinstance(o, Sym):
            if o._g is not self._g:
                raise InvalidError(f'{self._g.what}: values from different traces mixed')
            return o._i
        if isinstance(o, (bool, np.bool_)) or not isinstance(o, (int, float, np.integer, np.floating)):
            raise InvalidError(f'{self._g.what}: cannot combine a traced value with '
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
            return self._mk(self._g.op('div', self._i, self._of(o)))
        self._of(o)                                  # type check: a Python number
        if float(o) == 0.0:
            raise InvalidError(f'{self._g.what}: division by zero')
        return self * (1.0 / float(o))

    def __rtruediv__(self, o):
        num = self._of(o)
        if self._g.litval(num) == 1.0:
            return self._mk(self._g.op('rcp', self._i))
        return self._mk(self._g.op('div', num, self._i))

    def __pow__(self, n):
        if isinstance(n, Sym):
            return self._mk(self._g.op('pow', self._i, self._of(n)))
        self._of(n)                                  # type check: a Python number
        x = float(n)
        if x == 0.5:
            return self._mk(self._g.op('sqrt', self._i))
        if x == -0.5:
            return self._mk(self._g.op('rsqrt', self._i))
        if not x.is_integer() or abs(x) > 64:
            return self._mk(self._g.op('pow', self._i, self._g.lit(x)))
        m = abs(int(x))
        if m == 0:
            return self._mk(self._g.lit(1.0))
        r, base = None, self
        while m:                                   # square and multiply
            if m & 1:
                r = base if r is None else r * base
            m >>= 1
            if m:
                base = base * base
        return r if x > 0 else self._mk(self._g.op('rcp', r._i))

    def __rpow__(self, o):
        return self._mk(self._g.op('pow', self._of(o), self._i))

    def __abs__(self):
        return self._mk(self._g.op('abs', self._i))

    def __round__(self, ndigits=None):
        if ndigits is not None:
            raise InvalidError(f'{self._g.what}: round(x) takes no ndigits')
        return self._mk(self._g.op('round', self._i))

    def __bool__(self):
        raise InvalidError(f'{self._g.what}: a traced value has no truth value; Python '
                           'control flow runs at trace time. For a data-dependent '
                           'choice use gsvk.ops.where')

    # Comparisons are conditions for gsvk.ops.where: a > b is gt(a, b), a < b
    # is gt(b, a), a >= b is ge(a, b), a <= b is ge(b, a).
    def __gt__(self, o): return Cond(self._g, ('gt', self._i, self._of(o)))
    def __lt__(self, o): return Cond(self._g, ('gt', self._of(o), self._i))
    def __ge__(self, o): return Cond(self._g, ('ge', self._i, self._of(o)))
    def __le__(self, o): return Cond(self._g, ('ge', self._of(o), self._i))

    def __eq__(self, o):
        raise InvalidError(f'{self._g.what}: == and != of traced values are not in the '
                           'instruction set; use <, <=, >, >=')

    __ne__ = __eq__

    __hash__ = None

    def __float__(self):
        raise InvalidError(f'{self._g.what}: a traced value is not a number at trace time')

    __int__ = __index__ = __float__

    def __array__(self, *a, **kw):
        raise InvalidError(f'{self._g.what}: traced values do not convert to numpy arrays')

    def __repr__(self):
        return f'<traced value #{self._i}>'


class Cond:
    """A comparison of traced values, for gsvk.ops.where. ``&``, ``|`` and
    ``~`` combine conditions; where(c, x, y) compiles to selects on gt / ge,
    nested for the combinations, so every comparison is exact."""
    __slots__ = ('_g', '_t')

    def __init__(self, g: Graph, t: tuple):
        self._g, self._t = g, t

    def _other(self, o) -> 'Cond':
        if not isinstance(o, Cond):
            raise InvalidError(f'{self._g.what}: & and | combine two traced comparisons')
        if o._g is not self._g:
            raise InvalidError(f'{self._g.what}: values from different traces mixed')
        return o

    def __and__(self, o): return Cond(self._g, ('and', self._t, self._other(o)._t))
    def __or__(self, o): return Cond(self._g, ('or', self._t, self._other(o)._t))
    def __invert__(self): return Cond(self._g, ('not', self._t))

    def __bool__(self):
        raise InvalidError(f'{self._g.what}: a traced comparison has no truth value: use '
                           'gsvk.ops.where(cond, a, b); for the smaller or larger of two '
                           'values, gsvk.ops.min / gsvk.ops.max')

    def select(self, x: int, y: int) -> int:
        """The node of where(self, x, y)."""
        g = self._g

        def sel(t, x, y):
            k = t[0]
            if k in ('gt', 'ge'):
                return g.op('sel', g.op(k, t[1], t[2]), x, y)
            if k == 'not':
                return sel(t[1], y, x)
            if k == 'and':
                return sel(t[1], sel(t[2], x, y), y)
            return sel(t[1], x, sel(t[2], x, y))        # or
        return sel(self._t, x, y)


class Tape:
    """A graph compiled to shader instructions: live nodes in creation order
    (operands first), linear-scan registers, literals deduplicated, then the
    outputs from instruction ``out0`` on. Outputs: ('sts' | 'st1' | 'stg',
    index, node); ('stj', nz, node, e), an STG with e in the dst field;
    ('stq', channel, None), the end of a jacobian group. ``leafmap`` gives
    the instruction (opcode, operand) of leaves other than the tracer's own
    (a program's E[j][c], say); any other leaf is refused."""

    def __init__(self, g: Graph, outs, name: str, leafmap: dict | None = None):
        self.g, self.outs, self.name = g, outs, name
        leafmap = leafmap or {}
        nodes = g.nodes
        live, stack = set(), [o[2] for o in outs if o[2] is not None]
        while stack:
            i = stack.pop()
            if i not in live:
                live.add(i)
                if nodes[i][0] in _ARITH:
                    stack.extend(nodes[i][1:])
        order = sorted(live)
        last = {}
        for pos, i in enumerate(order):
            n = nodes[i]
            if n[0] in _ARITH:
                for a in n[1:]:
                    last[a] = pos
        end = len(order)
        for o in outs:
            if o[2] is not None:
                last[o[2]] = end
        lits, reg, free, n_reg, instrs = {}, {}, [], 0, []
        for pos, i in enumerate(order):
            n = nodes[i]
            if n[0] in _ARITH:
                ops = [reg[a] for a in n[1:]]
                for a in set(n[1:]):
                    if last[a] == pos:
                        free.append(reg[a])
            # A select is MOV r <- c, then SEL r, x, y: r must not be x's or y's.
            avoid = set(ops[1:]) if n[0] == 'sel' else ()
            cand = sorted(x for x in free if x not in avoid)
            if cand:
                r = cand[0]
                free.remove(r)
            else:
                r, n_reg = n_reg, n_reg + 1
            reg[i] = r
            if n[0] == 'lit':
                bits = struct.unpack('<i', struct.pack('<f', n[1]))[0]
                a = lits.setdefault(bits, len(lits))
                instrs.append((OP_LIT, r, a, 0))
            elif n in leafmap:
                op_, a_ = leafmap[n]
                instrs.append((op_, r, a_, 0))
            elif n[0] in _LEAVES:
                instrs.append((_LEAVES[n[0]], r, n[1], 0))
            elif n[0] not in _ARITH:
                raise InvalidError(f'{g.what}: the {name} tape reads {n}, which no input '
                                   'provides' + (' (a gather\'s entry that Derivatives did not '
                                                 'save)' if n[0] == 'unsaved' else ''))
            elif n[0] == 'sel':
                if r != ops[0]:
                    instrs.append((OP_MOV, r, ops[0], 0))
                instrs.append((OP_SEL, r, ops[1], ops[2]))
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
                code = {'sts': OP_STS, 'st1': OP_ST1}.get(kind, OP_STG)
                instrs.append((code, o[3] if kind == 'stj' else 0, idx, reg[i]))
        if len(instrs) > MAX_TAPE:
            raise InvalidError(f'{g.what}: the {name} tape has {len(instrs)} instructions, '
                               f'more than {MAX_TAPE}')
        if len(lits) > MAX_LIT:
            raise InvalidError(f'{g.what}: {len(lits)} distinct literals, more than {MAX_LIT}')
        if n_reg > MAX_REG:
            raise InvalidError(f'{g.what}: the {name} tape needs {n_reg} registers, '
                               f'more than {MAX_REG}')
        self.instrs = instrs
        self.words = encode(instrs)
        self.literals = [b for b, _ in sorted(lits.items(), key=lambda kv: kv[1])]
        self.n_reg = max(n_reg, 1)

    def run(self, n: int, out_width: int | None = None, **inputs):
        """Evaluate the graph in float64 over n samples. inputs: lde / lds / lda
        / ldp as (n, w) arrays, ldk as a sequence of floats."""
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
            else:
                with np.errstate(all='ignore'):
                    val[i] = np.broadcast_to(_EVAL[t[0]](*(val[a] for a in t[1:])), (n,))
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
                if nodes[i][0] in _ARITH:
                    stack.extend(nodes[i][1:])
        return live
