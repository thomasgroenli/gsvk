"""Programs: trace, differentiate (fit), and compile to tapes.

A fit term's program is a Python function ``fn(E, p, k) -> [r_0, ...]`` of

    E[j][c]   tpb j of the term applied to primal channel c at the sample
    p[i]      payload column i (per-sample data: targets, coefficients, ...)
    k.name    a constant, changeable between calls without recompiling

returning residuals; the loss is sum_samples sum_m rho_m(r_m), with rho_m =
1/2 r_m^2 unless the term gives residual m a loss ``rho(r, p, k)`` (traced on
the same graph with a leaf for r; docs/LOSS.md). Tracing runs
``fn`` once on symbols. The instruction set: ``+ - * /``, unary minus,
``**`` (integer powers multiply out; 0.5 and -0.5 are sqrt and rsqrt; any
other exponent is pow), ``abs`` and ``round`` (half to even), and the
functions of gsvk.ops (exp, log, sqrt, rsqrt, sin, cos, tanh, log1p, expm1,
pow, atan2, min, max, sign, wrap, where). Comparisons of traced values
(``< <= > >=``) and ops.isnan, combined with ``& | ~``, are conditions for
ops.where only.
Python numbers are baked into the tape (changing one recompiles); ``k.``
values are not. Python control flow runs at trace time, so loops and helper
functions unroll; a data-dependent branch on a traced value raises.

From the trace:

    jet      the (tpb, channel) pairs read, which the fit forward accumulates
    saved    the per-sample state the forward stores for the adjoint: every
             residual, then the jet entries the backward reads (option B,
             minimal state: the backward recomputes what it needs from them),
             then, with a loss, each residual's rho (the loss pass sums them)
    losses   per residual: psi = rho' (the reverse sweep over the loss's
             graph), which seeds the backward, and the Gauss-Newton weight W
             (default 1), which scales the hvp's seeds and the jacobian's and
             scaling's J by sqrt(W); both recomputed from the saved r
    tapes    forward (jet -> saved), backward (saved -> G = J_R^T psi),
             scaling (saved, X -> the absolute-row-sum cotangents behind the
             Jacobi D), and the Gauss-Newton product's two halves: tangent
             (saved, jet of v -> y = J_R v) and hvp (saved, y -> G = J_R^T W y);
             jacobian (saved -> the nonzero dr_m/dE_e, grouped by residual and
             channel: the Gauss-Newton diagonal's); register-allocated
             instruction lists that gsvk/_spirv.py writes into the fit
             shaders as straight-line SPIR-V
    host_*   float64 evaluators of the same graphs: the reference path.

gsvk.Map's programs (gsvk/map.py) use the same Graph, Sym and Tape, with no
derivatives: leaves ldp (input j) and ldk (scalar j), outputs sts (output m)
and stg (the value the call reduces).
"""

from __future__ import annotations

import struct

import numpy as np

from .errors import InvalidError

# Tape opcodes (gsvk/_spirv.py writes each as SPIR-V).
OP_LDE, OP_LDS, OP_LDP, OP_LDK, OP_LIT, OP_ADD, OP_SUB, OP_MUL, OP_NEG, OP_ABS, OP_LDX, \
    OP_STS, OP_STG, OP_LDA, OP_STQ, OP_ACC, OP_MAD = range(1, 18)
OP_DIV, OP_RCP, OP_SQRT, OP_RSQRT, OP_EXP, OP_LOG, OP_SIN, OP_COS, OP_TANH, OP_LOG1P, \
    OP_EXPM1, OP_POW, OP_ATAN2, OP_MIN, OP_MAX, OP_SIGN, OP_ROUND, OP_WRAP, OP_GT, OP_GE, \
    OP_SEL, OP_MOV, OP_MULZ = range(18, 41)
TAP_U, TAP_G = 64, 192   # tap-phase operands: U[0, 64), G[x - 64], then the tap's weights
MAX_TAPE, MAX_LIT, MAX_REG = 512, 32, 256
MAX_JAC = 128           # nonzero dr_m/dE_e a jacobian tape may store (registers)
_LEAVES = {'lde': OP_LDE, 'lds': OP_LDS, 'ldp': OP_LDP, 'ldk': OP_LDK, 'lit': OP_LIT,
           'ldx': OP_LDX, 'lda': OP_LDA}
_BINARY = {'add': OP_ADD, 'sub': OP_SUB, 'mul': OP_MUL, 'div': OP_DIV, 'pow': OP_POW,
           'atan2': OP_ATAN2, 'min': OP_MIN, 'max': OP_MAX, 'wrap': OP_WRAP, 'gt': OP_GT,
           'ge': OP_GE, 'mulz': OP_MULZ}
_UNARY = {'neg': OP_NEG, 'abs': OP_ABS, 'rcp': OP_RCP, 'sqrt': OP_SQRT, 'rsqrt': OP_RSQRT,
          'exp': OP_EXP, 'log': OP_LOG, 'sin': OP_SIN, 'cos': OP_COS, 'tanh': OP_TANH,
          'log1p': OP_LOG1P, 'expm1': OP_EXPM1, 'sign': OP_SIGN, 'round': OP_ROUND}
_TERNARY = {'sel': OP_SEL}           # sel(c, x, y) = x where c > 0, else y (c: a gt / ge)
_ARITH = {**_UNARY, **_BINARY, **_TERNARY}
# Ops whose reverse rule reads no operand value: linear, or zero derivative.
_READS_NOTHING = {'add', 'sub', 'neg', 'gt', 'ge', 'sign', 'round'}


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


def tap_phase(tape: 'Tape', kind: str, jet, n_ops: int) -> list:
    """The per-tap phase of an adjoint tape (kernel_fit_adj's fit_prog_tap): per tap,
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



# ---- derivative rules -----------------------------------------------------------------------
# Reverse mode: _reverse_rule gives (operand, contribution) for each operand on a
# path to the jet, from the node's adjoint g. val(j) rebuilds program node j in
# the tape graph from the saved state (Trace's `need` keeps what these read).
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


def _cone(nodes, outs, is_leaf):
    """The nodes below ``outs``, in creation order (operands first); which of
    them depend on a leaf ``is_leaf`` accepts; which sit below a branch of a
    select, min or max (``gated``: their adjoint is exactly 0 where the branch
    is not taken, so the reverse rules multiply by it with MULZ)."""
    live, stack = set(), list(outs)
    while stack:
        i = stack.pop()
        if i not in live:
            live.add(i)
            if nodes[i][0] in _ARITH:
                stack.extend(nodes[i][1:])
    live = sorted(live)
    dep = {}
    for i in live:
        n = nodes[i]
        dep[i] = is_leaf(n) or (n[0] in _ARITH and any(dep[a] for a in n[1:]))
    gated = dict.fromkeys(live, False)
    for i in reversed(live):                     # consumers come after their operands
        n = nodes[i]
        if n[0] in _ARITH:
            for k, a in enumerate(n[1:]):
                if gated[i] or n[0] in ('min', 'max') or (n[0] == 'sel' and k > 0):
                    gated[a] = True
    return live, dep, gated


class Trace:
    """One traced program: the graph, its residuals and everything derived."""

    def __init__(self, fn, n_tpbs: int, n_channels: int, n_payload: int, consts=None,
                 loss=None):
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
        self.live, dep, self.gated = _cone(nodes, R, lambda n: n[0] == 'E')
        self.dep = dep
        self.jet = sorted(nodes[i][1:] for i in self.live if nodes[i][0] == 'E')
        if not self.jet:
            raise InvalidError('fit program: the residuals do not depend on any E[j][c]')
        self.jet_index = {g.memo[('E', j, c)]: e for e, (j, c) in enumerate(self.jet)}
        self.J = len(self.jet)
        self.ops_used = sorted({j for j, _ in self.jet})

        # Values the adjoint rules read, and the jet entries they are
        # recomputed from: the other operand of a product on a path to the
        # jet, a select's condition, every operand of another nonlinear op.
        need = set()
        for i in self.live:
            n = nodes[i]
            if n[0] not in _ARITH or not dep[i] or n[0] in _READS_NOTHING:
                continue
            if n[0] == 'mul':
                if dep[n[1]]: need.add(n[2])
                if dep[n[2]]: need.add(n[1])
            elif n[0] == 'sel':
                need.add(n[1])
            else:
                need.update(n[1:])
        closure, stack = set(), list(need)
        while stack:
            i = stack.pop()
            if i not in closure:
                closure.add(i)
                if nodes[i][0] in _ARITH:
                    stack.extend(nodes[i][1:])
        self.saved_E = sorted((i for i in closure if nodes[i][0] == 'E'),
                              key=lambda i: self.jet_index[i])
        self._trace_losses(loss)
        # Saved: every residual, the saved jet entries, then (with a loss) each
        # residual's rho, which the loss pass sums.
        self.rho0 = self.M + len(self.saved_E)
        self.n_saved = self.rho0 + (self.M if self.has_loss else 0)
        # Whether hvp, diagonal and scaling read the saved state: jet entries
        # (a nonlinear program) or r (a weight W(r)). If not, J and W are
        # constant and those passes need no current forward.
        self.reads_lin = bool(self.saved_E) or any(
            w is not None and self._loss_cone(m, w)[1][w] for m, w in enumerate(self.loss_w))
        self._tapes = {}

    # ---- losses (docs/LOSS.md) ---------------------------------------------------------------
    def _trace_losses(self, loss) -> None:
        """Each residual's loss rho_m(r, p, k), traced on the program's graph
        with a leaf ('r', m) for r, and its Gauss-Newton weight W_m (None: 1)."""
        M, g = self.M, self.g
        if loss is None:
            fs = [None] * M
        elif callable(loss):
            fs = [loss] * M
        else:
            if isinstance(loss, (str, bytes)) or not hasattr(loss, '__iter__'):
                raise InvalidError(f'fit program: loss must be a callable, a list of them '
                                   f'(None for 1/2 r^2) or None, not a {type(loss).__name__}')
            fs = list(loss)
            if len(fs) != M:
                raise InvalidError(f'fit program: loss has {len(fs)} entries for {M} residuals')
            for m, f in enumerate(fs):
                if f is not None and not callable(f):
                    raise InvalidError(f'fit program: loss[{m}] is a {type(f).__name__}, not a '
                                       'callable or None')
        self.r_leaf, self.loss_rho, self.loss_w = [None] * M, [None] * M, [None] * M
        self._cones = {}
        P, K = _P(self), _K(self)
        for m, f in enumerate(fs):
            if f is None:
                continue
            leaf = self.r_leaf[m] = g.node(('r', m))
            out = f(Sym(g, leaf), P, K)
            if isinstance(out, (tuple, list)):
                if len(out) != 2:
                    raise InvalidError(f'fit program: loss {m} returned {len(out)} values; '
                                       'return rho, or (rho, W)')
                rho, w = out
            else:
                rho, w = out, None
            self.loss_rho[m] = self._loss_value(rho, m, 'rho')
            if not self._loss_cone(m, self.loss_rho[m])[1][self.loss_rho[m]]:
                raise InvalidError(f'fit program: loss {m} does not depend on r')
            if w is not None:
                wi = self._loss_value(w, m, 'W')
                v = g.litval(wi)
                if v is not None and not (np.isfinite(v) and v >= 0.0):
                    raise InvalidError(f'fit program: loss {m}: W = {v}; a Gauss-Newton weight '
                                       'is finite and >= 0')
                self.loss_w[m] = None if v == 1.0 else wi
        self.has_loss = any(f is not None for f in fs)

    def _loss_value(self, v, m: int, what: str) -> int:
        """The graph node of a loss's rho or W: a traced value of r, p and k
        (not E: a loss sees its residual only), or a Python number."""
        g = self.g
        if isinstance(v, Sym):
            if v._g is not g:
                raise InvalidError(f'fit program: loss {m}: {what} from another trace')
            i = v._i
        elif isinstance(v, (int, float, np.integer, np.floating)) \
                and not isinstance(v, (bool, np.bool_)):
            i = g.lit(float(v))
        else:
            raise InvalidError(f'fit program: loss {m}: {what} is a {type(v).__name__}')
        for j in self._loss_cone(m, i)[0]:
            n = g.nodes[j]
            if n[0] == 'E' or (n[0] == 'r' and j != self.r_leaf[m]):
                raise InvalidError(f'fit program: loss {m}: {what} reads '
                                   f'{"E" if n[0] == "E" else "another residual"}; a loss is '
                                   'a function of its residual r, p and k')
        return i

    def _loss_cone(self, m: int, out: int):
        key = (m, out)
        c = self._cones.get(key)
        if c is None:
            c = self._cones[key] = _cone(self.g.nodes, [out], lambda n: n == ('r', m))
        return c

    def _psi(self, t: Graph, m: int, val) -> int:
        """psi_m = d rho_m / d r: the reverse sweep over the loss's graph, by the
        program's rules. val copies loss nodes into t, r_leaf[m] already mapped."""
        nodes, rho, leaf = self.g.nodes, self.loss_rho[m], self.r_leaf[m]
        live, dep, gated = self._loss_cone(m, rho)
        adj = {rho: t.lit(1.0)}
        for i in reversed(live):
            if i not in adj or nodes[i][0] not in _ARITH:
                continue
            for a, v in _reverse_rule(t, nodes[i], adj[i], val, i, dep, gated):
                adj[a] = v if a not in adj else t.op('add', adj[a], v)
        return adj.get(leaf, t.lit(0.0))

    def _rho(self, t: Graph, m: int, rn: int, val, memo) -> int:
        """rho_m at the tape node rn of r_m: the loss, or 1/2 r^2 (r^2 rounds once
        and the half is exact, so the loss pass's 2 rho is the plain term's r^2)."""
        if self.loss_rho[m] is None:
            return t.op('mul', t.lit(0.5), t.op('mul', rn, rn))
        memo[self.r_leaf[m]] = rn
        return val(self.loss_rho[m])

    def _weight(self, t: Graph, m: int, val, memo, root: bool = False) -> int:
        """W_m (or its square root) with r_m read from the saved state."""
        w = self.loss_w[m]
        if w is None:
            return t.lit(1.0)
        memo[self.r_leaf[m]] = t.node(('lds', m))
        v = val(w)
        return t.op('sqrt', v) if root else v

    # ---- the graphs --------------------------------------------------------------------------
    def _copy(self, t: Graph, i: int, leaf, memo) -> int:
        """Rebuild program node i in tape graph t; leaf(i) maps E / p / k / lit.
        Iterative: a long program is a deep graph."""
        nodes, stack = self.g.nodes, [i]
        while stack:
            j = stack[-1]
            if j in memo:
                stack.pop()
                continue
            n = nodes[j]
            if n[0] in _ARITH:
                pending = [a for a in n[1:] if a not in memo]
                if pending:
                    stack.extend(pending)
                    continue
                memo[j] = t.op(n[0], *[memo[a] for a in n[1:]], exact=True)
            else:
                memo[j] = leaf(j)
            stack.pop()
        return memo[i]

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
        if self.has_loss:
            val = lambda i: self._copy(t, i, leaf, memo)
            outs += [('sts', self.rho0 + m, self._rho(t, m, outs[m][2], val, memo))
                     for m in range(self.M)]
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
            if n[0] not in _ARITH:
                continue                                 # a leaf: E, p, k or a literal
            for a, v in _reverse_rule(t, n, g_, val, i, dep, self.gated):
                adj[a] = v if a not in adj else t.op('add', adj[a], v)
        return {self.jet_index[i]: v for i, v in adj.items() if i in self.jet_index}

    def backward_graph(self, seed: str = 'lds'):
        """saved -> G = J_R^T psi per jet entry (dL/dE for L = sum rho(R), psi =
        rho'(R); psi = R for 1/2 R^2). With seed 'lda' the seeds are W y with y
        from the aux buffer: G = J_R^T W y for the tangent's y = J_R v, the
        Gauss-Newton product's second half."""
        t, memo = Graph(exact=False), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        seeds = {}
        for m, r in enumerate(self.R):
            if self.dep[r]:
                s = t.node((seed, m))
                if self.r_leaf[m] is not None:
                    if seed == 'lds':
                        memo[self.r_leaf[m]] = s
                        s = self._psi(t, m, val)
                    else:
                        s = t.op('mul', self._weight(t, m, val, memo), s)
                seeds[r] = s if r not in seeds else t.op('add', seeds[r], s)
        G = self._reverse(t, seeds, val)
        return t, [('stg', e, G[e]) for e in sorted(G)]

    def tangent_graph(self):
        """(saved, jet of v) -> y_m = sum_e J_me Ev_e, J_me = dr_m/dE_e at the
        saved state: forward-mode, the Gauss-Newton product's first half. The
        tangent forward walks v, so its jet (lde) is v's; the linearisation
        point's jet entries come from the saved state in the aux buffer (lda).
        Every residual is written, a constant one as 0."""
        t, memo = Graph(exact=False), {}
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
            else:
                tan[i] = _tangent_rule(t, n, ta, val, i, dep)
        return t, [('sts', m, tan[r] if dep[r] else zero) for m, r in enumerate(self.R)]

    def jacobian_graph(self):
        """saved -> J_me = dr_m/dE_e, the nonzero ones, grouped by (residual,
        channel of e): per group its entries ('stj': J[nz], with e), then
        ('stq', channel). Per combo the diagonal kernel sums a group's
        J[nz] w_e and adds the square to the channel's coefficient."""
        t, memo = Graph(exact=False), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        outs, self.jac_entries = [], []
        for m, r in enumerate(self.R):
            if not self.dep[r]:
                continue
            groups = {}
            seed = self._weight(t, m, val, memo, root=True)          # sqrt(W_m) J_me
            for e, v in sorted(self._reverse(t, {r: seed}, val).items()):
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
        t, memo = Graph(exact=False), {}
        leaf = self._saved_leaf(t)
        val = lambda i: self._copy(t, i, leaf, memo)
        rows = []
        for m, r in enumerate(self.R):                   # |sqrt(W_m) J_me|: J^T W J's
            J = self._reverse(t, {r: self._weight(t, m, val, memo, root=True)}, val) \
                if self.dep[r] else {}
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
        n_loss = sum(r is not None for r in self.loss_rho)
        return (f'{self.n_tpbs} tpbs x {self.n_channels} ch, {self.n_payload} payload, '
                f'{self.M} residuals ({n_loss} with a loss): jet {self.J}, saved {self.n_saved} '
                f'(R {self.M} + E {len(self.saved_E)}'
                + (f' + rho {self.M}' if self.has_loss else '') + '); tapes '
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
            elif n[0] in _LEAVES:
                instrs.append((_LEAVES[n[0]], r, n[1], 0))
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
                instrs.append((OP_STS if kind == 'sts' else OP_STG, o[3] if kind == 'stj' else 0,
                               idx, reg[i]))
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
