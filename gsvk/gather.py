"""gsvk.Gather and gsvk.Scatter: programmable gather and scatter through tpbs
(docs/CORE.md §3.1).

    g = gsvk.Gather(fn, components=4, k=('nu',))
    g(tpbs, x, primal, outs, ins=(), k=S, at={'nu': 0}, shared=(), masked='zero')
    # per sample s and group b:
    #   E[j][c] = (A_j primal[..., b K + c])(x_s)                  c < K
    #   outs[o][s, b W_o : (b + 1) W_o] = fn(E, *[t[s] for t in ins], k)[o]
    #   (an input's row: its group's W columns, or the row of a shared one)

    s = gsvk.Scatter(fn, components=4, tap=None, k=())
    s(tpbs, x, out, ins=(), k=S, at={}, accumulate=True, shared=())
    # per sample s and group b:  G = fn(*[t[s] for t in ins], k)
    # per tap i:  out[i, b K + c] += tap(G, w, k)[c]               w[j]: tpb j's weight
    #             default tap (G a dict {(j, c): value}): sum_j G[(j, c)] * w[j]

A program is a Python function in the program language (gsvk/_trace.py:
``+ - * /``, ``**``, ``abs``, ``round``, comparisons for gsvk.ops.where,
the functions of gsvk.ops), traced once when the Gather or Scatter is made
and compiled into the kernel as straight-line code. ``E[j][c]`` is tpb j of
the call applied to channel c of the primal at the sample; ``t[c]`` is
column c of an input's row; ``k.name`` a scalar the call reads on the GPU,
``S[at[name]]`` of its scalar tensor ``k=S``, so one compiled program
serves every value and every slot assignment. Gradients of a program come
from gsvk.vjp, gsvk.jvp and gsvk.Derivatives (gsvk/ad.py).

Channels are K components (the program's, ``components=K``) by B groups:
the primal has B * K channels, components innermost, and the program runs
for each group. The groups go through the channel loop: chunks of groups
over the grid's y, register and shared-memory tiers (TUNING §9.7). With
one tpb, K = 1 and the identity program the pair is the plain
interpolation and its transpose (gsvk/_identity.py).

- **tpbs** share their addressing in every dim (order, coef_period,
  stride, the same table tensor) and may differ in their pieces; one walk
  over the stencil serves them all. They are passed per call.
- **Per-sample tensors:** up to 3 inputs and (Gather) 2 outputs, float32
  ``(n, B width)`` with rows in x's order, group b's values at columns
  b width .. (b + 1) width; an input in ``shared`` is ``(n, width)``, read
  by every group. A Gather returns one list of values (one output) or a
  tuple of two lists (two outputs).
- **Masking:** a sample with a NaN fraction in x is masked: its output
  rows are written as zeros (masked='zero') or left as they are ('keep'),
  and the scatter skips it.
- **Taps that share a coefficient:** when the tap is not linear in w, taps
  of one sample that address one coefficient reach it as one tap with their
  summed weight (dims where the tables can map two taps to one coefficient,
  read from the tables and checked again when they change). A linear tap,
  the default included, needs no merging.

Limits: ndim <= MAX_NDIM (32), K <= 16; per program <= 16 tpbs, <= 4 distinct
pieces per dim, a jet of <= 64 (tpb, component) entries, a G of <= 128
values, <= 16 scalars, tapes of <= 512 instructions. Pieces of degp1 <= 15
evaluate unrolled, longer ones in a loop. Needs VK_KHR_push_descriptor.
"""

from __future__ import annotations

import inspect
import itertools
import math
import weakref

import numpy as np

from . import _spirv, knobs
from ._abi import (
    _AM,
    _PROG_BINDINGS,
    WALK_META_INTS,
    QUEUE_ROWS,
    INT32_MAX,
    PROG_MAX_COMP,
    PROG_MAX_JET,
    PROG_MAX_K,
    PROG_MAX_OPS,
    PROG_MAX_VAR,
    PROG_META_DEGP1,
    PROG_META_KMAP,
    PROG_META_TOTAL,
    PROG_QUEUE_BINDING,
    PROG_SPEC_FIELDS,
    pack_identity_mask,
    pack_prog_tables,
    pack_x_col,
)
from ._kernel import PREP_CACHE_MAX, kernel_for
from ._progkernel import prog_kernel_for
from ._ring import (
    _COMPUTE,
    _MB_C2TC,
    _MB_T2C_RW,
    _ST_BOTTOM,
    _ST_COMPUTE,
    _ST_TOP,
    _ST_TRANSFER,
    _WHOLE,
    _barrier,
    _vkCmdBindPipeline,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
    _vkCmdResetQueryPool,
    _vkCmdWriteTimestamp,
)
from ._trace import _ARITH, MAX_G, OP_LDA, OP_LDE, Graph, Sym, Tape
from .basis import table_of
from .device import Tensor, _bump, _writable
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, ShapeError
from .validate import MAX_NDIM, validate_tpb

__all__ = ['Gather', 'Scatter']

_F32 = np.dtype(np.float32)
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
_IN_LEAF = ('ldp', 'lda', 'lds')        # input i's leaf: the kernels' in0 / in1 / in2 loads
_MAX_IN = 3
_uids = itertools.count(1)


# ---- tracing --------------------------------------------------------------------------------

def _index(v, what: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0:
        raise InvalidError(f'{what} must be an int >= 0, not {v!r}')
    return int(v)


class _E:
    """E[j][c] while a Gather program is traced."""
    __slots__ = ('_g', '_K')

    def __init__(self, g: Graph, K: int):
        self._g, self._K = g, K

    def __getitem__(self, j):
        j = _index(j, 'gather program: E[j]: the tpb')
        if j >= PROG_MAX_OPS:
            raise InvalidError(f'gather program: E[{j}]: at most {PROG_MAX_OPS} tpbs')
        g, K = self._g, self._K

        class _Row:
            def __getitem__(self, c):
                c = _index(c, f'gather program: E[{j}][c]: the component')
                if c >= K:
                    raise InvalidError(f'gather program: E[{j}][{c}]: the program has '
                                       f'{K} components')
                return Sym(g, g.node(('E', j, c)))
        return _Row()


class _In:
    """An input's row while a program is traced: t[c] is column c."""
    __slots__ = ('_g', '_i', '_what')

    def __init__(self, g: Graph, i: int, what: str):
        self._g, self._i, self._what = g, i, what

    def __getitem__(self, c):
        c = _index(c, f'{self._what}: input {self._i}[c]: the column')
        return Sym(self._g, self._g.node((_IN_LEAF[self._i], c)))


class _K:
    """``k``: the program's scalars by name, read-only."""
    __slots__ = ('_g', '_names', '_what')

    def __init__(self, g: Graph, names: tuple, what: str):
        object.__setattr__(self, '_g', g)
        object.__setattr__(self, '_names', names)
        object.__setattr__(self, '_what', what)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if name not in self._names:
            raise InvalidError(f'{self._what}: k.{name} is not among the scalars '
                               f'{list(self._names)}')
        return Sym(self._g, self._g.node(('ldk', self._names.index(name))))

    def __setattr__(self, name, value):
        raise InvalidError(f'{self._what}: scalars are read-only')


class _W:
    """w[j] while a tap program is traced: tpb j's weight at the tap."""
    __slots__ = ('_g',)

    def __init__(self, g: Graph):
        self._g = g

    def __getitem__(self, j):
        j = _index(j, 'tap program: w[j]: the tpb')
        if j >= PROG_MAX_OPS:
            raise InvalidError(f'tap program: w[{j}]: at most {PROG_MAX_OPS} tpbs')
        return Sym(self._g, self._g.node(('w', j)))


def _names(k, what: str) -> tuple:
    names = (k,) if isinstance(k, str) else tuple(k)
    for nm in names:
        if not isinstance(nm, str) or not nm.isidentifier() or nm.startswith('_'):
            raise InvalidError(f'{what}: scalar name {nm!r} is not an identifier')
    if len(set(names)) != len(names):
        raise InvalidError(f'{what}: scalar names {list(names)} repeat')
    if len(names) > PROG_MAX_K:
        raise InvalidError(f'{what}: {len(names)} scalars, at most {PROG_MAX_K}')
    return names


def _components(K, what: str) -> int:
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) \
            or not 1 <= K <= PROG_MAX_COMP:
        raise InvalidError(f'{what}: components must be an int in 1..{PROG_MAX_COMP}, not {K!r}')
    return int(K)


def _params(fn, what: str, fixed: int) -> int:
    """The number of inputs of fn(…, *ins, k): its positional parameters
    less the ``fixed`` ones."""
    if not callable(fn):
        raise InvalidError(f'{what}: fn must be callable, got {type(fn).__name__}')
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        raise InvalidError(f'{what}: fn has no inspectable signature') from None
    if len(params) < fixed or any(p.kind not in _POSITIONAL for p in params):
        raise InvalidError(f'{what}: fn takes ' + ('E, ' if fixed == 2 else '')
                           + 'its inputs, then k, as positional parameters')
    n_in = len(params) - fixed
    if n_in > _MAX_IN:
        raise InvalidError(f'{what}: {n_in} inputs, at most {_MAX_IN}')
    return n_in


def _node(g: Graph, v, what: str) -> int:
    if isinstance(v, Sym):
        if v._g is not g:
            raise InvalidError(f'{what} comes from another trace')
        return v._i
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        return g.lit(float(v))
    raise InvalidError(f'{what} is a {type(v).__name__}')


def _live(nodes, outs) -> list:
    live, stack = set(), list(outs)
    while stack:
        i = stack.pop()
        if i not in live:
            live.add(i)
            if nodes[i][0] in _ARITH:
                stack.extend(nodes[i][1:])
    return sorted(live)


def _in_cols(nodes, live, n_in: int) -> list:
    """Per input, the columns its program reads (max + 1)."""
    cols = [0] * n_in
    for i in live:
        n = nodes[i]
        if n[0] in _IN_LEAF:
            k = _IN_LEAF.index(n[0])
            cols[k] = max(cols[k], n[1] + 1)
    return cols


def _linear_in_w(nodes, outs) -> bool:
    """Whether every output is linear (homogeneous) in the w leaves: then
    taps that share a coefficient may be summed after the tap as well as
    before it, and need no merging."""
    cls = {}
    for i in _live(nodes, outs):
        n = nodes[i]
        if n[0] == 'w':
            cls[i] = 'l'
        elif n[0] == 'lit':
            cls[i] = 'z' if n[1] == 0.0 else 'c'
        elif n[0] not in _ARITH:
            cls[i] = 'c'
        else:
            a = [cls[x] for x in n[1:]]
            if 'n' in a:
                cls[i] = 'n'
            elif all(x in 'cz' for x in a):
                cls[i] = 'c'
            elif n[0] in ('add', 'sub'):
                cls[i] = 'l' if all(x in 'lz' for x in a) else 'n'
            elif n[0] == 'neg':
                cls[i] = 'l'
            elif n[0] in ('mul', 'mulz'):
                cls[i] = 'z' if 'z' in a else 'l' if sorted(a) == ['c', 'l'] else 'n'
            elif n[0] == 'div':
                cls[i] = 'l' if a[0] == 'l' and a[1] == 'c' else 'n'
            elif n[0] == 'sel':
                cls[i] = 'l' if a[0] in 'cz' and all(x in 'lz' for x in a[1:]) else 'n'
            else:
                cls[i] = 'n'
    return all(cls[o] in 'lz' for o in outs)


# ---- the programs ---------------------------------------------------------------------------

class Gather:
    """A compiled gather program (module docstring).

    fn         : ``fn(E, *ins, k)`` -> a list of values (one output), or a
                 tuple of two lists (two outputs)
    components : K, the primal channels the program couples (E[j][c], c < K)
    k          : the names of the scalars the program reads as k.name
    """

    def __init__(self, fn, components: int, k=()):
        what = 'Gather'
        self.K = _components(components, what)
        self.names = _names(k, what)
        self.n_in = _params(fn, what, 2)
        g = Graph('gather program')
        out = fn(_E(g, self.K), *(_In(g, i, 'gather program') for i in range(self.n_in)),
                 _K(g, self.names, 'gather program'))
        if isinstance(out, tuple) and len(out) == 2 and all(isinstance(o, (list, tuple))
                                                             for o in out):
            groups = [list(out[0]), list(out[1])]
        elif isinstance(out, (list, tuple)) and not isinstance(out, Sym):
            groups = [list(out)]
        else:
            raise InvalidError('gather program: return a list of values, or a tuple of two '
                               'lists (two outputs)')
        outs = []
        for o, vals in enumerate(groups):
            if not vals:
                raise InvalidError(f'gather program: output {o} has no values')
            for c, v in enumerate(vals):
                outs.append(('sts' if o == 0 else 'st1', c,
                             _node(g, v, f'gather program: output {o}[{c}]')))
        nodes = g.nodes
        live = _live(nodes, [o[2] for o in outs])
        self.jet = sorted(nodes[i][1:] for i in live if nodes[i][0] == 'E')
        if not self.jet:
            raise InvalidError('gather program: the outputs read no E[j][c] (a program over '
                               'per-sample tensors alone is a gsvk.Map)')
        if len(self.jet) > PROG_MAX_JET:
            raise InvalidError(f'gather program: a jet of {len(self.jet)} (tpb, component) '
                               f'entries, at most {PROG_MAX_JET}')
        self._ops = sorted({j for j, _ in self.jet})
        self.in_cols = _in_cols(nodes, live, self.n_in)
        self.widths = [len(v) for v in groups]
        leafmap = {('E',) + e: (OP_LDE, i) for i, e in enumerate(self.jet)}
        self._tape = Tape(g, outs, 'gather', leafmap)
        #: The (input, column) pairs the program reads: the kernel loads them
        #: into P (gsvk/_spirv.py prog_inputs) before the walk where it can.
        self._pre = _spirv.input_slots(self._tape.instrs)
        self._uid = next(_uids)
        self._slots = weakref.WeakKeyDictionary()   # ProgKernel -> its pipeline slot

    def __repr__(self):
        return (f'<gsvk.Gather K={self.K} jet {len(self.jet)}, {self.n_in} in, '
                f'out {self.widths}, k={list(self.names)}: {len(self._tape.instrs)} instructions>')

    def _slot(self, pk):
        s = self._slots.get(pk)
        if s is None:
            s = self._slots[pk] = pk.program('gather', gather=(self._tape.instrs, self._tape.literals))
        return s

    def __call__(self, tpbs, x, primal, outs, ins=(), k=None, at=None, shared=(),
                 masked: str = 'zero') -> None:
        """outs[o][s, b w : (b + 1) w] = output o of the program at sample s and
        group b. A masked sample's rows are zeros (masked='zero') or left as
        they are ('keep'). Returns once the work is queued."""
        if _fast(self, 'gather', tpbs, x, primal, outs, ins, k, at, shared, True, masked, outs):
            return
        outs, ins = _tensors(outs, 'outs', 'Gather'), _tensors(ins, 'ins', 'Gather')
        if len(outs) != len(self.widths):
            raise InvalidError(f'Gather: {len(outs)} outputs, the program writes '
                               f'{len(self.widths)}')
        if masked not in ('zero', 'keep'):
            raise InvalidError(f"Gather: masked={masked!r}: 'zero' or 'keep'")
        _call(self, 'gather', tpbs, x, primal, outs, ins, k, at, shared, True, masked=masked)


class Scatter:
    """A compiled scatter program (module docstring).

    fn         : ``fn(*ins, k)`` -> G: a dict {(j, c): value} for the default
                 tap, or a list of values for ``tap``
    components : K, the output channels the program writes (c < K)
    tap        : ``tap(G, w, k)`` -> per tap, the value added to each
                 component: a list of K values, or a dict {c: value}; w[j]
                 is tpb j's weight at the tap. None: sum_j G[(j, c)] * w[j]
    k          : the names of the scalars the programs read as k.name
    """

    def __init__(self, fn, components: int, tap=None, k=()):
        what = 'Scatter'
        self.K = _components(components, what)
        self.names = _names(k, what)
        self.n_in = _params(fn, what, 1)
        g = Graph('scatter program')
        G = fn(*(_In(g, i, 'scatter program') for i in range(self.n_in)),
               _K(g, self.names, 'scatter program'))
        tg = Graph('tap program')
        if tap is None:
            if not isinstance(G, dict) or not G:
                raise InvalidError('scatter program: without a tap, return a dict {(j, c): '
                                   'value} of cotangents')
            keys = []
            for key in G:
                if not (isinstance(key, tuple) and len(key) == 2):
                    raise InvalidError(f'scatter program: key {key!r} is not (tpb, component)')
                j = _index(key[0], 'scatter program: a key\'s tpb')
                c = _index(key[1], 'scatter program: a key\'s component')
                if c >= self.K:
                    raise InvalidError(f'scatter program: key {key}: the program has '
                                       f'{self.K} components')
                if j >= PROG_MAX_OPS:
                    raise InvalidError(f'scatter program: key {key}: at most {PROG_MAX_OPS} tpbs')
                keys.append((j, c))
            keys = sorted(set(keys))
            vals = [G[key] for key in keys]
            w = _W(tg)
            per = {}
            for i, (j, c) in enumerate(keys):
                t = Sym(tg, tg.node(('lde', i))) * w[j]
                per[c] = t if c not in per else per[c] + t
            Dv = [per.get(c, 0.0) for c in range(self.K)]
        else:
            if not callable(tap):
                raise InvalidError(f'Scatter: tap must be callable, got {type(tap).__name__}')
            if isinstance(G, (Sym, dict)) or not isinstance(G, (list, tuple)) or not G:
                raise InvalidError('scatter program: with a tap, return a list of values (G)')
            vals = list(G)
            Gs = [Sym(tg, tg.node(('lde', i))) for i in range(len(vals))]
            Dv = tap(Gs, _W(tg), _K(tg, self.names, 'tap program'))
            if isinstance(Dv, dict):
                for c in Dv:
                    if _index(c, 'tap program: a component') >= self.K:
                        raise InvalidError(f'tap program: component {c}: the program has '
                                           f'{self.K}')
                Dv = [Dv.get(c, 0.0) for c in range(self.K)]
            elif isinstance(Dv, (list, tuple)) and not isinstance(Dv, Sym):
                Dv = list(Dv)
                if len(Dv) != self.K:
                    raise InvalidError(f'tap program: {len(Dv)} values for {self.K} components')
            else:
                raise InvalidError('tap program: return a list of K values or a dict {c: value}')
        if len(vals) > MAX_G:
            raise InvalidError(f'scatter program: G has {len(vals)} values, at most {MAX_G}')
        gouts = [('stg', i, _node(g, v, f'scatter program: G[{i}]')) for i, v in enumerate(vals)]
        self.in_cols = _in_cols(g.nodes, _live(g.nodes, [o[2] for o in gouts]), self.n_in)
        dn = [_node(tg, v, f'tap program: component {c}') for c, v in enumerate(Dv)]
        tlive = _live(tg.nodes, dn)
        self._ops = sorted({tg.nodes[i][1] for i in tlive if tg.nodes[i][0] == 'w'})
        if not self._ops:
            raise InvalidError('tap program: the values read no w[j] (no tpb is scattered '
                               'through)')
        self.linear = _linear_in_w(tg.nodes, dn)
        touts = [('sts', c, i) for c, i in enumerate(dn) if tg.litval(i) != 0.0]
        self._n_g = len(vals)
        self._tape = Tape(g, gouts, 'scatter')
        opmap = {j: i for i, j in enumerate(self._ops)}
        self._tap_tape = Tape(tg, touts, 'tap', {('w', j): (OP_LDA, opmap[j]) for j in self._ops})
        # The default tap through one tpb scatters per channel: the sum of
        # its G entries times the tap's weight (both channel tiers). G's keys
        # (tpb, component) are then the kernel's jet table.
        self._tap_linear = tap is None and len(self._ops) == 1
        self.jet = keys if self._tap_linear else []
        self._uid = next(_uids)
        self._slots = weakref.WeakKeyDictionary()

    def __repr__(self):
        return (f'<gsvk.Scatter K={self.K} G {self._n_g}, tpbs {self._ops}, {self.n_in} in, '
                f'k={list(self.names)}, {"linear" if self.linear else "nonlinear"} tap: '
                f'{len(self._tape.instrs)} + {len(self._tap_tape.instrs)} instructions>')

    def _slot(self, pk):
        s = self._slots.get(pk)
        if s is None:
            s = self._slots[pk] = pk.program(
                'scatter', scatter=(self._tape.instrs, self._tape.literals),
                tap=(self._tap_tape.instrs, self._tap_tape.literals))
        return s

    def __call__(self, tpbs, x, out, ins=(), k=None, at=None, accumulate=True,
                 shared=()) -> None:
        """out[i, c] (+)= the program's taps (module docstring). Returns once
        the work is queued."""
        if self.linear and _fast(self, 'scatter', tpbs, x, out, (), ins, k, at, shared,
                                 accumulate, None, (out,)):
            return
        ins = _tensors(ins, 'ins', 'Scatter')
        tables = None
        while True:
            if not self.linear:
                # Which dims can map two taps of a sample to one coefficient:
                # read from the tables (a transfer: outside the device lock).
                tables = _merge_tables(tpbs, out, self._ops)
                for t in tables:
                    t.read()
            done = _call(self, 'scatter', tpbs, x, out, [], ins, k, at, shared, accumulate,
                         tables)
            if done == 'zero':                       # no samples, accumulate=False
                out.zero()
            if done:
                return


# ---- validation -----------------------------------------------------------------------------

def _tensors(ts, what: str, op: str) -> list:
    if isinstance(ts, Tensor) or not hasattr(ts, '__iter__'):
        raise InvalidError(f'{op}: {what} is a list of tensors')
    ts = list(ts)
    for t in ts:
        if not isinstance(t, Tensor):
            raise InvalidError(f'{op}: {what} holds a {type(t).__name__}, expected gsvk.Tensor')
    return ts


def _check_tpbs(prog, tpbs, ndim: int, dev, op: str) -> list:
    if isinstance(tpbs, (str, bytes)) or not hasattr(tpbs, '__iter__'):
        raise InvalidError(f'{op}: tpbs is a list of tpbs (each a list of Basis1D per dim)')
    tpbs = [list(t) for t in tpbs]
    need = max(prog._ops) + 1
    if len(tpbs) < need:
        raise InvalidError(f'{op}: {len(tpbs)} tpbs, the program reads tpb {need - 1}')
    for j in prog._ops:
        tpb = tpbs[j]
        if validate_tpb(tpb) is not dev:
            raise DeviceMismatchError(f'{op}: tpbs[{j}] is not on the primal\'s device')
        if len(tpb) != ndim:
            raise ShapeError(f'{op}: tpbs[{j}]: {len(tpb)} dims, the primal has {ndim}')
    j0 = prog._ops[0]
    for d in range(ndim):
        b0 = tpbs[j0][d]
        for j in prog._ops:
            b = tpbs[j][d]
            if b.pieces.shape[:2] != b0.pieces.shape[:2]:
                raise ShapeError(f'{op}: tpbs[{j}][{d}]: (coef_period, order) '
                                 f'{b.pieces.shape[:2]} != tpbs[{j0}][{d}]\'s '
                                 f'{b0.pieces.shape[:2]}: the tpbs share their addressing')
            if b.stride != b0.stride or b.table is not b0.table:
                raise InvalidError(f'{op}: tpbs[{j}][{d}]: stride / table differ from '
                                   f'tpbs[{j0}][{d}]\'s: the tpbs share their addressing '
                                   '(pass the same table tensor, or None for each)')
    return tpbs


def _merge_tables(tpbs, field, ops):
    """Per dim, whether two taps of a sample can share a coefficient, as
    readers of the bases' tables (a nonlinear tap's merge mask); validation
    proper happens under the lock."""
    try:
        tpb = list(list(tpbs)[ops[0]])
        ext = field.shape[:len(tpb)]
        return [_TableRead(b, int(e)) for b, e in zip(tpb, ext)]
    except (TypeError, AttributeError, IndexError):
        return []


class _TableRead:
    """A basis's table rows mod the extent, read back when the table changes
    (an identity table clashes exactly when the order passes the extent)."""
    _cache: dict = {}

    __slots__ = ('t', 'order', 'ext')

    def __init__(self, b, ext: int):
        self.t, self.order, self.ext = b.table, b.pieces.shape[1], ext

    def key(self):
        t = self.t
        return (0, self.order, self.ext) if t is None else (t.uid, t.version, self.ext)

    def read(self) -> None:
        t = self.t
        if self.key() in _TableRead._cache:
            return
        if t is None:
            clash = self.order > self.ext
        elif not isinstance(t, Tensor) or not t.alive:
            return
        else:
            rows = np.mod(t.device._read(t, _capture_ok=True).astype(np.int64), self.ext)
            clash = any(len(set(r)) < len(r) for r in rows)
        if len(_TableRead._cache) > 256:
            _TableRead._cache.clear()
        _TableRead._cache[self.key()] = bool(clash)

    def clash(self):
        return _TableRead._cache.get(self.key())


def _scalars(prog, k, at, outs, op: str):
    if prog.names:
        if k is None:
            raise InvalidError(f'{op}: the program reads scalars {list(prog.names)}: pass k '
                               '(a float32 tensor) and at')
        if not isinstance(k, Tensor):
            raise InvalidError(f'{op}: k is a {type(k).__name__}, expected gsvk.Tensor')
        if k.dtype != _F32:
            raise InvalidError(f'{op}: k: dtype {k.dtype}, expected float32')
        if any(t is k for t in outs):
            raise InvalidError(f'{op}: k must not be an output')
        at = {} if at is None else dict(at)
        if set(at) != set(prog.names):
            raise InvalidError(f'{op}: at names {list(at)}, the program\'s scalars are '
                               f'{list(prog.names)}')
        size = k.nbytes // 4
        kmap = []
        for nm in prog.names:
            s = at[nm]
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) \
                    or not 0 <= s < size:
                raise InvalidError(f'{op}: at[{nm!r}] = {s!r}: an element of k (0 to {size - 1})')
            kmap.append(int(s))
        return tuple(kmap)
    if k is not None or at:
        raise InvalidError(f'{op}: the program reads no scalars (k=() at construction); pass '
                           'no k or at')
    return ()


def _call(prog, kind, tpbs, x, field, outs, ins, k, at, shared, accumulate, tables=None,
          masked: str | None = None):
    """Validate, prepare (cached) and queue one call. False when a table a
    nonlinear tap's merge depends on changed since it was read: read again;
    'zero' when a scatter with no samples must clear out (a transfer: the
    caller does it, outside the device lock)."""
    op = 'Gather' if kind == 'gather' else 'Scatter'
    if not isinstance(x, Tensor):
        raise InvalidError(f'{op}: x: expected gsvk.Tensor, got {type(x).__name__}')
    mask_zero = masked != 'keep'
    dev = x.device
    with dev._lock:
        epoch = dev._free_epoch                  # before the liveness checks
        for name, t in (('x', x), ('primal' if kind == 'gather' else 'out', field)):
            if not isinstance(t, Tensor):
                raise InvalidError(f'{op}: {name}: expected gsvk.Tensor, got {type(t).__name__}')
        tensors = [x, field] + list(outs) + list(ins) + ([k] if isinstance(k, Tensor) else [])
        for t in tensors:
            if t.device is not dev:
                raise DeviceMismatchError(f'{op}: tensors on devices {dev.index} and '
                                          f'{t.device.index}')
            if not t.alive:
                raise InvalidError(f'{op}: a tensor has been freed')
        if x.dtype != ENCODED:
            raise InvalidError(f'{op}: x: dtype {x.dtype}, expected gsvk.ENCODED')
        fname = 'primal' if kind == 'gather' else 'out'
        if field.dtype != _F32:
            raise InvalidError(f'{op}: {fname}: dtype {field.dtype}, expected float32')
        ndim = field.ndim - 1
        if ndim < 1:
            raise ShapeError(f'{op}: {fname}: shape {field.shape}, expected (*extents, channels)')
        if ndim > MAX_NDIM:
            raise ShapeError(f'{op}: {ndim} dims, at most {MAX_NDIM}')
        C = field.shape[-1]
        if C == 0 or C % prog.K:
            raise ShapeError(f'{op}: {fname} has {C} channels, not a multiple of the '
                             f'program\'s {prog.K} components')
        B = C // prog.K                                  # groups
        if x.ndim != 2 or x.shape[1] != ndim:
            raise ShapeError(f'{op}: x: shape {x.shape}, expected (n, {ndim})')
        n = x.shape[0]
        if len(ins) != prog.n_in:
            raise InvalidError(f'{op}: {len(ins)} inputs, the program takes {prog.n_in}')
        if isinstance(shared, (str, bytes)) or not hasattr(shared, '__iter__'):
            raise InvalidError(f'{op}: shared is a list of input indices')
        shared = list(shared)
        for i in shared:
            if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) \
                    or not 0 <= i < len(ins):
                raise InvalidError(f'{op}: shared[...] = {i!r}: an index into ins')
        # An input is per group, (n, B w), unless shared by the groups, (n, w).
        widths, grouped = [], 0
        for i, t in enumerate(ins):
            if t.dtype != _F32 or t.ndim != 2 or t.shape[0] != n:
                raise ShapeError(f'{op}: ins[{i}]: {t.shape} {t.dtype}, expected ({n}, width) '
                                 'float32')
            if i in shared:
                w = t.shape[1]
            else:
                grouped |= 1 << i
                if t.shape[1] % B:
                    raise ShapeError(f'{op}: ins[{i}] has {t.shape[1]} columns, not a multiple '
                                     f'of the {B} groups (or mark it shared)')
                w = t.shape[1] // B
            if w < max(prog.in_cols[i], 1):
                raise ShapeError(f'{op}: ins[{i}] has {w} columns a group, the program reads '
                                 f'column {prog.in_cols[i] - 1}')
            widths.append(w)
        for o, t in enumerate(outs):
            if t.dtype != _F32 or t.shape != (n, B * prog.widths[o]):
                raise ShapeError(f'{op}: outs[{o}]: {t.shape} {t.dtype}, expected '
                                 f'({n}, {B * prog.widths[o]}) float32 ({B} groups of '
                                 f'{prog.widths[o]})')
            _writable(t, op)
            if t.aliases(field) or t.aliases(x):
                raise InvalidError(f'{op}: outs[{o}] is the primal or x')
            # An output that is an input: each (sample, group) row is read
            # before it is written, so the input must have the output's
            # layout and be read per group (a shared row is every group's).
            for i, u in enumerate(ins):
                if t.aliases(u) and not (t.shape == u.shape and (
                        B == 1 or (i not in shared and widths[i] == prog.widths[o]))):
                    raise InvalidError(
                        f'{op}: outs[{o}] overlaps ins[{i}]: an output can be an input only '
                        'with its shape, read per group (not shared), so that each row is '
                        'read before it is written')
        if len(outs) == 2 and outs[0].aliases(outs[1]):
            raise InvalidError(f'{op}: the two outputs are one tensor')
        if kind == 'scatter':
            _writable(field, op)
            if any(field.aliases(t) for t in ins) or field.aliases(x):
                raise InvalidError(f'{op}: out is an input or x')
        kmap = _scalars(prog, k, at, outs + ([field] if kind == 'scatter' else []), op)
        if prog.names and kind == 'scatter' and field.aliases(k):
            raise InvalidError(f'{op}: k must not be out')
        for t in tensors:
            if t.nbytes > dev.max_ssbo_bytes:
                raise InvalidError(f'{op}: a tensor exceeds maxStorageBufferRange')
        tpbs = _check_tpbs(prog, tpbs, ndim, dev, op)
        merge = 0
        if tables is not None:
            clashes = [t.clash() for t in tables]
            if any(c is None for c in clashes) or len(tables) != ndim:
                return False                         # changed since read: read again
            perm = _perm(tpbs, prog._ops[0], ndim)
            merge = sum(int(clashes[d]) << i for i, d in enumerate(perm))
        if n == 0:
            return 'zero' if kind == 'scatter' and not accumulate else True
        kern = kernel_for(dev)
        pk = prog_kernel_for(kern)
        key = (prog._uid, kind, tuple(tuple((b.pieces.uid, _table_uid(b), b.stride)
                                            for b in tpbs[j]) for j in prog._ops),
               x.uid, field.uid, tuple(t.uid for t in ins), tuple(t.uid for t in outs),
               k.uid if isinstance(k, Tensor) else 0, kmap, bool(accumulate), merge, grouped,
               bool(mask_zero))
        # This path validates every tensor, so a cached prep (keyed on uids,
        # which are never reused) is for live tensors.
        prep = pk.preps.get(key)
        if prep is None:
            prep = _prepare(prog, kind, kern, pk, tpbs, x, field, widths, grouped, kmap, merge,
                            mask_zero)
            if len(pk.preps) >= PREP_CACHE_MAX:
                pk.preps.clear()
            pk.preps[key] = prep
        if tables is None:                      # the next identical call: _fast
            ck = _call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked)
            if len(pk.calls) >= PREP_CACHE_MAX:
                pk.calls.clear()
            pk.calls[ck] = [prep, epoch]
        if tables is not None and dev.capturing:
            dev.current_capture._check(('merge', prog._uid, tuple(t.key()[:1] for t in tables)),
                                      *_merge_check(tables, merge, perm))
        _run(prep, kind, kern, pk, tpbs, x, field, ins, outs, k, accumulate)
    return True


def _table_uid(b) -> int:
    """A basis's table in a cache key: its uid, 0 for the identity (the
    order, which fixes it, is in the pieces' shape)."""
    return 0 if b.table is None else b.table.uid


def _call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked):
    """A call's identity as passed: the program, the tensors' uids (never
    reused), the arguments as given, then the tpbs' (piece, table, stride)
    per op and dim (the one variable-length part, last)."""
    return (prog._uid, x.uid, field.uid, 0 if k is None else k.uid, accumulate, masked,
            tuple([t.uid for t in ins]), tuple([t.uid for t in outs]),
            tuple(at.items()) if at else None, tuple(shared) if shared else None,
            *[(b.pieces.uid, _table_uid(b), b.stride) for j in prog._ops for b in tpbs[j]])


_SEQ = (list, tuple)


def _fast(prog, kind, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked,
          written) -> bool:
    """Run a call validated before with the same tensors and arguments
    (ProgKernel.calls): directly while
    nothing on the device has been freed since, else once its tensors are
    found alive. False when it is not such a call: the caller validates
    (and reports). Not for a nonlinear tap, whose merge reads the tables."""
    try:
        if type(ins) not in _SEQ or type(outs) not in _SEQ or type(shared) not in _SEQ:
            return False                        # (an iterator is read once, by validation)
        ck = _call_key(prog, tpbs, x, field, outs, ins, k, at, shared, accumulate, masked)
        dev = x.device
        kern = dev._kernel
        ent = kern.prog.calls.get(ck)
    except (AttributeError, TypeError, IndexError, KeyError):
        return False
    if ent is None:
        return False
    with dev._lock:
        if dev._kernel is not kern:              # released meanwhile
            return False
        epoch = dev._free_epoch
        if ent[1] != epoch:
            if not _alive(prog, tpbs, x, field, outs, ins, k):
                return False
            ent[1] = epoch
        for t in written:
            if t.read_only:
                return False
        _run(ent[0], kind, kern, kern.prog, tpbs, x, field, ins, outs, k, accumulate)
    return True


def _alive(prog, tpbs, x, field, outs, ins, k) -> bool:
    for t in (x, field, *outs, *ins):
        if not t.alive:
            return False
    if k is not None and not k.alive:
        return False
    for j in prog._ops:
        for b in tpbs[j]:
            if not (b.pieces.alive and (b.table is None or b.table.alive)):
                return False
    return True


def _merge_check(tables, mask, perm):
    """A capture's replay check of a nonlinear tap's merge: read the tables
    back (outside the device lock) if they changed, then (under it) the mask
    must be the recorded one."""
    def prepare():
        for t in tables:
            t.read()

    def verify() -> bool:
        clashes = [t.clash() for t in tables]
        if any(c is None for c in clashes):
            return False
        if sum(int(clashes[d]) << i for i, d in enumerate(perm)) != mask:
            raise InvalidError('capture: a table changed which taps of a sample can share a '
                               'coefficient, so the scatter would record another pipeline; '
                               'capture again')
        return True
    return prepare, verify


def _perm(tpbs, j0: int, ndim: int) -> list:
    """Shader dims: descending order of basis order (TUNING §2.6)."""
    return sorted(range(ndim), key=lambda d: -tpbs[j0][d].pieces.shape[1])


# ---- planning and recording -------------------------------------------------------------------

class _Prep:
    """A call's derived state. No tensor references: ``parts`` names the
    concat's sources as (tpb, dim, 'pieces' | 'table', byte offset), taken
    from the call's tpbs when it runs."""
    __slots__ = ('uid', 'pipe', 'meta', 'pmeta', 'parts', 'concat_key', 'concat_bytes',
                 'coefs_bytes', 'table_base', 'table_bytes', 'groups', 'queue', 'variant',
                 'direct')


#: Accumulator floats a lane may hold for the gather's jets (TILE_K x
#: register groups x jet) or the general scatter's G and tap values: the
#: largest register tier of one-float channels, 16 at TILE_K 2.
REG_BUDGET = 32


def _tiers(prog, kind, B: int, ndim: int, cpu: bool) -> tuple:
    """(chunk, register tier) in the module's unit: the gather's groups, the
    scatter's channels. With one component and a one-entry jet (or the linear
    one-tpb tap) the channel tiers exactly (knobs.channel_tier); a wider
    jet takes as many groups as the tier has channels' worth of
    accumulators, at least one; the general scatter's tap holds each
    register group's G, register tier only."""
    K = prog.K
    if kind == 'gather':
        J = len(prog.jet)
        mcc, reg = knobs.channel_tier(B * J, ndim, cpu)
        cg = max(1, mcc // J)
        rg = cg if reg >= mcc else reg // J
        return cg, rg
    if prog._tap_linear:
        mcc, reg = knobs.channel_tier(B * K, ndim, cpu)
        cg = max(1, mcc // K)
        rg = cg if reg >= mcc else reg // K
        return cg * K, rg * K
    env = knobs._max_cached_ch_env()
    cg = max(1, env // K) if env is not None else \
        max(1, min(B, REG_BUDGET // (prog._n_g + K)))
    return cg * K, cg * K


def _prepare(prog, kind, k, pk, tpbs, x, field, widths, grouped, kmap, merge,
             mask_zero) -> _Prep:
    """Everything a call derives from its validated inputs: shader dims
    (descending order, order-1 dims last and folded), variants, the
    coefficient and table concat, the metas, the channel tiers, combo split,
    dim-0 cache, staged store, grid, chunk queue and residency, and the
    specialisation."""
    dev = k.dev
    ndim, C = field.ndim - 1, field.shape[-1]
    K = prog.K
    B = C // K
    n = x.shape[0]
    adjoint = kind == 'scatter'
    cpu = dev.type == 'cpu'
    ops = prog._ops
    opmap = {j: i for i, j in enumerate(ops)}
    jet = [(opmap[j], c) for j, c in prog.jet]
    perm = _perm(tpbs, ops[0], ndim)
    variants, opvar, vdeg = [], [[0] * ndim for _ in ops], []
    for i, d in enumerate(perm):
        vs = []
        for oi, j in enumerate(ops):
            c = tpbs[j][d].pieces
            for v, cv in enumerate(vs):
                if cv is c:
                    break
            else:
                v = len(vs)
                vs.append(c)
            opvar[oi][i] = v
        if len(vs) > PROG_MAX_VAR:
            raise InvalidError(f'{kind}: dim {d} has {len(vs)} distinct pieces among the tpbs, '
                               f'more than {PROG_MAX_VAR}')
        variants.append(vs)
        vdeg.append([c.shape[2] for c in vs])
    b0 = tpbs[ops[0]]
    orders = [b0[d].pieces.shape[1] for d in perm]
    combos = math.prod(orders)
    if combos > INT32_MAX:
        raise InvalidError(f'{kind}: Π(order) = {combos} > INT32_MAX')
    # Dims with order > 1 come first after the sort; the order-1 dims after
    # them fold into a per-op tail as a sample loads (SPEC_NACT).
    nact = max(1, sum(1 for o in orders if o > 1))

    # Coefficient / table concat: every variant of every dim, then the tables.
    pmeta = np.zeros(pk.meta_ints - pk.pmeta_off // 4, np.int32)
    parts, srcs, nc = [], [], 0
    for i, vs in enumerate(variants):
        d = perm[i]
        for v, c in enumerate(vs):
            pmeta[i * PROG_MAX_VAR + v] = nc
            pmeta[PROG_META_DEGP1 + i * PROG_MAX_VAR + v] = c.shape[2]
            j = next(ops[oi] for oi in range(len(ops)) if opvar[oi][i] == v)
            parts.append((c, 4 * nc))
            srcs.append((j, d, 'pieces', 4 * nc))
            nc += c.nbytes // 4
    pmeta[PROG_META_TOTAL] = nc
    pmeta[PROG_META_KMAP:PROG_META_KMAP + len(kmap)] = kmap
    table_base = -(-4 * nc // k.ssbo_align) * k.ssbo_align
    table_offs, nt = [], 0
    tables = [table_of(b, dev) for b in b0]
    for d in perm:
        tb = tables[d]
        table_offs.append(nt)
        parts.append((tb, table_base + 4 * nt))
        srcs.append((ops[0], d, 'table', table_base + 4 * nt))
        nt += tb.nbytes // 4
    p = _Prep()
    p.uid = next(_uids)
    p.parts, p.pmeta = srcs, pmeta
    p.concat_key = ('prog', tuple(t.uid for t, _ in parts))
    p.concat_bytes = table_base + 4 * nt
    p.coefs_bytes, p.table_base, p.table_bytes = 4 * nc, table_base, 4 * nt
    # One piece and one table (1D, one variant): bound as they are, with no
    # concat. (tpb, dim) of each.
    p.direct = (srcs[0][0], srcs[0][1], srcs[1][0], srcs[1][1]) if len(srcs) == 2 else None
    if p.concat_bytes > dev.max_ssbo_bytes:
        raise InvalidError(f'{kind}: coefficients and tables exceed maxStorageBufferRange')

    meta = np.zeros(WALK_META_INTS, np.int32)
    meta[0], meta[1], meta[2], meta[3] = n, C, combos, int(adjoint)
    for i, d in enumerate(perm):
        b = b0[d]
        meta[_AM['coef_period']][i] = b.pieces.shape[0]
        meta[_AM['order']][i] = orders[i]
        meta[_AM['degp1']][i] = vdeg[i][0]
        meta[_AM['stride']][i] = b.stride
        meta[_AM['table_period']][i] = tables[d].shape[0]
        meta[_AM['primal_extent']][i] = field.shape[d]
        meta[_AM['pstride']][i] = field.strides[d]
        meta[_AM['coef_offset']][i] = pmeta[i * PROG_MAX_VAR]
        meta[_AM['table_offset']][i] = table_offs[i]
    p.meta = meta

    # Channel tiers (the gather's in groups, the scatter's in channels).
    mcc, reg = _tiers(prog, kind, B, ndim, cpu)
    unit = len(jet) if kind == 'gather' else 1           # floats a tier slot holds
    J = len(jet)
    smem_floats = knobs.smem_floats_for_call(nc, k.max_smem_floats_per_wg)
    wg = knobs.wg_size_value(ndim, adjoint, reg >= mcc)
    spc = n / max(1, math.prod(field.shape[:ndim]))
    if adjoint:
        cluster_add = knobs.cluster_add_env_decision(C)
        if cluster_add is None:
            # From the samples' measured order (docs/ORDER.md §4.1).
            pairs, changes, _, _ = k._order_stats(b0, x, field, ())
            cluster_add = knobs.cluster_add_default(C, changes / pairs if pairs else 1.0,
                                                    pk.group_reduce, k.subgroup_size)
        if not pk.cluster_add_ok:
            cluster_add = 0
        tk = knobs.tile_k_value(ndim, bool(cluster_add) and pk.group_reduce, C, spc,
                                2 * k.subgroup_size)
        # The general tap's G and values per register group: K 1 past the budget.
        if not prog._tap_linear and knobs._tile_k_env() is None \
                and tk * (mcc // K) * (prog._n_g + K) > REG_BUDGET:
            tk = 1
    else:
        cluster_add = 0
        tk = knobs.tile_k_value(ndim, False, C, spc, 2 * k.subgroup_size)
        if knobs._tile_k_env() is None and tk * max(reg, 1) * J > REG_BUDGET:
            tk = 1
    periods = {t.shape[0] for t in tables}
    strides = {b.stride for b in b0}
    out_cols = B * prog.widths[0] if kind == 'gather' else C
    coalesce = knobs.coalesce_dual(out_cols, ndim, adjoint, mcc, reg, cpu)
    cs0, cs1 = knobs.combo_split(ndim, adjoint, n, orders, tk, wg, mcc, reg, cpu)
    npre = len(prog._pre) if kind == 'gather' else 0
    if kind == 'gather' and (coalesce or cs0 * cs1 > 1):
        # The staging tile holds a row of every group's jet a lane; acc_smem's
        # one float and s_queue_next besides (_check_resources).
        stage = tk * wg * (mcc * J + 1)
        if 4 * (smem_floats + stage + 2) > k.max_smem_bytes:
            coalesce, cs0, cs1 = 0, 1, 1
    nvar0 = len(vdeg[0])
    dim0 = knobs.dim0_cache(ndim, orders[0], cs0, tk, adjoint, mcc * unit)
    if dim0 and nvar0 * dim0 * tk > knobs.DIM0_CACHE_MAX:
        dim0 = 0
    chunk = wg // (cs0 * cs1) * tk
    n_chunks = -(-n // chunk)
    group_x = min(n_chunks, knobs.max_workgroups(k.max_group_x))
    if adjoint:
        cap = k._adjoint_cap(b0, x, field, wg, chunk, combos, C, bool(cluster_add))
    else:
        cap = (knobs.residency_override() or 0) * max(0, dev.sm_count)
    if cap:
        group_x = min(group_x, cap)
    units = B if kind == 'gather' else C
    group_y = min(knobs.chunk_split(units, mcc, group_x, cpu), k.max_group_y, QUEUE_ROWS)
    if cap:
        group_x = max(1, min(group_x, cap // group_y))
    queue = int(bool(cap) and group_x < n_chunks)

    v = dict(ndim=ndim, max_cached_ch=mcc, max_register_ch=reg, tile_k=tk, wg_size=wg,
             smem_floats=smem_floats,
             table_period=periods.pop() if len(periods) == 1 else 0,
             stride=strides.pop() if len(strides) == 1 else INT32_MAX,
             identity_mask=pack_identity_mask(b0[d].table is None for d in perm),
             dim0_cache=dim0, nact=nact, queue=queue,
             **pack_x_col(perm),
             coalesce_dual=coalesce, combo_split0=cs0, combo_split1=cs1,
             cluster_add=cluster_add, runs=0, sg_full=0,
             prog_k=K, prog_nops=len(ops), prog_jet=max(J, 1),
             prog_ng=getattr(prog, '_n_g', 1), prog_nk=len(kmap),
             prog_nout0=prog.widths[0] if kind == 'gather' else 1,
             prog_nout1=(prog.widths[1] if len(prog.widths) > 1 else 0) if kind == 'gather'
             else 0,
             prog_nin0=(widths + [1, 1, 1])[0], prog_nin1=(widths + [1, 1, 1])[1],
             prog_nin2=(widths + [1, 1, 1])[2], prog_grouped=grouped,
             prog_merge=merge if adjoint else 0,
             prog_tap_linear=int(adjoint and prog._tap_linear),
             prog_mask_zero=int(mask_zero), prog_npre=npre,
             **pack_prog_tables(opvar, vdeg, jet))
    if adjoint:
        v['sg_full'] = knobs.full_subgroups(wg, k.subgroup_size, cluster_add, pk.group_reduce)
        v['runs'] = knobs.runs_scatter(cluster_add, pk.group_reduce, tk, spc, k.subgroup_size)
    _check_resources(k, v, unit, kind)
    p.variant = v
    p.pipe = prog._slot(pk).get(tuple(v[f] for f in PROG_SPEC_FIELDS))
    p.groups = (group_x, group_y)
    p.queue = bool(queue)
    return p


def _check_resources(k, v: dict, unit: int, kind: str) -> None:
    """A variant must fit the device's workgroup and shared-memory limits
    (knob overrides can exceed them, and the driver then fails or hangs)."""
    wg = v['wg_size']
    if wg > min(k.max_wg_invocations, k.max_wg_size_x):
        raise InvalidError(f'{kind}: WG_SIZE={wg} exceeds the device limit '
                           f'{min(k.max_wg_invocations, k.max_wg_size_x)}')
    # The module's shared declarations: smem, acc_smem, the gather's stage
    # (one float unless staged; the scatter has none) and s_queue_next.
    smem_slots = v['max_cached_ch'] - v['max_register_ch']
    acc = v['tile_k'] * smem_slots * unit * wg if smem_slots > 0 else 1
    if kind == 'gather':
        staged = (v['coalesce_dual'] or v['combo_split0'] * v['combo_split1'] > 1) \
            and smem_slots <= 0
        stage = v['tile_k'] * wg * (v['max_cached_ch'] * unit + 1) if staged else 1
    else:
        stage = 0
    need = 4 * (v['smem_floats'] + acc + stage + 1)
    if need > k.max_smem_bytes:
        raise InvalidError(f'{kind}: the variant needs {need} bytes of shared memory, the '
                           f'device has {k.max_smem_bytes} (TILE_K={v["tile_k"]}, '
                           f'WG_SIZE={wg}, MAX_CACHED_CH={v["max_cached_ch"]}, '
                           f'MAX_REGISTER_CH={v["max_register_ch"]}); lower the '
                           'GSVK_* overrides')


def _run(p: _Prep, kind, k, pk, tpbs, x, field, ins, outs, kt, accumulate) -> None:
    """Refresh the concat buffer, replay or record the call, submit."""
    dev = k.dev
    op = 'Gather' if kind == 'gather' else 'Scatter'
    capturing = getattr(dev._tls, 'capture', None) is not None
    # GPU timestamps around the recording when the kernel takes them
    # (Kernel.timestamps: GSVK_DEBUG, or a bench).
    do_ts = k.timestamps and not capturing
    if p.direct is not None:
        j, d, jt, dt = p.direct
        cb, tb = tpbs[j][d].pieces, table_of(tpbs[jt][dt], dev)
        srcs = (cb, tb)
        key = (p.uid, do_ts)
    else:
        parts = [(tpbs[j][d].pieces if what == 'pieces' else table_of(tpbs[j][d], dev), off)
                 for j, d, what, off in p.parts]
        c = k._concat_for(p.concat_key, parts, p.concat_bytes, op)
        srcs = [t for t, _ in parts]
        key = (p.uid, c.id, do_ts)
    pk.last_prep = p
    adjoint = kind == 'scatter'
    fill = adjoint and not accumulate
    uses = ([x, field, *ins, *outs, *srcs] + ([kt] if kt is not None else [])
            if capturing else ())             # a capture records what the call reads
    slot, hit = k._claim(pk.ring, pk.index, key, op, uses)
    if not hit:
        mv = slot.meta_view
        mv[:WALK_META_INTS] = p.meta
        off = pk.pmeta_off // 4
        mv[off:off + len(p.pmeta)] = p.pmeta
        items = slot.dbi_items
        dummy = x.buffer
        if adjoint:
            bound = {0: x, 1: field, 6: ins[0] if len(ins) > 0 else None,
                     9: ins[1] if len(ins) > 1 else None, 2: ins[2] if len(ins) > 2 else None}
        else:
            bound = {0: x, 1: field, 2: outs[0], 10: outs[1] if len(outs) > 1 else None,
                     6: ins[0] if len(ins) > 0 else None, 9: ins[1] if len(ins) > 1 else None,
                     11: ins[2] if len(ins) > 2 else None}
        bound[7] = kt
        for b in (0, 1, 2, 6, 7, 9, 10, 11):
            t = bound.get(b)
            items[b].buffer, items[b].offset, items[b].range = \
                (t.buffer if t is not None else dummy), 0, _WHOLE
        if p.direct is not None:
            items[3].buffer, items[3].offset, items[3].range = cb.buffer, 0, _WHOLE
            items[4].buffer, items[4].offset, items[4].range = tb.buffer, 0, _WHOLE
        else:
            items[3].buffer, items[3].offset, items[3].range = c.buf, 0, max(p.coefs_bytes, 4)
            items[4].buffer, items[4].offset, items[4].range = c.buf, p.table_base, \
                max(p.table_bytes, 4)
        items[8].buffer, items[8].offset, items[8].range = \
            slot.meta_ubo, slot.meta_offset + pk.pmeta_off, 4 * len(p.pmeta)
        q = items[PROG_QUEUE_BINDING]
        q.buffer, q.offset, q.range = k.chunk_queue.buf, 0, _WHOLE
        cmd = slot.cmd
        flags = slot.begin(op)
        ts_lo = 2 * slot.index
        if do_ts:
            _vkCmdResetQueryPool(cmd, k.query_pool, ts_lo, 2)
            _vkCmdWriteTimestamp(cmd, _ST_TOP, k.query_pool, ts_lo)
        if p.queue:
            _barrier(cmd, _ST_COMPUTE, _ST_TRANSFER, _MB_C2TC)
            _vkCmdFillBuffer(cmd, k.chunk_queue.buf, 0, 4 * p.groups[1], 0)
        if fill:
            _vkCmdFillBuffer(cmd, field.buffer, 0, field.nbytes, 0)
        if fill or p.queue:
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe)
        k.push_descriptor(cmd, _COMPUTE, pk.layout.pll, 0, len(_PROG_BINDINGS), slot.writes)
        _vkCmdDispatch(cmd, p.groups[0], p.groups[1], 1)
        if do_ts:
            _vkCmdWriteTimestamp(cmd, _ST_BOTTOM, k.query_pool, ts_lo + 1)
        slot.end(op, dev._uma)
        k._commit(slot, pk.index, key, flags)
    if adjoint:
        _bump(field)
    else:
        for t in outs:
            _bump(t)
    slot.submit(op, wait=not knobs.async_dispatch())
    if do_ts:                  # read when the slot is reclaimed, or by wait_idle
        slot.ts_pending = (adjoint, field.ndim - 1, x.shape[0])
