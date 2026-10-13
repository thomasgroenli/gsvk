"""gsvk.Gather and gsvk.Scatter: programmable gather and scatter through tpbs
(docs/CORE.md §3.1).

    g = gsvk.Gather(fn, components=4, k=('nu',))
    g(tpbs, x, primal, outs, ins=(), k=S, at={'nu': 0})
    # per sample s:  E[j][c] = (A_j primal[..., c])(x_s)          c < K
    #                outs[o][s] = fn(E, *[t[s] for t in ins], k)[o]

    s = gsvk.Scatter(fn, components=4, tap=None, k=())
    s(tpbs, x, out, ins=(), k=S, at={}, accumulate=True)
    # per sample s:  G = fn(*[t[s] for t in ins], k)
    # per tap i:     out[i, c] += tap(G, w, k)[c]                  w[j]: tpb j's weight
    #                default tap (G a dict {(j, c): value}): sum_j G[(j, c)] * w[j]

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
for each group. This version runs B = 1 (the primal has K channels) and
ndim <= 8; the API is the one B > 1 will take (CORE.md §7, phase 2).

- **tpbs** share their addressing in every dim (order, coef_period,
  stride, the same table tensor) and may differ in their pieces; one walk
  over the stencil serves them all. They are passed per call, as for
  gsvk.apply.
- **Per-sample tensors:** up to 3 inputs and (Gather) 2 outputs, float32
  ``(n, width)`` with rows in x's order. A Gather returns one list of
  values (one output) or a tuple of two lists (two outputs).
- **Masking:** a sample with a NaN fraction in x is masked: its output
  rows are written as zeros, and the scatter skips it.
- **Taps that share a coefficient:** when the tap is not linear in w, taps
  of one sample that address one coefficient reach it as one tap with their
  summed weight (dims where the tables can map two taps to one coefficient,
  read from the tables and checked again when they change). A linear tap,
  the default included, needs no merging.

Limits: ndim <= 8, B = 1, K <= 16; per program <= 16 tpbs, <= 4 distinct
pieces per dim, degp1 <= 15, a jet of <= 64 (tpb, component) entries, a G
of <= 128 values, <= 16 scalars, tapes of <= 512 instructions; the order
of the highest-order dim <= 16. Needs VK_KHR_push_descriptor.
"""

from __future__ import annotations

import inspect
import itertools
import math
import weakref

import numpy as np

from . import knobs
from ._abi import (
    _AM,
    _FIT_BINDINGS,
    APPLY_META_INTS,
    FIT_MAX_CH,
    FIT_MAX_JET,
    FIT_MAX_K,
    FIT_MAX_NDIM,
    FIT_MAX_OPS,
    FIT_MAX_ORDER0,
    FIT_MAX_VAR,
    FIT_META_KMAP,
    FIT_META_TOTAL,
    FIT_SPEC_FIELDS,
    INT32_MAX,
    pack_degp1,
    pack_fit_tables,
    pack_identity_mask,
    pack_x_col,
)
from ._fitkernel import fit_kernel_for
from ._kernel import PREP_CACHE_MAX, kernel_for
from ._ring import (
    _COMPUTE,
    _MB_T2C_RW,
    _ST_COMPUTE,
    _ST_TRANSFER,
    _WHOLE,
    _barrier,
    _vkCmdBindPipeline,
    _vkCmdDispatch,
    _vkCmdFillBuffer,
)
from ._trace import _ARITH, MAX_G, OP_LDA, OP_LDE, Graph, Sym, Tape
from .device import Tensor, _bump, _writable
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, NdimError, ShapeError, UnsupportedError
from .validate import validate_tpb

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
        if j >= FIT_MAX_OPS:
            raise InvalidError(f'gather program: E[{j}]: at most {FIT_MAX_OPS} tpbs')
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
        if j >= FIT_MAX_OPS:
            raise InvalidError(f'tap program: w[{j}]: at most {FIT_MAX_OPS} tpbs')
        return Sym(self._g, self._g.node(('w', j)))


def _names(k, what: str) -> tuple:
    names = (k,) if isinstance(k, str) else tuple(k)
    for nm in names:
        if not isinstance(nm, str) or not nm.isidentifier() or nm.startswith('_'):
            raise InvalidError(f'{what}: scalar name {nm!r} is not an identifier')
    if len(set(names)) != len(names):
        raise InvalidError(f'{what}: scalar names {list(names)} repeat')
    if len(names) > FIT_MAX_K:
        raise InvalidError(f'{what}: {len(names)} scalars, at most {FIT_MAX_K}')
    return names


def _components(K, what: str) -> int:
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) \
            or not 1 <= K <= FIT_MAX_CH:
        raise InvalidError(f'{what}: components must be an int in 1..{FIT_MAX_CH}, not {K!r}')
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
        if len(self.jet) > FIT_MAX_JET:
            raise InvalidError(f'gather program: a jet of {len(self.jet)} (tpb, component) '
                               f'entries, at most {FIT_MAX_JET}')
        self.ops = sorted({j for j, _ in self.jet})
        self.in_cols = _in_cols(nodes, live, self.n_in)
        self.widths = [len(v) for v in groups]
        leafmap = {('E',) + e: (OP_LDE, i) for i, e in enumerate(self.jet)}
        self.tape = Tape(g, outs, 'gather', leafmap)
        self._uid = next(_uids)
        self._slots = weakref.WeakKeyDictionary()   # FitKernel -> its pipeline slot

    def __repr__(self):
        return (f'<gsvk.Gather K={self.K} jet {len(self.jet)}, {self.n_in} in, '
                f'out {self.widths}, k={list(self.names)}: {len(self.tape.instrs)} instructions>')

    def _slot(self, fk):
        s = self._slots.get(fk)
        if s is None:
            s = self._slots[fk] = fk.program('fwd', fwd=(self.tape.instrs, self.tape.literals))
        return s

    def __call__(self, tpbs, x, primal, outs, ins=(), k=None, at=None, shared=()) -> None:
        """outs[o][s] = output o of the program at sample s (zeros for a
        masked sample). Returns once the work is queued."""
        outs, ins = _tensors(outs, 'outs', 'Gather'), _tensors(ins, 'ins', 'Gather')
        if len(outs) != len(self.widths):
            raise InvalidError(f'Gather: {len(outs)} outputs, the program writes '
                               f'{len(self.widths)}')
        _call(self, 'gather', tpbs, x, primal, outs, ins, k, at, shared, True)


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
                if j >= FIT_MAX_OPS:
                    raise InvalidError(f'scatter program: key {key}: at most {FIT_MAX_OPS} tpbs')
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
        self.ops = sorted({tg.nodes[i][1] for i in tlive if tg.nodes[i][0] == 'w'})
        if not self.ops:
            raise InvalidError('tap program: the values read no w[j] (no tpb is scattered '
                               'through)')
        self.linear = _linear_in_w(tg.nodes, dn)
        touts = [('sts', c, i) for c, i in enumerate(dn) if tg.litval(i) != 0.0]
        self.n_g = len(vals)
        self.tape = Tape(g, gouts, 'scatter')
        opmap = {j: i for i, j in enumerate(self.ops)}
        self.tap_tape = Tape(tg, touts, 'tap', {('w', j): (OP_LDA, opmap[j]) for j in self.ops})
        self.jet = []
        self._uid = next(_uids)
        self._slots = weakref.WeakKeyDictionary()

    def __repr__(self):
        return (f'<gsvk.Scatter K={self.K} G {self.n_g}, tpbs {self.ops}, {self.n_in} in, '
                f'k={list(self.names)}, {"linear" if self.linear else "nonlinear"} tap: '
                f'{len(self.tape.instrs)} + {len(self.tap_tape.instrs)} instructions>')

    def _slot(self, fk):
        s = self._slots.get(fk)
        if s is None:
            s = self._slots[fk] = fk.program(
                'adj', adj=(self.tape.instrs, self.tape.literals),
                tap_tape=(self.tap_tape.instrs, self.tap_tape.literals))
        return s

    def __call__(self, tpbs, x, out, ins=(), k=None, at=None, accumulate=True,
                 shared=()) -> None:
        """out[i, c] (+)= the program's taps (module docstring). Returns once
        the work is queued."""
        ins = _tensors(ins, 'ins', 'Scatter')
        tables = None
        while True:
            if not self.linear:
                # Which dims can map two taps of a sample to one coefficient:
                # read from the tables (a transfer: outside the device lock).
                tables = _merge_tables(tpbs, out, self.ops)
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
    need = max(prog.ops) + 1
    if len(tpbs) < need:
        raise InvalidError(f'{op}: {len(tpbs)} tpbs, the program reads tpb {need - 1}')
    for j in prog.ops:
        tpb = tpbs[j]
        if validate_tpb(tpb) is not dev:
            raise DeviceMismatchError(f'{op}: tpbs[{j}] is not on the primal\'s device')
        if len(tpb) != ndim:
            raise NdimError(f'{op}: tpbs[{j}]: {len(tpb)} dims, the primal has {ndim}')
    j0 = prog.ops[0]
    for d in range(ndim):
        b0 = tpbs[j0][d]
        for j in prog.ops:
            b = tpbs[j][d]
            if b.coefficients.shape[:2] != b0.coefficients.shape[:2]:
                raise ShapeError(f'{op}: tpbs[{j}][{d}]: (coef_period, order) '
                                 f'{b.coefficients.shape[:2]} != tpbs[{j0}][{d}]\'s '
                                 f'{b0.coefficients.shape[:2]}: the tpbs share their addressing')
            if b.stride != b0.stride or b.table is not b0.table:
                raise InvalidError(f'{op}: tpbs[{j}][{d}]: stride / table differ from '
                                   f'tpbs[{j0}][{d}]\'s: the tpbs share their addressing '
                                   '(pass the same table tensor)')
            if b.coefficients.shape[2] > 15:
                raise InvalidError(f'{op}: tpbs[{j}][{d}]: degp1 {b.coefficients.shape[2]} > 15')
    return tpbs


def _merge_tables(tpbs, field, ops):
    """The tables a nonlinear tap's merge mask reads, as (table, extent)
    readers; validation proper happens under the lock."""
    try:
        tpb = list(list(tpbs)[ops[0]])
        ext = field.shape[:len(tpb)]
        return [_TableRead(b.table, int(e)) for b, e in zip(tpb, ext)]
    except (TypeError, AttributeError, IndexError):
        return []


class _TableRead:
    """A table's rows mod the extent, read back when the table changes."""
    _cache: dict = {}

    __slots__ = ('t', 'ext')

    def __init__(self, t, ext: int):
        self.t, self.ext = t, ext

    def key(self):
        return (self.t.uid, self.t.version, self.ext)

    def read(self) -> None:
        t = self.t
        if not isinstance(t, Tensor) or not t.alive or self.key() in _TableRead._cache:
            return
        if t.identity:
            clash = t.shape[1] > self.ext
        else:
            rows = np.mod(t.device.read(t, _capture_ok=True).astype(np.int64), self.ext)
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


def _call(prog, kind, tpbs, x, field, outs, ins, k, at, shared, accumulate, tables=None):
    """Validate, prepare (cached) and queue one call. False when a table a
    nonlinear tap's merge depends on changed since it was read: read again;
    'zero' when a scatter with no samples must clear out (a transfer: the
    caller does it, outside the device lock)."""
    op = 'Gather' if kind == 'gather' else 'Scatter'
    if not isinstance(x, Tensor):
        raise InvalidError(f'{op}: x: expected gsvk.Tensor, got {type(x).__name__}')
    dev = x.device
    with dev._lock:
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
            raise NdimError(f'{op}: {fname}: shape {field.shape}, expected (*extents, channels)')
        if ndim > FIT_MAX_NDIM:
            raise UnsupportedError(f'{op}: {ndim} dims: this version runs ndim <= '
                                   f'{FIT_MAX_NDIM} (docs/CORE.md §7, phase 2)')
        C = field.shape[-1]
        if C % prog.K:
            raise ShapeError(f'{op}: {fname} has {C} channels, not a multiple of the '
                             f'program\'s {prog.K} components')
        B = C // prog.K
        if B != 1:
            raise UnsupportedError(f'{op}: {B} groups of {prog.K} components: this version '
                                   'runs one (docs/CORE.md §7, phase 2)')
        if x.ndim != 2 or x.shape[1] != ndim:
            raise ShapeError(f'{op}: x: shape {x.shape}, expected (n, {ndim})')
        n = x.shape[0]
        if len(ins) != prog.n_in:
            raise InvalidError(f'{op}: {len(ins)} inputs, the program takes {prog.n_in}')
        for i, t in enumerate(ins):
            if t.dtype != _F32 or t.ndim != 2 or t.shape[0] != n:
                raise ShapeError(f'{op}: ins[{i}]: {t.shape} {t.dtype}, expected ({n}, width) '
                                 'float32')
            if t.shape[1] < max(prog.in_cols[i], 1):
                raise ShapeError(f'{op}: ins[{i}] has {t.shape[1]} columns, the program reads '
                                 f'column {prog.in_cols[i] - 1}')
        if isinstance(shared, (str, bytes)) or not hasattr(shared, '__iter__'):
            raise InvalidError(f'{op}: shared is a list of input indices')
        for s in shared:
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) \
                    or not 0 <= s < len(ins):
                raise InvalidError(f'{op}: shared[...] = {s!r}: an index into ins')
        for o, t in enumerate(outs):
            if t.dtype != _F32 or t.shape != (n, prog.widths[o]):
                raise ShapeError(f'{op}: outs[{o}]: {t.shape} {t.dtype}, expected '
                                 f'({n}, {prog.widths[o]}) float32')
            _writable(t, op)
            if t.aliases(field) or t.aliases(x):
                raise InvalidError(f'{op}: outs[{o}] is the primal or x')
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
            perm = _perm(tpbs, prog.ops[0], ndim)
            merge = sum(int(clashes[d]) << i for i, d in enumerate(perm))
        if n == 0:
            return 'zero' if kind == 'scatter' and not accumulate else True
        kern = kernel_for(dev)
        fk = fit_kernel_for(kern)
        key = (prog._uid, kind, tuple(tuple((b.coefficients.uid, b.table.uid, b.stride)
                                            for b in tpbs[j]) for j in prog.ops),
               x.uid, field.uid, tuple(t.uid for t in ins), tuple(t.uid for t in outs),
               k.uid if isinstance(k, Tensor) else 0, kmap, bool(accumulate), merge)
        # Every tensor is validated on every call, so a cached prep (keyed on
        # uids, which are never reused) is always for live tensors.
        prep = fk.preps.get(key)
        if prep is None:
            prep = _prepare(prog, kind, kern, fk, tpbs, x, field, ins, outs, kmap, merge)
            if len(fk.preps) >= PREP_CACHE_MAX:
                fk.preps.clear()
            fk.preps[key] = prep
        if tables is not None and dev.capturing:
            dev.current_capture.check(('merge', prog._uid, tuple(t.t.uid for t in tables)),
                                   *_merge_check(tables, merge, perm))
        _run(prep, kind, kern, fk, tpbs, x, field, ins, outs, k, accumulate)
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
    """Shader dims: descending order, as apply (TUNING §2.6)."""
    return sorted(range(ndim), key=lambda d: -tpbs[j0][d].coefficients.shape[1])


# ---- planning and recording -------------------------------------------------------------------

class _Prep:
    """A call's derived state. No tensor references: ``parts`` names the
    concat's sources as (tpb, dim, 'coefficients' | 'table', byte offset),
    taken from the call's tpbs when it runs."""
    __slots__ = ('uid', 'pipe', 'meta', 'fmeta', 'parts', 'concat_key', 'concat_bytes',
                 'coefs_bytes', 'table_base', 'table_bytes', 'groups', 'variant')


def _prepare(prog, kind, k, fk, tpbs, x, field, ins, outs, kmap, merge) -> _Prep:
    """Everything a call derives from its validated inputs (the old Fit's
    per-term plan): shader dims, variants, the coefficient and table
    concat, the metas, the specialisation and the grid."""
    dev = k.dev
    ndim, C = field.ndim - 1, field.shape[-1]
    n = x.shape[0]
    adjoint = kind == 'scatter'
    ops = prog.ops
    opmap = {j: i for i, j in enumerate(ops)}
    jet = [(opmap[j], c) for j, c in prog.jet]
    perm = _perm(tpbs, ops[0], ndim)
    variants, opvar, vdeg = [], [[0] * ndim for _ in ops], []
    for i, d in enumerate(perm):
        vs = []
        for oi, j in enumerate(ops):
            c = tpbs[j][d].coefficients
            for v, cv in enumerate(vs):
                if cv is c:
                    break
            else:
                v = len(vs)
                vs.append(c)
            opvar[oi][i] = v
        if len(vs) > FIT_MAX_VAR:
            raise InvalidError(f'{kind}: dim {d} has {len(vs)} distinct pieces among the tpbs, '
                               f'more than {FIT_MAX_VAR}')
        variants.append(vs)
        vdeg.append([c.shape[2] for c in vs])
    b0 = tpbs[ops[0]]
    orders = [b0[d].coefficients.shape[1] for d in perm]
    if orders[0] > FIT_MAX_ORDER0:
        raise InvalidError(f'{kind}: order {orders[0]} > {FIT_MAX_ORDER0}')
    combos = math.prod(orders)
    if combos > INT32_MAX:
        raise InvalidError(f'{kind}: Π(order) = {combos} > INT32_MAX')

    # Coefficient / table concat: every variant of every dim, then the tables.
    fmeta = np.zeros(fk.meta_ints - fk.fmeta_off // 4, np.int32)
    parts, srcs, nc = [], [], 0
    for i, vs in enumerate(variants):
        d = perm[i]
        for v, c in enumerate(vs):
            fmeta[i * FIT_MAX_VAR + v] = nc
            j = next(ops[oi] for oi in range(len(ops)) if opvar[oi][i] == v)
            parts.append((c, 4 * nc))
            srcs.append((j, d, 'coefficients', 4 * nc))
            nc += c.nbytes // 4
    fmeta[FIT_META_TOTAL] = nc
    fmeta[FIT_META_KMAP:FIT_META_KMAP + len(kmap)] = kmap
    table_base = -(-4 * nc // k.ssbo_align) * k.ssbo_align
    table_offs, nt = [], 0
    for d in perm:
        tb = b0[d].table
        table_offs.append(nt)
        parts.append((tb, table_base + 4 * nt))
        srcs.append((ops[0], d, 'table', table_base + 4 * nt))
        nt += tb.nbytes // 4
    p = _Prep()
    p.uid = next(_uids)
    p.parts, p.fmeta = srcs, fmeta
    p.concat_key = ('fit', tuple(t.uid for t, _ in parts))
    p.concat_bytes = table_base + 4 * nt
    p.coefs_bytes, p.table_base, p.table_bytes = 4 * nc, table_base, 4 * nt
    if p.concat_bytes > dev.max_ssbo_bytes:
        raise InvalidError(f'{kind}: coefficients and tables exceed maxStorageBufferRange')

    meta = np.zeros(APPLY_META_INTS, np.int32)
    meta[0], meta[1], meta[2] = n, C, combos
    for i, d in enumerate(perm):
        b = b0[d]
        meta[_AM['coef_period']][i] = b.coefficients.shape[0]
        meta[_AM['order']][i] = orders[i]
        meta[_AM['degp1']][i] = vdeg[i][0]
        meta[_AM['stride']][i] = b.stride
        meta[_AM['table_period']][i] = b.table.shape[0]
        meta[_AM['primal_extent']][i] = field.shape[d]
        meta[_AM['pstride']][i] = field.strides[d]
        meta[_AM['coef_offset']][i] = fmeta[i * FIT_MAX_VAR]
        meta[_AM['table_offset']][i] = table_offs[i]
    p.meta = meta

    periods = {b.table.shape[0] for b in b0}
    strides = {b.stride for b in b0}
    spc = n / max(1, math.prod(field.shape[:ndim]))
    widths = [t.shape[1] for t in ins] + [1] * (_MAX_IN - len(ins))
    base = dict(ndim=ndim, max_cached_ch=C, max_register_ch=C,
                smem_floats=knobs.smem_floats_for_call(0, nc, k.max_smem_floats_per_wg),
                table_period=periods.pop() if len(periods) == 1 else 0,
                stride=strides.pop() if len(strides) == 1 else INT32_MAX,
                identity_mask=pack_identity_mask(b0[d].table.identity for d in perm),
                dim0_cache=0, nact=ndim, queue=0,
                **pack_degp1([g_[0] for g_ in vdeg]), **pack_x_col(perm),
                fit_nops=len(ops), fit_jet=max(len(jet), 1),
                fit_nout0=prog.widths[0] if not adjoint else 1,
                fit_nout1=(prog.widths[1] if len(prog.widths) > 1 else 0) if not adjoint else 0,
                fit_nin0=widths[0], fit_nin1=widths[1], fit_nin2=widths[2], fit_nk=len(kmap),
                fit_order0=orders[0], fit_merge=merge if adjoint else 0,
                **pack_fit_tables(opvar, vdeg, jet))
    if adjoint:
        cluster_add = knobs.cluster_add_env_decision(C)
        if cluster_add is None:
            # From the samples' measured order, as apply's adjoint (docs/ORDER.md §4.1).
            pairs, changes, _, _ = k._order_stats(b0, x, field, ())
            cluster_add = knobs.cluster_add_default(C, changes / pairs if pairs else 1.0,
                                                    fk.group_reduce, k.subgroup_size)
        if not fk.cluster_add_ok:
            cluster_add = 0
        wg = knobs.wg_size_value(ndim, True, True)
        tk = knobs.tile_k_value(ndim, bool(cluster_add) and fk.group_reduce, C, spc,
                                2 * k.subgroup_size)
        if prog.n_g > 32 and knobs._tile_k_env() is None:
            tk = 1                                           # G[TILE_K][n_g]: register budget
        runs = knobs.runs_scatter(cluster_add, fk.group_reduce, tk, spc, k.subgroup_size)
        v = dict(base, wg_size=wg, tile_k=tk, runs=runs, cluster_add=cluster_add,
                 fit_ng=prog.n_g,
                 sg_full=knobs.full_subgroups(wg, k.subgroup_size, cluster_add, fk.group_reduce))
    else:
        wg = knobs.wg_size_value(ndim, False, True)
        tk = knobs._tile_k_env() or 1
        v = dict(base, wg_size=wg, tile_k=tk, runs=0, cluster_add=0, fit_ng=1, sg_full=0)
    p.variant = v
    p.pipe = prog._slot(fk).get(tuple(v[f] for f in FIT_SPEC_FIELDS))
    g = max(1, min(-(-n // (wg * tk)), knobs.max_workgroups(k.max_group_x)))
    if adjoint and not v['cluster_add']:
        # Per-lane atomics: residency from the samples' measured working set,
        # as apply's adjoint (TUNING §1.4).
        cap = k._adjoint_cap(b0, x, field, wg, wg * tk, combos, C, False)
        g = min(g, cap) if cap else g
    p.groups = g
    return p


def _run(p: _Prep, kind, k, fk, tpbs, x, field, ins, outs, kt, accumulate) -> None:
    """Refresh the concat buffer, replay or record the call, submit."""
    dev = k.dev
    op = 'Gather' if kind == 'gather' else 'Scatter'
    parts = [(getattr(tpbs[j][d], what), off) for j, d, what, off in p.parts]
    c = k._concat_for(p.concat_key, parts, p.concat_bytes, op)
    adjoint = kind == 'scatter'
    fill = adjoint and not accumulate
    key = (p.uid, c.id)
    uses = [x, field] + list(ins) + list(outs) + ([kt] if kt is not None else []) \
        + [t for t, _ in parts]
    slot, hit = k._claim(fk.ring, fk.index, key, op, uses)
    if not hit:
        mv = slot.meta_view
        mv[:APPLY_META_INTS] = p.meta
        off = fk.fmeta_off // 4
        mv[off:off + len(p.fmeta)] = p.fmeta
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
        items[3].buffer, items[3].offset, items[3].range = c.buf, 0, max(p.coefs_bytes, 4)
        items[4].buffer, items[4].offset, items[4].range = c.buf, p.table_base, \
            max(p.table_bytes, 4)
        items[8].buffer, items[8].offset, items[8].range = \
            slot.meta_ubo, slot.meta_offset + fk.fmeta_off, 4 * len(p.fmeta)
        cmd = slot.cmd
        flags = slot.begin(op)
        if fill:
            _vkCmdFillBuffer(cmd, field.buffer, 0, field.nbytes, 0)
            _barrier(cmd, _ST_TRANSFER, _ST_COMPUTE, _MB_T2C_RW)
        _vkCmdBindPipeline(cmd, _COMPUTE, p.pipe)
        k.push_descriptor(cmd, _COMPUTE, fk.fwd.pll, 0, len(_FIT_BINDINGS), slot.writes)
        _vkCmdDispatch(cmd, p.groups, 1, 1)
        slot.end(op, dev.uma)
        k._commit(slot, fk.index, key, flags)
    for t in ([field] if adjoint else outs):
        _bump(t)
    slot.submit(op, wait=not knobs.async_dispatch())
