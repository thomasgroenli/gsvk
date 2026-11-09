"""gsvk.Gather and gsvk.Scatter: programmable gather and scatter through tpbs
(docs/CORE.md §3.1).

    g = gsvk.Gather(fn, components=4, k=('nu',))
    g(tpbs, x, primal, outs, ins=(), k=S, at={'nu': 0}, shared=(), masked='zero')
    # per sample s and group b:
    #   E[j][c] = (A_j primal[..., b K + c])(x_s)                  c < K
    #   outs[o][s, b W_o : (b + 1) W_o] = fn(E, *[t[s] for t in ins], k)[o]
    #   (an input's row: its group's W columns, or the row of a shared one)

    s = gsvk.Scatter(fn, components=4, tap=None, k=())
    s(tpbs, x, primal, ins=(), k=S, at={}, accumulate=True, shared=())
    # per sample s and group b:  G = fn(*[t[s] for t in ins], k)
    # per tap i:  primal[i, b K + c] += tap(G, w, k)[c]            w[j]: tpb j's weight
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
one tpb, K = 1 and the identity program the pair is A(x) and its
transpose, gsvk.evaluate and gsvk.spread (gsvk/identity.py).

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

import itertools
import weakref

import numpy as np

from . import _program as P
from . import _spirv
from ._abi import PROG_MAX_COMP, PROG_MAX_JET, PROG_MAX_K, PROG_MAX_OPS, pack_jet
from ._args import tensors
from ._launch import call, fast, merge_tables
from ._trace import _ARITH, MAX_G, OP_LDA, OP_LDE, OP_LDK, OP_LDP, OP_LDS, Graph, Sym, Tape
from .errors import InvalidError

__all__ = ['Gather', 'Scatter']

_F32 = np.dtype(np.float32)
_MAX_IN = 3
_uids = itertools.count(1)


# ---- tracing --------------------------------------------------------------------------------

#: Input i's load in the kernels' tapes (in0 / in1 / in2).
_IN_OPS = (OP_LDP, OP_LDA, OP_LDS)


def _io_leaf(t):
    """The tape load of a program's input column or scalar (both kernels;
    gsvk/_program.py names the leaves)."""
    if t[0] == 'in':
        return _IN_OPS[t[1]], t[2]
    if t[0] == 'k':
        return OP_LDK, t[1]
    return None


class _Keys(dict):
    """A dict G as a tap program sees it: its keys only."""

    def __missing__(self, key):
        raise InvalidError(f'tap program: G[{key!r}]: not a key of the scatter program\'s G '
                           f'({list(self)})')


def _components(K, what: str) -> int:
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) \
            or not 1 <= K <= PROG_MAX_COMP:
        raise InvalidError(f'{what}: components must be an int in 1..{PROG_MAX_COMP}, not {K!r}')
    return int(K)


def _fixed(K, ops, jet, n_g, n_k, nout0, nout1, tap_linear, npre, writes) -> dict:
    """The spec constants a program fixes, by field (gsvk/_abi.py
    PROG_PROGRAM_FIELDS); its module holds them as constants. The jet's
    entries name their tpb by its place among the program's (``ops``);
    ``writes``: the components a scatter writes (the gather's module
    ignores it)."""
    opmap = {j: i for i, j in enumerate(ops)}
    return dict(prog_k=K, prog_nops=len(ops), prog_jet=max(len(jet), 1), prog_ng=n_g,
                prog_nk=n_k, prog_nout0=nout0, prog_nout1=nout1,
                prog_tap_linear=int(tap_linear), prog_npre=npre,
                prog_writes=sum(1 << c for c in writes),
                **pack_jet([(opmap[j], c) for j, c in jet]))


def _linear_in_w(nodes, outs) -> bool:
    """Whether every output is linear (homogeneous) in the w leaves: then
    taps that share a coefficient may be summed after the tap as well as
    before it, and need no merging."""
    cls = {}
    for i in P.live(nodes, outs):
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
        self.K = K = _components(components, what)
        self.names = P.scalar_names(k, what, PROG_MAX_K)
        self.n_in = P.n_inputs(fn, what, 2, 'fn(E, *ins, k)', _MAX_IN)
        g = Graph('gather program')

        def jet_entry(j, c):
            if j >= PROG_MAX_OPS:
                raise InvalidError(f'gather program: E[{j}]: at most {PROG_MAX_OPS} tpbs')
            if c >= K:
                raise InvalidError(f'gather program: E[{j}][{c}]: the program has {K} '
                                   'components')
            return g.node(('E', j, c))
        out = fn(P.Grid(g, jet_entry, 'gather program: E'),
                 *P.inputs(g, self.n_in, 'gather program'),
                 P.Scalars(g, self.names, 'gather program'))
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
                             P.node(g, v, f'gather program: output {o}[{c}]')))
        nodes = g.nodes
        live = P.live(nodes, [o[2] for o in outs])
        self.jet = sorted(nodes[i][1:] for i in live if nodes[i][0] == 'E')
        if not self.jet:
            raise InvalidError('gather program: the outputs read no E[j][c] (a program over '
                               'per-sample tensors alone is a gsvk.Map)')
        if len(self.jet) > PROG_MAX_JET:
            raise InvalidError(f'gather program: a jet of {len(self.jet)} (tpb, component) '
                               f'entries, at most {PROG_MAX_JET}')
        self._ops = sorted({j for j, _ in self.jet})
        self.in_cols = P.in_cols(nodes, live, self.n_in)
        self.widths = [len(v) for v in groups]
        entry = {e: i for i, e in enumerate(self.jet)}
        self._tape = Tape(g, outs, 'gather',
                          lambda t: (OP_LDE, entry[t[1:]]) if t[0] == 'E' else _io_leaf(t))
        #: The (input, column) pairs the program reads: the kernel loads them
        #: into P (gsvk/_spirv.py prog_inputs) before the walk where it can.
        self._pre = _spirv.input_slots(self._tape.instrs)
        self._fixed = _fixed(K, self._ops, self.jet, 1, len(self.names), self.widths[0],
                             self.widths[1] if len(self.widths) > 1 else 0, False, len(self._pre),
                             range(K))
        self._uid = next(_uids)
        self._slots = weakref.WeakKeyDictionary()   # ProgKernel -> its pipeline slot

    def __repr__(self):
        return (f'<gsvk.Gather K={self.K} jet {len(self.jet)}, {self.n_in} in, '
                f'out {self.widths}, k={list(self.names)}: {len(self._tape.instrs)} instructions>')

    def _slot(self, pk):
        s = self._slots.get(pk)
        if s is None:
            s = self._slots[pk] = pk.program('gather', self._fixed,
                                             gather=(self._tape.instrs, self._tape.literals))
        return s

    def __call__(self, tpbs, x, primal, outs, ins=(), k=None, at=None, shared=(),
                 masked: str = 'zero') -> None:
        """outs[o][s, b w : (b + 1) w] = output o of the program at sample s and
        group b. A masked sample's rows are zeros (masked='zero') or left as
        they are ('keep'). Returns once the work is queued."""
        if fast(self, 'gather', tpbs, x, primal, outs, ins, k, at, shared, True, masked, outs):
            return
        outs, ins = tensors(outs, 'outs', 'Gather'), tensors(ins, 'ins', 'Gather')
        if len(outs) != len(self.widths):
            raise InvalidError(f'Gather: {len(outs)} outputs, the program writes '
                               f'{len(self.widths)}')
        if masked not in ('zero', 'keep'):
            raise InvalidError(f"Gather: masked={masked!r}: 'zero' or 'keep'")
        call(self, 'gather', tpbs, x, primal, outs, ins, k, at, shared, True, masked=masked)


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
        self.names = P.scalar_names(k, what, PROG_MAX_K)
        self.n_in = P.n_inputs(fn, what, 1, 'fn(*ins, k)', _MAX_IN)
        g = Graph('scatter program')
        G = fn(*P.inputs(g, self.n_in, 'scatter program'),
               P.Scalars(g, self.names, 'scatter program'))
        tg = Graph('tap program')

        def weight(j):
            if j >= PROG_MAX_OPS:
                raise InvalidError(f'tap program: w[{j}]: at most {PROG_MAX_OPS} tpbs')
            return tg.node(('w', j))
        w = P.Row(tg, weight, 'tap program: w[j]')
        if tap is None:
            if not isinstance(G, dict) or not G:
                raise InvalidError('scatter program: without a tap, return a dict {(j, c): '
                                   'value} of cotangents')
            keys = []
            for key in G:
                if not (isinstance(key, tuple) and len(key) == 2):
                    raise InvalidError(f'scatter program: key {key!r} is not (tpb, component)')
                j = P.index(key[0], 'scatter program: a key\'s tpb')
                c = P.index(key[1], 'scatter program: a key\'s component')
                if c >= self.K:
                    raise InvalidError(f'scatter program: key {key}: the program has '
                                       f'{self.K} components')
                if j >= PROG_MAX_OPS:
                    raise InvalidError(f'scatter program: key {key}: at most {PROG_MAX_OPS} tpbs')
                keys.append((j, c))
            keys = sorted(set(keys))
            vals = [G[key] for key in keys]
            per = {}
            for i, (j, c) in enumerate(keys):
                t = Sym(tg, tg.node(('G', i))) * w[j]
                per[c] = t if c not in per else per[c] + t
            Dv = [per.get(c, 0.0) for c in range(self.K)]
        else:
            if not callable(tap):
                raise InvalidError(f'Scatter: tap must be callable, got {type(tap).__name__}')
            # G reaches the tap as the program returned it: a list, or a dict
            # (any keys) of the same values.
            if isinstance(G, dict) and G:
                vals = list(G.values())
                Gs = _Keys({key: Sym(tg, tg.node(('G', i))) for i, key in enumerate(G)})
            elif isinstance(G, (list, tuple)) and not isinstance(G, Sym) and G:
                vals = list(G)
                Gs = [Sym(tg, tg.node(('G', i))) for i in range(len(vals))]
            else:
                raise InvalidError('scatter program: with a tap, return G: a list or a dict of '
                                   'values')
            Dv = tap(Gs, w, P.Scalars(tg, self.names, 'tap program'))
            if isinstance(Dv, dict):
                for c in Dv:
                    if P.index(c, 'tap program: a component') >= self.K:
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
        gouts = [('stg', i, P.node(g, v, f'scatter program: G[{i}]')) for i, v in enumerate(vals)]
        self.in_cols = P.in_cols(g.nodes, P.live(g.nodes, [o[2] for o in gouts]), self.n_in)
        dn = [P.node(tg, v, f'tap program: component {c}') for c, v in enumerate(Dv)]
        tlive = P.live(tg.nodes, dn)
        self._ops = sorted({tg.nodes[i][1] for i in tlive if tg.nodes[i][0] == 'w'})
        if not self._ops:
            raise InvalidError('tap program: the values read no w[j] (no tpb is scattered '
                               'through)')
        self.linear = _linear_in_w(tg.nodes, dn)
        touts = [('sts', c, i) for c, i in enumerate(dn) if tg.litval(i) != 0.0]
        self._n_g = len(vals)
        self._tape = Tape(g, gouts, 'scatter', _io_leaf)
        opmap = {j: i for i, j in enumerate(self._ops)}

        def tap_leaf(t):
            if t[0] == 'G':
                return OP_LDE, t[1]
            if t[0] == 'w':
                return OP_LDA, opmap[t[1]]
            if t[0] == 'k':
                return OP_LDK, t[1]
            return None
        self._tap_tape = Tape(tg, touts, 'tap', tap_leaf)
        # The default tap through one tpb scatters per channel: the sum of
        # its G entries times the tap's weight (both channel tiers). G's keys
        # (tpb, component) are then the kernel's jet table.
        self._tap_linear = tap is None and len(self._ops) == 1
        self.jet = keys if self._tap_linear else []
        #: The components the tap writes (its values that are not the literal 0).
        self._writes = frozenset(c for _, c, _ in touts)
        self._fixed = _fixed(self.K, self._ops, self.jet, self._n_g, len(self.names), 1, 0,
                             self._tap_linear, 0, self._writes)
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
                'scatter', self._fixed, scatter=(self._tape.instrs, self._tape.literals),
                tap=(self._tap_tape.instrs, self._tap_tape.literals))
        return s

    def __call__(self, tpbs, x, primal, ins=(), k=None, at=None, accumulate=True,
                 shared=()) -> None:
        """primal[i, c] (+)= the program's taps (module docstring). Returns once
        the work is queued."""
        if self.linear and fast(self, 'scatter', tpbs, x, primal, (), ins, k, at, shared,
                                accumulate, None, (primal,)):
            return
        ins = tensors(ins, 'ins', 'Scatter')
        tables = None
        while True:
            if not self.linear:
                # Which dims can map two taps of a sample to one coefficient:
                # read from the tables (a transfer: outside the device lock).
                tables = merge_tables(tpbs, primal, self._ops)
                for t in tables:
                    t.read()
            done = call(self, 'scatter', tpbs, x, primal, [], ins, k, at, shared, accumulate,
                        tables)
            if done == 'zero':                       # no samples, accumulate=False
                primal.zero()
            if done:
                return
