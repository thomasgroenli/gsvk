"""gsvk.Map: a traced program over aligned float32 tensors, element by element.

    S = dev.zeros((8,))                                  # the call's scalars
    axpy = gsvk.Map(lambda x, y, k: [y + k.alpha * x], k=('alpha',))
    axpy([y], [x, y], k=S, at={'alpha': 2})              # y = y + S[2] x

The program ``fn(x_0, ..., x_{n-1}, k)`` gets one traced value per input
(its element i) and ``k.name``, the scalar ``S[at[name]]`` of the call, and
returns the outputs' values at element i. The language is the fit's
(gsvk/_trace.py): ``+ - * /``, ``**``, unary minus, ``abs``, ``round``, the
comparisons for gsvk.ops.where, and the functions of gsvk.ops. Python
numbers are compiled in. Scalars are read on the GPU when the call runs, so
values a solver computes there (a step length from a dot product) never
visit the host, and one compiled program serves every slot assignment.

A reduction: with ``sum=``, ``max=`` or ``min=`` naming one of the scalars,
fn returns ``(outputs, value)`` and the call writes the sum (max, min) of
value over the elements to that scalar, as float32, in the same pass:

    def fn(r, ap, d, k):
        r1 = r - k.alpha * ap
        z = r1 / (d + k.mu)
        return [r1, z], r1 * z                           # outputs, the value summed
    step = gsvk.Map(fn, k=('alpha', 'mu', 'rz'), sum='rz')
    step([r, z], [r, ap, d], k=S, at={'alpha': 2, 'mu': 5, 'rz': 1})

The sum is double-float (about float64's accuracy over the float32 values)
and the order of its additions is fixed by the element count alone, so the
same values give the same bits on every run and device. It is written as
float32, or with ``sum=('hi', 'lo')`` naming two scalars, as the
double-float pair itself: hi the float32 sum, lo the rest (the sum is
hi + lo to about float64's accuracy). max and min
propagate NaN; over no elements they give -inf and +inf, the sum 0. The
program reads the scalar's old value if it reads it at all.

Tensors pair up element by element in memory order: every input and output
is float32 with the same number of elements, whatever their shapes. An
output may also be an input (each element is read before it is written).
Outputs are distinct, and the scalar tensor is not one of them. A call
returns once its work is queued, like gsvk.Gather.
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np

from . import knobs
from ._abi import _MAP_BINDINGS, MAP_MAX_K, MAP_MAX_T, MAP_META_INTS, MAP_RED_GROUPS, MAP_WG
from ._kernel import kernel_for
from ._mapkernel import map_kernel_for
from ._ring import _COMPUTE, _vkCmdBindPipeline, _vkCmdDispatch
from ._trace import Graph, Sym, Tape
from .device import Tensor, _bump, _writable
from .errors import DeviceMismatchError, InvalidError, ShapeError

__all__ = ['Map']

_F32 = np.dtype(np.float32)
_RED = {'sum': 1, 'max': 2, 'min': 3}
_RED_PAIR = 4                       # sum written as the (hi, lo) pair
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
_uids = itertools.count(1)


class _K:
    """``k``: the Map's scalars by name, read-only."""
    __slots__ = ('_g', '_names')

    def __init__(self, g: Graph, names: tuple):
        object.__setattr__(self, '_g', g)
        object.__setattr__(self, '_names', names)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if name not in self._names:
            raise InvalidError(f'map program: k.{name} is not among the Map\'s scalars '
                               f'{list(self._names)}')
        return Sym(self._g, self._g.node(('ldk', self._names.index(name))))

    def __setattr__(self, name, value):
        raise InvalidError('map program: scalars are read-only')


class Map:
    """A compiled program over aligned float32 tensors (module docstring).

    fn          : ``fn(x_0, ..., x_{n-1}, k)`` -> the outputs at an element,
                  or ``(outputs, value)`` with a reduction
    k           : the names of the scalars the program may read as k.name
    sum/max/min : the scalar a reduction of value writes (at most one);
                  sum may name two, (hi, lo), for the double-float pair
    """

    def __init__(self, fn, k=(), sum=None, max=None, min=None):
        if not callable(fn):
            raise InvalidError(f'Map: fn must be callable, got {type(fn).__name__}')
        names = (k,) if isinstance(k, str) else tuple(k)
        for nm in names:
            if not isinstance(nm, str) or not nm.isidentifier() or nm.startswith('_'):
                raise InvalidError(f'Map: scalar name {nm!r} is not an identifier')
        if len(set(names)) != len(names):
            raise InvalidError(f'Map: scalar names {list(names)} repeat')
        if len(names) > MAP_MAX_K:
            raise InvalidError(f'Map: {len(names)} scalars, at most {MAP_MAX_K}')
        reds = [(kind, nm) for kind, nm in (('sum', sum), ('max', max), ('min', min))
                if nm is not None]
        if len(reds) > 1:
            raise InvalidError('Map: one reduction at most (sum=, max= or min=)')
        self.reduce = reds[0] if reds else None
        # The scalars the reduction writes: one, or for sum= a (hi, lo) pair.
        self._targets = ()
        if self.reduce is not None:
            kind, tg = self.reduce
            pair = kind == 'sum' and isinstance(tg, (tuple, list))
            targets = tuple(tg) if pair else (tg,)
            if pair and (len(targets) != 2 or targets[0] == targets[1]):
                raise InvalidError(f'Map: sum={tg!r}: a scalar name, or two distinct ones '
                                   '(hi, lo)')
            for nm in targets:
                if nm not in names:
                    raise InvalidError(f'Map: {kind}={tg!r}: {nm!r} is not among the '
                                       f'scalars k={list(names)}')
            self._targets = targets
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            raise InvalidError('Map: fn has no inspectable signature') from None
        if not params or any(p.kind not in _POSITIONAL for p in params):
            raise InvalidError('Map: fn takes its inputs, then k, as positional parameters: '
                               'fn(x_0, ..., k)')
        n_in = len(params) - 1

        g = Graph('map program')
        out = fn(*(Sym(g, g.node(('ldp', j))) for j in range(n_in)), _K(g, names))
        if self.reduce is not None:
            if not (isinstance(out, tuple) and len(out) == 2
                    and isinstance(out[0], (list, tuple))):
                raise InvalidError(f'map program: with {self.reduce[0]}= it returns '
                                   '(outputs, value): a list of outputs, then the value reduced')
            outputs, value = out
        else:
            if isinstance(out, Sym) or not isinstance(out, (list, tuple)):
                raise InvalidError('map program: return a list of outputs')
            outputs, value = out, None

        def node(v, what):
            if isinstance(v, Sym):
                if v._g is not g:
                    raise InvalidError(f'map program: {what} comes from another trace')
                return v._i
            if isinstance(v, (int, float, np.integer, np.floating)) \
                    and not isinstance(v, (bool, np.bool_)):
                return g.lit(float(v))
            raise InvalidError(f'map program: {what} is a {type(v).__name__}')
        outs = [('sts', m, node(v, f'output {m}')) for m, v in enumerate(outputs)]
        if value is not None:
            outs.append(('stg', 0, node(value, 'the reduced value')))
        if n_in + len(outputs) == 0:
            raise InvalidError('Map: the program has no inputs and no outputs')
        if not outs:
            raise InvalidError('map program: no outputs')
        self._tape = Tape(g, outs, 'map')
        self.n_in, self.n_out, self.names = n_in, len(outputs), names
        self._red = 0 if self.reduce is None else \
            _RED_PAIR if len(self._targets) == 2 else _RED[self.reduce[0]]
        self._uid = next(_uids)

    def __repr__(self):
        red = f', {self.reduce[0]}={self.reduce[1]!r}' if self.reduce else ''
        return (f'<gsvk.Map {self.n_in} in, {self.n_out} out, k={list(self.names)}{red}: '
                f'{len(self._tape.instrs)} instructions>')

    def __call__(self, outs, ins, k: Tensor | None = None, at: dict | None = None) -> None:
        """outs[m][i] = output m of the program at element i of ins (and the
        scalars k[at[name]]); with a reduction, k[at[target]] = the reduced
        value. Returns once the work is queued."""
        op = 'Map'
        outs, ins = _tensors(outs, 'outs'), _tensors(ins, 'ins')
        if len(ins) != self.n_in:
            raise InvalidError(f'Map: {len(ins)} inputs, the program takes {self.n_in}')
        if len(outs) != self.n_out:
            raise InvalidError(f'Map: {len(outs)} outputs, the program returns {self.n_out}')
        elems = ins + outs
        dev = elems[0].device
        with dev._lock:
            for t in elems + ([k] if k is not None else []):
                if t.device is not dev:
                    raise DeviceMismatchError(f'Map: tensors on devices {dev.index} and '
                                              f'{t.device.index}')
                if not t._finalizer.alive:
                    raise InvalidError('Map: a tensor has been freed')
                if t.dtype != _F32:
                    raise InvalidError(f'Map: a {t.dtype} tensor; Map takes float32')
            n = elems[0].nbytes // 4
            for t in elems:
                if t.nbytes // 4 != n:
                    raise ShapeError(f'Map: {t.shape} has {t.nbytes // 4} elements, '
                                     f'{elems[0].shape} {n}')
            for t in outs:
                _writable(t, op)
            if len({t.uid for t in outs}) != len(outs):
                raise InvalidError('Map: an output is given twice')
            if self.names:
                if k is None:
                    raise InvalidError(f'Map: the program reads scalars {list(self.names)}: '
                                       'pass k (a float32 tensor) and at')
                if any(t is k for t in outs):
                    raise InvalidError('Map: k must not be an output')
                at = {} if at is None else dict(at)
                if set(at) != set(self.names):
                    raise InvalidError(f'Map: at names {list(at)}, the Map\'s scalars are '
                                       f'{list(self.names)}')
                size = k.nbytes // 4
                kmap = []
                for nm in self.names:
                    s = at[nm]
                    if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) \
                            or not 0 <= s < size:
                        raise InvalidError(f'Map: at[{nm!r}] = {s!r}: an element of k '
                                           f'(0 to {size - 1})')
                    kmap.append(int(s))
                kmap = tuple(kmap)
                if self._red:
                    _writable(k, op)
            else:
                if k is not None or at:
                    raise InvalidError('Map: the program reads no scalars (k=() at '
                                       'construction); pass no k or at')
                kmap = ()
            red_slots = [kmap[self.names.index(nm)] for nm in self._targets]
            red_slot = red_slots[0] if red_slots else 0
            red_lo = red_slots[1] if len(red_slots) == 2 else 0
            if n == 0 and not self._red:
                return
            if 4 * n > dev.max_ssbo_bytes:
                raise InvalidError('Map: tensors exceed maxStorageBufferRange')

            # One binding per distinct tensor, inputs first.
            tensors, slot_of = [], {}

            def slot(t):
                s = slot_of.get(t.uid)
                if s is None:
                    s = slot_of[t.uid] = len(tensors)
                    tensors.append(t)
                return s
            slots_in = tuple(slot(t) for t in ins)
            slots_out = tuple(slot(t) for t in outs)
            if len(tensors) > MAP_MAX_T:
                raise InvalidError(f'Map: {len(tensors)} distinct tensors, at most {MAP_MAX_T}')

            kern = kernel_for(dev)
            mk = map_kernel_for(kern)
            key = (self._uid, tuple(t.uid for t in tensors), slots_in, slots_out,
                   k.uid if k is not None else 0, kmap, red_slot)
            slot_, hit = kern._claim(mk.ring, mk.index, key, op,
                                     tensors + ([k] if k is not None else []))
            if not hit:
                pipe = mk.pipeline(self._uid, self._tape, slots_in, slots_out, self._red)
                groups = max(1, -(-n // MAP_WG))
                groups = (min(groups, MAP_RED_GROUPS) if self._red
                          else min(groups, knobs.max_workgroups(kern.max_group_x)))
                meta = np.zeros(MAP_META_INTS, np.int32)
                meta[:4] = n, len(kmap), red_slot, red_lo
                meta[4:4 + len(kmap)] = kmap
                slot_.write_meta(meta)
                items = slot_.dbi_items
                dummy = mk.parts.buffer
                for b in range(MAP_MAX_T):
                    items[b].buffer = tensors[b].buffer if b < len(tensors) and n else dummy
                items[MAP_MAX_T].buffer = k.buffer if k is not None else dummy
                items[MAP_MAX_T + 1].buffer = dummy
                cmd = slot_.cmd
                flags = slot_.begin(op)
                _vkCmdBindPipeline(cmd, _COMPUTE, pipe)
                kern.push_descriptor(cmd, _COMPUTE, mk.layout.pll, 0, len(_MAP_BINDINGS),
                                     slot_.writes)
                _vkCmdDispatch(cmd, groups, 1, 1)
                slot_.end(op, dev._uma)
                kern._commit(slot_, mk.index, key, flags)
            for t in outs:
                _bump(t)
            if self._red:
                _bump(k)
            slot_.submit(op, wait=not knobs.async_dispatch())


def _tensors(ts, what: str) -> list:
    if isinstance(ts, Tensor) or not hasattr(ts, '__iter__'):
        raise InvalidError(f'Map: {what} is a list of tensors')
    ts = list(ts)
    for t in ts:
        if not isinstance(t, Tensor):
            raise InvalidError(f'Map: {what} holds a {type(t).__name__}, expected gsvk.Tensor')
    return ts
