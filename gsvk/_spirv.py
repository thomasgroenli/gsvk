"""Programs as straight-line SPIR-V, spliced into the prebuilt modules.

The programmable shaders call stub functions where a program runs
(gather's ``prog_gather`` and ``prog_inputs``, scatter's
``prog_scatter`` and ``prog_tap``, map.comp.glsl's ``map_prog``). At pipeline creation this module
replaces each stub's body with the tape's instructions, one SPIR-V
instruction (or a short sequence) per tape instruction, in SSA form: the
tape's registers become SPIR-V ids. The driver then sees straight-line
code whatever the program, so no unrolling decision stands between a
program and its compiled form (on NVIDIA 595 a tape interpreter stops
unrolling once its dispatch chain times the tape length passes a
threshold; see docs/TUNING.md §9).

The tapes come from gsvk/_trace.py (Tape.instrs, Tape.literals); the
semantics are _trace._EVAL's, with the modules IEEE-exact
(SignedZeroInfNanPreserve, prog_common.glsl).
"""

from __future__ import annotations

import array
import struct

from . import _trace as T

# SPIR-V opcodes used here.
_OpName, _OpMemberName, _OpExtInstImport, _OpExtInst = 5, 6, 11, 12
_OpTypeBool, _OpTypeInt, _OpTypeFloat, _OpTypeStruct, _OpTypePointer = 20, 21, 22, 30, 32
_OpConstant, _OpSpecConstant = 43, 50
_OpFunction, _OpFunctionParameter, _OpFunctionEnd = 54, 55, 56
_SpecId = 1
_OpVariable, _OpLoad, _OpStore, _OpAccessChain, _OpDecorate, _OpMemberDecorate = 59, 61, 62, 65, 71, 72
_OpFNegate, _OpIAdd, _OpFAdd, _OpFSub, _OpFMul, _OpFDiv = 127, 128, 129, 131, 133, 136
_OpIsNan, _OpLogicalOr, _OpSelect = 156, 166, 169
_OpFOrdEqual, _OpFOrdLessThan, _OpFOrdGreaterThan, _OpFOrdGreaterThanEqual = 180, 184, 186, 190
_OpLabel, _OpReturn = 248, 253
_StorageBuffer, _Function = 12, 7
# GLSL.std.450
_RoundEven, _FAbs, _FSign, _Sin, _Cos, _Atan2, _Pow, _Exp, _Log = 2, 4, 6, 13, 14, 25, 26, 27, 28
_Sqrt, _InverseSqrt, _FMin, _FMax = 31, 32, 37, 40

_STUBS = {'gather': 'prog_gather(', 'inputs': 'prog_inputs(', 'scatter': 'prog_scatter(',
          'tap': 'prog_tap(', 'map': 'map_prog('}
_IN_OPS = {T.OP_LDP: 0, T.OP_LDA: 1, T.OP_LDS: 2}     # a tape's input loads: input n
_BUFFERS = {'in0': 'In0Buffer', 'in1': 'In1Buffer', 'in2': 'In2Buffer'}


def _string(words) -> str:
    return struct.pack(f'<{len(words)}I', *words).split(b'\0')[0].decode()


class _Module:
    """A SPIR-V module as instructions [opcode, operand words...], with the
    ids, types and constants the emitter needs."""

    def __init__(self, spv: bytes):
        w = memoryview(spv).cast('I')
        self.header = list(w[:5])
        self.ins, i = [], 5
        while i < len(w):
            n = w[i] >> 16
            self.ins.append([w[i] & 0xFFFF, *w[i + 1:i + n]])
            i += n
        self.names = {x[1]: _string(x[2:]) for x in self.ins if x[0] == _OpName}
        self.consts: dict[tuple, int] = {}
        self.new_globals: list[list] = []
        ty = {}
        for x in self.ins:
            op = x[0]
            if op == _OpTypeFloat and x[2] == 32 and len(x) == 3:
                ty['float'] = x[1]
            elif op == _OpTypeInt and x[2] == 32:
                ty['uint' if x[3] == 0 else 'int'] = x[1]
            elif op == _OpTypeBool:
                ty['bool'] = x[1]
            elif op == _OpExtInstImport and _string(x[2:]) == 'GLSL.std.450':
                self.glsl = x[1]
        for x in self.ins:
            if x[0] == _OpTypePointer and x[3] == ty.get('float') \
                    and x[2] in (_StorageBuffer, _Function):
                ty['sb_float' if x[2] == _StorageBuffer else 'fn_float'] = x[1]
            elif x[0] == _OpConstant and x[1] in (ty.get('float'), ty.get('uint'), ty.get('int')):
                self.consts.setdefault((x[1], x[3]), x[2])
        self.ty = ty
        # Buffers: block struct (OpName) -> StorageBuffer pointer -> variable;
        # the programs' inputs by their names in the tapes.
        ptr = {x[1]: x[3] for x in self.ins if x[0] == _OpTypePointer and x[2] == _StorageBuffer}
        self.blocks = {}
        for x in self.ins:
            if x[0] == _OpVariable and x[1] in ptr and ptr[x[1]] in self.names:
                self.blocks[self.names[ptr[x[1]]]] = x[2]
        self.buffers = {k: self.blocks[b] for k, b in _BUFFERS.items() if b in self.blocks}

    def new_id(self) -> int:
        i = self.header[3]
        self.header[3] += 1
        return i

    def const(self, kind: str, bits: int) -> int:
        """The id of a 32-bit constant of type kind ('float' bits, 'uint', 'int')."""
        key = (self.ty[kind], bits)
        cid = self.consts.get(key)
        if cid is None:
            cid = self.consts[key] = self.new_id()
            self.new_globals.append([_OpConstant, self.ty[kind], cid, bits])
        return cid

    def fconst(self, v: float) -> int:
        return self.const('float', struct.unpack('<I', struct.pack('<f', v))[0])

    def replace_body(self, prefix: str, body_fn) -> None:
        """Replace the body of the function named ``prefix...`` with body_fn's
        instructions (given the parameter ids), and mark it Inline."""
        fid = next(i for i, n in self.names.items() if n.startswith(prefix))
        start = next(k for k, x in enumerate(self.ins) if x[0] == _OpFunction and x[2] == fid)
        k = start + 1
        params = []
        while self.ins[k][0] == _OpFunctionParameter:
            params.append(self.ins[k][2])
            k += 1
        end = next(j for j in range(k, len(self.ins)) if self.ins[j][0] == _OpFunctionEnd)
        old = {x[2] for x in self.ins[k:end] if _has_result(x)} | \
              {x[1] for x in self.ins[k:end] if x[0] == _OpLabel}
        self.ins[start][3] |= 0x1                      # FunctionControl Inline
        self.ins[k:end] = [[_OpLabel, self.new_id()], *body_fn(params), [_OpReturn]]
        # Debug names and decorations of the old body's ids go with it.
        self.ins = [x for x in self.ins
                    if not (x[0] in (_OpName, _OpDecorate) and x[1] in old)]

    def bytes(self) -> bytes:
        first_fn = next(k for k, x in enumerate(self.ins) if x[0] == _OpFunction)
        ins = self.ins[:first_fn] + self.new_globals + self.ins[first_fn:]
        out = array.array('I', self.header)
        for x in ins:
            out.append(((len(x)) << 16) | x[0])
            out.extend(x[1:])
        return out.tobytes()


def _has_result(x) -> bool:
    """Instructions in a function body that define a result id (word 2)."""
    return x[0] not in (_OpStore, _OpLabel, _OpReturn, _OpFunctionEnd) and len(x) > 2


class _Body:
    """Straight-line code for one tape: SSA values for the tape's registers."""

    def __init__(self, m: _Module):
        self.m, self.out = m, []
        self.f = m.ty['float']

    def emit(self, op, *words) -> int:
        rid = self.m.new_id()
        self.out.append([op, words[0], rid, *words[1:]])
        return rid

    def ext(self, inst, *args) -> int:
        return self.emit(_OpExtInst, self.f, self.m.glsl, inst, *args)

    def fop(self, op, *args) -> int:
        return self.emit(op, self.f, *args)

    def cmp(self, op, a, b) -> int:
        return self.emit(op, self.m.ty['bool'], a, b)

    def sel(self, c, x, y) -> int:
        return self.emit(_OpSelect, self.f, c, x, y)

    def load(self, ptr_kind, base, *idx) -> int:
        p = self.emit(_OpAccessChain, self.m.ty[ptr_kind], base, *idx)
        return self.emit(_OpLoad, self.f, p)

    def store(self, ptr_kind, base, *idx, value) -> None:
        p = self.emit(_OpAccessChain, self.m.ty[ptr_kind], base, *idx)
        self.out.append([_OpStore, p, value])

    def buf(self, name, row, col) -> tuple:
        """(variable, member 0, row + col) for an access chain into a buffer."""
        m = self.m
        idx = self.emit(_OpIAdd, m.ty['uint'], row, m.const('uint', col)) if col else row
        return m.buffers[name], m.const('int', 0), idx

    def poly(self, x, coefs) -> int:
        """Horner: coefs[0] + x (coefs[1] + x (...)), coefs highest last."""
        acc = self.m.fconst(coefs[-1])
        for c in reversed(coefs[:-1]):
            acc = self.fop(_OpFAdd, self.m.fconst(c), self.fop(_OpFMul, x, acc))
        return acc

    def expm1(self, x) -> int:
        """e^x - 1: Taylor to x^11 / 11! for |x| < 1/2, exp(x) - 1 beyond."""
        fact = [1.0]
        for i in range(2, 13):
            fact.append(fact[-1] * i)
        p = self.poly(x, [1.0 / fact[i] for i in range(1, 11)])     # 1/2! .. 1/11!
        series = self.fop(_OpFAdd, x, self.fop(_OpFMul, self.fop(_OpFMul, x, x), p))
        alt = self.fop(_OpFSub, self.ext(_Exp, x), self.m.fconst(1.0))
        small = self.cmp(_OpFOrdLessThan, self.ext(_FAbs, x), self.m.fconst(0.5))
        return self.sel(small, series, alt)

    def log1p(self, x) -> int:
        """log(1 + x): 2 atanh(x / (2 + x)) as a series for |x| < 1/2, log(1 + x) beyond."""
        m = self.m
        s = self.fop(_OpFDiv, x, self.fop(_OpFAdd, m.fconst(2.0), x))
        q = self.fop(_OpFMul, s, s)
        p = self.poly(q, [1.0 / 3, 1.0 / 5, 1.0 / 7, 1.0 / 9, 1.0 / 11, 1.0 / 13, 1.0 / 15])
        series = self.fop(_OpFMul, self.fop(_OpFMul, m.fconst(2.0), s),
                          self.fop(_OpFAdd, m.fconst(1.0), self.fop(_OpFMul, q, p)))
        alt = self.ext(_Log, self.fop(_OpFAdd, m.fconst(1.0), x))
        small = self.cmp(_OpFOrdLessThan, self.ext(_FAbs, x), m.fconst(0.5))
        return self.sel(small, series, alt)

    def tanh(self, x) -> int:
        """t / (t + 2), t = expm1(2 min(|x|, 9)), with x's sign; NaN for NaN."""
        m = self.m
        ax = self.ext(_FAbs, x)
        t = self.expm1(self.fop(_OpFMul, m.fconst(2.0), self.ext(_FMin, ax, m.fconst(9.0))))
        r = self.fop(_OpFDiv, t, self.fop(_OpFAdd, t, m.fconst(2.0)))
        r = self.sel(self.cmp(_OpFOrdLessThan, x, m.fconst(0.0)), self.fop(_OpFNegate, r), r)
        return self.sel(self.emit(_OpIsNan, m.ty['bool'], x), x, r)

    def arith(self, op: int, a, b, d) -> int:
        """One arithmetic instruction (a, b, d: operand ids; d is SEL's
        condition, the destination register's value before)."""
        m = self.m
        if op == T.OP_ADD: return self.fop(_OpFAdd, a, b)
        if op == T.OP_SUB: return self.fop(_OpFSub, a, b)
        if op == T.OP_MUL: return self.fop(_OpFMul, a, b)
        if op == T.OP_NEG: return self.fop(_OpFNegate, a)
        if op == T.OP_ABS: return self.ext(_FAbs, a)
        if op == T.OP_DIV: return self.fop(_OpFDiv, a, b)
        if op == T.OP_RCP: return self.fop(_OpFDiv, m.fconst(1.0), a)
        if op == T.OP_SQRT: return self.ext(_Sqrt, a)
        if op == T.OP_RSQRT: return self.ext(_InverseSqrt, a)
        if op == T.OP_EXP: return self.ext(_Exp, a)
        if op == T.OP_LOG: return self.ext(_Log, a)
        if op == T.OP_SIN: return self.ext(_Sin, a)
        if op == T.OP_COS: return self.ext(_Cos, a)
        if op == T.OP_TANH: return self.tanh(a)
        if op == T.OP_LOG1P: return self.log1p(a)
        if op == T.OP_EXPM1: return self.expm1(a)
        if op == T.OP_POW: return self.ext(_Pow, a, b)
        if op == T.OP_ATAN2: return self.ext(_Atan2, a, b)
        if op in (T.OP_MIN, T.OP_MAX):
            nan = self.emit(_OpLogicalOr, m.ty['bool'], self.emit(_OpIsNan, m.ty['bool'], a),
                            self.emit(_OpIsNan, m.ty['bool'], b))
            return self.sel(nan, self.fop(_OpFAdd, a, b),
                            self.ext(_FMin if op == T.OP_MIN else _FMax, a, b))
        if op == T.OP_SIGN:
            return self.sel(self.emit(_OpIsNan, m.ty['bool'], a), a, self.ext(_FSign, a))
        if op == T.OP_ROUND: return self.ext(_RoundEven, a)
        if op == T.OP_WRAP:
            q = self.ext(_RoundEven, self.fop(_OpFDiv, a, b))
            return self.fop(_OpFSub, a, self.fop(_OpFMul, b, q))
        if op in (T.OP_GT, T.OP_GE):
            c = self.cmp(_OpFOrdGreaterThan if op == T.OP_GT else _OpFOrdGreaterThanEqual, a, b)
            return self.sel(c, m.fconst(1.0), m.fconst(0.0))
        if op == T.OP_SEL:
            return self.sel(self.cmp(_OpFOrdGreaterThan, d, m.fconst(0.0)), a, b)
        if op == T.OP_MULZ:
            return self.sel(self.cmp(_OpFOrdEqual, a, m.fconst(0.0)), m.fconst(0.0),
                            self.fop(_OpFMul, a, b))
        raise AssertionError(f'no SPIR-V for opcode {op}')


def input_slots(instrs) -> list:
    """The (input, column) pairs a tape reads, in the order of the gather's
    P array (prog_inputs)."""
    return sorted({(_IN_OPS[op], a) for op, _, a, _ in instrs if op in _IN_OPS})


def _inputs_body(m: _Module, pre, params) -> list:
    """The gather's input loads (prog_inputs: i0, i1, i2, P): P[i] =
    column a of the group's row in input n, for (n, a) = pre[i]."""
    b = _Body(m)
    rows = [b.emit(_OpLoad, m.ty['uint'], x) for x in params[:3]]
    P = params[3]
    for i, (n, a) in enumerate(pre):
        v = b.load('sb_float', *b.buf(f'in{n}', rows[n], a))
        b.store('fn_float', P, m.const('int', i), value=v)
    return b.out


_LOADS = frozenset({T.OP_LDE, T.OP_LDP, T.OP_LDA, T.OP_LDS})
_STORES = frozenset({T.OP_STS, T.OP_ST1, T.OP_STG})


def _emit(m: _Module, b: _Body, instrs, literals, K, load, store) -> list:
    """A tape into ``b``, the same for every stub: literals, moves, the
    scalars (LDK a reads Kv[a], ``K``) and arithmetic here; the stub's own
    leaves through ``load(op, a)`` (the jet, an input, a weight) and its
    outputs through ``store(op, a, value)``."""
    reg = {}
    zero = m.fconst(0.0)
    for op, dst, a, bb in instrs:
        if op in _STORES:
            store(op, a, reg[bb])
        elif op in _LOADS:
            reg[dst] = load(op, a)
        elif op == T.OP_LDK:
            reg[dst] = b.load('fn_float', K, m.const('int', a))
        elif op == T.OP_LIT:
            reg[dst] = m.const('float', literals[a] & 0xFFFFFFFF)
        elif op == T.OP_MOV:
            reg[dst] = reg[a]
        else:
            reg[dst] = b.arith(op, reg.get(a, zero), reg.get(bb, zero), reg.get(dst, zero))
    return b.out


def _tape_body(m: _Module, instrs, literals, phase: str, params, pre=()) -> list:
    """The per-sample phase: 'gather' (prog_gather: E, P, Kv, O0, O1) or
    'scatter' (prog_scatter: Kv, i0, i1, i2, G). LDE a reads the jet's E[a];
    LDP / LDA / LDS a load column a of the group's row in input 0 / 1 / 2:
    the scatter's from the buffer, the gather's from P, which prog_inputs
    filled (slot pre.index((n, a))). STS / ST1 a write O0[a] / O1[a], the
    group's output values, STG a writes G[a]."""
    b = _Body(m)
    if phase == 'gather':
        jet, P, K, O0, O1 = params
        slot = {e: i for i, e in enumerate(pre)}

        def load(op, a):
            if op == T.OP_LDE:
                return b.load('fn_float', jet, m.const('int', a))
            return b.load('fn_float', P, m.const('int', slot[(_IN_OPS[op], a)]))

        def store(op, a, v):
            b.store('fn_float', O0 if op == T.OP_STS else O1, m.const('int', a), value=v)
    else:
        K, G = params[0], params[4]
        rows = [b.emit(_OpLoad, m.ty['uint'], x) for x in params[1:4]]

        def load(op, a):
            n = _IN_OPS[op]
            return b.load('sb_float', *b.buf(f'in{n}', rows[n], a))

        def store(op, a, v):
            b.store('fn_float', G, m.const('int', a), value=v)
    return _emit(m, b, instrs, literals, K, load, store)


def _tap_tape_body(m: _Module, instrs, literals, params) -> list:
    """A traced tap program (prog_tap: G, W, Kv, D): LDE a loads G[a], LDA
    a the tap's weight in op a (W[a]); STS c writes the value to D[c], the
    tap's scatter value for component c. The kernel zeroes D; a component's
    first STS assigns, as 0 + x does not fold under the IEEE-exact mode (one
    add a component, combo and group), and a later one adds."""
    b = _Body(m)
    G, W, K, D = params
    written = set()

    def load(op, a):
        return b.load('fn_float', G if op == T.OP_LDE else W, m.const('int', a))

    def store(op, a, v):
        idx = m.const('int', a)
        if a in written:
            v = b.fop(_OpFAdd, b.load('fn_float', D, idx), v)
        written.add(a)
        b.store('fn_float', D, idx, value=v)
    return _emit(m, b, instrs, literals, K, load, store)


def _map_body(m: _Module, instrs, literals, slots_in, slots_out, params) -> list:
    """A map program (map.comp.glsl's map_prog: i, K, red): LDP j loads input j
    at element i from its tensor's binding (slots_in[j]); STS m stores output
    m (binding slots_out[m]), STG the value the call reduces."""
    b = _Body(m)
    i_p, K, red = params
    i = b.emit(_OpLoad, m.ty['uint'], i_p)
    member = m.const('int', 0)
    t = lambda s: m.blocks[f'T{s}Buffer']

    def load(op, a):
        return b.load('sb_float', t(slots_in[a]), member, i)

    def store(op, a, v):
        if op == T.OP_STG:
            b.out.append([_OpStore, red, v])
        else:
            b.store('sb_float', t(slots_out[a]), member, i, value=v)
    return _emit(m, b, instrs, literals, K, load, store)


def splice_map(spv: bytes, instrs, literals, slots_in, slots_out) -> bytes:
    """map with map_prog replaced by a map program's tape (gsvk/map.py):
    input j and output m read and write the bindings slots_in[j] and
    slots_out[m]."""
    m = _Module(spv)
    m.replace_body(_STUBS['map'], lambda p: _map_body(m, instrs, literals, slots_in, slots_out, p))
    return m.bytes()


def bake(spv: bytes, values: dict) -> bytes:
    """The module with the 32-bit spec constants of the ids in ``values``
    made constants of those values (OpSpecConstant to OpConstant, their
    SpecId dropped): what a program fixes is in its module, and a
    pipeline's specialisation carries only what varies by call."""
    w = array.array('I')
    w.frombytes(spv)
    by_id, i = {}, 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xFFFF
        if op == _OpDecorate and w[i + 2] == _SpecId and w[i + 3] in values:
            by_id[w[i + 1]] = values[w[i + 3]] & 0xFFFFFFFF
        i += n
    out, i = w[:5], 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xFFFF
        if op == _OpSpecConstant and w[i + 2] in by_id:
            assert n == 4, 'a 32-bit spec constant'
            out.extend(((4 << 16) | _OpConstant, w[i + 1], w[i + 2], by_id[w[i + 2]]))
        elif not (op == _OpDecorate and w[i + 2] == _SpecId and w[i + 1] in by_id):
            out.extend(w[i:i + n])
        i += n
    return out.tobytes()


def splice(spv: bytes, gather=None, scatter=None, tap=None) -> bytes:
    """The module with its program stubs replaced: gather / scatter / tap
    are the (instrs, literals) of a Tape (gsvk/_trace.py): a gather's program
    (its input loads go to prog_inputs, in input_slots order), a scatter's
    per-sample program and its tap program."""
    m = _Module(spv)
    if tap is not None:
        m.replace_body(_STUBS['tap'], lambda p: _tap_tape_body(m, tap[0], tap[1], p))
    if gather is not None:
        pre = input_slots(gather[0])
        m.replace_body(_STUBS['inputs'], lambda p: _inputs_body(m, pre, p))
        m.replace_body(_STUBS['gather'],
                       lambda p: _tape_body(m, gather[0], gather[1], 'gather', p, pre))
    if scatter is not None:
        m.replace_body(_STUBS['scatter'],
                       lambda p: _tape_body(m, scatter[0], scatter[1], 'scatter', p))
    return m.bytes()
