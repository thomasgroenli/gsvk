"""Host constants vs the shipped shaders' interface (no GPU needed).

The host fills the meta UBOs by offset, binds by binding number and
passes spec constants by id. This reflects the committed SPIR-V (what
actually runs) and fails with a precise message if a shader edit moved
anything: the walk modules (gsvk.Gather, gsvk.Scatter), the encode and
order families and gsvk.Map.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from importlib.resources import files

import numpy as np

import gsvk
from gsvk import _abi as A
from gsvk import _pipeline as P
from gsvk import _spirv, _trace
from gsvk import knobs, ops
from gsvk._abi import MAX_NDIM

SHADERS = files('gsvk') / 'shaders'
SPIRV = SHADERS / 'spirv'

# SPIR-V opcodes / enums used below.
_OP_NAME, _OP_MEMBER_NAME, _OP_EXEC_MODE, _OP_CONSTANT = 5, 6, 16, 43
_OP_TYPE_ARRAY, _OP_TYPE_STRUCT, _OP_TYPE_POINTER, _OP_VARIABLE = 28, 30, 32, 59
_OP_SPEC_CONSTANT_COMPOSITE, _OP_DECORATE, _OP_MEMBER_DECORATE = 51, 71, 72
_DEC_SPEC_ID, _DEC_ARRAY_STRIDE, _DEC_BUILTIN, _DEC_BINDING, _DEC_SET, _DEC_OFFSET = 1, 6, 11, 33, 34, 35
_SC_UNIFORM, _SC_STORAGE_BUFFER = 2, 12
_MODE_LOCAL_SIZE, _BUILTIN_WORKGROUP_SIZE = 17, 25
# Reads: the operand words that are ids. Instructions that read none
# (debug, annotations, constants, literal-only declarations) ...
_NO_READS = {2, 3, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 21, 22, 43, 48, 49, 50, 71, 72, 330}
# ... and those whose operands past the first n are literals (load / store
# memory operands, composite indices, shuffle components, switch cases,
# merge controls, vector and matrix sizes).
_ID_HEAD = {23: 2, 24: 2, 61: 3, 62: 2, 79: 4, 81: 3, 82: 4, 246: 2, 247: 1, 251: 2}
_OP_EXT_INST = 12


def _string(words) -> str:
    return b''.join(struct.pack('<I', w) for w in words).split(b'\0', 1)[0].decode()


def reflect(spv_name) -> dict:
    """Bindings, meta-block layout (and the fields of a record array in it),
    spec ids (and those some instruction reads), named constants and local
    size of one .spv (a shipped module's name, or a module's bytes)."""
    data = spv_name if isinstance(spv_name, bytes) else (SPIRV / f'{spv_name}.spv').read_bytes()
    w = struct.unpack(f'<{len(data) // 4}I', data)
    names, member_names, consts, arrays, structs, ptrs, vars_ = {}, {}, {}, {}, {}, {}, {}
    elems = {}
    deco, member_off, stride, composites, local_size = {}, {}, {}, {}, None
    read = set()
    i = 5
    while i < len(w):
        n, op, a = w[i] >> 16, w[i] & 0xFFFF, w[i + 1:i + (w[i] >> 16)]
        if op == _OP_EXT_INST:
            read.update(a[:3] + a[4:])
        elif op not in _NO_READS:
            read.update(a[:_ID_HEAD.get(op, len(a))])
        if op == _OP_NAME:
            names[a[0]] = _string(a[1:])
        elif op == _OP_MEMBER_NAME:
            member_names[(a[0], a[1])] = _string(a[2:])
        elif op == _OP_CONSTANT:
            consts[a[1]] = a[2]
        elif op == _OP_TYPE_ARRAY:
            arrays[a[0]] = a[2]
            elems[a[0]] = a[1]
        elif op == _OP_TYPE_STRUCT:
            structs[a[0]] = list(a[1:])
        elif op == _OP_TYPE_POINTER:
            ptrs[a[0]] = a[2]
        elif op == _OP_VARIABLE:
            vars_[a[1]] = (ptrs.get(a[0]), a[2])
        elif op == _OP_SPEC_CONSTANT_COMPOSITE:
            composites[a[1]] = list(a[2:])
        elif op == _OP_DECORATE:
            deco.setdefault(a[0], {})[a[1]] = a[2] if len(a) > 2 else None
            if a[1] == _DEC_ARRAY_STRIDE:
                stride[a[0]] = a[2]
        elif op == _OP_MEMBER_DECORATE and a[2] == _DEC_OFFSET:
            member_off[(a[0], a[1])] = a[3]
        elif op == _OP_EXEC_MODE and a[1] == _MODE_LOCAL_SIZE:
            local_size = a[2]
        i += n

    bindings, meta, metas, records = {}, None, {}, {}
    for vid, (ty, sc) in vars_.items():
        d = deco.get(vid, {})
        if _DEC_BINDING not in d:
            continue
        assert d.get(_DEC_SET) == 0, (spv_name, vid)
        kind = {_SC_UNIFORM: 'UBO', _SC_STORAGE_BUFFER: 'SSBO'}[sc]
        prev = bindings.setdefault(d[_DEC_BINDING], kind)
        assert prev == kind, (spv_name, d[_DEC_BINDING])
        if kind == 'UBO':
            fields = []
            for m, mty in enumerate(structs[ty]):
                count = consts[arrays[mty]] if mty in arrays else 1
                size = 4 * count if mty not in arrays else stride[mty] * count
                fields.append((member_names[(ty, m)], member_off[(ty, m)], count, size))
                el = elems.get(mty)
                if el in structs:   # {field: (stride, [(member, offset, count)])}
                    records[member_names[(ty, m)]] = (stride[mty], [
                        (member_names[(el, j)], member_off[(el, j)],
                         consts[arrays[t]] if t in arrays else 1)
                        for j, t in enumerate(structs[el])])
            meta = (d[_DEC_BINDING], fields)
            metas[d[_DEC_BINDING]] = fields

    spec = {deco[t][_DEC_SPEC_ID]: names.get(t, '?') for t in deco if _DEC_SPEC_ID in deco[t]}
    reads = {deco[t][_DEC_SPEC_ID] for t in deco if _DEC_SPEC_ID in deco[t] and t in read}
    for cid, parts in composites.items():  # local_size_x_id: WorkgroupSize builtin
        if deco.get(cid, {}).get(_DEC_BUILTIN) == _BUILTIN_WORKGROUP_SIZE:
            local_size = ('spec', deco[parts[0]][_DEC_SPEC_ID])
    named = {names[t]: v for t, v in consts.items() if t in names}
    return dict(bindings=bindings, meta=meta, metas=metas, records=records, spec=spec,
                reads=reads, named=named, local_size=local_size)


def _kinds(types) -> dict:
    return {i: 'UBO' if t == A._UBO else 'SSBO' for i, t in enumerate(types)}


GATHER_SPVS = ('gather',)
SCATTER_SPVS = ('scatter', 'scatter_af', 'scatter_nosg', 'scatter_af_nosg',
                'scatter_grp', 'scatter_af_grp')
WALK_SPVS = GATHER_SPVS + SCATTER_SPVS
ENCODE_SPVS = ('encode', 'count', 'scan',
               'scan_reduce', 'scan_add', 'indices', 'permute')
ORDER_SPVS = ('order_changes', 'order_mark', 'order_dilate', 'order_hist')
ORDER_SPEC = {'order_dilate': {0: 'AXIS'}, 'order_hist': {0: 'SPACE', 1: 'SLOT'}}
# GLSL name of each host spec field (gsvk._abi.PROG_SPEC gives the ids).
SPEC_GLSL = {'ndim': 'NDIM', 'max_cached_ch': 'MAX_CACHED_CH', 'tile_k': 'TILE_K',
             'wg_size': 'WG_SIZE', 'smem_floats': 'SMEM_FLOATS',
             'max_register_ch': 'MAX_REGISTER_CH', 'cluster_add': 'CLUSTER_ADD',
             'table_period': 'SPEC_TABLE_PERIOD', 'stride': 'SPEC_STRIDE',
             'identity_mask': 'SPEC_IDENTITY_MASK',
             'coalesce_dual': 'COALESCE_DUAL',
             'combo_split0': 'COMBO_SPLIT0', 'combo_split1': 'COMBO_SPLIT1',
             'dim0_cache': 'DIM0_CACHE', 'nact': 'SPEC_NACT', 'sg_full': 'SG_FULL', 'runs': 'RUNS',
             'queue': 'QUEUE',
             **{f: f'SPEC_{f.upper()}' for f in A.X_COL_FIELDS}}
_OP_CAPABILITY, _CAP_ATOMIC_FLOAT32_ADD = 17, 6033


def capabilities(spv: bytes) -> set:
    words = memoryview(spv).cast('I')
    caps, i = set(), 5
    while i < len(words):
        n, op = words[i] >> 16, words[i] & 0xFFFF
        if op == _OP_CAPABILITY:
            caps.add(int(words[i + 1]))
        i += max(n, 1)
    return caps


# Encode family: spec tuples are (ndim,) or ().
ENCODE_SPEC = {'encode': 1, 'count': 3, 'indices': 2, 'permute': 1}
# Host dispatches ceil(n / LOCAL_SIZE_X) workgroups of these.
LOCAL_SIZE_SPVS = ('encode', 'count', 'indices', 'permute') + ORDER_SPVS
SCAN_GLSL = ('scan', 'scan_reduce', 'scan_add')


class ShaderAbi(unittest.TestCase):

    def test_pack_identity_mask(self):
        """Spec id 10: bit d for dim d, as signed int32 (dim 31 the sign bit)."""
        self.assertEqual(A.pack_identity_mask([False, True, True]), 6)
        self.assertEqual(A.pack_identity_mask([True] * 32), -1)

    def test_spec_words_hold_max_ndim(self):
        """The per-dim spec words have room for MAX_NDIM dims: 6 five-bit
        columns (0 .. 31) a word, and one int32 identity mask."""
        self.assertGreaterEqual(6 * len(A.X_COL_FIELDS), MAX_NDIM)
        self.assertLessEqual(MAX_NDIM, 32)

    def test_pack_x_col(self):
        """Spec ids 18, 19, 24-27 hold x's column of shader dim d at bits
        5*(d%6) of word d//6; the decode below is the shader's x_col(). The
        shader's defaults are the identity map."""
        perm = [(7 * d + 3) % 32 for d in range(32)]
        words = A.pack_x_col(perm)
        self.assertEqual(tuple(words), A.X_COL_FIELDS)
        w = list(words.values())
        for d, col in enumerate(perm):
            self.assertEqual((w[d // 6] >> (5 * (d % 6))) & 31, col)
        self.assertEqual(A.pack_x_col(range(6))['x_col_0'], 0x0A418820)
        text = (SHADERS / 'walk_common.glsl').read_text()
        defaults = {f'x_col_{m[1]}': int(m[2], 16)
                    for m in re.finditer(r'const int SPEC_X_COL_(\d) = 0x([0-9A-F]+);', text)}
        self.assertEqual(defaults, A.pack_x_col(range(32)))

    def test_encode_meta_layout(self):
        for spv in ENCODE_SPVS:
            binding, fields = reflect(spv)['meta']
            by_name = {n: (o, c) for n, o, c, _ in fields}
            with self.subTest(spv=spv):
                self.assertEqual(binding, A._ENCODE_BINDINGS.index(A._UBO))
                self.assertEqual([(n, o) for n, o, _, _ in fields[:4]],
                                 [('n_samples', 0), ('B', 4), ('stride', 4 * A._EM_STRIDE),
                                  ('pad', 12)])
                self.assertEqual(by_name['n_knots'], (4 * A._EM_N_KNOTS.start, MAX_NDIM))
                self.assertEqual(by_name['kv_offset'], (4 * A._EM_KV_OFFSET.start, MAX_NDIM))
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.ENCODE_META_INTS)

    def test_bindings(self):
        """The encode family (the gather and scatter: ProgAbi)."""
        want = _kinds(A._ENCODE_BINDINGS)
        for spv in ENCODE_SPVS:
            with self.subTest(spv=spv):
                got = reflect(spv)['bindings']
                self.assertEqual({b: want.get(b) for b in got}, got)

    def test_spec_constants(self):
        """The encode family declares the ids the host fills; retired ids stay
        unused, by the host and by every walk module (the gather and scatter's
        own: ProgAbi)."""
        self.assertEqual(set(A.PROG_SPEC_IDS) & A.RETIRED_SPEC_IDS, set())
        for spv in WALK_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(set(reflect(spv)['spec']) & A.RETIRED_SPEC_IDS, set())
        for spv in ENCODE_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(sorted(reflect(spv)['spec']), list(range(ENCODE_SPEC.get(spv, 0))))

    def test_spec_ids_read(self):
        """Every id the encode, order and map modules declare is read; the
        walk modules may declare ids they ignore (prog_common.glsl declares
        the gather's and the scatter's), but every id the host fills is read
        by some build."""
        for spv in ENCODE_SPVS + ORDER_SPVS + ('map',):
            r = reflect(spv)
            with self.subTest(spv=spv):
                self.assertEqual(set(r['spec']) - r['reads'], set())
        read = set().union(*(reflect(spv)['reads'] for spv in WALK_SPVS))
        self.assertEqual(set(A.PROG_SPEC_IDS) - read, set())

    def test_order_abi(self):
        """The order family (gsvk/_orderkernel.py): the encode family's
        bindings, the meta UBO (binding 4) as gsvk/_abi.py _OM_BOUNDS / _OM,
        and each module's spec ids."""
        header = ('n_samples', 'ndim', 'start', 'n_levels', 'key_total', 'cells', 'pad0', 'pad1')
        want = [(f, 4 * i, 1) for i, f in enumerate(header)]
        want.append(('bounds', 4 * A._OM_BOUNDS.start, A.ORDER_MAX_LEVELS))
        want += [(f, 4 * s.start, s.stop - s.start) for f, s in A._OM.items()]
        kinds = _kinds(A._ENCODE_BINDINGS)
        for spv in ORDER_SPVS:
            r = reflect(spv)
            binding, fields = r['meta']
            with self.subTest(spv=spv):
                self.assertEqual({b: kinds.get(b) for b in r['bindings']}, r['bindings'])
                self.assertEqual(binding, A._ENCODE_BINDINGS.index(A._UBO))
                self.assertEqual([(n, o, c) for n, o, c, _ in fields], want)
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.ORDER_META_INTS)
                self.assertEqual(r['spec'], ORDER_SPEC.get(spv, {}))

    def test_map_abi(self):
        """map: bindings, the meta UBO, MAP_RED's id and the workgroup
        size the host dispatches by (gsvk/_abi.py MAP_*)."""
        r = reflect('map')
        self.assertEqual(r['bindings'], _kinds(A._MAP_BINDINGS))
        binding, fields = r['meta']
        self.assertEqual(binding, A._MAP_BINDINGS.index(A._UBO))
        self.assertEqual([(n, o, c) for n, o, c, _ in fields],
                         [('n', 0, 1), ('nk', 4, 1), ('red_slot', 8, 1), ('red_lo', 12, 1),
                          ('kmap', 16, A.MAP_MAX_K)])
        self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.MAP_META_INTS)
        self.assertEqual(r['spec'], {i: 'MAP_RED' for i in A.MAP_SPEC_IDS})
        self.assertEqual(r['local_size'], A.MAP_WG)

    def test_local_size(self):
        for spv in LOCAL_SIZE_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(reflect(spv)['local_size'], A.LOCAL_SIZE_X)

    def test_subgroup_capabilities(self):
        """Each scatter build declares the subgroup ops its fallback rung
        promises (C11): _grp basic|vote|arith|ballot|shuffle, plain
        basic|vote|arith, _nosg none. The gather declares none, and no
        float atomics, so one build loads on every device."""
        for spv in SCATTER_SPVS:
            with self.subTest(spv=spv):
                need = P.required_subgroup_ops(P._load_spv(spv))
                self.assertEqual(need, {'nosg': 0, 'grp': 0x1f}.get(spv.rsplit('_', 1)[-1], 0x7))
                self.assertEqual(_CAP_ATOMIC_FLOAT32_ADD in capabilities(P._load_spv(spv)),
                                 '_af' in spv)
        for spv in GATHER_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(P.required_subgroup_ops(P._load_spv(spv)), 0)
                self.assertNotIn(_CAP_ATOMIC_FLOAT32_ADD, capabilities(P._load_spv(spv)))

    def test_dim0_cache_max(self):
        text = (SHADERS / 'walk_common.glsl').read_text()
        self.assertEqual(int(re.search(r'const int DIM0_CACHE_MAX = (\d+);', text)[1]),
                         knobs.DIM0_CACHE_MAX)

    def test_scan_tile(self):
        # A #define folded into literals: only visible in the GLSL.
        for name in SCAN_GLSL:
            text = (SHADERS / f'{name}.comp.glsl').read_text()
            with self.subTest(glsl=name):
                self.assertEqual(int(re.search(r'#define\s+SCAN_TILE\s+(\d+)', text)[1]),
                                 A.SCAN_TILE)


class ProgAbi(unittest.TestCase):
    """The gather and scatter builds (the walk modules with the programs
    spliced in: gsvk/_spirv.py)."""

    def test_bindings(self):
        kinds = _kinds(A._PROG_BINDINGS)
        self.assertEqual(len(kinds), A.PROG_QUEUE_BINDING + 1)
        for spv in WALK_SPVS:
            with self.subTest(spv):
                # The gather declares every binding, the scatter all but
                # the outputs.
                want = (kinds if spv in GATHER_SPVS
                        else {i: t for i, t in kinds.items() if i not in A.PROG_OUT_BINDINGS})
                self.assertEqual(reflect(spv)['bindings'], want)

    def test_spec_ids(self):
        """Every spec id a module declares is the host's field at that id;
        the gather declares all but the scatter's (cluster add, full
        subgroups, runs, the linear tap), the scatter all but the gather's
        staging (coalesce, combo split, the inputs' count)."""
        self.assertEqual(len(set(A.PROG_SPEC_IDS)), len(A.PROG_SPEC_IDS))
        want = {i: SPEC_GLSL.get(f) or f.upper() for f, i in A.PROG_SPEC}
        want[3] = '?'                       # WG_SIZE: the WorkgroupSize builtin, unnamed
        for spv in WALK_SPVS:
            with self.subTest(spv):
                r = reflect(spv)
                self.assertEqual(r['local_size'], ('spec', 3))
                spec = r['spec']
                self.assertEqual({i: n for i, n in spec.items()}, {i: want[i] for i in spec})
                missing = set(want) - set(spec)
                self.assertEqual(missing, {13, 14, 15, 281} if spv in SCATTER_SPVS
                                 else {6, 21, 28, 212})

    def test_meta_layout(self):
        """The meta UBO as gsvk/_abi.py PROG_META_* and _AM: 4 scalars, a
        record per shader dim, the variants' offsets and degp1 and the
        scalars' slot map (sized by the GLSL's PROG_MAX_VAR and PROG_MAX_K)."""
        head = ('n_samples', 'n_channels', 'num_combos', 'total_coef_floats')
        want = [(f, 4 * i, 1, 4) for i, f in enumerate(head)]
        want += [('dim', 4 * A._PROG_META_HEAD, MAX_NDIM, 4 * len(A._DIM_FIELDS) * MAX_NDIM),
                 ('var_off', 4 * A.PROG_META_VAR_OFF, MAX_NDIM,
                  4 * MAX_NDIM * (A.PROG_MAX_VAR - 1)),
                 ('var_degp1', 4 * A.PROG_META_VAR_DEGP1, MAX_NDIM, 4 * MAX_NDIM * A.PROG_MAX_VAR),
                 ('kmap', 4 * A.PROG_META_KMAP, A.PROG_MAX_K, 4 * A.PROG_MAX_K)]
        record = [(f, 4 * (A._AM[f].start - A._PROG_META_HEAD), 1) for f in A._DIM_FIELDS]
        self.assertEqual(A._PROG_BINDINGS[A.PROG_META_BINDING], A._UBO)
        for spv in WALK_SPVS:
            r = reflect(spv)
            fields = r['metas'][A.PROG_META_BINDING]
            with self.subTest(spv):
                self.assertEqual(fields, want)
                self.assertEqual(r['records'], {'dim': (4 * A._AM['order'].step, record)})
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.PROG_META_INTS)

    def test_nan_preserve_strip(self):
        """The gather and scatter modules declare the IEEE-exact mode, and strip_nan_preserve
        removes exactly its capability and execution-mode instructions."""
        def marks(spv):
            w = struct.unpack(f'<{len(spv) // 4}I', spv)
            i, found = 5, []
            while i < len(w):
                n, op = w[i] >> 16, w[i] & 0xFFFF
                if (op == 17 and w[i + 1] == 4466) or (op == 16 and w[i + 2] == 4461):
                    found.append(op)
                i += n
            return found
        for name in ('gather', 'scatter', 'scatter_af_grp',
                     'scatter_nosg'):
            spv = P._load_spv(name)
            self.assertEqual(sorted(marks(spv)), [16, 17], name)
            out = P.strip_nan_preserve(spv)
            self.assertEqual(marks(out), [], name)
            self.assertEqual(len(spv) - len(out), 24, name)        # 2 + 4 words

    def test_spirv_emission(self):
        """Every arithmetic opcode has its SPIR-V (gsvk/_spirv.py), and the
        spliced modules validate (spirv-val, when on PATH or next to the
        interpreter): a gather of every op, a scatter of its vjp through the
        default tap and through a squaring tap with a scalar."""
        def every_op(E, p, k):
            a, b = E[0][0], E[1][0]
            return [ops.exp(a) + ops.log(b * b + 1.0) + ops.sin(a) * ops.cos(b) + ops.tanh(a)
                    + ops.log1p(b * b) + ops.expm1(a) + ops.pow(b * b + 0.5, a) + ops.atan2(a, b)
                    + ops.min(a, b) + ops.max(a, b) + ops.sign(a) * abs(b) + round(a)
                    + ops.wrap(a, 0.7) + ops.where(a > b, ops.sqrt(a * a + 1.0), 1.0 / (b * b + 1))
                    + ops.rsqrt(a * a + 2.0) + a / (b * b + 1.0) - p[0] * k.w
                    + ops.where(a <= b, a, b)]
        D = gsvk.Derivatives(every_op)
        g = gsvk.Gather(lambda E, p, k: [*every_op(E, p, k), *[E[j][c] for j, c in D.saved]],
                        components=1, k=('w',))
        ns = len(D.saved)
        s = gsvk.Scatter(lambda sv, p, k: D.vjp([sv[1 + i] for i in range(ns)], [sv[0]], p, k=k),
                         components=1, k=('w',))
        sq = gsvk.Scatter(lambda sv, p, k: [sv[0], sv[1]], components=1, k=('w',),
                          tap=lambda G, w, k: [k.w * (G[0] * w[0] + G[1] * w[1]) ** 2])
        used = {i[0] for t in (g._tape, s._tape, s._tap_tape, sq._tap_tape) for i in t.instrs}
        arith = {v for v in _trace._ARITH.values()}
        self.assertEqual(arith - used, set())                      # every op is exercised
        mods = {'gather': _spirv.splice(P._load_spv('gather'),
                                        gather=(g._tape.instrs, g._tape.literals))}
        for name, prog in (('scatter', s), ('square', sq)):
            mods[name] = _spirv.splice(P._load_spv('scatter_af_grp'),
                                       scatter=(prog._tape.instrs, prog._tape.literals),
                                       tap=(prog._tap_tape.instrs, prog._tap_tape.literals))
        ids = dict(A.PROG_SPEC)
        for name, prog in (('gather', g), ('scatter', s), ('square', sq)):
            mods[f'{name} baked'] = _spirv.bake(mods[name], {ids[f]: v for f, v in prog._fixed.items()})
        val = shutil.which('spirv-val') or os.path.join(os.path.dirname(sys.executable), 'spirv-val')
        if not os.path.exists(val):
            self.skipTest('spirv-val not found')
        for name, spv in mods.items():
            with tempfile.NamedTemporaryFile(suffix='.spv') as f:
                f.write(spv)
                f.flush()
                r = subprocess.run([val, '--target-env', 'vulkan1.2',
                                    '--uniform-buffer-standard-layout', f.name],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f'{name}: {r.stdout}{r.stderr}')

    def test_bake(self):
        """A program's module holds the spec constants it fixes as constants
        of its values (gsvk/_spirv.py bake): its spec ids are the call's
        among those the build declares."""
        g = gsvk.Gather(lambda E, a, k: [E[0][0] * a[0] + k.w, E[1][1]], components=2, k=('w',))
        s = gsvk.Scatter(lambda d, k: [d[0], d[1]], components=2,
                         tap=lambda G, w, k: [G[0] * w[0], G[1] * w[0] * w[0]])
        ids = dict(A.PROG_SPEC)
        for kind, spv, prog, tapes in (
                ('gather', 'gather', g, dict(gather=(g._tape.instrs, g._tape.literals))),
                ('scatter', 'scatter_af_grp', s, dict(scatter=(s._tape.instrs, s._tape.literals),
                                                       tap=(s._tap_tape.instrs, s._tap_tape.literals)))):
            base = P._load_spv(spv)
            declared = set(reflect(spv)['spec'])
            r = reflect(_spirv.bake(_spirv.splice(base, **tapes),
                                    {ids[f]: v for f, v in prog._fixed.items()}))
            with self.subTest(kind):
                self.assertEqual(set(prog._fixed), set(A.PROG_PROGRAM_FIELDS))
                self.assertEqual(set(r['spec']), declared & set(A.PROG_CALL_SPEC_IDS))
                for f, v in prog._fixed.items():
                    if ids[f] in declared:
                        self.assertEqual(r['named'][SPEC_GLSL.get(f) or f.upper()],
                                         v & 0xFFFFFFFF, f)

    def test_pack_prog_tables(self):
        """The decode below is the shader's prog_opvar / prog_vdeg / prog_nvar /
        prog_jop / prog_jch, over every dim (MAX_NDIM) and op."""
        rng = np.random.default_rng(0)
        ndim, n_ops = A.MAX_NDIM, A.PROG_MAX_OPS
        vdeg = [list(rng.integers(1, 20, rng.integers(1, 5))) for _ in range(ndim)]
        opvar = [[int(rng.integers(0, len(vdeg[d]))) for d in range(ndim)] for _ in range(n_ops)]
        jet = [(int(rng.integers(0, 16)), int(rng.integers(0, 16))) for _ in range(A.PROG_MAX_JET)]
        w = A.pack_prog_tables(opvar, vdeg)
        self.assertEqual(set(w), {f for f, _ in A.PROG_SPEC if f.startswith(
            ('prog_nvar_', 'prog_opvar_', 'prog_vdeg_'))})
        jw = A.pack_jet(jet)
        self.assertEqual(set(jw), {f for f, _ in A.PROG_SPEC if f.startswith('prog_jetw_')})
        for j in range(n_ops):
            for d in range(ndim):
                e = j * 32 + d
                self.assertEqual((w[f'prog_opvar_{e // 16}'] >> (2 * (e & 15))) & 3, opvar[j][d])
        for d in range(ndim):
            self.assertEqual(((w[f'prog_nvar_{d // 16}'] >> (2 * (d & 15))) & 3) + 1, len(vdeg[d]))
            for v, g in enumerate(vdeg[d]):
                e = d * 4 + v
                self.assertEqual((w[f'prog_vdeg_{e // 8}'] >> (4 * (e & 7))) & 15,
                                 g if g <= 15 else 0)     # past 15: the meta's
        for e, (op, ch) in enumerate(jet):
            b = (jw[f'prog_jetw_{e >> 2}'] >> (8 * (e & 3))) & 255
            self.assertEqual((b & 15, b >> 4), (op, ch))
        for v in [*w.values(), *jw.values()]:
            self.assertTrue(-2 ** 31 <= v < 2 ** 31)

    def test_grouped_builds_have_no_integer_reductions(self):
        """The grouped scatter classifies with ballots, shuffles and votes
        only: no integer subgroup reductions, the source of the NVIDIA 595
        REDUX fault (TUNING §1.11)."""
        integer_reductions = {349, 351, 353, 354, 356, 357, 359, 360, 361}
        for spv in ('scatter_grp', 'scatter_af_grp'):
            data = (SPIRV / f'{spv}.spv').read_bytes()
            words = memoryview(data).cast('I')
            found, i = set(), 5
            while i < len(words):
                n, op = words[i] >> 16, words[i] & 0xFFFF
                if op in integer_reductions:
                    found.add(op)
                i += max(n, 1)
            with self.subTest(spv):
                self.assertEqual(found, set())


if __name__ == '__main__':
    unittest.main()
