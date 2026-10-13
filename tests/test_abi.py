"""Host constants vs the shipped shaders' interface (no GPU needed).

The host fills the meta UBOs by offset, binds by binding number and
passes spec constants by position; the shaders are synced verbatim
from the C tree. This reflects the committed SPIR-V (what actually
runs) and fails with a precise message if a re-sync moved anything.
"""

from __future__ import annotations

import importlib.util
import os
import re
import struct
import unittest
from importlib.resources import files

from gsvk import _abi as A
from gsvk import _pipeline as P
from gsvk import knobs
from gsvk.validate import MAX_NDIM

SHADERS = files('gsvk') / 'shaders'
SPIRV = SHADERS / 'spirv'

# SPIR-V opcodes / enums used below.
_OP_NAME, _OP_MEMBER_NAME, _OP_EXEC_MODE, _OP_CONSTANT = 5, 6, 16, 43
_OP_TYPE_ARRAY, _OP_TYPE_STRUCT, _OP_TYPE_POINTER, _OP_VARIABLE = 28, 30, 32, 59
_OP_SPEC_CONSTANT_COMPOSITE, _OP_DECORATE, _OP_MEMBER_DECORATE = 51, 71, 72
_DEC_SPEC_ID, _DEC_ARRAY_STRIDE, _DEC_BUILTIN, _DEC_BINDING, _DEC_SET, _DEC_OFFSET = 1, 6, 11, 33, 34, 35
_SC_UNIFORM, _SC_STORAGE_BUFFER = 2, 12
_MODE_LOCAL_SIZE, _BUILTIN_WORKGROUP_SIZE = 17, 25


def _string(words) -> str:
    return b''.join(struct.pack('<I', w) for w in words).split(b'\0', 1)[0].decode()


def reflect(spv_name: str) -> dict:
    """Bindings, meta-block layout (and the fields of a record array in it),
    spec ids and local size of one .spv."""
    data = (SPIRV / f'{spv_name}.spv').read_bytes()
    w = struct.unpack(f'<{len(data) // 4}I', data)
    names, member_names, consts, arrays, structs, ptrs, vars_ = {}, {}, {}, {}, {}, {}, {}
    elems = {}
    deco, member_off, stride, composites, local_size = {}, {}, {}, {}, None
    i = 5
    while i < len(w):
        n, op, a = w[i] >> 16, w[i] & 0xFFFF, w[i + 1:i + (w[i] >> 16)]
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

    bindings, meta, records = {}, None, {}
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
                if el in structs:   # {field: (stride, [(member, offset)])}
                    records[member_names[(ty, m)]] = (stride[mty], [
                        (member_names[(el, j)], member_off[(el, j)]) for j in range(len(structs[el]))])
            meta = (d[_DEC_BINDING], fields)

    spec = {deco[t][_DEC_SPEC_ID]: names.get(t, '?') for t in deco if _DEC_SPEC_ID in deco[t]}
    for cid, parts in composites.items():  # local_size_x_id: WorkgroupSize builtin
        if deco.get(cid, {}).get(_DEC_BUILTIN) == _BUILTIN_WORKGROUP_SIZE:
            local_size = ('spec', deco[parts[0]][_DEC_SPEC_ID])
    return dict(bindings=bindings, meta=meta, records=records, spec=spec, local_size=local_size)


def _kinds(types) -> dict:
    return {i: 'UBO' if t == A._UBO else 'SSBO' for i, t in enumerate(types)}


FWD_SPVS = ('kernel_apply_fwd_tuned',)
ADJ_SPVS = ('kernel_apply_adj_tuned', 'kernel_apply_adj_tuned_af', 'kernel_apply_adj_tuned_nosg',
            'kernel_apply_adj_tuned_af_nosg', 'kernel_apply_adj_tuned_grp',
            'kernel_apply_adj_tuned_af_grp')
APPLY_SPVS = FWD_SPVS + ADJ_SPVS
ENCODE_SPVS = ('kernel_encode_tuned', 'kernel_count_tuned', 'kernel_scan_tuned',
               'kernel_scan_reduce_tuned', 'kernel_scan_add_tuned', 'kernel_indices_tuned',
               'kernel_permute_tuned', 'kernel_unpermute_tuned')
# GLSL name of each host spec field (gsvk._abi.FWD_SPEC / ADJ_SPEC give the ids).
SPEC_GLSL = {'ndim': 'NDIM', 'max_cached_ch': 'MAX_CACHED_CH', 'tile_k': 'TILE_K',
             'wg_size': 'WG_SIZE', 'smem_floats': 'SMEM_FLOATS',
             'max_register_ch': 'MAX_REGISTER_CH', 'cluster_add': 'CLUSTER_ADD',
             'table_period': 'SPEC_TABLE_PERIOD', 'stride': 'SPEC_STRIDE',
             'identity_mask': 'SPEC_IDENTITY_MASK',
             'overwrite': 'OVERWRITE', 'coalesce_dual': 'COALESCE_DUAL',
             'combo_split0': 'COMBO_SPLIT0', 'combo_split1': 'COMBO_SPLIT1',
             'dim0_cache': 'DIM0_CACHE', 'nact': 'SPEC_NACT', 'sg_full': 'SG_FULL', 'runs': 'RUNS',
             'queue': 'QUEUE',
             **{f: f'SPEC_{f.upper()}' for f in A.DEGP1_FIELDS + A.X_COL_FIELDS}}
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


def opcodes(spv: bytes) -> set:
    words = memoryview(spv).cast('I')
    ops, i = set(), 5
    while i < len(words):
        ops.add(int(words[i] & 0xFFFF))
        i += max(words[i] >> 16, 1)
    return ops


# OpGroupNonUniform integer and logical reductions (IAdd, IMul, S/U/F Min and
# Max, bitwise and logical And / Or / Xor). NVIDIA lowers integer reductions
# to REDUX, whose guard 595.91 miscompiles (TUNING §1.11).
_OP_GROUP_INT_REDUCTIONS = {349, 351, 353, 354, 355, 356, 357, 358,
                            359, 360, 361, 362, 363, 364}
# Encode family: spec tuples are (ndim,) or ().
ENCODE_SPEC = {'kernel_encode_tuned': 1, 'kernel_count_tuned': 3, 'kernel_indices_tuned': 2}
# Host dispatches ceil(n / LOCAL_SIZE_X) workgroups of these.
LOCAL_SIZE_SPVS = ('kernel_encode_tuned', 'kernel_count_tuned', 'kernel_indices_tuned',
                   'kernel_permute_tuned', 'kernel_unpermute_tuned')
SCAN_GLSL = ('kernel_scan_tuned', 'kernel_scan_reduce_tuned', 'kernel_scan_add_tuned')


class ShaderAbi(unittest.TestCase):

    def test_apply_meta_layout(self):
        want = [(f, 4 * i, 1) for i, f in
                enumerate(('n_samples', 'n_channels', 'num_combos', 'adjoint'))]
        want.append(('dim', 16, MAX_NDIM))
        record = [(f, 4 * (A._AM[f].start - 4)) for f in A._APPLY_FIELDS]
        for spv in APPLY_SPVS:
            r = reflect(spv)
            binding, fields = r['meta']
            with self.subTest(spv=spv):
                self.assertEqual(binding, A._APPLY_BINDINGS.index(A._UBO))
                self.assertEqual([(n, o, c) for n, o, c, _ in fields], want)
                self.assertEqual(r['records'], {'dim': (4 * A._AM['order'].step, record)})
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.APPLY_META_INTS)

    def test_pack_degp1(self):
        """Spec ids 9, 16, 22, 23 hold dim d's degp1 at bits 4*(d%8) of word
        d//8, as signed int32; the decode below is the shader's spec_degp1()."""
        degs = [4, 3, 16, 2, 1, 5, 6, 15, 7, 2] + [3] * 21 + [9]
        words = A.pack_degp1(degs)
        self.assertEqual(tuple(words), A.DEGP1_FIELDS)
        w = list(words.values())
        self.assertEqual((w[0], w[3]), (0xF6512034 - (1 << 32), 0x93333333 - (1 << 32)))
        for d, g in enumerate(degs):
            self.assertEqual((w[d // 8] >> (4 * (d & 7))) & 15, g if g <= 15 else 0)
        self.assertEqual(A.pack_degp1([4]), dict(zip(A.DEGP1_FIELDS, (4, 0, 0, 0))))

    def test_pack_identity_mask(self):
        """Spec id 10: bit d for dim d, as signed int32 (dim 31 the sign bit)."""
        self.assertEqual(A.pack_identity_mask([False, True, True]), 6)
        self.assertEqual(A.pack_identity_mask([True] * 32), -1)

    def test_spec_words_hold_max_ndim(self):
        """The per-dim spec words have room for MAX_NDIM dims: 8 degp1
        nibbles a word, 6 five-bit columns (0 .. 31) a word, and one int32
        identity mask."""
        self.assertGreaterEqual(8 * len(A.DEGP1_FIELDS), MAX_NDIM)
        self.assertGreaterEqual(6 * len(A.X_COL_FIELDS), MAX_NDIM)
        self.assertLessEqual(MAX_NDIM, 32)

    def test_pipeline_stats_spec(self):
        """scripts/pipeline_stats.py builds its own spec tuples; it must know
        every spec field."""
        path = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'pipeline_stats.py')
        spec = importlib.util.spec_from_file_location('pipeline_stats', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for adjoint, fields in ((False, A.FWD_SPEC_FIELDS), (True, A.ADJ_SPEC_FIELDS)):
            self.assertEqual(len(mod.default_spec(3, 4, adjoint, None)), len(fields))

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
        text = (SHADERS / 'kernel_apply_common.glsl').read_text()
        defaults = {f'x_col_{m[1]}': int(m[2], 16)
                    for m in re.finditer(r'const int SPEC_X_COL_(\d) = 0x([0-9A-F]+);', text)}
        self.assertEqual(defaults, A.pack_x_col(range(32)))

    def test_encode_meta_layout(self):
        for spv in ENCODE_SPVS:
            binding, fields = reflect(spv)['meta']
            by_name = {n: (o, c) for n, o, c, _ in fields}
            with self.subTest(spv=spv):
                self.assertEqual(binding, A._ENCODE_BINDINGS.index(A._UBO))
                self.assertEqual([o for _, o, _, _ in fields[:4]], [0, 4, 8, 12])
                self.assertEqual([n for n, *_ in fields[:2]], ['n_samples', 'B'])
                self.assertEqual(by_name['n_knots'], (4 * A._EM_N_KNOTS.start, MAX_NDIM))
                self.assertEqual(by_name['kv_offset'], (4 * A._EM_KV_OFFSET.start, MAX_NDIM))
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.ENCODE_META_INTS)
                if 'permute' in spv:  # host writes stride at [3]
                    self.assertEqual(fields[3][0], 'stride')

    def test_bindings(self):
        for spvs, host in ((APPLY_SPVS, A._APPLY_BINDINGS), (ENCODE_SPVS, A._ENCODE_BINDINGS)):
            want = _kinds(host)
            for spv in spvs:
                with self.subTest(spv=spv):
                    got = reflect(spv)['bindings']
                    self.assertEqual({b: want.get(b) for b in got}, got)

    def test_spec_constants(self):
        """Each apply module declares exactly the constant ids of its host
        spec table, under the expected names; the shared ids agree."""
        for spv in APPLY_SPVS:
            table = A.FWD_SPEC if spv in FWD_SPVS else A.ADJ_SPEC
            want = {i: SPEC_GLSL[f] for f, i in table}
            with self.subTest(spv=spv):
                r = reflect(spv)
                # glslang folds the local_size_x_id constant into the
                # (unnamed) WorkgroupSize composite; identify it by that.
                wg = dict(table)['wg_size']
                self.assertEqual(r['local_size'], ('spec', wg))
                self.assertEqual(sorted(r['spec']), sorted(want))
                self.assertEqual({i: n for i, n in r['spec'].items() if i != wg},
                                 {i: n for i, n in want.items() if i != wg})
        self.assertEqual(len(set(A.FWD_SPEC_IDS)), len(A.FWD_SPEC_IDS))
        self.assertEqual(len(set(A.ADJ_SPEC_IDS)), len(A.ADJ_SPEC_IDS))
        self.assertNotIn(11, A.FWD_SPEC_IDS + A.ADJ_SPEC_IDS)   # IS_ADJOINT, retired
        for spv in ENCODE_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(sorted(reflect(spv)['spec']), list(range(ENCODE_SPEC.get(spv, 0))))

    def test_map_abi(self):
        """kernel_map: bindings, the meta UBO, MAP_RED's id and the workgroup
        size the host dispatches by (gsvk/_abi.py MAP_*)."""
        r = reflect('kernel_map')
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
        """Each adjoint build declares the subgroup ops its fallback rung
        promises (C11): _grp basic|vote|arith|ballot|shuffle, plain
        basic|vote|arith, _nosg none. The forward declares none, and no
        float atomics, so one build loads on every device."""
        for spv in ADJ_SPVS:
            with self.subTest(spv=spv):
                need = P.required_subgroup_ops(P._load_spv(spv))
                self.assertEqual(need, {'nosg': 0, 'grp': 0x1f}.get(spv.rsplit('_', 1)[1], 0x7))
                self.assertEqual(_CAP_ATOMIC_FLOAT32_ADD in capabilities(P._load_spv(spv)),
                                 '_af' in spv)
        for spv in FWD_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(P.required_subgroup_ops(P._load_spv(spv)), 0)
                self.assertNotIn(_CAP_ATOMIC_FLOAT32_ADD, capabilities(P._load_spv(spv)))

    def test_grouped_builds_reduce_no_integers(self):
        """The grouped adjoint builds (the NVIDIA default) use no subgroup
        min / max or other integer reduction: NVIDIA lowers those to REDUX,
        whose guard 595.91 miscompiles, so this keeps the grouped module clear
        of that fault without a GPU. Float adds, shuffles, ballots and votes
        are fine."""
        for spv in ADJ_SPVS:
            if not spv.endswith('_grp'):
                continue
            with self.subTest(spv=spv):
                found = opcodes(P._load_spv(spv)) & _OP_GROUP_INT_REDUCTIONS
                self.assertEqual(found, set())

    def test_dim0_cache_max(self):
        text = (SHADERS / 'kernel_apply_common.glsl').read_text()
        self.assertEqual(int(re.search(r'const int DIM0_CACHE_MAX = (\d+);', text)[1]),
                         knobs.DIM0_CACHE_MAX)

    def test_scan_tile(self):
        # A #define folded into literals: only visible in the GLSL.
        for name in SCAN_GLSL:
            text = (SHADERS / f'{name}.comp.glsl').read_text()
            with self.subTest(glsl=name):
                self.assertEqual(int(re.search(r'#define\s+SCAN_TILE\s+(\d+)', text)[1]),
                                 A.SCAN_TILE)


if __name__ == '__main__':
    unittest.main()
