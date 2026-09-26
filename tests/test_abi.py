"""Host constants vs the shipped shaders' interface (no GPU needed).

The host fills the meta UBOs by offset, binds by binding number and
passes spec constants by position; the shaders are synced verbatim
from the C tree. This reflects the committed SPIR-V (what actually
runs) and fails with a precise message if a re-sync moved anything.
"""

from __future__ import annotations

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
    """Bindings, meta-block layout, spec ids and local size of one .spv."""
    data = (SPIRV / f'{spv_name}.spv').read_bytes()
    w = struct.unpack(f'<{len(data) // 4}I', data)
    names, member_names, consts, arrays, structs, ptrs, vars_ = {}, {}, {}, {}, {}, {}, {}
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

    bindings, meta = {}, None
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
            meta = (d[_DEC_BINDING], fields)

    spec = {deco[t][_DEC_SPEC_ID]: names.get(t, '?') for t in deco if _DEC_SPEC_ID in deco[t]}
    for cid, parts in composites.items():  # local_size_x_id: WorkgroupSize builtin
        if deco.get(cid, {}).get(_DEC_BUILTIN) == _BUILTIN_WORKGROUP_SIZE:
            local_size = ('spec', deco[parts[0]][_DEC_SPEC_ID])
    return dict(bindings=bindings, meta=meta, spec=spec, local_size=local_size)


def _kinds(types) -> dict:
    return {i: 'UBO' if t == A._UBO else 'SSBO' for i, t in enumerate(types)}


APPLY_SPVS = ('kernel_apply_tuned', 'kernel_apply_tuned_af', 'kernel_apply_tuned_nosg',
              'kernel_apply_tuned_af_nosg', 'kernel_apply_tuned_grp', 'kernel_apply_tuned_af_grp')
ENCODE_SPVS = ('kernel_encode_tuned', 'kernel_count_tuned', 'kernel_scan_tuned',
               'kernel_scan_reduce_tuned', 'kernel_scan_add_tuned', 'kernel_indices_tuned',
               'kernel_permute_tuned', 'kernel_unpermute_tuned')
# Spec tuple Kernel.apply builds (kernel.py, apply_slot.get), by constant_id.
APPLY_SPEC = ('NDIM', 'MAX_CACHED_CH', 'TILE_K', 'WG_SIZE', 'SMEM_FLOATS',
              'MAX_REGISTER_CH', 'CLUSTER_ADD', 'SPEC_TABLE_PERIOD', 'SPEC_STRIDE', 'SPEC_DEGP1_LO',
              'SPEC_IDENTITY_MASK', 'IS_ADJOINT', 'OVERWRITE', 'COALESCE_DUAL',
              'COMBO_SPLIT0', 'COMBO_SPLIT1', 'SPEC_DEGP1_HI', 'DIM0_CACHE')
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
        want += [(f, 4 * A._AM[f].start, MAX_NDIM) for f in A._APPLY_FIELDS]
        for spv in APPLY_SPVS:
            binding, fields = reflect(spv)['meta']
            with self.subTest(spv=spv):
                self.assertEqual(binding, A._APPLY_BINDINGS.index(A._UBO))
                self.assertEqual([(n, o, c) for n, o, c, _ in fields], want)
                self.assertEqual(fields[-1][1] + fields[-1][3], 4 * A.APPLY_META_INTS)

    def test_pack_degp1(self):
        """Spec ids 9 / 16 hold dim d's degp1 at bits 4*(d%8), as signed
        int32; the decode below is the shader's spec_degp1()."""
        degs = [4, 3, 16, 2, 1, 5, 6, 15, 7, 2]
        lo, hi = A.pack_degp1(degs)
        self.assertEqual((lo, hi), (0xF6512034 - (1 << 32), 0x27))
        for d, g in enumerate(degs):
            self.assertEqual(((lo if d < 8 else hi) >> (4 * (d & 7))) & 15, g if g <= 15 else 0)
        self.assertEqual(A.pack_degp1([4]), (4, 0))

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
        for spv in APPLY_SPVS:
            with self.subTest(spv=spv):
                r = reflect(spv)
                # glslang folds the local_size_x_id constant into the
                # (unnamed) WorkgroupSize composite; identify it by that.
                wg = APPLY_SPEC.index('WG_SIZE')
                self.assertEqual(r['local_size'], ('spec', wg))
                self.assertEqual(sorted(r['spec']), list(range(len(APPLY_SPEC))))
                self.assertEqual({i: n for i, n in r['spec'].items() if i != wg},
                                 {i: n for i, n in enumerate(APPLY_SPEC) if i != wg})
        for spv in ENCODE_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(sorted(reflect(spv)['spec']), list(range(ENCODE_SPEC.get(spv, 0))))

    def test_local_size(self):
        for spv in LOCAL_SIZE_SPVS:
            with self.subTest(spv=spv):
                self.assertEqual(reflect(spv)['local_size'], A.LOCAL_SIZE_X)

    def test_subgroup_capabilities(self):
        """Each apply build declares the subgroup ops its fallback rung
        promises (C11): _grp basic|vote|arith|ballot|shuffle, plain
        basic|vote|arith, _nosg none."""
        for spv in APPLY_SPVS:
            with self.subTest(spv=spv):
                need = P.required_subgroup_ops(P._load_spv(spv))
                self.assertEqual(need, {'nosg': 0, 'grp': 0x1f}.get(spv.rsplit('_', 1)[1], 0x7))

    def test_dim0_cache_max(self):
        text = (SHADERS / 'kernel_apply_tuned.comp.glsl').read_text()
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
