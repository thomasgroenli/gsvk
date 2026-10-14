"""Host-side constants of the shader interface: meta UBO layouts, descriptor
bindings, spec-constant order, workgroup and scan tile sizes. They must
match the committed SPIR-V; tests/test_abi.py reflects the modules and
checks them."""

from __future__ import annotations

import volkano as vk

from .validate import MAX_NDIM

LOCAL_SIZE_X = 256   # encode-family shaders' local_size_x
SCAN_TILE = 4096     # MUST equal SCAN_TILE in kernel_scan*_tuned.comp.glsl

INT32_MAX = 0x7FFFFFFF

# Per-dim spec words, enough for MAX_NDIM = 32 dims: each dim's degp1 in 4
# bits, 8 dims a word; x's column of each dim in 5 bits, 6 dims a word.
_DEGP1_SPEC = (('degp1_0', 9), ('degp1_1', 16), ('degp1_2', 22), ('degp1_3', 23))
_X_COL_SPEC = (('x_col_0', 18), ('x_col_1', 19), ('x_col_2', 24), ('x_col_3', 25),
               ('x_col_4', 26), ('x_col_5', 27))
DEGP1_FIELDS = tuple(f for f, _ in _DEGP1_SPEC)
X_COL_FIELDS = tuple(f for f, _ in _X_COL_SPEC)

# Apply spec constants as (field, constant_id), in the order of the spec
# tuple the host builds for each module. The ids are shared by the forward
# and adjoint modules (kernel_apply_common.glsl declares 0-5, 7-10, 16-20, 22-27, 30;
# the forward adds 12-15, the adjoint 6, 21 and 28); 11 was IS_ADJOINT,
# retired when the directions became separate modules.
_APPLY_COMMON_SPEC = (('ndim', 0), ('max_cached_ch', 1), ('tile_k', 2), ('wg_size', 3),
                      ('smem_floats', 4), ('max_register_ch', 5), ('table_period', 7),
                      ('stride', 8), ('identity_mask', 10), ('dim0_cache', 17), ('nact', 20),
                      *_DEGP1_SPEC, *_X_COL_SPEC, ('queue', 30))
FWD_SPEC = _APPLY_COMMON_SPEC + (('overwrite', 12), ('coalesce_dual', 13),
                                 ('combo_split0', 14), ('combo_split1', 15))
ADJ_SPEC = _APPLY_COMMON_SPEC + (('cluster_add', 6), ('sg_full', 21), ('runs', 28))
FWD_SPEC_FIELDS = tuple(f for f, _ in FWD_SPEC)
ADJ_SPEC_FIELDS = tuple(f for f, _ in ADJ_SPEC)
FWD_SPEC_IDS = tuple(i for _, i in FWD_SPEC)
ADJ_SPEC_IDS = tuple(i for _, i in ADJ_SPEC)


def _int32(w: int) -> int:
    """An unsigned 32-bit word as the signed int32 spec data type."""
    return w - (1 << 32) if w >= 1 << 31 else w


def pack_x_col(perm) -> dict[str, int]:
    """Spec ids 18, 19, 24-27 (SPEC_X_COL_0 .. _5): the column of x holding
    shader dim d (perm[d]) in bits 5*(d%6).. of word d//6. The host runs the
    dims sorted by basis order (TUNING §2.6)."""
    words = [0] * len(X_COL_FIELDS)
    for d, col in enumerate(perm):
        words[d // 6] |= col << (5 * (d % 6))
    return dict(zip(X_COL_FIELDS, words))


def pack_degp1(degp1s) -> dict[str, int]:
    """Spec ids 9, 16, 22, 23 (SPEC_DEGP1_0 .. _3): dim d's degp1 in bits
    4*(d%8).. of word d//8, 0 where degp1 > 15 (that dim's Horner then
    loops). Signed int32, the spec data type."""
    words = [0] * len(DEGP1_FIELDS)
    for d, g in enumerate(degp1s):
        if g <= 15:
            words[d // 8] |= g << (4 * (d % 8))
    return dict(zip(DEGP1_FIELDS, map(_int32, words)))


def pack_identity_mask(identity) -> int:
    """Spec id 10 (SPEC_IDENTITY_MASK): bit d set where dim d's table is the
    shared identity table. Signed int32."""
    return _int32(sum(1 << d for d, i in enumerate(identity) if i))

# Apply meta UBO (binding 5, std430): 4 scalars, then a record of the 9
# per-dim fields for each shader dim (TUNING §2.6). _AM[field] selects that
# field of every record. §1.7.
_APPLY_FIELDS = ('coef_period', 'order', 'degp1', 'stride', 'table_period',
                 'primal_extent', 'pstride', 'coef_offset', 'table_offset')
APPLY_META_INTS = 4 + len(_APPLY_FIELDS) * MAX_NDIM
_AM = {name: slice(4 + i, APPLY_META_INTS, len(_APPLY_FIELDS))
       for i, name in enumerate(_APPLY_FIELDS)}

# Encode-family meta UBO (binding 4): n_samples, B, n_channels, stride,
# n_knots[MAX_NDIM], kv_offset[MAX_NDIM].
ENCODE_META_INTS = 4 + 2 * MAX_NDIM
_EM_N_KNOTS = slice(4, 4 + MAX_NDIM)
_EM_KV_OFFSET = slice(4 + MAX_NDIM, 4 + 2 * MAX_NDIM)

# Order statistics (kernel_order_*, docs/ORDER.md §5): meta = 8 header ints
# (n_samples, ndim, start, n_levels, key_total, cells, 2 pad), the window
# lengths, then per-dim records. Result = pairs, changes, then level counts
# of the marked keys (D) and of their stencil image (WS).
ORDER_MAX_LEVELS = 16
ORDER_META_INTS = 8 + ORDER_MAX_LEVELS + 5 * MAX_NDIM
_OM_BOUNDS = slice(8, 8 + ORDER_MAX_LEVELS)
_OM = {name: slice(8 + ORDER_MAX_LEVELS + i * MAX_NDIM, 8 + ORDER_MAX_LEVELS + (i + 1) * MAX_NDIM)
       for i, name in enumerate(('pext', 'tper', 'order', 'stride', 'toff'))}
ORDER_RESULT_INTS = 2 + 2 * ORDER_MAX_LEVELS
#: Largest key space the order maps take (three uint maps of this size).
ORDER_MAX_KEYS = 1 << 26

_SSBO = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
_UBO = vk.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER

# Apply DSL: x, primal, dual, coefs, table (SSBO) + meta (UBO) + the chunk
# queue's counters (SSBO, QUEUE).
_APPLY_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _SSBO, _UBO, _SSBO)
#: Chunk-queue counters: one per grid row y (gl_WorkGroupID.y).
APPLY_QUEUE_ROWS = 16384
# Encode-family DSL: 4 SSBO, meta UBO at 4, SSBO at 5 (unused slots dummy-bound).
_ENCODE_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _UBO, _SSBO)

# ---- gather / scatter (gsvk.Gather, gsvk.Scatter): kernel_gather / kernel_scatter
# (programs spliced in by gsvk/_spirv.py) -------------------------------------------------------

PROG_MAX_OPS, PROG_MAX_VAR, PROG_MAX_JET, PROG_MAX_COMP, PROG_MAX_ORDER0 = 16, 4, 64, 16, 16
PROG_MAX_TAPE, PROG_MAX_LIT, PROG_MAX_K = 512, 32, 16
# DSL: x, primal (gather) / out (scatter), out0 (gather) / in2 (scatter),
# coefs, table (SSBO), apply meta (UBO), in0, the scalars (SSBO), program
# meta (UBO), in1, out1 (gather), in2 (gather), the chunk queue's counters
# (SSBO, QUEUE). A binding a module does not declare is bound to any buffer.
_PROG_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _SSBO, _UBO, _SSBO, _SSBO, _UBO, _SSBO, _SSBO,
                  _SSBO, _SSBO)
PROG_QUEUE_BINDING = 12
# Program meta UBO (binding 8): var_off[MAX_NDIM * PROG_MAX_VAR],
# total_coef_floats, kmap[PROG_MAX_K] (the scalars' elements of binding 7).
PROG_META_TOTAL = MAX_NDIM * PROG_MAX_VAR
PROG_META_KMAP = PROG_META_TOTAL + 1
PROG_META_INTS = PROG_META_KMAP + PROG_MAX_K
# ---- map (gsvk.Map): kernel_map.comp.glsl (programs spliced in by gsvk/_spirv.py) ------

MAP_MAX_T, MAP_MAX_K = 16, 16      # distinct tensors a call binds; scalars a program reads
# Map DSL: the call's tensors (SSBO 0..15), the scalar tensor S (16), the
# reduction's partials and counter (17), meta (UBO 18: n, nk, red_slot, red_lo,
# kmap[MAP_MAX_K]).
_MAP_BINDINGS = (_SSBO,) * MAP_MAX_T + (_SSBO, _SSBO, _UBO)
MAP_META_INTS = 4 + MAP_MAX_K
MAP_SPEC_IDS = (0,)                # MAP_RED: 0 none, 1 sum, 2 max, 3 min, 4 sum as (hi, lo)
MAP_WG = 256                       # kernel_map's local_size_x
# The reduction's grid cap, the same on every device: with the elements per
# lane it fixes the order of the sum's additions (kernel_map.comp.glsl).
MAP_RED_GROUPS = 1024

# Gather / scatter spec constants: apply's common tuple, the forward's
# staging (coalesce, combo split) and the adjoint's scatter ids, then the
# programmable kernels' own (kernel_prog_common.glsl, 200 on). A module
# ignores the ids it does not declare.
_PROG_OWN_SPEC = (
    ('prog_k', 200), ('prog_nops', 201), ('prog_jet', 202), ('prog_ng', 203), ('prog_nk', 204),
    ('prog_nout0', 205), ('prog_nout1', 206), ('prog_nin0', 207), ('prog_nin1', 208),
    ('prog_nin2', 209), ('prog_grouped', 210), ('prog_merge', 211), ('prog_tap_linear', 212),
    ('prog_mask_zero', 213), ('prog_order0', 214),
    *((f'prog_nvar_{i}', 215 + i) for i in range(2)),
    *((f'prog_opvar_{i}', 217 + i) for i in range(32)),
    *((f'prog_vdeg_{i}', 249 + i) for i in range(16)),
    *((f'prog_jetw_{i}', 265 + i) for i in range(16)),
    ('prog_npre', 281),
)
PROG_SPEC = _APPLY_COMMON_SPEC + (('coalesce_dual', 13), ('combo_split0', 14),
                                  ('combo_split1', 15), ('cluster_add', 6), ('sg_full', 21),
                                  ('runs', 28)) + _PROG_OWN_SPEC
PROG_SPEC_FIELDS = tuple(f for f, _ in PROG_SPEC)
PROG_SPEC_IDS = tuple(i for _, i in PROG_SPEC)


def pack_prog_tables(opvar, vdeg, jet) -> dict[str, int]:
    """The programmable kernels' table spec words. opvar[j][d]: the variant
    of shader dim d in op j (2 bits, entry j * 32 + d, 16 a word);
    vdeg[d][v]: degp1 of variant v of dim d (4 bits, entry d * 4 + v, 8 a
    word); nvar(d) - 1 in 2 bits per dim (16 a word); jet: (op, component)
    per entry (8 bits, 4 a word)."""
    ow, dw, jw, nw = [0] * 32, [0] * 16, [0] * 16, [0] * 2
    for j, row in enumerate(opvar):
        for d, v in enumerate(row):
            e = j * 32 + d
            ow[e // 16] |= v << (2 * (e % 16))
    for d, degs in enumerate(vdeg):
        nw[d // 16] |= (len(degs) - 1) << (2 * (d % 16))
        for v, g in enumerate(degs):
            e = d * 4 + v
            dw[e // 8] |= g << (4 * (e % 8))
    for e, (op, ch) in enumerate(jet):
        jw[e // 4] |= (op | (ch << 4)) << (8 * (e % 4))
    out = {f'prog_nvar_{i}': _int32(w) for i, w in enumerate(nw)}
    out.update({f'prog_opvar_{i}': _int32(w) for i, w in enumerate(ow)})
    out.update({f'prog_vdeg_{i}': _int32(w) for i, w in enumerate(dw)})
    out.update({f'prog_jetw_{i}': _int32(w) for i, w in enumerate(jw)})
    return out
