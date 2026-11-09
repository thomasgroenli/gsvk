"""Host-side constants of the shader interface: meta UBO layouts, descriptor
bindings, spec-constant order, workgroup and scan tile sizes. They must
match the committed SPIR-V; tests/test_abi.py reflects the modules and
checks them."""

from __future__ import annotations

import volkano as vk

#: Per-call ndim cap: sizes the per-dim records of the meta UBOs and the
#: per-dim spec words (TUNING §1.7).
MAX_NDIM = 32

LOCAL_SIZE_X = 256   # encode-family shaders' local_size_x
SCAN_TILE = 4096     # MUST equal SCAN_TILE in scan*.comp.glsl

INT32_MAX = 0x7FFFFFFF

# Per-dim spec words, enough for MAX_NDIM = 32 dims: x's column of each dim
# in 5 bits, 6 dims a word.
_X_COL_SPEC = (('x_col_0', 18), ('x_col_1', 19), ('x_col_2', 24), ('x_col_3', 25),
               ('x_col_4', 26), ('x_col_5', 27))
X_COL_FIELDS = tuple(f for f, _ in _X_COL_SPEC)

# The walk's spec constants as (field, constant_id), shared by the gather
# and the scatter (walk_common.glsl declares 0-5, 7, 8, 10, 17-20, 24-27);
# PROG_SPEC below adds each module's own. 9, 11, 12, 16, 22, 23, 14 and 15
# (COMBO_SPLIT0/1: the combo split is gone) and 30 (QUEUE: the chunk queue is
# the only chunk loop) are retired: they must stay unused (tests/test_abi.py).
RETIRED_SPEC_IDS = frozenset({9, 11, 12, 14, 15, 16, 22, 23, 30})
_WALK_SPEC = (('ndim', 0), ('max_cached_ch', 1), ('tile_k', 2), ('wg_size', 3),
              ('smem_floats', 4), ('max_register_ch', 5), ('table_period', 7),
              ('stride', 8), ('identity_mask', 10), ('dim0_cache', 17), ('nact', 20),
              *_X_COL_SPEC)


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


def pack_identity_mask(identity) -> int:
    """Spec id 10 (SPEC_IDENTITY_MASK): bit d set where dim d's basis has the
    identity table (``table=None``). Signed int32."""
    return _int32(sum(1 << d for d, i in enumerate(identity) if i))

# Encode-family meta UBO (binding 4, encode_common.glsl): n_samples, B,
# stride, a pad, n_knots[MAX_NDIM], kv_offset[MAX_NDIM].
ENCODE_META_INTS = 4 + 2 * MAX_NDIM
_EM_STRIDE = 2
_EM_N_KNOTS = slice(4, 4 + MAX_NDIM)
_EM_KV_OFFSET = slice(4 + MAX_NDIM, 4 + 2 * MAX_NDIM)

# Order statistics (order_*, docs/ORDER.md §5): meta = 8 header ints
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

#: Chunk-queue counters: one per grid row y (gl_WorkGroupID.y).
QUEUE_ROWS = 16384
# Encode-family DSL: 4 SSBO, meta UBO at 4 (unused slots dummy-bound).
_ENCODE_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _UBO)

# ---- gsvk.Gather, gsvk.Scatter: gather.comp.glsl, scatter.comp.glsl (programs
# spliced in by gsvk/_spirv.py) -------------------------------------------------------

PROG_MAX_OPS, PROG_MAX_VAR, PROG_MAX_JET, PROG_MAX_COMP = 16, 4, 64, 16
PROG_MAX_K = 16
# DSL, one numbering for both modules: the call's tensors (x, the grid, the
# inputs, the gather's outputs, the scalars), then the pieces and tables
# (concatenated over dims and variants), the meta UBO and the chunk queue's
# counters. The scatter declares no outputs; a binding a module does
# not declare is bound to any buffer.
PROG_X_BINDING, PROG_FIELD_BINDING, PROG_SCALARS_BINDING = 0, 1, 7
PROG_IN_BINDINGS, PROG_OUT_BINDINGS = (2, 3, 4), (5, 6)
PROG_COEFS_BINDING, PROG_TABLE_BINDING, PROG_META_BINDING, PROG_QUEUE_BINDING = 8, 9, 10, 11
_PROG_BINDINGS = (_SSBO,) * PROG_META_BINDING + (_UBO, _SSBO)
# The meta UBO (std430, walk_common.glsl): n_samples, n_channels,
# num_combos, total_coef_floats (every variant's pieces), a record per
# shader dim (TUNING §2.6) with variant 0's pieces offset (coef_offset), then
# var_off[MAX_NDIM][PROG_MAX_VAR - 1] (variant v >= 1's pieces offset at
# [d][v - 1]), var_degp1[MAX_NDIM][PROG_MAX_VAR] and kmap[PROG_MAX_K] (the
# scalars binding's element of each scalar the programs read). _AM[field]
# selects that field of every record. §1.7.
_PROG_META_HEAD = 4
_DIM_FIELDS = ('coef_period', 'order', 'stride', 'table_period', 'primal_extent', 'pstride',
               'table_offset', 'coef_offset')
PROG_META_VAR_OFF = _PROG_META_HEAD + len(_DIM_FIELDS) * MAX_NDIM
PROG_META_VAR_DEGP1 = PROG_META_VAR_OFF + MAX_NDIM * (PROG_MAX_VAR - 1)
PROG_META_KMAP = PROG_META_VAR_DEGP1 + MAX_NDIM * PROG_MAX_VAR
PROG_META_INTS = PROG_META_KMAP + PROG_MAX_K
_AM = {name: slice(_PROG_META_HEAD + i, PROG_META_VAR_OFF, len(_DIM_FIELDS))
       for i, name in enumerate(_DIM_FIELDS)}
# ---- map (gsvk.Map): map.comp.glsl (programs spliced in by gsvk/_spirv.py) ------

MAP_MAX_T, MAP_MAX_K = 16, 16      # distinct tensors a call binds; scalars a program reads
# Map DSL: the call's tensors (SSBO 0..15), the scalar tensor S (16), the
# reduction's partials and counter (17), meta (UBO 18: n, nk, red_slot, red_lo,
# kmap[MAP_MAX_K]).
_MAP_BINDINGS = (_SSBO,) * MAP_MAX_T + (_SSBO, _SSBO, _UBO)
MAP_META_INTS = 4 + MAP_MAX_K
MAP_SPEC_IDS = (0,)                # MAP_RED: 0 none, 1 sum, 2 max, 3 min, 4 sum as (hi, lo)
MAP_WG = 256                       # map.comp.glsl's local_size_x
# The reduction's grid cap, the same on every device: with the elements per
# lane it fixes the order of the sum's additions (map.comp.glsl).
MAP_RED_GROUPS = 1024

# Gather / scatter spec constants: the walk's, the gather's staging
# (coalesce, combo split) and the scatter's ids, then the programmable
# kernels' own (prog_common.glsl, 200 on). A module ignores the ids it
# does not declare.
_PROG_OWN_SPEC = (
    ('prog_k', 200), ('prog_nops', 201), ('prog_jet', 202), ('prog_ng', 203), ('prog_nk', 204),
    ('prog_nout0', 205), ('prog_nout1', 206), ('prog_nin0', 207), ('prog_nin1', 208),
    ('prog_nin2', 209), ('prog_grouped', 210), ('prog_merge', 211), ('prog_tap_linear', 212),
    ('prog_mask_zero', 213),
    *((f'prog_nvar_{i}', 215 + i) for i in range(2)),
    *((f'prog_opvar_{i}', 217 + i) for i in range(32)),
    *((f'prog_vdeg_{i}', 249 + i) for i in range(16)),
    *((f'prog_jetw_{i}', 265 + i) for i in range(16)),
    ('prog_npre', 281), ('prog_writes', 282),
)
PROG_SPEC = _WALK_SPEC + (('coalesce_dual', 13), ('cluster_add', 6), ('sg_full', 21),
                          ('runs', 28)) + _PROG_OWN_SPEC
PROG_SPEC_FIELDS = tuple(f for f, _ in PROG_SPEC)
PROG_SPEC_IDS = tuple(i for _, i in PROG_SPEC)
# The spec constants a program alone fixes (its components, tpbs, jet, G,
# scalars, outputs, input loads): its module holds them as constants
# (gsvk/_spirv.py bake). A pipeline is specialised by the rest, the call's.
PROG_PROGRAM_FIELDS = ('prog_k', 'prog_nops', 'prog_jet', 'prog_ng', 'prog_nk', 'prog_nout0',
                       'prog_nout1', 'prog_tap_linear', 'prog_npre', 'prog_writes',
                       *(f'prog_jetw_{i}' for i in range(16)))
PROG_CALL_SPEC = tuple((f, i) for f, i in PROG_SPEC if f not in PROG_PROGRAM_FIELDS)
PROG_CALL_SPEC_FIELDS = tuple(f for f, _ in PROG_CALL_SPEC)
PROG_CALL_SPEC_IDS = tuple(i for _, i in PROG_CALL_SPEC)


def pack_prog_tables(opvar, vdeg) -> dict[str, int]:
    """A call's variant tables (spec words): opvar[j][d], the variant of
    shader dim d in op j (2 bits, entry j * 32 + d, 16 a word); vdeg[d][v],
    degp1 of variant v of dim d (4 bits, entry d * 4 + v, 8 a word; 0 past
    15, which the meta then holds); nvar(d) - 1 in 2 bits per dim (16 a
    word)."""
    ow, dw, nw = [0] * 32, [0] * 16, [0] * 2
    for j, row in enumerate(opvar):
        for d, v in enumerate(row):
            e = j * 32 + d
            ow[e // 16] |= v << (2 * (e % 16))
    for d, degs in enumerate(vdeg):
        nw[d // 16] |= (len(degs) - 1) << (2 * (d % 16))
        for v, g in enumerate(degs):
            e = d * 4 + v
            dw[e // 8] |= (g if g <= 15 else 0) << (4 * (e % 8))
    out = {f'prog_nvar_{i}': _int32(w) for i, w in enumerate(nw)}
    out.update({f'prog_opvar_{i}': _int32(w) for i, w in enumerate(ow)})
    out.update({f'prog_vdeg_{i}': _int32(w) for i, w in enumerate(dw)})
    return out


def pack_jet(jet) -> dict[str, int]:
    """A program's jet table (spec words): (op, component) per entry, op in
    bits 0-3 and the component in 4-7 (8 bits, 4 a word)."""
    jw = [0] * 16
    for e, (op, ch) in enumerate(jet):
        jw[e // 4] |= (op | (ch << 4)) << (8 * (e % 4))
    return {f'prog_jetw_{i}': _int32(w) for i, w in enumerate(jw)}
