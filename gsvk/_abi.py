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

# Apply spec constants as (field, constant_id), in the order of the spec
# tuple the host builds for each module. The ids are shared by the forward
# and adjoint modules (kernel_apply_common.glsl declares 0-5, 7-10, 16-20);
# 11 was IS_ADJOINT, retired when the directions became separate modules.
_APPLY_COMMON_SPEC = (('ndim', 0), ('max_cached_ch', 1), ('tile_k', 2), ('wg_size', 3),
                      ('smem_floats', 4), ('max_register_ch', 5), ('table_period', 7),
                      ('stride', 8), ('degp1_lo', 9), ('identity_mask', 10),
                      ('degp1_hi', 16), ('dim0_cache', 17), ('x_col_lo', 18), ('x_col_hi', 19),
                      ('nact', 20))
FWD_SPEC = _APPLY_COMMON_SPEC + (('overwrite', 12), ('coalesce_dual', 13),
                                 ('combo_split0', 14), ('combo_split1', 15))
ADJ_SPEC = _APPLY_COMMON_SPEC + (('cluster_add', 6), ('sg_full', 21))
FWD_SPEC_FIELDS = tuple(f for f, _ in FWD_SPEC)
ADJ_SPEC_FIELDS = tuple(f for f, _ in ADJ_SPEC)
FWD_SPEC_IDS = tuple(i for _, i in FWD_SPEC)
ADJ_SPEC_IDS = tuple(i for _, i in ADJ_SPEC)


def pack_x_col(perm) -> tuple[int, int]:
    """Spec ids 18 / 19 (SPEC_X_COL_LO / _HI): the column of x holding
    shader dim d (perm[d]) in bits 4*(d%8).. of LO (d < 8) or HI. The host
    runs the dims sorted by basis order (TUNING §2.6). Signed int32."""
    words = [0, 0]
    for d, col in enumerate(perm):
        words[d // 8] |= col << (4 * (d % 8))
    return tuple(w - (1 << 32) if w >= 1 << 31 else w for w in words)


def pack_degp1(degp1s) -> tuple[int, int]:
    """Spec ids 9 / 16 (SPEC_DEGP1_LO / _HI): dim d's degp1 in bits
    4*(d%8).. of LO (d < 8) or HI, 0 where degp1 > 15 (that dim's Horner
    then loops). Signed int32, the spec data type."""
    words = [0, 0]
    for d, g in enumerate(degp1s):
        if g <= 15:
            words[d // 8] |= g << (4 * (d % 8))
    return tuple(w - (1 << 32) if w >= 1 << 31 else w for w in words)

# Apply meta UBO (binding 5, std430): 4 scalars + 9 per-dim arrays, indexed
# by shader dim (TUNING §2.6). §1.7.
_APPLY_FIELDS = ('coef_period', 'order', 'degp1', 'stride', 'table_period',
                 'primal_extent', 'pstride', 'coef_offset', 'table_offset')
APPLY_META_INTS = 4 + len(_APPLY_FIELDS) * MAX_NDIM
_AM = {name: slice(4 + i * MAX_NDIM, 4 + (i + 1) * MAX_NDIM)
       for i, name in enumerate(_APPLY_FIELDS)}

# Encode-family meta UBO (binding 4): n_samples, B, n_channels, stride,
# n_knots[MAX_NDIM], kv_offset[MAX_NDIM].
ENCODE_META_INTS = 4 + 2 * MAX_NDIM
_EM_N_KNOTS = slice(4, 4 + MAX_NDIM)
_EM_KV_OFFSET = slice(4 + MAX_NDIM, 4 + 2 * MAX_NDIM)

_SSBO = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
_UBO = vk.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER

# Apply DSL: x, primal, dual, coefs, table (SSBO) + meta (UBO).
_APPLY_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _SSBO, _UBO)
# Encode-family DSL: 4 SSBO, meta UBO at 4, SSBO at 5 (unused slots dummy-bound).
_ENCODE_BINDINGS = (_SSBO, _SSBO, _SSBO, _SSBO, _UBO, _SSBO)
