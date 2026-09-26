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

#: kernel_apply_tuned spec-constant ids 0..17, in the order of Kernel.last_apply_spec.
APPLY_SPEC_FIELDS = ('ndim', 'max_cached_ch', 'tile_k', 'wg_size', 'smem_floats',
                     'max_register_ch', 'cluster_add', 'table_period', 'stride', 'degp1_lo',
                     'identity_mask', 'adjoint', 'overwrite', 'coalesce_dual',
                     'combo_split0', 'combo_split1', 'degp1_hi', 'dim0_cache')


def pack_degp1(degp1s) -> tuple[int, int]:
    """Spec ids 9 / 16 (SPEC_DEGP1_LO / _HI): dim d's degp1 in bits
    4*(d%8).. of LO (d < 8) or HI, 0 where degp1 > 15 (that dim's Horner
    then loops). Signed int32, the spec data type."""
    words = [0, 0]
    for d, g in enumerate(degp1s):
        if g <= 15:
            words[d // 8] |= g << (4 * (d % 8))
    return tuple(w - (1 << 32) if w >= 1 << 31 else w for w in words)

# Apply meta UBO (binding 5, std430): 4 scalars + 9 per-dim arrays. §1.7.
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
