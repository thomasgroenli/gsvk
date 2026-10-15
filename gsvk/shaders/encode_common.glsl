/* The encode family's shared declarations (encode, count, scan,
 * scan_reduce, scan_add, indices, permute): every module binds four SSBOs
 * (0-3, its own) and this meta UBO at binding 4 (gsvk/_abi.py
 * _ENCODE_BINDINGS, _EM_*). */
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32

/* n_samples; B: the buckets (the key space; the encode's: intervals of dim
 * 0); stride: permute's row width in words (2 * ndim for x, the columns
 * otherwise); n_knots and kv_offset: each dim's knot count and offset in the
 * concatenated knot vectors. */
layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;
    int   stride;
    int   pad;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;
