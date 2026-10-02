/* gsvk order statistics: declarations shared by the kernel_order_* shaders
 * (docs/ORDER.md §3, §5). They measure, for samples in memory order:
 *   - the change rate p: consecutive valid samples in different cells;
 *   - for windows of consecutive samples, the distinct cells D(L) and the
 *     primal cells their stencils touch WS(L).
 *
 * A cell is a sample's key per dim, k_d = row * pext + b with
 * row = ix mod table_period and b = (ix * stride) mod primal_extent: the
 * stencil of dim d depends on ix only through them (dim_factor's
 * addressing). Keys and primal cells are row-major, dim 0 slowest.
 *
 * Maps are uint per key or primal cell, holding the first window level
 * that reaches it (0xffffffff: none). Marking takes the min over a level's
 * samples; dim d's relation key -> primal indices then maps one axis at a
 * time, taking the min over each primal index's preimage keys (the stencil
 * is a product, so the union of stencils is the composition of per-dim
 * images); a histogram of levels gives D (keys) and WS (primal cells) for
 * every window length at once.
 *
 * No integer subgroup reductions (TUNING §1.11): plain shared-memory trees
 * and one global atomic per workgroup. */
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM   32
#define MAX_LEVELS 16
#define NO_LEVEL   0xffffffffu

layout(set = 0, binding = 4, std430) uniform Meta {
    int  n_samples;
    int  ndim;
    int  start;           /* first sample of the window */
    int  n_levels;
    uint key_total;       /* keys: prod(table_period * primal_extent) */
    uint cells;           /* primal cells: prod(primal_extent) */
    int  pad0;
    int  pad1;
    int  bounds[MAX_LEVELS];   /* window lengths, increasing */
    int  pext[MAX_NDIM];       /* primal extent */
    int  tper[MAX_NDIM];       /* table period */
    int  order[MAX_NDIM];
    int  stride[MAX_NDIM];
    int  toff[MAX_NDIM];       /* dim's table offset in `tables`, ints */
} meta;

/* Non-negative remainder; as kernel_apply_common.glsl's (GLSL `%` on a
 * negative operand is undefined). */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}
