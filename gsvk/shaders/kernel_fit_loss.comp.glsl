/* gsvk fit, loss: the sum of every residual's loss rho, reduced on the GPU
 * (rho = 1/2 r^2 unless the term gives the residual a loss; docs/LOSS.md).
 *
 *   LOSS_MODE 0 (per term): workgroup g sums 2 rho over its share of the
 *     term's samples, LOSS_M columns of each saved row from LOSS_COL0, and
 *     writes the pair partial[LOSS_PART0 + g]. LOSS_RHO 0: the columns are
 *     the residuals, 2 rho = r^2. LOSS_RHO 1: they are the forward's rho
 *     (a term with a loss; 1/2 r^2 for its plain residuals, so 2 rho is the
 *     same r^2), and 2 rho is exact.
 *   LOSS_MODE 1 (once): one workgroup sums the LOSS_NPARTS partials and
 *     writes out = 1/2 the total.
 *
 * Every sum is double-float: a (hi, lo) pair of floats added with TwoSum,
 * about float64's accuracy over the float32 squares, without a float64
 * capability. The `precise` qualifier keeps the compiler from contracting
 * or reassociating the TwoSum steps. Each sample's square (or rho) rounds
 * once, so the total is within about one float32 rounding of the exact sum
 * of the float32 residuals' losses, relative to the sum of their absolute
 * values (the loss itself when every rho >= 0). The order of every addition is
 * fixed by the sizes alone: no atomics, so the same residuals give the same
 * bits. NaN-skipped rows hold zeros (the forward writes them).
 *
 * Bindings are the fit layout's (gsvk/_abi.py _FIT_BINDINGS): 1 out (two
 * floats, hi and lo), 2 the saved state, 9 the partials. */
#version 460

layout(constant_id = 0) const int LOSS_MODE   = 0;
layout(constant_id = 1) const int LOSS_N      = 0;   /* the term's samples */
layout(constant_id = 2) const int LOSS_NSAVE  = 1;   /* saved row width */
layout(constant_id = 3) const int LOSS_M      = 1;   /* residuals: the row's first columns */
layout(constant_id = 4) const int LOSS_PART0  = 0;   /* the term's first partial */
layout(constant_id = 5) const int LOSS_NPARTS = 0;   /* every term's partials (final pass) */
layout(constant_id = 6) const int LOSS_COL0   = 0;   /* the columns' first */
layout(constant_id = 7) const int LOSS_RHO    = 0;   /* 1: the columns are rho, not r */

const uint LOSS_WG = 256u;
layout(local_size_x = 256) in;

layout(set = 0, binding = 1, std430) writeonly buffer OutBuffer   { vec2 out_loss[]; };
layout(set = 0, binding = 2, std430) readonly  buffer SavedBuffer { float saved[]; };
layout(set = 0, binding = 9, std430)           buffer PartBuffer  { vec2 part[]; };

shared vec2 red[LOSS_WG];

/* (hi, lo) + b, renormalised: TwoSum of the high parts, the low parts and
 * the rounding error added after. */
vec2 df_add(vec2 a, vec2 b) {
    precise float s  = a.x + b.x;
    precise float bb = s - a.x;
    precise float e  = (a.x - (s - bb)) + (b.x - bb);
    precise float t  = e + (a.y + b.y);
    precise float hi = s + t;
    precise float lo = t - (hi - s);
    return vec2(hi, lo);
}

/* The workgroup's sum of its lanes' acc, on every lane: a fixed tree. */
vec2 wg_sum(vec2 acc, uint tid) {
    red[tid] = acc;
    barrier();
    for (uint h = LOSS_WG / 2u; h > 0u; h >>= 1) {
        if (tid < h) red[tid] = df_add(red[tid], red[tid + h]);
        barrier();
    }
    return red[0];
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    vec2 acc = vec2(0.0);
    if (LOSS_MODE == 0) {
        uint stride = gl_NumWorkGroups.x * LOSS_WG;
        for (uint s = gl_WorkGroupID.x * LOSS_WG + tid; s < uint(LOSS_N); s += stride) {
            uint row = s * uint(LOSS_NSAVE) + uint(LOSS_COL0);
            for (int m = 0; m < LOSS_M; m++) {
                float r = saved[row + uint(m)];
                acc = df_add(acc, vec2(LOSS_RHO != 0 ? 2.0 * r : r * r, 0.0));
            }
        }
        vec2 t = wg_sum(acc, tid);
        if (tid == 0u) part[uint(LOSS_PART0) + gl_WorkGroupID.x] = t;
    } else {
        for (uint i = tid; i < uint(LOSS_NPARTS); i += LOSS_WG) acc = df_add(acc, part[i]);
        vec2 t = wg_sum(acc, tid);
        if (tid == 0u) out_loss[0] = 0.5 * t;
    }
}
