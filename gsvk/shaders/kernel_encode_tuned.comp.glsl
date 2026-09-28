/* gs_kernel_vulkan_tuned — encode compute shader.
 *
 * Per-sample x_world → x_encoded transform (binary search on kv; a
 * periodic wrap when both end knots are finite): the interval index in
 * [0, n_intervals_d) and the fraction across it, in [0, 1], or a NaN
 * fraction for a coordinate with no position on the axis (encode_one).
 * No histogram, no sort — the output preserves caller's sample order.
 *
 * x_encoded is gsvk.ENCODED: per (sample, dim) a uvec2, .x the fraction's
 * float bits and .y the interval, so the fraction keeps float32 precision
 * at any interval index.
 *
 * Dispatch shape: ceil(n_samples / LOCAL_SIZE_X) workgroups.
 *
 * Shared descriptor-set layout with the rest of the encode-pipeline
 * shaders (5 SSBO + 1 UBO). Encode uses bindings 0, 1, 2, 4; the
 * unused slots are dummy-bound by the host to keep descriptor writes
 * uniform across passes.
 *
 *   binding 0 SSBO : x_world   (float in)
 *   binding 1 SSBO : x_encoded (uvec2 out: frac bits, interval)
 *   binding 2 SSBO : kv        (float in, packed via meta.kv_offset[d])
 *   binding 3 SSBO : (unused — count / indices pass)
 *   binding 4 UBO  : encode meta (n_samples, per-dim n_knots / kv_offset)
 */
#version 460

#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 16
layout(local_size_x = 256) in;

layout(constant_id = 0) const int NDIM = 1;

layout(set = 0, binding = 4, std430) uniform Meta {
    int   n_samples;
    int   B;             /* intervals[0] — unused here */
    int   n_channels;    /* unused here */
    int   _pad1;
    int   n_knots  [MAX_NDIM];
    int   kv_offset[MAX_NDIM];
} meta;

layout(set = 0, binding = 0, std430) readonly buffer XWorld   { float x_world  []; };
layout(set = 0, binding = 1, std430)          buffer XEncoded { uvec2 x_encoded[]; };
layout(set = 0, binding = 2, std430) readonly buffer KvBuf    { float kv       []; };

/* The last knot index i with kv[i] <= xv (kv[i] < xv if `below`), clamped
 * to an interval index [0, n_knots - 2]. */
int bisect_locate_idx(int kv_off, int n_knots, float xv, bool below) {
    int n_intervals = n_knots - 1;
    int lo = 0;
    int hi = n_knots;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        float k = kv[kv_off + mid];
        if (below ? k < xv : k <= xv) lo = mid + 1;
        else                          hi = mid;
    }
    int n = lo - 1;
    if (n < 0)                  n = 0;
    if (n > n_intervals - 1)    n = n_intervals - 1;
    return n;
}

/* One encoded coordinate: the fraction's bits, then the interval. */
uvec2 encoded(int n, float f) { return uvec2(floatBitsToUint(f), uint(n)); }

/* Interval n and fraction of w, given kv_lo <= w < kv_hi: the bisection
 * then has kv[n] <= w < kv[n+1], so the width is positive and the fraction
 * in [0, 1] (1 only by rounding). A ghost interval (an infinite knot) has
 * fraction 0. */
uvec2 locate_one(int kv_off, int n_knots, float w) {
    int   n     = bisect_locate_idx(kv_off, n_knots, w, false);
    float lo    = kv[kv_off + n];
    float width = kv[kv_off + n + 1] - lo;
    return encoded(n, isinf(width) ? 0.0 : (w - lo) / width);
}

/* World coordinate -> (interval, fraction). An axis whose end knots are
 * both finite is periodic; one with an infinite end knot is not, and covers
 * [kv_lo, kv_hi]. A coordinate with no position on the axis (NaN, +-inf on
 * a periodic axis, outside a non-periodic one) gets a NaN fraction, which
 * apply skips. */
uvec2 encode_one(int kv_off, int n_knots, float xv) {
    float kv_lo  = kv[kv_off];
    float kv_hi  = kv[kv_off + n_knots - 1];
    float period = kv_hi - kv_lo;
    if (isnan(xv)) return encoded(0, xv);
    if (!isinf(period)) {
        /* Periodic: take whole periods off until w is in [kv_lo, kv_hi).
         * Inside, that is none and x is located as given. */
        precise float w = xv;
        if (!(w >= kv_lo && w < kv_hi)) {
            float k = floor((xv - kv_lo) / period);
            w = fma(-k, period, xv);            /* xv - k * period, one rounding */
            if (isnan(w)) return encoded(0, w); /* xv = +-inf */
            /* Still outside only when xv is within rounding of the seam,
             * where kv_hi and kv_lo are the same point. */
            if (!(w >= kv_lo && w < kv_hi)) w = kv_lo;
        }
        return locate_one(kv_off, n_knots, w);
    }
    /* Not periodic: no wrap. The end knots belong to the axis: an infinite
     * one's ghost interval takes +-inf at fraction 0 (locate), a finite
     * kv_hi is the end of the last interval of positive width. */
    if (!(xv >= kv_lo && xv <= kv_hi)) return encoded(0, uintBitsToFloat(0x7fc00000u));
    if (xv == kv_hi && !isinf(kv_hi))
        return encoded(bisect_locate_idx(kv_off, n_knots, xv, true), 1.0);
    return locate_one(kv_off, n_knots, xv);
}

void main() {
    uint sn = gl_GlobalInvocationID.x;
    if (int(sn) >= meta.n_samples) return;

    [[unroll]] for (int d = 0; d < NDIM; d++) {
        uint flat_idx = sn * uint(NDIM) + uint(d);
        x_encoded[flat_idx] = encode_one(meta.kv_offset[d], meta.n_knots[d],
                                         x_world[flat_idx]);
    }
}
