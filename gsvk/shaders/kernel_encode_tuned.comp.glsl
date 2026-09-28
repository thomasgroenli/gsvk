/* gs_kernel_vulkan_tuned — encode compute shader.
 *
 * Per-sample x_world → x_encoded transform. Each entry encodes via
 * KnotVector.encode (binary search on kv, periodic wrap, interval index
 * in [0, n_intervals_d) and the fraction across it). No histogram, no
 * sort — the output preserves caller's sample order.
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

int bisect_locate_idx(int kv_off, int n_knots, float xv) {
    int n_intervals = n_knots - 1;
    int lo = 0;
    int hi = n_knots;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (kv[kv_off + mid] <= xv) lo = mid + 1;
        else                         hi = mid;
    }
    int n = lo - 1;
    if (n < 0)                  n = 0;
    if (n > n_intervals - 1)    n = n_intervals - 1;
    return n;
}

/* One encoded coordinate: the fraction's bits, then the interval. */
uvec2 encoded(int n, float f) { return uvec2(floatBitsToUint(f), uint(n)); }

uvec2 locate_one(int kv_off, int n_knots, float xv) {
    int   n     = bisect_locate_idx(kv_off, n_knots, xv);
    float lo    = kv[kv_off + n];
    float hi    = kv[kv_off + n + 1];
    float width = hi - lo;
    if (width == 0.0) return encoded(n, 0.0);
    float f = (xv - lo) / width;
    if (isnan(f))     return encoded(n, 0.0);
    return encoded(n, f);
}

/* Mirrors KnotVector.encode. The interval lies in [0, n_intervals) and
 * the fraction in [0, 1]: apply evaluates the fraction as given. */
uvec2 encode_one(int kv_off, int n_knots, float xv) {
    float kv_lo = kv[kv_off];
    float kv_hi = kv[kv_off + n_knots - 1];
    float ext   = kv_hi - kv_lo;
    int   n_int = n_knots - 1;
    if (!isinf(ext)) {
        /* Periodic. A sample inside the period is located as given: taking
         * kv_lo off and adding it back would round it to ulp(kv_lo). */
        if (xv >= kv_lo && xv < kv_hi) return locate_one(kv_off, n_knots, xv);
        float xx = xv;
        if (xx < kv_lo) {
            float n_periods = ceil((kv_lo - xx) / ext);
            xx = xx + n_periods * ext;
        }
        float diff = xx - kv_lo;
        float q_f  = floor(diff / ext);
        float r    = diff - q_f * ext;
        float w    = r + kv_lo;
        /* Rounding can leave w just outside the period, where the fraction
         * would leave [0, 1]; kv_hi is kv_lo one period on. NaN lands here. */
        if (!(w >= kv_lo && w < kv_hi)) w = kv_lo;
        return locate_one(kv_off, n_knots, w);
    }
    if (xv <  kv_lo) return encoded(n_int - 1, 0.0);
    if (xv >= kv_hi) return encoded(0, 0.0);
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
