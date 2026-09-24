/* gs_kernel_vulkan_tuned — encode compute shader.
 *
 * Per-sample x_world → x_encoded transform. Each entry encodes via
 * KnotVector.encode (binary search on kv, periodic wrap, ix_int + frac
 * with integer part in [0, n_intervals_d)). No histogram, no sort —
 * the output preserves caller's sample order.
 *
 * Dispatch shape: ceil(n_samples / LOCAL_SIZE_X) workgroups.
 *
 * Shared descriptor-set layout with the rest of the encode-pipeline
 * shaders (5 SSBO + 1 UBO). Encode uses bindings 0, 1, 2, 4; the
 * unused slots are dummy-bound by the host to keep descriptor writes
 * uniform across passes.
 *
 *   binding 0 SSBO : x_world   (float in)
 *   binding 1 SSBO : x_encoded (float out)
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
layout(set = 0, binding = 1, std430)          buffer XEncoded { float x_encoded[]; };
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

float locate_one(int kv_off, int n_knots, float xv) {
    int   n     = bisect_locate_idx(kv_off, n_knots, xv);
    float lo    = kv[kv_off + n];
    float hi    = kv[kv_off + n + 1];
    float width = hi - lo;
    if (width == 0.0) return float(n);
    float f = (xv - lo) / width;
    if (isnan(f))     return float(n);
    return float(n) + f;
}

/* Mirrors KnotVector.encode. Integer part of result lies in
 * [0, n_intervals); apply's per-sample bounds check relies on this. */
float encode_one(int kv_off, int n_knots, float xv) {
    float kv_lo = kv[kv_off];
    float kv_hi = kv[kv_off + n_knots - 1];
    float ext   = kv_hi - kv_lo;
    int   n_int = n_knots - 1;
    if (!isinf(ext)) {
        float xx = xv;
        if (xx < kv_lo) {
            float n_periods = ceil((kv_lo - xx) / ext);
            xx = xx + n_periods * ext;
        }
        float diff = xx - kv_lo;
        float q_f  = floor(diff / ext);
        float r    = diff - q_f * ext;
        return locate_one(kv_off, n_knots, r + kv_lo);
    }
    if (xv <  kv_lo) return float(n_int - 1);
    if (xv >= kv_hi) return 0.0;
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
