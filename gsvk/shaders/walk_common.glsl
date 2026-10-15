/* gsvk walk through tpbs: declarations and helpers shared by the gather
 * (gather.comp.glsl) and the scatter (scatter.comp.glsl), which include
 * this file right after #version and their own #extension lines.
 *
 *   1. The walk reads encoded x: per sample and dim the interval index and
 *      the fraction across it (gsvk.ENCODED: frac float bits, then the
 *      int32 interval), from gsvk.encode or the caller (TUNING §2.7).
 *   2. Samples are walked in the order x holds them. A caller that wants
 *      cell order sorts first (gsvk.histogram, gsvk.permute).
 *   3. One module per direction. Each is compiled for its own register
 *      demand, the gather declares no subgroup or atomic capability (so
 *      one build serves every device), and editing one direction leaves
 *      the other's SPIR-V unchanged. Spec constant ids are shared: 0-5,
 *      7, 8, 10, 17-20, 24-27 and 30 below; 13-15 in the gather, 6, 21 and
 *      28 in the scatter. 9, 11, 12, 16, 22 and 23 are retired.
 *   4. NDIM, MAX_CACHED_CH, TILE_K, WG_SIZE, SMEM_FLOATS,
 *      MAX_REGISTER_CH and the rest are specialization constants. The
 *      host caches a VkPipeline per distinct tuple; spec-const folding
 *      fully unrolls the per-dim and per-channel loops and sizes
 *      per-thread register arrays exactly.
 *   5. TILE_K samples per thread inside a grid-stride outer loop (or the
 *      chunk queue, QUEUE). Each WG processes `chunk_size = WG_SIZE *
 *      TILE_K` samples per outer iteration.
 *
 * Tuning rationale (defaults, env-var overrides, driver quirks) lives in
 * docs/TUNING.md; the § references below point there. */

#extension GL_EXT_control_flow_attributes : enable

/* std430 layout on a uniform block needs this GLSL extension at
 * compile time (so glslang accepts the qualifier) PLUS the Vulkan
 * `uniformBufferStandardLayout` feature at device-create time (so
 * the driver actually honors the layout at runtime). gsvk/device.py
 * enables the latter unconditionally. */
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32   /* per-call ndim cap; sizes the meta UBO's per-dim records below */

/* Spec consts. Default values are placeholders — host always sets
 * them via VkSpecializationInfo. The defaults keep the shader
 * compilable on its own for tooling (spirv-val etc). */
layout(constant_id = 0) const int  NDIM           = 1;
layout(constant_id = 1) const int  MAX_CACHED_CH  = 16;
layout(constant_id = 2) const int  TILE_K         = 1;
layout(constant_id = 3) const uint WG_SIZE        = 256;
layout(constant_id = 4) const int  SMEM_FLOATS    = 1;
/* MAX_REGISTER_CH: per-chunk channel split between a per-thread register
 * tier and the workgroup-shared `acc_smem` SMEM tier. The first
 * MAX_REGISTER_CH channels of each MAX_CACHED_CH-wide chunk are held
 * in registers; the remaining MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH
 * channels are held in `acc_smem`.
 *
 *   MAX_REGISTER_CH = MAX_CACHED_CH  → SMEM tier empty (register-only,
 *                                       BASE-equivalent shape)
 *   MAX_REGISTER_CH = 0              → register tier empty (SMEM-only)
 *   0 < MAX_REGISTER_CH < MAX_CACHED_CH → layered
 *
 * Default 0 preserves the SMEM-only path; the host's picker raises this
 * (typically to MAX_CACHED_CH at small n_channels) for the register-only
 * fast path. */
layout(constant_id = 5) const int  MAX_REGISTER_CH = 0;

/* Addressing param fold. The host promotes the per-dim addressing
 * params to spec consts when they're uniform across dims, so the
 * combo-loop addressing folds at pipeline-compile time instead of
 * being read per-combo from the meta UBO — removing the per-combo
 * `positive_modulo(ix_int, table_period)` and the `* stride` for the
 * common (LOOKBACK / DG / textbook) cases, with NO per-(k,d) register
 * state (so no occupancy cliff, unlike a runtime hoist).
 *
 *   SPEC_TABLE_PERIOD: 0 = general (read meta.dim[d].table_period); >=1 =
 *       uniform value. table_period is a tensor shape[0] (always >=1),
 *       so 0 is an unambiguous "general" sentinel. =1 folds the
 *       table_row modulo to 0 (and the table_row*order to nothing).
 *   SPEC_STRIDE: 0x7fffffff = general (read meta.dim[d].stride); else the
 *       uniform stride. =1 folds `ix_int * stride` to `ix_int`. The
 *       sentinel is INT_MAX because 0 / negative strides are valid
 *       values, so no small int is safe.
 *
 * The table_data[] load is left runtime (idx-dependent); removing it
 * for identity tables is a separate spec-const flag. */
layout(constant_id = 7) const int SPEC_TABLE_PERIOD = 0;
layout(constant_id = 8) const int SPEC_STRIDE       = 0x7fffffff;
/* SPEC_IDENTITY_MASK: bit d set = dim d uses the identity (LOOKBACK) table
 * [[0 .. order-1]], so its table entry is the combo slot itself and the
 * dependent table_data load (and the table-row modulo) disappear. */
layout(constant_id = 10) const int SPEC_IDENTITY_MASK = 0;
/* SPEC_X_COL_0 .. _5: the column of x holding shader dim d, 5 bits per dim,
 * 6 dims a word (dim d at bit 5*(d%6) of word d/6). The host runs the dims
 * in descending order of basis order (TUNING §2.6). A spec constant rather
 * than a meta array: the read folds at compile time, where a UBO read in
 * front of every x load cost small dispatches 6-14%. Default: identity. */
layout(constant_id = 18) const int SPEC_X_COL_0 = 0x0A418820;
layout(constant_id = 19) const int SPEC_X_COL_1 = 0x16A4A0E6;
layout(constant_id = 24) const int SPEC_X_COL_2 = 0x2307B9AC;
layout(constant_id = 25) const int SPEC_X_COL_3 = 0x2F6AD272;
layout(constant_id = 26) const int SPEC_X_COL_4 = 0x3BCDEB38;
layout(constant_id = 27) const int SPEC_X_COL_5 = 0x000003FE;
/* SPEC_NACT: dims 0 .. NACT-1 have order > 1 (the host sorts the dims by
 * descending order); the rest have order 1, so the sample loader folds them
 * into one factor as it loads them, and only the first NACT dims hold state
 * past the load. 0 = every dim (default). */
layout(constant_id = 20) const int SPEC_NACT = 0;
const int NACT = (SPEC_NACT >= 1 && SPEC_NACT <= NDIM) ? SPEC_NACT : NDIM;
/* DIM0_CACHE (NDIM >= 2): dim 0's factors depend only on the sample and
 * i0, not on the outer combo, so each lane evaluates its DIM0_CACHE =
 * order[0] / COMBO_SPLIT0 of them (weight and primal offset; the combo
 * split is forward-only, so the adjoint caches all order[0]) once per
 * sample into registers, and the inner combo loop, unrolled, reads them
 * instead of re-evaluating dim 0 on every outer iteration (4D, order 4,
 * with the stacked outer dims: 88 factor evaluations per sample instead of
 * 340). 0 = evaluate dim 0 in the loop. At most DIM0_CACHE_MAX. */
layout(constant_id = 17) const int DIM0_CACHE = 0;
const int DIM0_CACHE_MAX = 16;
const int I0_UNROLL = DIM0_CACHE > 0 ? DIM0_CACHE : 1;   /* inner-loop unroll */

/* Workgroup size pulled from spec const id 3 — Vulkan-GLSL feature
 * (--target-env vulkan1.1+) that lets the host pick the WG size at
 * pipeline creation. Pairs with TILE_K so per-device sweeps can
 * trade WG count against per-thread work. */
layout(local_size_x_id = 3) in;

/* All-or-nothing LDS cache for coefs. Layout:
 *   smem[0 .. total_coefs_floats) = coefs
 *
 * SMEM_FLOATS is a spec const sized at pipeline creation by the host
 * to whichever of {1024, 2048, 4096, 8192} fits the workload (rounded
 * up from total_coefs_floats, capped at half of
 * VkPhysicalDeviceLimits.maxComputeSharedMemorySize so multiple WGs
 * can be resident per SM). When the workload doesn't fit, host
 * compiles SMEM_FLOATS=1 (placeholder allocation) and USE_SMEM folds
 * to false — every read_coef goes to global. */
shared float smem[SMEM_FLOATS];
const bool USE_SMEM = (SMEM_FLOATS > 1);

/* SMEM tier of the layered acc/dv cache. The register tier (per-chunk
 * `float acc[TILE_K][MAX_REGISTER_CH]`, declared in each chunk body)
 * holds the first MAX_REGISTER_CH channels; this `acc_smem` array holds
 * the next MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH channels.
 *
 * Layout is `[k * SMEM_CH * WG_SIZE + si * WG_SIZE + tid]` — consecutive
 * threads land on consecutive banks regardless of MAX_SMEM_CH, no
 * cross-thread access, no barriers needed. The macro is only expanded
 * inside `if (MAX_SMEM_CH > 0)` guards so when the tier is empty (e.g.
 * the register-only path at small n_ch) the spec const folds out the
 * whole block and the size-1 dummy `acc_smem` slot is never touched. */
const int MAX_SMEM_CH = MAX_CACHED_CH - MAX_REGISTER_CH;
#ifdef ACC_SM_WIDTH
/* An includer with ACC_SM_WIDTH floats per shared-memory-tier slot (the
 * gather: a group's jet) sizes the tier by it; the scatter's slots are one. */
const int ACC_SMEM_SIZE = (MAX_SMEM_CH > 0)
    ? TILE_K * MAX_SMEM_CH * ACC_SM_WIDTH * int(WG_SIZE)
    : 1;
#else
const int ACC_SMEM_SIZE = (MAX_SMEM_CH > 0)
    ? TILE_K * MAX_SMEM_CH * int(WG_SIZE)
    : 1;
#endif
shared float acc_smem[ACC_SMEM_SIZE];
#define ACC_SM(K, SI) acc_smem[(K) * MAX_SMEM_CH * int(WG_SIZE) + (SI) * int(WG_SIZE) + int(tid)]

/* QUEUE (both modules): a workgroup takes every chunk, its first too, from a
 * counter instead of a grid-stride step. The chunks in flight are then always
 * the latest taken: a contiguous window of about as many chunks as there are
 * resident workgroups, whatever the grid, and the workgroups share the work
 * out among themselves (docs/ORDER.md §4.2). A static first chunk would split
 * the window once the grid outgrows residency: workgroups launched late would
 * start on chunks far behind the queue. One counter per grid row y, zeroed
 * before each dispatch. 0: the grid-stride loop. */
layout(constant_id = 30) const int QUEUE = 0;
layout(set = 0, binding = 12, std430) buffer QueueBuffer { uint queue[]; };
shared uint s_queue_next;

/* The workgroup's next chunk_base. Every invocation calls it, in uniform
 * control flow (the chunk loop's start and increment). */
uint queue_next(uint chunk_size) {
    barrier();
    if (gl_LocalInvocationIndex == 0u)
        s_queue_next = atomicAdd(queue[gl_WorkGroupID.y], 1u) * chunk_size;
    barrier();
    return s_queue_next;
}
/* Meta block ships as a std430 uniform buffer at set=0, binding=5.
 * Total size: 4 scalars + MAX_NDIM records of 9 int32 = 16 + 1152 = 1168
 * bytes at MAX_NDIM=32. Comfortably under any device's
 * maxUniformBufferRange (16 KiB Vulkan-spec floor). `n_channels` rides
 * the UBO instead of a spec const (user-controlled, high-cardinality;
 * pipeline-cache hit-rate dictates this — see §1.9).
 *
 * Why UBO and not push constants: the meta block is ~1.2 KB,
 * which exceeds the Vulkan-spec floor of 128 bytes for
 * `maxPushConstantsSize`. Sizing the kernel against the spec floor
 * keeps it portable to implementations that don't raise the limit.
 * std430 on UBO requires the Vulkan 1.2 core
 * `uniformBufferStandardLayout` feature, enabled at vkCreateDevice.
 * See §1.7. */
/* `adjoint` is written by the host but read by neither module: the
 * direction is the module. The per-dim records are in shader dim order: the
 * host sorts the dims by descending order (TUNING §2.6; see x_col()). A
 * record per dim rather than an array per field keeps a call's fields
 * together, 36 bytes a dim, whatever MAX_NDIM is (§1.7). */
struct DimMeta {
    int coef_period;
    int order;
    int degp1;
    int stride;
    int table_period;
    int primal_extent;
    int pstride;
    int coef_offset;
    int table_offset;
};
layout(set = 0, binding = 5, std430) uniform Meta {
    int     n_samples;
    int     n_channels;
    int     num_combos;
    int     adjoint;
    DimMeta dim[MAX_NDIM];
} meta;

/* SSBO bindings, the same set for both modules (gsvk/_abi.py has the
 * whole map, the programs' bindings included):
 *   0: x      — encoded (n_samples, NDIM) uvec2: .x the fraction's float
 *              bits, .y the int32 interval (gsvk.ENCODED); consumed
 *              sequentially
 *   1: primal — coefficient grid; read by the gather, added to atomically
 *              by the scatter (declared by each module)
 *   3: coefs  — concatenated polynomial pieces (one buffer for all dims;
 *              the program meta's var_off picks each piece)
 *   4: table  — concatenated int32 per-dim tables (one buffer for all
 *              dims; meta.dim[d].table_offset picks per-dim slice). */
layout(set = 0, binding = 0, std430) readonly buffer XBuffer { uvec2 x[]; };
layout(set = 0, binding = 3, std430) readonly buffer CoefsBuffer  { float coefs[];      };
layout(set = 0, binding = 4, std430) readonly buffer TableBuffer  { int   table_data[]; };

/* coefs at smem[0..total_coefs). */
float read_coef(int idx) {
    if (USE_SMEM) return smem[uint(idx)];
    return coefs[idx];
}

/* Column of x holding shader dim d. `d` is a compile-time constant at
 * every call site once the dim loops unroll, so this folds like
 * SPEC_IDENTITY_MASK. */
int x_col(int d) {
    int w = (d < 6) ? SPEC_X_COL_0 : (d < 12) ? SPEC_X_COL_1 : (d < 18) ? SPEC_X_COL_2
          : (d < 24) ? SPEC_X_COL_3 : (d < 30) ? SPEC_X_COL_4 : SPEC_X_COL_5;
    return (w >> (5 * (d % 6))) & 31;
}

/* Polynomial at xv, coefficients low to high at p_off. sdeg = the piece's
 * degp1 from the spec tables (unrolled), or 0 for the loop over degree + 1
 * terms. */
float horner(int p_off, int sdeg, int degree, float xv) {
    if (sdeg != 0) {
        float r = read_coef(p_off + (sdeg - 1));
        [[unroll]] for (int k = sdeg - 2; k >= 0; k--) {
            r = r * xv + read_coef(p_off + k);
        }
        return r;
    }
    float r = read_coef(p_off + degree);
    for (int k = degree - 1; k >= 0; k--) {
        r = r * xv + read_coef(p_off + k);
    }
    return r;
}

/* Non-negative remainder for signed `a`, positive `b`. GLSL `%` on a
 * negative operand is undefined in SPIR-V (OpSMod/OpSRem), and NVIDIA
 * returns uint(a) % b, so negative `a` (textbook table = [-(order-1)..0],
 * negative strides, x < 0) landed in wrong cells whenever b was not a
 * power of two. Fold a < 0 to ~a = -a-1 >= 0, take an unsigned
 * remainder, mirror back. */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}

/* Stage the coefficients in shared memory once per workgroup (USE_SMEM);
 * the grid-stride loop reuses them for every chunk. NDIM is a spec const,
 * so the size loop unrolls; coef_period / order / degp1 come from the meta
 * UBO but the multiplications are cheap. Storage is sized by coef_period
 * (= the pieces' shape[0]), not the axis-side intervals. Called from main
 * in uniform control flow (it has a barrier). */
void stage_coefs(uint tid) {
    int total_coefs_floats = 0;
    [[unroll]] for (int d = 0; d < NDIM; d++) {
        total_coefs_floats += meta.dim[d].coef_period * meta.dim[d].order * meta.dim[d].degp1;
    }
    if (USE_SMEM) {
        for (uint i = tid; i < uint(total_coefs_floats); i += WG_SIZE) {
            smem[i] = coefs[i];
        }
        barrier();
        memoryBarrierShared();
    }
}
