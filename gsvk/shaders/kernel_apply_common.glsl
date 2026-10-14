/* gsvk walk through tpbs: declarations and helpers shared by the gather
 * (kernel_gather.comp.glsl) and the scatter (kernel_scatter.comp.glsl),
 * which include this file right after #version and their own #extension
 * lines. (It began as gsvk.apply's, which the identity programs replaced.)
 *
 * Same numerical contract as genspline's kernel_apply.comp.glsl (the
 * naive shader; cpu_naive is the behavioral oracle). Differences from
 * naive, all paired with host-side support:
 *
 *   1. As of ABI v5 apply consumes pre-encoded x: the interval index and
 *      the fraction across it. The host runs a separate encode kernel
 *      ahead of time; no kv binding, no in-shader encode. gsvk stores
 *      the two apart (gsvk.ENCODED: frac float bits, then the int32
 *      interval) where genspline has one float interval + frac, whose
 *      fraction loses a bit per doubling of the interval index
 *      (TUNING §2.7).
 *   2. Sample iteration is always sequential. Whichever layout the
 *      caller has populated x_enc / dual with is what gets walked.
 *      For the sort-order fast path the caller runs histogram and
 *      `permute(... inverse=false)` over x_enc (and dual, for
 *      adjoint) before calling apply, and `permute(... inverse=true)`
 *      over dual after (forward).
 *   3. One module per direction. Each is compiled for its own register
 *      demand, the gather declares no subgroup or atomic capability (so
 *      one build serves every device), and editing one direction leaves
 *      the other's SPIR-V unchanged. Spec constant ids are shared: 0-5,
 *      7-10, 16-20, 22-27 and 30 below; 13-15 in the gather, 6, 21 and 28
 *      in the scatter; 11 (the former IS_ADJOINT) and 12 (apply's
 *      OVERWRITE) are retired.
 *   4. NDIM, MAX_CACHED_CH, TILE_K, WG_SIZE, SMEM_FLOATS,
 *      MAX_REGISTER_CH and the rest are specialization constants. The
 *      host caches a VkPipeline per distinct tuple; spec-const folding
 *      fully unrolls the per-dim and per-channel loops and sizes
 *      per-thread register arrays exactly.
 *   5. TILE_K samples per thread inside a grid-stride outer loop.
 *      Each WG processes `chunk_size = WG_SIZE * TILE_K` samples per
 *      outer iteration then advances by `gl_NumWorkGroups.x *
 *      chunk_size`.
 *
 * Tuning rationale (defaults, env-var overrides, driver quirks) lives in
 * docs/TUNING.md, carried over from genspline's kernel_vulkan_tuned.md;
 * the `md §` references below point there. */

#extension GL_EXT_control_flow_attributes : enable

/* std430 layout on a uniform block needs this GLSL extension at
 * compile time (so glslang accepts the qualifier) PLUS the Vulkan
 * `uniformBufferStandardLayout` feature at device-create time (so
 * the driver actually honors the layout at runtime). The platform
 * enables the latter unconditionally; see ntm/src/platform_vulkan.c. */
#extension GL_EXT_scalar_block_layout : enable

#define MAX_NDIM 32   /* per-call ndim cap; sizes the meta UBO's per-dim records below */

/* Spec consts. Default values are placeholders — host always sets
 * them via VkSpecializationInfo. Defaults of 1 keep the shader
 * compilable on its own for tooling (spirv-val etc) and reduce to
 * the pre-tiling, pre-spec-const behavior. */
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

/* v5-addressing param fold. The host promotes the per-dim addressing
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
 *       sentinel is INT_MAX because 0 / negative strides are valid v5
 *       values, so no small int is safe.
 *
 * The table_data[] load is left runtime (idx-dependent); removing it
 * for identity tables is a separate spec-const flag. */
layout(constant_id = 7) const int SPEC_TABLE_PERIOD = 0;
layout(constant_id = 8) const int SPEC_STRIDE       = 0x7fffffff;
/* SPEC_DEGP1_0 .. _3: degp1 of each dim, 4 bits per dim, 8 dims a word (dim
 * d at bit 4*(d%8) of word d/8). A nonzero nibble unrolls that dim's
 * horner(), so its coefficient loads issue back to back instead of one per
 * loop iteration; 0 (degp1 > 15) reads meta.dim[d].degp1 and loops. Dims may
 * differ. */
layout(constant_id = 9)  const int SPEC_DEGP1_0 = 0;
layout(constant_id = 16) const int SPEC_DEGP1_1 = 0;
layout(constant_id = 22) const int SPEC_DEGP1_2 = 0;
layout(constant_id = 23) const int SPEC_DEGP1_3 = 0;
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
 * (kv is no longer cached here — apply doesn't read kv as of ABI v5).
 *
 * SMEM_FLOATS is a spec const sized at pipeline creation by the host
 * to whichever of {1024, 2048, 4096, 8192} fits the workload (rounded
 * up from total_coefs_floats, capped at half of
 * VkPhysicalDeviceLimits.maxComputeSharedMemorySize so multiple WGs
 * can be resident per SM). When the workload doesn't fit, host
 * compiles SMEM_FLOATS=1 (placeholder allocation) and USE_SMEM folds
 * to false — every read_coef goes to global, identical to the pre-
 * SMEM shader. */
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
 * gather: a group's jet) sizes the tier by it; apply's build is unchanged. */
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
#ifdef QUEUE_BINDING   /* an includer that has binding 6 for something else */
layout(set = 0, binding = QUEUE_BINDING, std430) buffer QueueBuffer { uint queue[]; };
#else
layout(set = 0, binding = 6, std430) buffer QueueBuffer { uint queue[]; };
#endif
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
 * v9 Phase 4: dropped `_unused_ndim` (NDIM was always a spec const)
 * and `intervals`; added v5 addressing arrays (`coef_period`, `stride`,
 * `table_period`, `primal_extent`, `table_offset`). Total size:
 * 4 scalars + MAX_NDIM records of 9 int32 = 16 + 1152 = 1168 bytes at
 * MAX_NDIM=32. Comfortably under any device's maxUniformBufferRange
 * (16 KiB Vulkan-spec floor). `n_channels` rides the UBO instead of a
 * spec const (user-controlled, high-cardinality; pipeline-cache hit-
 * rate dictates this — see md §1.9).
 *
 * Why UBO and not push constants: the meta block is ~1.2 KB,
 * which exceeds the Vulkan-spec floor of 128 bytes for
 * `maxPushConstantsSize`. Sizing the kernel against the spec floor
 * keeps it portable to implementations that don't raise the limit.
 * std430 on UBO requires the Vulkan 1.2 core
 * `uniformBufferStandardLayout` feature, enabled by the platform at
 * vkCreateDevice. See md §1.7. */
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

/* SSBO bindings, the same set for both modules:
 *   0: x      — pre-encoded (n_samples, NDIM) uvec2: .x the fraction's float
 *              bits, .y the int32 interval (gsvk.ENCODED); consumed
 *              sequentially
 *   1: primal — coefficient grid; read by the forward, written atomically
 *              by the adjoint (declared by each module)
 *   2: dual   — per-sample values; written by the forward, read by the
 *              adjoint (declared by each module)
 *   3: coefs  — concatenated polynomial pieces (one buffer for all dims;
 *              meta.dim[d].coef_offset picks per-dim slice)
 *   4: table  — concatenated int32 per-dim v5 tables (one buffer for all
 *              dims; meta.dim[d].table_offset picks per-dim slice). */
layout(set = 0, binding = 0, std430) readonly buffer XBuffer { uvec2 x[]; };
layout(set = 0, binding = 3, std430) readonly buffer CoefsBuffer  { float coefs[];      };
layout(set = 0, binding = 4, std430) readonly buffer TableBuffer  { int   table_data[]; };

/* coefs at smem[0..total_coefs). coef_base is 0 now (kv gone). */
float read_coef(int idx) {
    if (USE_SMEM) return smem[uint(idx)];
    return coefs[idx];
}

/* Column of x holding shader dim d; folds like spec_degp1(). */
int x_col(int d) {
    int w = (d < 6) ? SPEC_X_COL_0 : (d < 12) ? SPEC_X_COL_1 : (d < 18) ? SPEC_X_COL_2
          : (d < 24) ? SPEC_X_COL_3 : (d < 30) ? SPEC_X_COL_4 : SPEC_X_COL_5;
    return (w >> (5 * (d % 6))) & 31;
}

/* degp1 of dim d baked into the pipeline, or 0. `d` is a compile-time
 * constant at every call site once the dim loops unroll, so this folds
 * like SPEC_IDENTITY_MASK. */
int spec_degp1(int d) {
    int w = (d < 8) ? SPEC_DEGP1_0 : (d < 16) ? SPEC_DEGP1_1 : (d < 24) ? SPEC_DEGP1_2
          : SPEC_DEGP1_3;
    return (w >> (4 * (d & 7))) & 15;
}

/* Polynomial at xv, coefficients low to high at p_off. sdeg = spec_degp1
 * of the dim (unrolled), or 0 for the loop over degree + 1 terms. */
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

/* Non-negative remainder for signed `a`, positive `b`. Matches
 * gs_positive_modulo in kernel_math.h. GLSL `%` on a negative operand is
 * undefined in SPIR-V (OpSMod/OpSRem), and NVIDIA returns uint(a) % b, so
 * negative `a` (textbook table = [-(order-1)..0], negative strides,
 * x < 0) landed in wrong cells whenever b was not a power of two. Fold
 * a < 0 to ~a = -a-1 >= 0, take an unsigned remainder, mirror back. */
int positive_modulo(int a, int b) {
    uint t = uint(a ^ (a >> 31));
    uint r = t % uint(b);
    return int((a < 0) ? (uint(b) - 1u - r) : r);
}

/* One dimension's contribution to combo slot `idx` of a sample: the
 * polynomial weight at `frac` and the primal offset of the cell. v5
 * addressing: table row = ix mod table_period, cell = ix * stride + table
 * entry, wrapped mod primal_extent; matches kernel_math.h
 * gs_apply_compute_combo. The coefficient loads (Horner) are issued before
 * the dependent table load. The wrap resolves without a division unless
 * the cell is more than one period out of range. Inlined; `d` is a
 * compile-time constant at every call site. */
void dim_factor(int d, int idx, int ix, float frac, int p_off_row, out float w, out int p) {
    int sdeg    = spec_degp1(d);
    int degp1_d = (sdeg != 0) ? sdeg : meta.dim[d].degp1;
    w = horner(p_off_row + idx * degp1_d, sdeg, degp1_d - 1, frac);
    int stride_d = (SPEC_STRIDE != 0x7fffffff) ? SPEC_STRIDE : meta.dim[d].stride;
    int tper_d   = (SPEC_TABLE_PERIOD != 0) ? SPEC_TABLE_PERIOD : meta.dim[d].table_period;
    int pext_d   = meta.dim[d].primal_extent;
    int entry;
    if (((SPEC_IDENTITY_MASK >> d) & 1) != 0) {
        entry = idx;
    } else {
        entry = table_data[meta.dim[d].table_offset + positive_modulo(ix, tper_d) * meta.dim[d].order + idx];
    }
    int s = ix * stride_d + entry;
    int wrap = s - ((s >= pext_d) ? pext_d : 0) + ((s < 0) ? pext_d : 0);
    if (uint(wrap) >= uint(pext_d)) wrap = positive_modulo(s, pext_d);
    p = wrap * meta.dim[d].pstride;
}

/* Offset of dim d's coefficient row for interval ix: the row is ix mod
 * coef_period (coef_period and primal_extent are independent). */
int coef_row_offset(int d, int ix) {
    return meta.dim[d].coef_offset
         + positive_modulo(ix, meta.dim[d].coef_period) * meta.dim[d].order * meta.dim[d].degp1;
}

/* One level of the combo loop's stacked partial products: wpart[d] is the
 * product of the factors of dims d .. NDIM-1 at their current indices, ppart
 * the sum of their primal offsets. Re-evaluates active dim d (< NACT) at idx
 * on top of dim d + 1's partial product; the top active dim's parent is the
 * order-1 dims' product, which the sample loader folds as it loads them
 * (w_tail / p_tail). Inlined; `d` is a compile-time constant at every call
 * site. */
void stack_dim(int d, int idx, inout float wpart[NACT][TILE_K], inout int ppart[NACT][TILE_K],
               bool valid[TILE_K], int ix_int[TILE_K][NACT], float ix_frac[TILE_K][NACT],
               int p_off_base[TILE_K][NACT], float w_tail[TILE_K], int p_tail[TILE_K]) {
    int up = min(d + 1, NACT - 1);          /* dim d's parent; unused for the top active dim */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        float wu = (d + 1 < NACT) ? wpart[up][k] : w_tail[k];
        int   pu = (d + 1 < NACT) ? ppart[up][k] : p_tail[k];
        wpart[d][k] = wu; ppart[d][k] = pu;
        if (!valid[k]) continue;
        float w; int pd;
        dim_factor(d, idx, ix_int[k][d], ix_frac[k][d], p_off_base[k][d], w, pd);
        wpart[d][k] = w * wu;
        ppart[d][k] = pd + pu;
    }
}

/* Stage the coefficients in shared memory once per workgroup (USE_SMEM);
 * the grid-stride loop reuses them for every chunk. NDIM is a spec const,
 * so the size loop unrolls; coef_period / order / degp1 come from the meta
 * UBO but the multiplications are cheap. v9: storage is sized by
 * coef_period (= coefficients.shape[0]), not the axis-side intervals.
 * Called from main in uniform control flow (it has a barrier). */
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

/* Channel-row register cache. Sized `acc[TILE_K][MAX_CACHED_CH]` for
 * forward, `dv[TILE_K][MAX_CACHED_CH]` for adjoint — MAX_CACHED_CH is
 * a spec const that bounds per-thread register pressure to a known
 * budget; n_channels itself is dynamic in the meta UBO. Host picks
 * the default; env-overridable. See md §1.9 for per-arch tuning data.
 *
 * Structure is chunks-outer / combo-inner with a prologue-epilogue
 * split. The pipeline cache is keyed on MAX_CACHED_CH (small tier set),
 * not n_channels (unbounded, user-controlled) — resampling workloads
 * with variable channel counts pay no per-call pipeline compile cost. */
