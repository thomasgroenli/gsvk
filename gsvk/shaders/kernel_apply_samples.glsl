/* Per-sample state for one grid-stride step: the shared text of the
 * forward and adjoint main(). A textual fragment, not a shader: each
 * module includes it at the top of its grid-stride loop body. From
 * `chunk_base`, `tid`, LANES_WG, SPLIT_CS and SAMPLE_OF(k) (the sample a
 * lane holds in slot k, defined by each module) it declares sn_k, valid,
 * in_range, ix_int, ix_frac and p_off_base for the NACT active dims, and
 * w_tail / p_tail for the order-1 dims after them. One copy matters here:
 * the defined-for-every-k handling below is load-bearing on NVIDIA
 * (TUNING §1.11). */
    /* Pure sequential iteration. Sample layout in `x` is the
     * caller's choice (typically histogram → `permute` into sort
     * order before invoking apply); the shader just walks `x` in
     * order. `sn_k` is kept around (rather than collapsed to a
     * per-lane `sn`) because the downstream chunk loops read it
     * across all k slots after the encode/validate block. */
    uint  sn_k   [TILE_K];
    bool  valid  [TILE_K];
    bool  in_range[TILE_K];
    int   ix_int [TILE_K][NACT];
    float ix_frac[TILE_K][NACT];
    /* The order-1 dims NACT .. NDIM-1 have one factor per sample: their
     * product and the sum of their primal offsets are folded here as each
     * column loads, so those dims hold no state past the load and the
     * per-thread state grows with NACT, not NDIM (TUNING §1.1). Folded from
     * the last dim down, the order the stacked products took before. */
    float w_tail [TILE_K];
    int   p_tail [TILE_K];

    /* Every per-sample value below is defined for every k, valid or not:
     * NVIDIA's compiler has produced wrong adjoints from undefined values in
     * masked-off samples (reachable with TILE_K 3-5, or 2 at WG 256). */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        sn_k[k]  = SAMPLE_OF(k);
        valid[k] = in_range[k] = (int(sn_k[k]) < meta.n_samples);
        [[unroll]] for (int d = 0; d < NACT; d++) { ix_int[k][d] = 0; ix_frac[k][d] = 0.0; }
        w_tail[k] = 1.0;
        p_tail[k] = 0;
    }

    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!valid[k]) continue;
        uint sn = sn_k[k];
        [[unroll]] for (int d = 0; d < NACT; d++) {
            uvec2 xv = x[sn * uint(NDIM) + uint(x_col(d))];
            float f  = uintBitsToFloat(xv.x);
            if (isnan(f)) { valid[k] = false; break; }
            ix_int [k][d] = int(xv.y);
            ix_frac[k][d] = f;
            /* v9 Phase 3 / 4: no integer bounds check. ix_int can be any
             * int — the v5 inner-loop wraps independently mod coef_period,
             * mod table_period, and mod primal_extent. A NaN fraction
             * remains the canonical skip sentinel. */
        }
        if (!valid[k]) continue;
        [[unroll]] for (int d = NDIM - 1; d >= NACT; d--) {
            uvec2 xv = x[sn * uint(NDIM) + uint(x_col(d))];
            float f  = uintBitsToFloat(xv.x);
            if (isnan(f)) { valid[k] = false; break; }
            float w; int pd;
            dim_factor(d, 0, int(xv.y), f, coef_row_offset(d, int(xv.y)), w, pd);
            w_tail[k] = w * w_tail[k];
            p_tail[k] = pd + p_tail[k];
        }
    }

    /* v9 Phase 4: p_off_base is the coefficient row's offset, the row
     * indexed mod coef_period (= shape[0] of the coefficients tensor), not
     * by ix_int directly: coef_period and primal_extent are independent.
     * Under default LOOKBACK (coef_period = primal_extent and ix_int
     * already in [0, primal_extent)), the wrap is a no-op. */
    int p_off_base[TILE_K][NACT];
    [[unroll]] for (int d = 0; d < NACT; d++) {
        [[unroll]] for (int k = 0; k < TILE_K; k++)
            p_off_base[k][d] = coef_row_offset(d, ix_int[k][d]);
    }
