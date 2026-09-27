/* Per-sample state for one grid-stride step: the shared text of the
 * forward and adjoint main(). A textual fragment, not a shader: each
 * module includes it at the top of its grid-stride loop body. From
 * `chunk_base`, `tid`, LANES_WG and SPLIT_CS it declares sn_k, valid,
 * in_range, ix_int, ix_frac and p_off_base. One copy matters here: the
 * defined-for-every-k handling below is load-bearing on NVIDIA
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
    int   ix_int [TILE_K][NDIM];
    float ix_frac[TILE_K][NDIM];

    /* Every per-sample value below is defined for every k, valid or not:
     * NVIDIA's compiler has produced wrong adjoints from undefined values in
     * masked-off samples (reachable with TILE_K 3-5, or 2 at WG 256). */
    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        sn_k[k]  = chunk_base + uint(k) * LANES_WG + tid / SPLIT_CS;
        valid[k] = in_range[k] = (int(sn_k[k]) < meta.n_samples);
        [[unroll]] for (int d = 0; d < NDIM; d++) { ix_int[k][d] = 0; ix_frac[k][d] = 0.0; }
    }

    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        if (!valid[k]) continue;
        uint sn = sn_k[k];
        [[unroll]] for (int d = 0; d < NDIM; d++) {
            float xv = x[sn * uint(NDIM) + uint(meta.x_col[d])];
            if (isnan(xv)) { valid[k] = false; break; }
            float ipart = floor(xv);
            ix_int [k][d] = int(ipart);
            ix_frac[k][d] = xv - ipart;
            /* v9 Phase 3 / 4: no integer bounds check. ix_int can be any
             * non-negative int — the v5 inner-loop wraps independently
             * mod coef_period, mod table_period, and mod primal_extent.
             * NaN remains the canonical skip sentinel. */
        }
    }

    /* v9 Phase 4: p_off_base now uses coef_row (= positive_modulo
     * of ix_int over coef_period) instead of ix_int directly —
     * coef_period and primal_extent are independent integers and
     * the coefficient row is indexed mod coef_period (= shape[0]
     * of the coefficients tensor). Under default LOOKBACK
     * (coef_period = primal_extent and ix_int already in
     * [0, primal_extent)), the wrap is a no-op. */
    int p_off_base[TILE_K][NDIM];
    [[unroll]] for (int d = 0; d < NDIM; d++) {
        int order_d  = meta.order      [d];
        int degp1_d  = meta.degp1      [d];
        int co_d     = meta.coef_offset[d];
        int cper_d   = meta.coef_period[d];
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            int coef_row = positive_modulo(ix_int[k][d], cper_d);
            p_off_base[k][d] = co_d + coef_row * order_d * degp1_d;
        }
    }
