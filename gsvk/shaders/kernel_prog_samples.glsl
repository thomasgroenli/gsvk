/* Per-sample state for one grid-stride step of the programmable kernels:
 * kernel_apply_samples.glsl with a tail factor per op. A textual fragment
 * each module includes at the top of its grid-stride loop body. From
 * `chunk_base`, `tid`, LANES_WG, SPLIT_CS and SAMPLE_OF(k) it declares
 * sn_k, valid, in_range, ix_int, ix_frac and crow (the coefficient row,
 * prog_row) for the NACT active dims, and w_tail (per op) / p_tail for the
 * order-1 dims after them. Every value is defined for every k, valid or
 * not (TUNING §1.11). */
    uint  sn_k   [TILE_K];
    bool  valid  [TILE_K];
    bool  in_range[TILE_K];
    int   ix_int [TILE_K][NACT];
    float ix_frac[TILE_K][NACT];
    /* The order-1 dims NACT .. NDIM-1 have one factor per sample and op:
     * their per-op product and the sum of their primal offsets are folded
     * here as each column loads (each variant evaluated once). */
    float w_tail [PROG_NOPS][TILE_K];
    int   p_tail [TILE_K];

    [[unroll]] for (int k = 0; k < TILE_K; k++) {
        sn_k[k]  = SAMPLE_OF(k);
        valid[k] = in_range[k] = (int(sn_k[k]) < meta.n_samples);
        [[unroll]] for (int d = 0; d < NACT; d++) { ix_int[k][d] = 0; ix_frac[k][d] = 0.0; }
        [[unroll]] for (int j = 0; j < PROG_NOPS; j++) w_tail[j][k] = 1.0;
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
        }
        if (!valid[k]) continue;
        [[unroll]] for (int d = NDIM - 1; d >= NACT; d--) {
            uvec2 xv = x[sn * uint(NDIM) + uint(x_col(d))];
            float f  = uintBitsToFloat(xv.x);
            if (isnan(f)) { valid[k] = false; break; }
            int ix = int(xv.y);
            ivec2 cr = prog_row(d, ix);
            float fv[PROG_MAX_VAR];
            [[unroll]] for (int v = 0; v < PROG_MAX_VAR; v++) {
                fv[v] = 0.0;
                if (v < prog_nvar(d)) fv[v] = prog_w(d, v, 0, f, cr);
            }
            [[unroll]] for (int j = 0; j < PROG_NOPS; j++)
                w_tail[j][k] = fv[prog_opvar(j, d)] * w_tail[j][k];
            p_tail[k] = prog_addr(d, 0, ix) + p_tail[k];
        }
    }

    /* The coefficient row of each active dim: the row is the interval mod
     * coef_period. */
    ivec2 crow[TILE_K][NACT];
    [[unroll]] for (int k = 0; k < TILE_K; k++)
        [[unroll]] for (int d = 0; d < NACT; d++)
            crow[k][d] = prog_row(d, ix_int[k][d]);
