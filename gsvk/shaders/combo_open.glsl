/* The combo loop's head, shared by the chunk bodies (gather_chunk.glsl,
 * scatter_chunk.glsl), which follow it with their combo body and
 * combo_close.glsl. An odometer over dims 1 .. NACT-1 around dim 0, with
 * a stacked partial product per op (prog_stack): each variant of a dim is
 * re-evaluated once per change of its index. COMBO_SPLIT1 lanes step dim 1
 * from st1, COMBO_SPLIT0 lanes dim 0 from st0 (the gather's combo split;
 * the scatter's are 1, so every lane steps the same combos and the loop
 * control around its subgroup operations is uniform). The body sees i0 and
 * j0 (dim 0's index and its dim-0 cache slot), wrest / prest (the other
 * dims' per-op product and primal offset per sample slot). */
    int n_outer = (NACT == 1) ? 1
                : (meta.dim[0].order > 0 ? meta.num_combos / meta.dim[0].order : 0);
    if (COMBO_SPLIT1 > 1)   /* only with dim 1 active (host) */
        n_outer = n_outer / meta.dim[1].order * (meta.dim[1].order / COMBO_SPLIT1);
    int idx_d[NACT];
    [[unroll]] for (int d = 0; d < NACT; d++) idx_d[d] = (d == 1) ? st1 : 0;
    float wpart[PROG_NOPS][NACT][TILE_K];
    int   ppart[NACT][TILE_K];
    int top = NACT - 1;

    [[loop]] for (int o = 0; o < n_outer; o++) {
        if (top > 1) {
            [[unroll]] for (int d = NACT - 1; d >= 2; d--)
                if (d <= top) prog_stack(d, idx_d[d], wpart, ppart, valid, ix_int, ix_frac, crow,
                                         w_tail, p_tail);
        }
        if (NACT > 1)
            prog_stack(1, idx_d[min(1, NACT - 1)], wpart, ppart, valid, ix_int, ix_frac, crow,
                       w_tail, p_tail);
        float wrest[PROG_NOPS][TILE_K];
        int   prest[TILE_K];
        [[unroll]] for (int k = 0; k < TILE_K; k++) {
            prest[k] = (NACT > 1) ? ppart[min(1, NACT - 1)][k] : p_tail[k];
            [[unroll]] for (int j = 0; j < PROG_NOPS; j++)
                wrest[j][k] = (NACT > 1) ? wpart[j][min(1, NACT - 1)][k] : w_tail[j][k];
        }
        [[loop]] for (int i0b = st0; i0b < meta.dim[0].order; i0b += COMBO_SPLIT0 * I0_UNROLL)
        [[unroll]] for (int j0 = 0; j0 < I0_UNROLL; j0++) {
            int i0 = i0b + j0 * COMBO_SPLIT0;
