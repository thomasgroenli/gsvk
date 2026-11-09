/* Group classification for the grouped scatter: a textual fragment for
 * main(), after prog_samples.glsl. From valid and ix_int it declares
 * sg_full, grp, lead_a, lead_b, inA and inB, and for GRP_RUNS run_start
 * and run_tail. */
#ifndef NO_SUBGROUP
    /* Classify the group (see scatter_group). Every branch condition is a
     * vote, so `grp` is subgroup-uniform. Addresses depend on a sample only
     * through its active dims' intervals and its order-1 dims' combined
     * offset p_tail (cell_key), so equal keys mean equal addresses for every
     * combo. Samples in different cells whose order-1 dims wrap to the same
     * offset share a group too.
     *
     * Cells are compared with the leader's (shuffle) and the per-lane
     * results combined with subgroupAll; no subgroupMin / subgroupMax.
     * NVIDIA 595.91 lowers those to a helper whose REDUX fast path it can
     * guard with a caller predicate (UP3 encoded as P3): the helper then
     * returns the vote mask as both min and max, every cell test passes and
     * a two-cell group is scattered as one (TUNING §1.11). */
    /* The subgroup is full. Taken here, each chunk, rather than once before
     * the chunk loop: NVIDIA 595 holds a flag live across the loop as a
     * predicate it spills to local memory (16 bytes, LAUNCH.md §9). Every
     * lane runs every chunk, so it is the same each time. */
    bool sg_full = CLUSTER_ADD != 0
                && subgroupBallotBitCount(subgroupBallot(true)) == gl_SubgroupSize;
    int  grp    = GRP_MIXED;
    uint lead_a = 0u, lead_b = 0u;
    uint inA = 0u, inB = 0u;
    [[unroll]] for (int k = 0; k < TILE_K; k++) if (valid[k]) inA |= 1u << uint(k);
    /* Under SG_FULL a partial or narrow subgroup stays GRP_MIXED. */
    if (CLUSTER_ADD != 0 && (SG_FULL == 0 || (sg_full && gl_SubgroupSize >= 8u))) {
        bool any_valid = false;
        [[unroll]] for (int k = 0; k < TILE_K; k++) any_valid = any_valid || valid[k];
        if (subgroupAny(any_valid)) {
            /* Leader: the lowest lane holding a valid sample. A is its
             * first valid sample's cell; inA keeps the valid samples in it. */
            lead_a = subgroupBallotFindLSB(subgroupBallot(any_valid));
            int kf = -1;
            [[unroll]] for (int k = TILE_K - 1; k >= 0; k--) if (valid[k]) kf = k;
            [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
                int ixl = 0;
                [[unroll]] for (int k = 0; k < TILE_K; k++) if (k == kf) ixl = CELL_KEY(k, d);
                int ixa = subgroupShuffle(ixl, lead_a);
                [[unroll]] for (int k = 0; k < TILE_K; k++) if (CELL_KEY(k, d) != ixa) inA &= ~(1u << uint(k));
            }
            [[unroll]] for (int k = 0; k < TILE_K; k++)
                if (valid[k] && !MBIT(inA, k)) inB |= 1u << uint(k);
            if (subgroupAll(inB == 0u)) {
                grp = GRP_ONE;
            } else {
                /* B: every other valid sample; one cell if they all share
                 * the cell of the B leader's first B sample. */
                lead_b = subgroupBallotFindLSB(subgroupBallot(inB != 0u));
                int kb = -1;
                [[unroll]] for (int k = TILE_K - 1; k >= 0; k--) if (MBIT(inB, k)) kb = k;
                bool same = true;
                [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
                    int ixl = 0;
                    [[unroll]] for (int k = 0; k < TILE_K; k++) if (k == kb) ixl = CELL_KEY(k, d);
                    int ixb = subgroupShuffle(ixl, lead_b);
                    [[unroll]] for (int k = 0; k < TILE_K; k++)
                        if (MBIT(inB, k) && CELL_KEY(k, d) != ixb) same = false;
                }
                if (subgroupAll(same)) grp = GRP_TWO;
            }
        }
    }
    /* A mixed group (TILE_K 1, full subgroup of at most 32 lanes) with few
     * enough runs of equal cell keys scatters one atomic per run
     * (GRP_RUNS). Every shuffle runs in uniform control flow: a lane that
     * skipped one would hand its neighbour an undefined key. */
    uint run_start = 0u;
    bool run_tail  = false;
    if (RUNS != 0 && TILE_K == 1 && CLUSTER_ADD != 0 && grp == GRP_MIXED && sg_full
        && gl_SubgroupSize <= 32u) {
        uint S = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
        uint prv = lane == 0u ? 0u : lane - 1u;
        uint prev_valid = subgroupShuffle(valid[0] ? 1u : 0u, prv);
        bool differs = false;
        [[unroll]] for (int d = 0; d < N_CELL_KEY; d++) {
            int kv = CELL_KEY(0, d);
            int kp = subgroupShuffle(kv, prv);
            differs = differs || kv != kp;
        }
        bool head = lane == 0u || !valid[0] || prev_valid == 0u || differs;
        uint hb = subgroupBallot(head).x;
        if (bitCount(hb) <= RUNS_MAX(S)) {
            grp       = GRP_RUNS;
            run_start = uint(findMSB(hb & (lane == 31u ? 0xffffffffu : ((2u << lane) - 1u))));
            run_tail  = lane == S - 1u || ((hb >> (lane + 1u)) & 1u) != 0u;
        }
    }
#endif
