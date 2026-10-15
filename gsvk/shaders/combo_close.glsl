/* The combo loop's tail (combo_open.glsl): closes dim 0's loop, steps the
 * odometer and closes the outer loop. `top` is the highest dim that
 * changed, the one prog_stack re-evaluates from. */
        }
        [[unroll]] for (int d = 1; d < NACT; d++) {
            top = d;
            idx_d[d] += (d == 1) ? COMBO_SPLIT1 : 1;
            if (idx_d[d] < meta.dim[d].order) break;
            idx_d[d] = (d == 1) ? st1 : 0;
        }
    }
