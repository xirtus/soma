#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int32_t bounce_1d_wall(int32_t *pos, int32_t *vel, int32_t lo, int32_t hi) {
    if (*pos < lo) {
        *pos = lo;
        *vel = -*vel;
        return 1;
    }
    if (*pos > hi) {
        *pos = hi;
        *vel = -*vel;
        return 1;
    }
    return 0;
}

