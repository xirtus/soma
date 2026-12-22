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
        *vel *= -1;
        return 1;
    } else if (*pos > hi) {
        *pos = hi;
        *vel *= -1;
        return 1;
    }
    return 0;
}


int main(void) {
    int32_t pos = -1, vel = INT32_MIN;
    int r = bounce_1d_wall(&pos, &vel, 0, 10);
    printf("ret=%d pos=%d vel=%d\n", r, pos, vel);
    return 0;
}
