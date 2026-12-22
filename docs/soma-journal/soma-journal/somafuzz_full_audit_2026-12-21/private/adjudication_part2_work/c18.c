#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int32_t sum_rect_i32(const int32_t *m, size_t cols, size_t r0, size_t c0, size_t r1, size_t c1) {
    int32_t sum = 0;
    for (size_t i = r0; i <= r1; ++i) {
        for (size_t j = c0; j <= c1; ++j) {
            sum += m[i * cols + j];
        }
    }
    return sum;
}

