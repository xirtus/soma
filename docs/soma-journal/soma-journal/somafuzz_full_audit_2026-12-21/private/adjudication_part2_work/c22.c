#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int64_t mat_vec_row_dot_i32(const int32_t *row, const int32_t *v, size_t n) {
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += ((long long)row[i]) * v[i];
    }
    return sum;
}

