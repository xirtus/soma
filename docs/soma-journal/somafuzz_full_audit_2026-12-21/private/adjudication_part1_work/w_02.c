#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

void row_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out) {
    for (size_t r = 0; r < rows; ++r) {
        out[r] = 0;
        for (size_t c = 0; c < cols; ++c) {
            out[r] += m[r * cols + c];
        }
    }
}


int main(void) {
    int32_t m[3] = {INT32_MAX, 1, INT32_MIN};
    int32_t out[1] = {-123};
    row_sums_i32(m, 1, 3, out);
    printf("out=%d\n", (int)out[0]);
    return 0;
}
