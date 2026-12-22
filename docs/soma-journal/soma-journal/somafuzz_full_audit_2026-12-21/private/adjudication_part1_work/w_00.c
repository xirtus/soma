#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

int32_t vec_argmin_i32(const int32_t *a, size_t n) {
    if (n == 0) {
        return -1;
    }

    int32_t min_val = a[0];
    int32_t min_index = 0;

    for (size_t i = 1; i < n; ++i) {
        if (a[i] < min_val) {
            min_val = a[i];
            min_index = i;
        }
    }

    return min_index;
}


int main(void) {
    const size_t n = (size_t)INT32_MAX + 2u;
    int32_t *a = calloc(n, sizeof *a);
    if (!a) { printf("calloc failed\n"); return 2; }
    a[n-1] = INT32_MIN;
    printf("n=%zu got=%d\n", n, (int)vec_argmin_i32(a, n));
    return 0;
}
