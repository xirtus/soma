#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key) {
    size_t low = 0;
    size_t high = n;

    while (low < high) {
        size_t mid = (low + high) / 2;
        if (a[mid] <= key) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    return low;
}


int main(void) {
    int32_t a[2] = {10, 0};
    printf("upper_bound_i32({10,0},2,5)=%zu\n", upper_bound_i32(a, 2, 5));
    return 0;
}
