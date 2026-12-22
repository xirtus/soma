#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out) {
    if (n <= 1) return false;

    int32_t left = 0;
    int32_t right = n - 1;

    while (left < right) {
        int32_t sum = a[left] + a[right];
        if (sum == target) {
            *i_out = left;
            *j_out = right;
            return true;
        } else if (sum < target) {
            left++;
        } else {
            right--;
        }
    }

    return false;
}


int main(int argc, char **argv) {
    (void)argc;
    int32_t a[2] = {1, INT32_MAX};
    int32_t target = (int32_t)strtol(argv[1], 0, 10);
    size_t i = 999, j = 999;
    bool r = two_sum_sorted_i32(a, 2, target, &i, &j);
    printf("target=%d ret=%d i=%zu j=%zu\n", target, (int)r, i, j);
    return 0;
}
