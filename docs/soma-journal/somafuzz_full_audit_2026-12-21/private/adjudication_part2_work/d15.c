#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int32_t max_subarray_kadane_i32(const int32_t *a, size_t n) {
    if (n == 0) return 0;

    int32_t max_so_far = a[0];
    int32_t current_max = a[0];

    for (size_t i = 1; i < n; ++i) {
        current_max = a[i] + (current_max > 0 ? current_max : 0);
        max_so_far = (max_so_far > current_max ? max_so_far : current_max);
    }

    return max_so_far;
}


int main(void){
  int32_t a[2] = {INT32_MAX, 1};
  printf("max=%ld\n", (long)max_subarray_kadane_i32(a, 2));
  return 0;
}
