#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


void col_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out) {
    for (size_t c = 0; c < cols; ++c) {
        out[c] = 0;
        for (size_t r = 0; r < rows; ++r) {
            out[c] += m[r * cols + c];
        }
    }
}


int main(void){
  int32_t m[3] = {INT32_MAX, 1, -1};
  int32_t out[1] = {0};
  col_sums_i32(m, 3, 1, out);
  printf("out[0]=%d\n", out[0]);
  return 0;
}
