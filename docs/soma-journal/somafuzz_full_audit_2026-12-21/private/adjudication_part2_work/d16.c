#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


void flip_horiz_i32(int32_t *m, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        int32_t *start = m + i * cols;
        int32_t *end = start + cols - 1;
        while (start < end) {
            int32_t temp = *start;
            *start = *end;
            *end = temp;
            ++start;
            --end;
        }
    }
}


int main(void){
  flip_horiz_i32(NULL, 1, 0);
  puts("returned");
  return 0;
}
