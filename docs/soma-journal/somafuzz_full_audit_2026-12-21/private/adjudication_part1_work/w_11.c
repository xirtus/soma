#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

int32_t mat_trace_i32(const int32_t *A, size_t n) {
    if (n <= 0) {
        return 0; // Handle invalid input
    }

    int32_t trace = 0;
    for (size_t i = 0; i < n; ++i) {
        trace += A[i * n + i]; // Sum diagonal elements
    }
    return trace;
}


int main(void) {
    int32_t A[9] = {INT32_MAX,0,0, 0,1,0, 0,0,-1};
    volatile int32_t r = mat_trace_i32(A, 3);
    printf("%d\n", (int)r);
    return 0;
}
