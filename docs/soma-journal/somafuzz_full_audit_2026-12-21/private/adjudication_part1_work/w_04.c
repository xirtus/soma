#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

void running_max_i32(const int32_t *in, int32_t *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[0];
        for (size_t k = 1; k <= i; ++k) {
            if (in[k] > out[i]) {
                out[i] = in[k];
            }
        }
    }
}


int main(void) {
    int32_t a[3] = {1, 3, 2};
    running_max_i32(a, a, 3);
    printf("%d %d %d\n", a[0], a[1], a[2]);
    return 0;
}
