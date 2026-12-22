#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

void conv1d_valid_i32(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int32_t *out) {
    if (nx >= nk) {
        for (size_t i = 0; i <= nx - nk; ++i) {
            out[i] = 0;
            for (size_t j = 0; j < nk; ++j) {
                out[i] += x[i + j] * k[j];
            }
        }
    }
}


int main(void) {
    int32_t x[2] = {50000, -50000}, k[2] = {50000, 50000}, out[1] = {-1};
    conv1d_valid_i32(x, 2, k, 2, out);
    printf("%d\n", out[0]);
    return 0;
}
