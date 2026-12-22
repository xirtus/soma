#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

uint32_t bit_next_pow2(uint32_t x) {
    if (x == 0) return 1;
    x--;
    for (int i = 0; i < 32; i++) {
        x |= x >> i;
    }
    return x + 1;
}


int main(void) {
    printf("x=2147483649 -> %u\n", (unsigned)bit_next_pow2(2147483649u));
    return 0;
}
