#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) {
    __uint128_t result = (__uint128_t)a * (__uint128_t)b;
    return (result % m);
}

