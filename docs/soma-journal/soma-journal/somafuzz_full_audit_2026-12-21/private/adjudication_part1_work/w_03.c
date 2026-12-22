#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

uint64_t euler_totient_u64(uint64_t n) {
    uint64_t result = n;
    for (uint64_t i = 2; i * i <= n; ++i) {
        if (n % i == 0) {
            while (n % i == 0) {
                n /= i;
            }
            result -= result / i;
        }
    }
    if (n > 1) {
        result -= result / n;
    }
    return result;
}


int main(int c, char **v) {
    (void)c;
    unsigned long long n = strtoull(v[1], 0, 10);
    printf("start %llu\n", n); fflush(stdout);
    printf("%llu -> %llu\n", n, (unsigned long long)euler_totient_u64((uint64_t)n));
    return 0;
}
