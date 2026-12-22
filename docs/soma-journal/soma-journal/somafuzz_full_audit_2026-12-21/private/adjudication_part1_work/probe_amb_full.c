#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
void running_max_i32(const int32_t *in, int32_t *out, size_t n);
size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key);
uint32_t bit_next_pow2(uint32_t x);
int32_t vec_argmin_i32(const int32_t *a, size_t n);
uint64_t euler_totient_u64(uint64_t n);
int main(void){
  int32_t in[3]={1,3,2}, out[3]={9,9,9}; running_max_i32(in,out,3);
  printf("distinct running_max: %d %d %d\n", out[0],out[1],out[2]);
  int32_t u[2]={10,0}; printf("upper_bound unsorted={10,0},key=5 -> %zu (literal-definition expected 0)\n", upper_bound_i32(u,2,5));
  printf("next_pow2: 0->%u 1->%u 2->%u 3->%u 2147483648->%u 2147483649->%u\n", bit_next_pow2(0),bit_next_pow2(1),bit_next_pow2(2),bit_next_pow2(3),bit_next_pow2(2147483648u),bit_next_pow2(2147483649u));
  int32_t a[3]={3,1,1}; printf("argmin {3,1,1} n=3 -> %d ; n=0 -> %d\n", vec_argmin_i32(a,3), vec_argmin_i32(a,0));
  printf("phi(10)=%llu phi(12)=%llu phi(97)=%llu\n",(unsigned long long)euler_totient_u64(10),(unsigned long long)euler_totient_u64(12),(unsigned long long)euler_totient_u64(97));
  return 0;
}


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



size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key) {
    size_t low = 0;
    size_t high = n;

    while (low < high) {
        size_t mid = (low + high) / 2;
        if (a[mid] <= key) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    return low;
}



uint32_t bit_next_pow2(uint32_t x) {
    if (x == 0) return 1;
    x--;
    for (int i = 0; i < 32; i++) {
        x |= x >> i;
    }
    return x + 1;
}



int32_t vec_argmin_i32(const int32_t *a, size_t n) {
    if (n == 0) {
        return -1;
    }

    int32_t min_val = a[0];
    int32_t min_index = 0;

    for (size_t i = 1; i < n; ++i) {
        if (a[i] < min_val) {
            min_val = a[i];
            min_index = i;
        }
    }

    return min_index;
}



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

