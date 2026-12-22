#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

void mat_mul_i32(const int32_t *A, const int32_t *B, int32_t *C, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            int32_t sum = 0;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}


int main(void){int32_t A[2]={INT32_MAX,INT32_MAX};int32_t B[2]={2,-2};int32_t C[1]={123};mat_mul_i32(A,B,C,1,2,1);printf("observed C[0]=%d\n",C[0]);return 0;}
