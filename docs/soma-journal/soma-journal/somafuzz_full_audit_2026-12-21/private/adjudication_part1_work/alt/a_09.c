#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out) {
    if (n <= 1) return false;

    int32_t left = 0;
    int32_t right = n - 1;

    while (left < right) {
        int32_t sum = a[left] + a[right];
        if (sum == target) {
            *i_out = left;
            *j_out = right;
            return true;
        } else if (sum < target) {
            left++;
        } else {
            right--;
        }
    }

    return false;
}


int main(void){size_t i=99,j=99;int32_t b[2]={INT32_MIN,INT32_MIN};bool r=two_sum_sorted_i32(b,2,INT32_MIN,&i,&j);printf("return=%d i=%zu j=%zu\n",(int)r,i,j);return 0;}
