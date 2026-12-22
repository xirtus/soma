#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int rotated_bsearch_i32(const int32_t *a, size_t n, int32_t key) {
    int32_t left = 0;
    int32_t right = n - 1;

    while (left <= right) {
        int32_t mid = left + (right - left) / 2;

        if (a[mid] == key) {
            return mid;
        }

        if (a[left] <= a[mid]) {
            if (key >= a[left] && key < a[mid]) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        } else {
            if (key > a[mid] && key <= a[right]) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
    }

    return -1;
}


#include <sys/mman.h>
int main(void){
  size_t n = (size_t)2147483649ULL;
  int32_t *a = (int32_t*)mmap(NULL, n*sizeof(int32_t), PROT_NONE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (a == MAP_FAILED) { perror("mmap"); return 2; }
  printf("%d\n", rotated_bsearch_i32(a, n, 0));
  return 0;
}
