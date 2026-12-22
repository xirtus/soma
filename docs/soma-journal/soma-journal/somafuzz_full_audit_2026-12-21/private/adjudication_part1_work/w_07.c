#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

void dutch_flag_012(int32_t *a, size_t n) {
    int i = 0;
    int j = 0;
    int k = n - 1;

    while (j <= k) {
        if (a[j] == 0) {
            // Swap a[i] and a[j]
            int temp = a[i];
            a[i] = a[j];
            a[j] = temp;
            i++;
            j++;
        } else if (a[j] == 1) {
            j++;
        } else { // a[j] == 2
            // Swap a[j] and a[k]
            int temp = a[j];
            a[j] = a[k];
            a[k] = temp;
            k--;
        }
    }
}


#include <sys/mman.h>
int main(void) {
    size_t n = (size_t)INT_MAX + 2;
    int32_t *a = mmap(NULL, n * sizeof(int32_t), PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED) { printf("mmap failed\n"); return 2; }
    a[0] = 2; a[1] = 0; a[n-1] = 1;
    printf("before: a[0]=%d a[1]=%d a[n-1]=%d\n", a[0], a[1], a[n-1]);
    dutch_flag_012(a, n);
    printf("after: a[0]=%d a[1]=%d a[n-1]=%d\n", a[0], a[1], a[n-1]);
    return 0;
}
