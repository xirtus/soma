#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


void box_blur_1d_u8(const uint8_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        int sum = 0;
        int count = 0;

        // Check if the current index is within bounds
        if (i > 0) {
            sum += src[i - 1];
            count++;
        }
        sum += src[i];
        count++;
        if (i < n - 1) {
            sum += src[i + 1];
            count++;
        }

        // Calculate the average and store it in dst
        dst[i] = sum / count;
    }
}

