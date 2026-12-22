#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int circ_pop_tail(const int32_t *buf, int cap, int *head, int *len, int32_t *out) {
    if (*len <= 0) {
        return -1;
    }
    
    // Calculate the index of the tail element
    int tail_index = (*head + *len - 1) % cap;
    
    // Copy the tail element to the output variable
    *out = buf[tail_index];
    
    // Decrement the length of the circular buffer
    *len -= 1;
    
    return 0;
}

