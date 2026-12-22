#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


int find_matching_paren(const char *s, size_t open_idx) {
    int balance = 0;
    while (open_idx < strlen(s)) {
        if (s[open_idx] == '(') {
            balance++;
        } else if (s[open_idx] == ')') {
            balance--;
            if (balance == 0) {
                return open_idx;
            }
        }
        open_idx++;
    }
    return -1; // No matching ')' found
}

