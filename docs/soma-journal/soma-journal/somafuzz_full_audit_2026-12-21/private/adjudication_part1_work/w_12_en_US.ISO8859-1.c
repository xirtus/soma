#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

bool is_valid_c_ident(const char *s) {
    // Check if the string is empty
    if (*s == '\0') {
        return false;
    }

    // Check if the first character is a letter or underscore
    if (!isalpha(s[0]) && s[0] != '_') {
        return false;
    }

    // Iterate over the rest of the string
    for (const char *p = s + 1; *p != '\0'; ++p) {
        // Check if each character is a letter, digit, or underscore
        if (!isalnum(*p) && *p != '_') {
            return false;
        }
    }

    // If all checks pass, the string is a valid C identifier
    return true;
}


#include <locale.h>
int main(void) {
    setlocale(LC_ALL, "en_US.ISO8859-1");
    char s[] = {(char)0xE9, 0};
    printf("%d\n", (int)is_valid_c_ident(s));
    return 0;
}
