#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>


#include <locale.h>
bool is_valid_c_ident(const char *s) {
    if (!s || !*s) {
        return false;
    }
    
    if (!isalpha(s[0]) && s[0] != '_') {
        return false;
    }
    
    for (const char *p = s + 1; p < s + strlen(s); ++p) {
        if (!isalnum(*p) && *p != '_') {
            return false;
        }
    }
    
    return true;
}


int main(void){
  if (!setlocale(LC_ALL, "en_US.ISO8859-1")) { fprintf(stderr, "no locale\n"); return 2; }
  char s[2] = {(char)0xE9, 0};
  printf("is_valid=%d\n", (int)is_valid_c_ident(s));
  return 0;
}
