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


#include <sys/mman.h>
int main(void){
  size_t len = (size_t)1 << 31;
  char *s = mmap(NULL, len+1, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
  if (s == MAP_FAILED) { perror("mmap"); return 2; }
  memset(s, '(', len); s[len] = '\0';
  printf("%d\n", find_matching_paren(s, 0));
  return 0;
}
