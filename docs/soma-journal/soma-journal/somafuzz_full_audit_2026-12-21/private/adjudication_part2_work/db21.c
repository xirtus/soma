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


#include <sys/mman.h>
int main(void){
  size_t cap=1073741827u; size_t bytes=cap*sizeof(int32_t);
  int32_t *buf=(int32_t*)mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
  if(buf==MAP_FAILED){perror("mmap");return 2;}
  buf[1073741824u]=42;
  int head=1073741826, len=1073741826; int32_t out=-999;
  int r=circ_pop_tail(buf,(int)cap,&head,&len,&out);
  printf("r=%d out=%d head=%d len=%d\n",r,(int)out,head,len); return 0;
}
