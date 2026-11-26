/* GCC/newlib-only bounded heap. Not compiled by the unchanged Keil project. */
#include <stddef.h>
#include <stdint.h>
#include <errno.h>

extern char _end;
extern char _heap_limit;

void *_sbrk(ptrdiff_t increment) {
    static uintptr_t next;
    const uintptr_t base=(uintptr_t)&_end;
    const uintptr_t limit=(uintptr_t)&_heap_limit;
    uintptr_t previous;
    if(!next) next=base;
    previous=next;
    if(increment>=0) {
        if((uintptr_t)increment>limit-next) { errno=ENOMEM; return (void*)-1; }
        next+=(uintptr_t)increment;
    } else {
        /* -(increment + 1) is representable even for PTRDIFF_MIN. */
        uintptr_t amount=(uintptr_t)(-(increment+1))+1u;
        if(amount>next-base) { errno=ENOMEM; return (void*)-1; }
        next-=amount;
    }
    return (void*)previous;
}
