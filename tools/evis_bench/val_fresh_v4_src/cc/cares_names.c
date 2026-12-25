#include "vf.h"
#include <ares.h>

/* Each reply contains an owner at offset 12 and a second name with a
   compression pointer into the first one. No resolver or network I/O. */
enum { N = 4200 };
static unsigned char packets[N][192];
static char *names[N];
static long consumed[N];

static void setup(const char *data) {
    for (int i = 0; i < N; ++i) {
        unsigned char *p = packets[i] + 12;
        for (int j = 0; j < 5; ++j) {
            *p++ = 21;
            for (int k = 0; k < 21; ++k) *p++ = 'a' + vf_below(26);
        }
        p = packets[i] + 128;
        *p++ = 12;
        for (int j = 0; j < 12; ++j) *p++ = 'a' + vf_below(26);
        *p++ = 0xc0;
        *p = 12;
    }
}
static void prepare(void) {}
VF_WORK void work_cares_names(void) {
    for (int i = 0; i < N; ++i)
        VF_CHECK(ares_expand_name(packets[i]+128, packets[i], sizeof packets[i],
                                 &names[i], &consumed[i]) == ARES_SUCCESS);
}
static uint64_t digest(void) {
    uint64_t sum = 0;
    for (int i = 0; i < N; ++i) {
        VF_CHECK(consumed[i] == 15 && strlen(names[i]) == 122);
        sum = vf_bytes(sum, names[i], 122);
        ares_free_string(names[i]);
    }
    return sum;
}
VF_MAIN(cares_names)
