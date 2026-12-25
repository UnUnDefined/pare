#include "vf.h"
#include <fluxsort.h>

enum { N = 90000 };
static unsigned keys[N], input[N];

static void setup(const char *data) {
    for (int i = 0; i < N; i++) input[i] = vf_next();
}
static void prepare(void) { memcpy(keys, input, sizeof keys); }
VF_WORK void work_fluxsort_keys(void) {
    /* The primitive API uses sizeof(int) + 1 for unsigned int. */
    fluxsort_prim(keys, N, sizeof(unsigned) + 1);
}
static uint64_t digest(void) {
    for (int i = 1; i < N; i++) VF_CHECK(keys[i-1] <= keys[i]);
    return vf_bytes(0, keys, sizeof keys);
}
VF_MAIN(fluxsort_keys)
