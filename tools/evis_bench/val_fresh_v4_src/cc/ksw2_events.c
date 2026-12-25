#include "vf.h"
#include <ksw2.h>

/* Match two streams over 16 event codes with dropped and substituted events. */
enum { N = 900, M = 16 };
static uint8_t a[N], b[N];
static int8_t weights[M*M];
static int length, score, capacity, count;
static uint32_t *edits;

static __attribute__((noinline)) void setup(const char *data) {
    for (int i = 0; i < M*M; ++i) weights[i] = i/M == i%M ? 3 : -2;
    for (int i = 0; i < N; ++i) {
        a[i] = vf_below(M);
        if (vf_below(16)) b[length++] = vf_below(9) ? a[i] : vf_below(M);
    }
}
static void prepare(void) { capacity = count = 0; edits = NULL; }
VF_WORK void work_ksw2_events(void) {
    score = ksw_gg(NULL, N, a, length, b, M, weights, 5, 1, 170, &capacity, &count, &edits);
}
static __attribute__((noinline)) uint64_t digest(void) {
    VF_CHECK(score > 0 && count > 0);
    uint64_t result = vf_bytes(score, edits, count * sizeof(*edits));
    free(edits);
    return result;
}
VF_MAIN(ksw2_events)
