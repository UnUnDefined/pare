#include "vf.h"
/* Use upstream's record type, comparison, and implementation together. */
#define main upstream_example
#include <WikiSort.c>
#undef main

enum { N = 40000 };
static Test input[N], records[N];

static void setup(const char *data) {
    for (int i = 0; i < N; i += 16) {
        unsigned base = vf_below(8000);
        for (int j = 0; j < 16; ++j) input[i+j].value = base + j;
    }
}
static void prepare(void) { memcpy(records, input, sizeof input); }
VF_WORK void work_wikisort_runs(void) { WikiSort(records, N, TestCompare); }
static uint64_t digest(void) {
    for (int i = 1; i < N; ++i) VF_CHECK(records[i-1].value <= records[i].value);
    return vf_bytes(0, records, sizeof records);
}
VF_MAIN(wikisort_runs)
