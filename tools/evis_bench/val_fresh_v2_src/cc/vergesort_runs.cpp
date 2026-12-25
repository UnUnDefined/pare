#include "vf.h"
#include <algorithm>
#include <vergesort.h>

constexpr size_t N = 90000;
static uint64_t input[N], values[N];
static void setup(const char *) {
    for (size_t i = 0; i < N; ++i)
        input[i] = i % 1024 < 480 ? i * 4 + vf_below(4) : vf_below(N * 4);
}
static void prepare() { memcpy(values, input, sizeof input); }

VF_WORK void work_vergesort_runs() {
    vergesort::vergesort(values, values + N);
}
static uint64_t digest() {
    VF_CHECK(std::is_sorted(values, values + N));
    return vf_bytes(0, values, sizeof values);
}
VF_MAIN(vergesort_runs)
