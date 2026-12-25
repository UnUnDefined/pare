/* Records of 16 bytes in five orders that occur: at random, nearly sorted, sorted with new ones at the end, up and down again, and with few different keys. */
#include "vf.h"

#include <utility>

#include "ska_sort.hpp"

struct Record {
    int64_t key;
    uint32_t id;
    float weight;
};

enum { N = 20000, KINDS = 5 };

static Record given[KINDS][N], now[KINDS][N];

static void setup(const char *) {
    for (int k = 0; k < KINDS; k++)
        for (int i = 0; i < N; i++) {
            int64_t key = 0;
            switch (k) {
            case 0: key = (int64_t)(vf_next() >> 20) - (1ll << 43); break;
            case 1: key = 1000ll * i + (vf_below(20) ? vf_below(900) : vf_below(3000000)); break;
            case 2: key = i < N * 9 / 10 ? 50ll * i : vf_below(50 * N); break;
            case 3: key = i < N / 2 ? i : N - i; break;
            default: key = vf_skewed(200);
            }
            given[k][i] = {key, (uint32_t)i, (float)vf_unit()};
        }
}

static void prepare() { memcpy(now, given, sizeof now); }

VF_WORK void work_ska_records() {
    for (int k = 0; k < KINDS; k++) ska_sort(now[k], now[k] + N, [](const Record &r) { return std::make_pair(r.key, r.id); });
}

static uint64_t digest() {
    for (int k = 0; k < KINDS; k++)
        for (int i = 1; i < N; i++) VF_CHECK(now[k][i - 1].key < now[k][i].key || (now[k][i - 1].key == now[k][i].key && now[k][i - 1].id < now[k][i].id));
    return vf_bytes(0, now, sizeof now);
}

VF_MAIN(ska_records)
