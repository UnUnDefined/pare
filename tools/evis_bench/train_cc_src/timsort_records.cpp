// Records of 16 bytes, sorted by their key: lists that were merged, a list with its parts in reverse, one that was sorted before a few edits, and one in no order.
#include "vf.h"

#include <vector>

#include "gfx/timsort.hpp"

struct Record {
    uint64_t key, payload;
};

static constexpr size_t EACH = 30000;
static std::vector<Record> input[4], sorted[4];

static void setup(const char *) {
    for (auto &list : input) list.resize(EACH);
    uint64_t key = 0;
    for (size_t i = 0; i < EACH; i++) {
        if (i % 1500 == 0) key = vf_below(100000);
        input[0][i].key = key += vf_skewed(200);
    }
    for (size_t i = 0; i < EACH; i++) input[1][i].key = (i / 700) * 5000 + (700 - i % 700) * 9 - vf_below(9);
    for (size_t i = 0; i < EACH; i++) input[2][i].key = i * 40 + vf_below(30);
    for (int i = 0; i < 300; i++) std::swap(input[2][vf_below(EACH)].key, input[2][vf_below(EACH)].key);
    for (auto &r : input[3]) r.key = vf_next() >> 20;
    for (auto &list : input)
        for (size_t i = 0; i < EACH; i++) list[i].payload = i;
}

static void prepare() {
    for (int i = 0; i < 4; i++) sorted[i] = input[i];
}

VF_WORK void work_timsort_records() {
    for (auto &list : sorted) gfx::timsort(list.begin(), list.end(), [](const Record &a, const Record &b) { return a.key < b.key; });
}

static uint64_t digest() {
    uint64_t sum = 0;
    for (auto &list : sorted) {
        for (size_t i = 1; i < EACH; i++) VF_CHECK(list[i - 1].key < list[i].key || (list[i - 1].key == list[i].key && list[i - 1].payload < list[i].payload));
        sum = vf_bytes(sum, list.data(), sizeof(Record) * EACH);
    }
    return sum;
}

VF_MAIN(timsort_records)
