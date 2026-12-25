#include "vf.h"
#include <bitset.h>

enum { COLS = 64, WORDS = 4096, PAIRS = 16 };
static bitset_t *filters[COLS], *matches[COLS];
static unsigned column[COLS][PAIRS][2];

static void setup(const char *data) {
    for (int i = 0; i < COLS; i++) {
        filters[i] = bitset_create_with_capacity(64 * WORDS);
        matches[i] = bitset_create_with_capacity(64 * WORDS);
        VF_CHECK(filters[i] && matches[i]);
        for (int j = 0; j < WORDS; j++)
            filters[i]->array[j] = vf_next() & vf_next();
        for (int j = 0; j < PAIRS; j++) {
            column[i][j][0] = vf_below(COLS);
            column[i][j][1] = vf_below(COLS);
        }
    }
}
static void prepare(void) {
    for (int i = 0; i < COLS; i++) bitset_clear(matches[i]);
}
VF_WORK void work_cbitset_pairs(void) {
    for (int i = 0; i < COLS; i++)
        for (int j = 0; j < PAIRS; j++) {
            VF_CHECK(bitset_inplace_union(matches[i], filters[column[i][j][0]]));
            bitset_inplace_difference(matches[i], filters[column[i][j][1]]);
        }
}
static uint64_t digest(void) {
    uint64_t sum = 0;
    for (int i = 0; i < COLS; i++)
        sum = vf_bytes(sum, matches[i]->array, bitset_size_in_bytes(matches[i]));
    return sum;
}
VF_MAIN(cbitset_pairs)
