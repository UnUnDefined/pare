#include "vf.h"
#include "rax.h"

enum { COUNT = 24000, QUERIES = 35000 };
static rax *tree;
static unsigned char keys[COUNT][32];
static size_t len[COUNT], ids[QUERIES];
static void *responses[QUERIES];

static void setup(const char *data) {
    tree = raxNew();
    VF_CHECK(tree);
    for (unsigned i = 0; i < COUNT; i++) {
        len[i] = snprintf((char *)keys[i], sizeof keys[i], "/api/%03u/resources/%u", vf_below(160), i);
        VF_CHECK(raxInsert(tree, keys[i], len[i], &keys[i], NULL));
    }
    for (unsigned i = 0; i < QUERIES; i++) ids[i] = vf_below(COUNT);
}
static void prepare(void) {}

VF_WORK void work_rax_routes(void) {
    for (unsigned i = 0; i < QUERIES; i++) {
        size_t k = ids[i];
        responses[i] = raxFind(tree, keys[k], len[k]);
    }
}
static uint64_t digest(void) {
    uint64_t sum = 0;
    for (unsigned i = 0; i < QUERIES; i++) {
        VF_CHECK(responses[i] == &keys[ids[i]]);
        sum = vf_bytes(sum, responses[i], len[ids[i]]);
    }
    return sum;
}
VF_MAIN(rax_routes)
