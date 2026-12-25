#include "vf.h"
#include <art.h>
/* Select libart's portable node16 implementation after system headers. */
#undef __amd64__
#include <art.c>

enum { N = 32000, ROUTES = 8192, LEN = 25 };
static art_tree routes;
static unsigned char paths[N][LEN+1];
static int values[ROUTES], answers[N], expected[N];

static void route(unsigned char *key, unsigned id) {
    int len = snprintf((char *)key, LEN+1, "/region/%03u/item/%08x", id / 32u, id);
    VF_CHECK(len == LEN);
}
static void setup(const char *data) {
    VF_CHECK(art_tree_init(&routes) == 0);
    for (unsigned i = 0; i < ROUTES; ++i) {
        unsigned char key[LEN+1];
        route(key, i);
        values[i] = i;
        VF_CHECK(!art_insert(&routes, key, LEN, &values[i]));
    }
    for (int i = 0; i < N; ++i) {
        unsigned id = vf_below(ROUTES);
        if (i % 5 == 0) id += ROUTES;
        route(paths[i], id);
        expected[i] = id < ROUTES ? (int)id : -1;
    }
}
static void prepare(void) {}
VF_WORK void work_art_routes(void) {
    for (int i = 0; i < N; ++i) {
        const int *p = art_search(&routes, paths[i], LEN);
        answers[i] = p ? *p : -1;
    }
}
static uint64_t digest(void) {
    VF_CHECK(!memcmp(answers, expected, sizeof answers));
    return vf_bytes(0, answers, sizeof answers);
}
VF_MAIN(art_routes)
