/* An index in memory: rows go into a B-tree in the order in which they arrive, ranges are read from it and summed up, and the largest values are sorted. */
#include "vf.h"

#include "kbtree.h"
#include "ksort.h"

typedef struct {
    uint64_t key, value;
} row_t;

#include "klib_made.h"

enum { ROWS = 50000, RANGES = 200 };

static row_t rows[ROWS], sorted[ROWS];
static uint64_t from[RANGES], sums[RANGES][3], misses;
static kbtree_t(rows) *tree;

/* Keys are times with a source below them. Most rows arrive nearly in order, some are late, and some are sent twice. */
static void setup(const char *data) {
    (void)data;
    uint64_t at = 1700000000000u;
    for (int i = 0; i < ROWS; i++) {
        at += vf_skewed(40);
        uint64_t late = vf_below(5) ? vf_skewed(3000) : vf_below(4000000);
        rows[i].key = (at - late) << 8 | vf_below(24);
        rows[i].value = vf_skewed(100000);
        if (i && !vf_below(50)) rows[i].key = rows[vf_below((uint32_t)i)].key;
    }
    for (int i = 0; i < RANGES; i++) from[i] = rows[vf_below(ROWS)].key - vf_below(1000);
}

static void prepare(void) {
    if (tree) __kb_destroy(tree);
    tree = NULL;
    memcpy(sorted, rows, sizeof rows);
    memset(sums, 0, sizeof sums);
    misses = 0;
}

VF_WORK void work_klib_btree(void) {
    tree = kb_init(rows, KB_DEFAULT_SIZE);
    for (int i = 0; i < ROWS; i++) {
        row_t *known = kb_getp(rows, tree, &rows[i]);
        if (known)
            known->value += rows[i].value;
        else
            kb_putp(rows, tree, &rows[i]);
    }
    for (int i = 0; i < RANGES; i++) {
        row_t low = {from[i], 0};
        kbitr_t it;
        if (!kb_itr_get(rows, tree, &low, &it) && !kb_itr_valid(&it)) misses++;
        for (int n = 0; n < 300 && kb_itr_valid(&it); n++) {
            const row_t *r = &kb_itr_key(row_t, &it);
            sums[i][0] += r->value;
            sums[i][1] = r->value > sums[i][1] ? r->value : sums[i][1];
            sums[i][2] = r->key;
            kb_itr_next(rows, tree, &it);
        }
    }
    ks_introsort(rows, ROWS, sorted);
}

static uint64_t digest(void) {
    uint64_t sum = vf_add(misses, (uint64_t)kb_size(tree));
    sum = vf_bytes(sum, sums, sizeof sums);
    for (int i = 1; i < ROWS; i++) VF_CHECK(!row_before(sorted[i], sorted[i - 1]));
    return vf_bytes(sum, sorted, sizeof sorted);
}

VF_MAIN(klib_btree)
