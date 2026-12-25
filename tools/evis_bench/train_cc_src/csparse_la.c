/* Sparse matrices with 2,000 rows: A with a band and random entries, its transpose and their product, and a grid with some far links that is factored and solved. */
#include "vf.h"

#include "cs.h"

enum { N = 2000, WIDE = 50 };

static cs *entries, *grid;
static cs *a, *across, *product;
static css *order;
static csn *factor;
static double right[N], half[N], solution[N];

static void setup(const char *data) {
    (void)data;
    entries = cs_spalloc(N, N, 16 * N, 1, 1);
    grid = cs_spalloc(N, N, 16 * N, 1, 1);
    VF_CHECK(entries && grid);
    for (csi j = 0; j < N; j++) {
        for (csi i = CS_MAX(0, j - 3); i <= CS_MIN(N - 1, j + 3); i++) VF_CHECK(cs_entry(entries, i, j, i == j ? 8 + vf_unit() : vf_unit() - 0.5));
        for (int k = 0; k < 4; k++) VF_CHECK(cs_entry(entries, vf_below(N), j, vf_unit() - 0.5));
    }
    /* Both triangles, and more on the diagonal than beside it */
    for (csi j = 0; j < N; j++) {
        double beside = 0.25;
        csi to[2] = {(j + 1) % WIDE ? j + 1 : -1, j + WIDE < N ? j + WIDE : -1};
        for (int k = 0; k < 2; k++) {
            if (to[k] < 0) continue;
            double x = 0.5 + vf_unit();
            VF_CHECK(cs_entry(grid, j, to[k], -x) && cs_entry(grid, to[k], j, -x) && cs_entry(grid, to[k], to[k], x));
            beside += x;
        }
        VF_CHECK(cs_entry(grid, j, j, beside));
        right[j] = vf_unit() * 2 - 1;
    }
    for (int k = 0; k < 40; k++) {
        csi i = vf_below(N), j = vf_below(N);
        if (i != j) VF_CHECK(cs_entry(grid, i, j, -0.125) && cs_entry(grid, j, i, -0.125) && cs_entry(grid, i, i, 0.125) && cs_entry(grid, j, j, 0.125));
    }
}

static void prepare(void) {
    a = cs_spfree(a);
    across = cs_spfree(across);
    product = cs_spfree(product);
    order = cs_sfree(order);
    factor = cs_nfree(factor);
}

VF_WORK void work_csparse_la(void) {
    a = cs_compress(entries);
    VF_CHECK(a && cs_dupl(a));
    across = cs_transpose(a, 1);
    product = cs_multiply(a, across);
    VF_CHECK(product);
    cs *k = cs_compress(grid);
    VF_CHECK(k && cs_dupl(k));
    order = cs_schol(1, k);
    factor = cs_chol(k, order);
    VF_CHECK(factor);
    cs_ipvec(order->pinv, right, half, N);
    cs_lsolve(factor->L, half);
    cs_ltsolve(factor->L, half);
    cs_pvec(order->pinv, half, solution, N);
    cs_spfree(k);
}

static uint64_t matrix(uint64_t sum, const cs *m) {
    size_t n = (size_t)m->p[m->n];
    return vf_bytes(vf_bytes(vf_bytes(sum, m->p, sizeof *m->p * (size_t)(m->n + 1)), m->i, sizeof *m->i * n), m->x, sizeof *m->x * n);
}

static uint64_t digest(void) {
    double off = 0, rest[N];
    for (csi i = 0; i < N; i++) rest[i] = -right[i];
    cs *k = cs_compress(grid);
    VF_CHECK(k && cs_gaxpy(k, solution, rest));
    cs_spfree(k);
    for (csi i = 0; i < N; i++) off = CS_MAX(off, fabs(rest[i]));
    VF_CHECK(off < 1e-9 && product->p[N] > 50 * N);
    return vf_bytes(matrix(matrix(matrix(0, across), product), factor->L), solution, sizeof solution);
}

VF_MAIN(csparse_la)
