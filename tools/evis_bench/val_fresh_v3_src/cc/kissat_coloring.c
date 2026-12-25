#include "vf.h"
#include <kissat.h>

enum { N = 96, COLORS = 4 };
static kissat *solver;
static unsigned char edge[N][N];

static int lit(int i, int color) { return i * COLORS + color + 1; }
static void setup(const char *data) {
    int planted[N];
    for (int i = 0; i < N; i++) planted[i] = vf_below(COLORS);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < i; j++)
            edge[i][j] = planted[i] != planted[j] && vf_below(N) < 7;
}
static void prepare(void) {
    solver = kissat_init();
    VF_CHECK(kissat_set_option(solver, "lucky", 0) >= 0);
    for (int i = 0; i < N; i++) {
        for (int a = 0; a < COLORS; a++) kissat_add(solver, lit(i, a));
        kissat_add(solver, 0);
        for (int a = 0; a < COLORS; a++) {
            for (int b = 0; b < a; b++) {
                kissat_add(solver, -lit(i, a));
                kissat_add(solver, -lit(i, b));
                kissat_add(solver, 0);
            }
            for (int j = 0; j < i; j++) if (edge[i][j]) {
                kissat_add(solver, -lit(i, a));
                kissat_add(solver, -lit(j, a));
                kissat_add(solver, 0);
            }
        }
    }
}
VF_WORK void work_kissat_coloring(void) { VF_CHECK(kissat_solve(solver) == 10); }
static uint64_t digest(void) {
    int colors[N];
    uint64_t sum = 0;
    for (int i = 0; i < N; i++) {
        colors[i] = -1;
        for (int a = 0; a < COLORS; a++) if (kissat_value(solver, lit(i,a)) > 0) {
            VF_CHECK(colors[i] == -1);
            colors[i] = a;
        }
        VF_CHECK(colors[i] >= 0);
        for (int j = 0; j < i; j++)
            VF_CHECK(!edge[i][j] || colors[i] != colors[j]);
        sum = vf_add(sum, colors[i]);
    }
    kissat_release(solver);
    return sum;
}
VF_MAIN(kissat_coloring)
