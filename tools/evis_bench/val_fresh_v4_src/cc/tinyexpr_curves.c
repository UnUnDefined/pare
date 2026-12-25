#include "vf.h"
#include <tinyexpr.h>

enum { N = 24000 };
static te_expr *expr;
static double x, y, input[N][2], result[N];

static void setup(const char *data) {
    te_variable vars[] = {{.name="x", .address=&x}, {.name="y", .address=&y}};
    int error;
    expr = te_compile("((3*x-4*y)*x+2*y*y-1)/(1+x*x+y*y)+(x-y)*(2*x+y)", vars, 2, &error);
    VF_CHECK(expr && !error);
    for (int i = 0; i < N; ++i) {
        input[i][0] = vf_unit();
        input[i][1] = vf_unit();
    }
}
static void prepare(void) {}
VF_WORK void work_tinyexpr_curves(void) {
    for (int i = 0; i < N; ++i) {
        x = input[i][0];
        y = input[i][1];
        result[i] = te_eval(expr);
    }
}
static uint64_t digest(void) { return vf_bytes(0, result, sizeof result); }
VF_MAIN(tinyexpr_curves)
