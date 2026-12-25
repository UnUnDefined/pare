#include "vf.h"
#include <gsl/gsl_cblas.h>

enum { M = 192, N = 160 };
static double x[M][N], gram[N][N];

static void setup(const char *data) {
    for (int j = 0; j < N; ++j) {
        double sum = 0;
        for (int i = 0; i < M; ++i) sum += (x[i][j] = vf_normal());
        for (int i = 0; i < M; ++i) x[i][j] -= sum / M;
    }
}
static void prepare(void) {}
VF_WORK void work_gsl_covariance(void) {
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N, M,
                1.0/(M-1), x[0], N, x[0], N, 0.0, gram[0], N);
}
static uint64_t digest(void) {
    for (int i = 0; i < N; ++i) VF_CHECK(gram[i][i] > 0);
    return vf_bytes(0, gram, sizeof gram);
}
VF_MAIN(gsl_covariance)
