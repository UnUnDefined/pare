#include "vf.h"
#include <linear.h>

enum { N = 2500, D = 128, K = 16 };
static feature_node features[N][K+1], *rows[N];
static double labels[N];
static problem samples = {N, D, labels, rows, -1};
static parameter options;
static model *classifier;

static void setup(const char *data) {
    for (int i = 0; i < N; i++) {
        rows[i] = features[i];
        double score = 0;
        for (int j = 0; j < K; j++) {
            int index = j * (D/K) + (int)vf_below(D/K) + 1;
            double value = vf_unit() - 0.5;
            features[i][j] = {index, value};
            score += index % 2 ? value : -value;
        }
        features[i][K] = {-1, 0};
        labels[i] = score + vf_unit() > 0.5 ? 1 : -1;
    }
    options.solver_type = L2R_LR;
    options.regularize_bias = 1;
    options.eps = 0.001;
    options.C = 1;
    set_print_string_function([](const char *) {});
    VF_CHECK(!check_parameter(&samples, &options));
}
static void prepare(void) {}
VF_WORK void work_liblinear_fit(void) { classifier = train(&samples, &options); }
static uint64_t digest(void) {
    VF_CHECK(classifier);
    uint64_t sum = 0;
    for (int i = 0; i < N; i++) sum = vf_add(sum, predict(classifier, rows[i]) > 0);
    free_and_destroy_model(&classifier);
    return sum;
}
VF_MAIN(liblinear_fit)
