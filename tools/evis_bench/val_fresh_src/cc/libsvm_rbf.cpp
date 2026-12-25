/* A classifier with a radial kernel: trained on one part of the rows, asked about the rest. */
#include "vf.h"

#include "svm.h"

enum { TRAIN = 420, TEST = 260, FEATURES = 24 };

static svm_node nodes[TRAIN + TEST][FEATURES + 1], *rows[TRAIN];
static double kinds[TRAIN], values[TEST];
static svm_problem problem;
static svm_parameter how;
static uint64_t vectors;

/* Two classes that overlap, bent around each other. As in files for libsvm, a feature that is zero is left out. */
static void setup(const char *) {
    for (int i = 0; i < TRAIN + TEST; i++) {
        int kind = vf_below(100) < 42;
        double bend = vf_normal();
        int n = 0;
        for (int k = 0; k < FEATURES; k++) {
            double x = 0.45 * vf_normal() + (k < 6 ? (kind ? 0.55 : -0.35) * bend * bend * (k % 2 ? 1 : -1) : k < 10 ? (kind ? 0.3 : -0.2) : 0);
            if (k >= 14 && vf_below(3)) continue;
            nodes[i][n].index = k + 1;
            nodes[i][n++].value = vf_rounded(x);
        }
        nodes[i][n].index = -1;
        if (i < TRAIN) {
            rows[i] = nodes[i];
            kinds[i] = kind ? 1 : -1;
        }
    }
    problem.l = TRAIN;
    problem.y = kinds;
    problem.x = rows;
    how.svm_type = C_SVC;
    how.kernel_type = RBF;
    how.gamma = 1.0 / FEATURES;
    how.cache_size = 16;
    how.eps = 1e-3;
    how.C = 2;
    how.shrinking = 1;
    svm_set_print_string_function([](const char *) {});
    VF_CHECK(!svm_check_parameter(&problem, &how));
}

static void prepare() { vectors = 0; }

VF_WORK void work_libsvm_rbf() {
    svm_model *model = svm_train(&problem, &how);
    vectors = (uint64_t)model->l;
    for (int i = 0; i < TEST; i++) svm_predict_values(model, nodes[TRAIN + i], &values[i]);
    svm_free_and_destroy_model(&model);
}

static uint64_t digest() {
    VF_CHECK(vectors > 50 && vectors < TRAIN);
    return vf_bytes(vf_add(0, vectors), values, sizeof values);
}

VF_MAIN(libsvm_rbf)
