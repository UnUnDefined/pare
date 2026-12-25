#include "vf.h"
#include <floatfann.h>

enum { N = 320, IN = 40, OUT = 8 };
static float inputs[N][IN], targets[N][OUT], predictions[N][OUT];
static struct fann *network;

static void setup(const char *data) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < IN; j++) inputs[i][j] = vf_unit();
        targets[i][vf_below(OUT)] = 1;
    }
}
static void prepare(void) {
    network = fann_create_standard(3, IN, 64, OUT);
    VF_CHECK(network);
    srand(1701);
    fann_randomize_weights(network, -0.1f, 0.1f);
    fann_set_training_algorithm(network, FANN_TRAIN_INCREMENTAL);
}

VF_WORK void work_fann_train(void) {
    for (int i = 0; i < N; i++) fann_train(network, inputs[i], targets[i]);
    for (int i = 0; i < N; i++)
        memcpy(predictions[i], fann_run(network, inputs[i]), sizeof predictions[i]);
}
static uint64_t digest(void) {
    fann_destroy(network);
    return vf_bytes(0, predictions, sizeof predictions);
}
VF_MAIN(fann_train)
