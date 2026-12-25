#include "vf.h"
#include <edlib.h>

enum { PAIRS = 32, N = 2048 };
static char ref[PAIRS][N], query[PAIRS][N];
static int distances[PAIRS];

static void setup(const char *data) {
    for (int i = 0; i < PAIRS; i++) {
        for (int j = 0; j < N; j++) {
            ref[i][j] = "ACGT"[vf_below(4)];
            query[i][j] = vf_below(6) ? ref[i][j] : "ACGT"[vf_below(4)];
        }
    }
}
static void prepare(void) {}
VF_WORK void work_edlib_align(void) {
    auto config = edlibNewAlignConfig(512, EDLIB_MODE_NW, EDLIB_TASK_DISTANCE, nullptr, 0);
    for (int i = 0; i < PAIRS; i++) {
        auto hit = edlibAlign(query[i], N, ref[i], N, config);
        VF_CHECK(hit.status == EDLIB_STATUS_OK && hit.editDistance >= 0);
        distances[i] = hit.editDistance;
        edlibFreeAlignResult(hit);
    }
}
static uint64_t digest(void) { return vf_bytes(0, distances, sizeof distances); }
VF_MAIN(edlib_align)
