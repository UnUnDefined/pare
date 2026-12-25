#include "vf.h"
#include <bliss/graph.hh>

constexpr unsigned SIDE = 48, N = SIDE * SIDE;
static bliss::Graph graph(N);
static unsigned labels[N];
static uint64_t generators;
static void setup(const char *) {
    for (unsigned i = 0; i < N; ++i) {
        graph.add_edge(i, i - i % SIDE + (i + 1) % SIDE);
        graph.add_edge(i, (i + SIDE) % N);
    }
}
static void prepare() {}

VF_WORK void work_bliss_torus() {
    bliss::Stats stats;
    const auto *label = graph.canonical_form(stats);
    memcpy(labels, label, sizeof labels);
    generators = stats.get_nof_generators();
}
static uint64_t digest() {
    VF_CHECK(generators > 0);
    return vf_bytes(generators, labels, sizeof labels);
}
VF_MAIN(bliss_torus)
