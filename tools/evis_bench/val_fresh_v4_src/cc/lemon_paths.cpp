#include "vf.h"
#include <lemon/smart_graph.h>
#include <lemon/dijkstra.h>

using Graph = lemon::SmartDigraph;
using Cost = Graph::ArcMap<int>;
enum { N = 8200 };
static Graph network;
static Cost weight(network);
static lemon::Dijkstra<Graph, Cost> shortest(network, weight);

static void setup(const char *) {
    for (int i = 0; i < N; ++i) network.addNode();
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < 6; ++j) {
            int dest = j ? vf_below(N) : (i + 1) % N;
            auto arc = network.addArc(network.nodeFromId(i), network.nodeFromId(dest));
            weight[arc] = 1 + vf_below(99);
        }
    }
}
static void prepare() {}
VF_WORK void work_lemon_paths() { shortest.run(network.nodeFromId(0)); }
static uint64_t digest() {
    uint64_t sum = 0;
    for (int i = 0; i < N; ++i) sum = vf_add(sum, shortest.dist(network.nodeFromId(i)));
    return sum;
}
VF_MAIN(lemon_paths)
