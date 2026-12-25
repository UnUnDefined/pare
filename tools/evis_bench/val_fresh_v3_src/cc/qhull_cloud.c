#include "vf.h"
#include <libqhull_r/qhull_ra.h>

enum { N = 5000 };
static coordT points[N * 3];
static qhT hull;

static void setup(const char *data) {
    for (int i = 0; i < N; ) {
        double x = 2*vf_unit()-1, y = 2*vf_unit()-1, z = 2*vf_unit()-1;
        if (x*x + y*y + z*z > 1) continue;
        points[3*i] = x;
        points[3*i+1] = y;
        points[3*i+2] = z;
        i++;
    }
}
static void prepare(void) { qh_zero(&hull, stderr); }
VF_WORK void work_qhull_cloud(void) {
    char flags[] = "qhull Qt";
    VF_CHECK(!qh_new_qhull(&hull, 3, N, points, False, flags, NULL, stderr));
}
static uint64_t digest(void) {
    qhT *qh = &hull;
    facetT *facet;
    vertexT *vertex, **vertexp;
    uint64_t sum = hull.num_facets;
    FORALLfacets {
        FOREACHvertex_(facet->vertices)
            sum = vf_add(sum, qh_pointid(qh, vertex->point));
    }
    int blocks, bytes;
    qh_freeqhull(qh, !qh_ALL);
    qh_memfreeshort(qh, &blocks, &bytes);
    VF_CHECK(!blocks && !bytes);
    return sum;
}
VF_MAIN(qhull_cloud)
