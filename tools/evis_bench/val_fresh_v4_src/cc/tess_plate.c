#include "vf.h"
#include <tesselator.h>

/* Mesh a square sheet with a grid of disjoint rectangular cutouts. */
enum { SIDE = 27 };
static TESSreal holes[SIDE*SIDE][4][2];
static TESStesselator *mesh;

static void setup(const char *data) {
    for (int i = 0; i < SIDE*SIDE; ++i) {
        int x = 32*(i % SIDE) + 2 + vf_below(6);
        int y = 32*(i / SIDE) + 2 + vf_below(6);
        int w = 8 + vf_below(13), h = 8 + vf_below(13);
        TESSreal hole[4][2] = {{x,y}, {x,y+h}, {x+w,y+h}, {x+w,y}};
        memcpy(holes[i], hole, sizeof hole);
    }
}
static void prepare(void) {
    TESSreal plate[4][2] = {{0,0}, {SIDE*32,0}, {SIDE*32,SIDE*32}, {0,SIDE*32}};
    mesh = tessNewTess(NULL);
    VF_CHECK(mesh);
    tessAddContour(mesh, 2, plate, sizeof plate[0], 4);
    for (int i = 0; i < SIDE*SIDE; ++i)
        tessAddContour(mesh, 2, holes[i], sizeof holes[i][0], 4);
}
VF_WORK void work_tess_plate(void) {
    VF_CHECK(tessTesselate(mesh, TESS_WINDING_ODD, TESS_POLYGONS, 3, 2, NULL));
}
static uint64_t digest(void) {
    int n = tessGetElementCount(mesh);
    VF_CHECK(n == 2 + 6*SIDE*SIDE);
    uint64_t sum = vf_bytes(0, tessGetVertices(mesh), 2*tessGetVertexCount(mesh)*sizeof(TESSreal));
    sum = vf_bytes(sum, tessGetElements(mesh), 3*n*sizeof(TESSindex));
    tessDeleteTess(mesh);
    return sum;
}
VF_MAIN(tess_plate)
