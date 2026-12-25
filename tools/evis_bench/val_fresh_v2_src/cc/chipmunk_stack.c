#include "vf.h"
#include <chipmunk/chipmunk.h>

enum { N = 140 };
static cpSpace *space;
static cpBody *bodies[N];
static cpShape *shapes[N], *floor_shape;

static void setup(const char *data) {}
static void prepare(void) {
    space = cpSpaceNew();
    cpSpaceSetGravity(space, cpv(0, -9.81));
    floor_shape = cpSegmentShapeNew(cpSpaceGetStaticBody(space), cpv(-50, 0), cpv(50, 0), 0.1);
    cpShapeSetFriction(floor_shape, 0.7);
    cpSpaceAddShape(space, floor_shape);
    for (int i = 0; i < N; i++) {
        bodies[i] = cpBodyNew(1, cpMomentForBox(1, 1, 1));
        cpBodySetPosition(bodies[i], cpv(i % 14 + 0.02 * (i / 14), i / 14 + 0.61));
        cpSpaceAddBody(space, bodies[i]);
        shapes[i] = cpBoxShapeNew(bodies[i], 1, 1, 0);
        cpShapeSetFriction(shapes[i], 0.5);
        cpSpaceAddShape(space, shapes[i]);
    }
}

VF_WORK void work_chipmunk_stack(void) {
    for (int i = 0; i < 24; i++) cpSpaceStep(space, 1.0 / 60);
}
static uint64_t digest(void) {
    uint64_t sum = 0;
    for (int i = 0; i < N; i++) {
        cpVect p = cpBodyGetPosition(bodies[i]);
        sum = vf_bytes(sum, &p, sizeof p);
        cpSpaceRemoveShape(space, shapes[i]);
        cpShapeFree(shapes[i]);
        cpSpaceRemoveBody(space, bodies[i]);
        cpBodyFree(bodies[i]);
    }
    cpSpaceRemoveShape(space, floor_shape);
    cpShapeFree(floor_shape);
    cpSpaceFree(space);
    return sum;
}
VF_MAIN(chipmunk_stack)
