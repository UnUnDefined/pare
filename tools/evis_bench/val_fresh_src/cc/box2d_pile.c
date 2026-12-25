/* 200 bodies fall into a box with ramps and push each other around: 120 steps of a game. */
#include "vf.h"

#include "box2d/box2d.h"

enum { BODIES = 200, STEPS = 120 };

static b2WorldId world;
static b2BodyId bodies[BODIES];

static void setup(const char *data) { (void)data; }

static void wall(float x, float y, float w, float h, float angle) {
    b2BodyDef body = b2DefaultBodyDef();
    body.position = (b2Vec2){x, y};
    body.rotation = b2MakeRot(angle);
    b2ShapeDef shape = b2DefaultShapeDef();
    b2Polygon box = b2MakeBox(w, h);
    b2CreatePolygonShape(b2CreateBody(world, &body), &shape, &box);
}

/* A new world for every run, with the same bodies in the same places */
static void prepare(void) {
    if (b2World_IsValid(world)) b2DestroyWorld(world);
    vf_state = 0x0a11ce21;
    b2WorldDef def = b2DefaultWorldDef();
    def.enableSleep = true;
    world = b2CreateWorld(&def);
    wall(0, -1, 14, 1, 0);
    wall(-14, 12, 1, 14, 0);
    wall(14, 12, 1, 14, 0);
    wall(-6, 7, 5, 0.25f, -0.35f);
    wall(6, 11, 5, 0.25f, 0.3f);
    for (int i = 0; i < BODIES; i++) {
        b2BodyDef body = b2DefaultBodyDef();
        body.type = b2_dynamicBody;
        body.position = (b2Vec2){-11.0f + 1.2f * (float)(i % 19) + 0.2f * (float)vf_unit(), 1.0f + 1.15f * (float)(i / 19) + 0.1f * (float)vf_unit()};
        body.linearVelocity = (b2Vec2){(float)(vf_unit() * 6 - 3), 0};
        body.angularVelocity = (float)(vf_unit() * 4 - 2);
        bodies[i] = b2CreateBody(world, &body);
        b2ShapeDef shape = b2DefaultShapeDef();
        shape.density = 0.5f + (float)vf_unit();
        shape.material.friction = 0.2f + 0.6f * (float)vf_unit();
        shape.material.restitution = vf_below(4) ? 0.0f : 0.5f;
        float size = 0.25f + 0.25f * (float)vf_unit();
        switch (vf_below(3)) {
        case 0: {
            b2Circle circle = {{0, 0}, size};
            b2CreateCircleShape(bodies[i], &shape, &circle);
            break;
        }
        case 1: {
            b2Capsule capsule = {{-size, 0}, {size, 0}, 0.6f * size};
            b2CreateCapsuleShape(bodies[i], &shape, &capsule);
            break;
        }
        default: {
            b2Polygon box = b2MakeBox(size, 0.5f * size + 0.1f);
            b2CreatePolygonShape(bodies[i], &shape, &box);
        }
        }
    }
}

VF_WORK void work_box2d_pile(void) {
    for (int i = 0; i < STEPS; i++) b2World_Step(world, 1.0f / 60.0f, 4);
}

static uint64_t digest(void) {
    uint64_t sum = 0;
    for (int i = 0; i < BODIES; i++) {
        b2Transform at = b2Body_GetTransform(bodies[i]);
        VF_CHECK(at.p.x > -20 && at.p.x < 20 && at.p.y > -3);
        b2Vec2 speed = b2Body_GetLinearVelocity(bodies[i]);
        sum = vf_bytes(sum, &at, sizeof at);
        sum = vf_bytes(sum, &speed, sizeof speed);
    }
    return sum;
}

VF_MAIN(box2d_pile)
