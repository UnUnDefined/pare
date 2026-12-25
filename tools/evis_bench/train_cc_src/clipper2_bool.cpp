// A map: parcels against zones. Union, intersection and difference of 400 polygons with 8 to 20 corners, and a border around the parcels.
#include "vf.h"

#include <cmath>

#include "clipper2/clipper.h"

using namespace Clipper2Lib;

static constexpr int EACH = 200;
static Paths64 parcels, zones, result[4];

// Corners at random distances around a point, in units of a hundredth
static Path64 polygon(double x, double y, double size) {
    int n = 8 + (int)vf_below(13);
    Path64 out;
    for (int i = 0; i < n; i++) {
        double turn = 6.283185307179586 * (i + 0.6 * vf_unit()) / n, far = size * (0.55 + 0.45 * vf_unit());
        out.emplace_back((int64_t)std::llround(vf_rounded(x + far * std::cos(turn))), (int64_t)std::llround(vf_rounded(y + far * std::sin(turn))));
    }
    return out;
}

static void setup(const char *) {
    for (int i = 0; i < EACH; i++) parcels.push_back(polygon(100000 * vf_unit(), 100000 * vf_unit(), 2200 + vf_below(1800)));
    for (int i = 0; i < EACH; i++) zones.push_back(polygon(100000 * vf_unit(), 100000 * vf_unit(), 1500 + vf_below(3500)));
}

static void prepare() {
    for (auto &r : result) r.clear();
}

VF_WORK void work_clipper2_bool() {
    result[0] = Union(parcels, zones, FillRule::NonZero);
    result[1] = Intersect(parcels, zones, FillRule::NonZero);
    result[2] = Difference(parcels, zones, FillRule::NonZero);
    result[3] = InflatePaths(parcels, 120.0, JoinType::Round, EndType::Polygon);
}

static uint64_t digest() {
    uint64_t sum = 0;
    double area[4];
    for (int k = 0; k < 4; k++) {
        for (auto &path : result[k]) {
            sum = vf_add(sum, path.size());
            for (auto &p : path) sum = vf_add(vf_add(sum, (uint64_t)p.x), (uint64_t)p.y);
        }
        area[k] = Area(result[k]);
        uint64_t bits;
        memcpy(&bits, &area[k], 8);
        sum = vf_add(sum, bits);
    }
    VF_CHECK(area[1] > 0 && area[2] > 0 && area[0] > area[1] + area[2] && area[3] > area[1] + area[2]);
    return sum;
}

VF_MAIN(clipper2_bool)
