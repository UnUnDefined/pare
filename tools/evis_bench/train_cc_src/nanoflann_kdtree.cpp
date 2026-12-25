// A laser scan of 40,000 points in 3 dimensions: an index is built, then 2,500 queries for the 16 nearest points and 1,000 for all that are near.
#include "vf.h"

#include <vector>

#include "nanoflann.hpp"

struct Cloud {
    struct Point {
        float at[3];
    };
    std::vector<Point> points;
    size_t kdtree_get_point_count() const { return points.size(); }
    float kdtree_get_pt(size_t i, size_t axis) const { return points[i].at[axis]; }
    template <class Box>
    bool kdtree_get_bbox(Box &) const { return false; }
};

using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Cloud>, Cloud, 3, uint32_t>;

static constexpr size_t POINTS = 40000, NEAREST = 2500, AROUND = 1000, K = 16;
static Cloud cloud;
static std::vector<Cloud::Point> queries;
static std::vector<uint32_t> index_of;
static std::vector<float> distance_of;
static std::vector<nanoflann::ResultItem<uint32_t, float>> near;
static std::vector<size_t> ends;

// Two walls, a floor and some boxes, all a little rough
static Cloud::Point scanned() {
    float u = (float)(vf_unit() * 20), v = (float)(vf_unit() * 20), rough = (float)(0.01 * vf_normal());
    switch (vf_below(5)) {
        case 0: return {{u, rough, v * 0.2f}};
        case 1: return {{rough, u, v * 0.2f}};
        case 2: {
            float box = (float)vf_below(12);
            return {{box * 1.5f + u * 0.04f, box + v * 0.04f, 0.8f + rough}};
        }
        default: return {{u, v, rough}};
    }
}

static void setup(const char *) {
    cloud.points.resize(POINTS);
    for (auto &p : cloud.points) p = scanned();
    queries.resize(NEAREST + AROUND);
    for (auto &q : queries) {
        q = scanned();
        q.at[2] += 0.05f;
    }
}

static void prepare() {
    index_of.assign(NEAREST * K, 0);
    distance_of.assign(NEAREST * K, 0);
    near.clear();
    ends.clear();
}

VF_WORK void work_nanoflann_kdtree() {
    Tree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
    for (size_t i = 0; i < NEAREST; i++) VF_CHECK(tree.knnSearch(queries[i].at, K, &index_of[i * K], &distance_of[i * K]) == K);
    std::vector<nanoflann::ResultItem<uint32_t, float>> found;
    for (size_t i = 0; i < AROUND; i++) {
        tree.radiusSearch(queries[NEAREST + i].at, 0.06f, found);
        near.insert(near.end(), found.begin(), found.end());
        ends.push_back(near.size());
    }
}

static uint64_t digest() {
    uint64_t sum = vf_bytes(vf_bytes(0, index_of.data(), index_of.size() * 4), distance_of.data(), distance_of.size() * 4);
    VF_CHECK(near.size() > AROUND * 4 && near.size() < AROUND * 200);
    for (auto &r : near) {
        uint32_t bits;
        memcpy(&bits, &r.second, 4);
        sum = vf_add(sum, (uint64_t)r.first << 32 | bits);
    }
    return vf_bytes(sum, ends.data(), ends.size() * sizeof ends[0]);
}

VF_MAIN(nanoflann_kdtree)
