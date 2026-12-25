#include "vf.h"
#include <snappy.h>

enum { N = 1024 * 1024 };
static char raster[N], compressed[2*N];
static size_t bytes;

static void setup(const char *) {
    for (int i = 0; i < N; ++i) {
        int x = i % 1024, y = i / 1024;
        raster[i] = (char)((x/8 ^ y/8) + (vf_below(16) ? 0 : vf_below(16)));
    }
    VF_CHECK(snappy::MaxCompressedLength(N) <= sizeof compressed);
}
static void prepare() {}
VF_WORK void work_snappy_raster() {
    snappy::RawCompress(raster, N, compressed, &bytes);
}
static uint64_t digest() {
    VF_CHECK(bytes && bytes < N);
    return vf_bytes(0, compressed, bytes);
}
VF_MAIN(snappy_raster)
