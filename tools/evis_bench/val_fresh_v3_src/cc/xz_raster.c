#include "vf.h"
#include <stdbool.h>
#include <xz.h>
#include "raster.h"

static struct xz_dec *decoder;
static unsigned char pixels[1 << 20];

static void setup(const char *data) {
    xz_crc32_init();
    decoder = xz_dec_init(XZ_SINGLE, 0);
    VF_CHECK(decoder);
}
static void prepare(void) {}
VF_WORK void work_xz_raster(void) {
    struct xz_buf b = {raster_xz, 0, sizeof raster_xz, pixels, 0, sizeof pixels};
    VF_CHECK(xz_dec_run(decoder, &b) == XZ_STREAM_END);
    VF_CHECK(b.in_pos == sizeof raster_xz && b.out_pos == sizeof pixels);
}
static uint64_t digest(void) {
    for (size_t i = 0; i < sizeof pixels; i++)
        VF_CHECK(pixels[i] == (((i >> 3) ^ (i >> 10)) & 31));
    return vf_bytes(0, pixels, sizeof pixels);
}
VF_MAIN(xz_raster)
