#include "vf.h"
#include <nghttp2/nghttp2.h>

enum { N = 8000, FIELDS = 6 };
static nghttp2_hd_deflater *deflater;
static char paths[N][64];
static nghttp2_nv headers[N][FIELDS];
static uint8_t blocks[N][256];
static nghttp2_ssize lengths[N];

static nghttp2_nv field(const char *k, const char *v) {
    return (nghttp2_nv){(uint8_t *)k, (uint8_t *)v, strlen(k), strlen(v), NGHTTP2_NV_FLAG_NONE};
}
static void setup(const char *data) {
    for (int i = 0; i < N; i++) {
        snprintf(paths[i], sizeof paths[i], "/images/%u/thumb/%u.jpg", vf_below(32), vf_below(100000));
        headers[i][0] = field(":method", "GET");
        headers[i][1] = field(":scheme", "https");
        headers[i][2] = field(":authority", "assets.example.org");
        headers[i][3] = field(":path", paths[i]);
        headers[i][4] = field("accept", "image/jpeg");
        headers[i][5] = field("accept-encoding", "gzip, deflate");
    }
}
static void prepare(void) { VF_CHECK(!nghttp2_hd_deflate_new(&deflater, 4096)); }
VF_WORK void work_nghttp2_headers(void) {
    for (int i = 0; i < N; i++) {
        lengths[i] = nghttp2_hd_deflate_hd2(deflater, blocks[i], sizeof blocks[i], headers[i], FIELDS);
        VF_CHECK(lengths[i] > 0);
    }
}
static uint64_t digest(void) {
    nghttp2_hd_deflate_del(deflater);
    uint64_t sum = 0;
    for (int i = 0; i < N; i++) sum = vf_bytes(sum, blocks[i], lengths[i]);
    return sum;
}
VF_MAIN(nghttp2_headers)
