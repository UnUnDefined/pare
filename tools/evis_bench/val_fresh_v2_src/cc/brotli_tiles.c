#include "vf.h"
#include <brotli/encode.h>
#include <brotli/decode.h>
static uint8_t input[256 * 256 * 3], packed[sizeof input * 2], decoded[sizeof input];
static size_t n, m;
static void setup(const char *data) {
    for (size_t i = 0; i < sizeof input; ++i) {
        size_t x = i / 3 % 256, y = i / (3 * 256);
        input[i] = (x / 8 + y / 16) * 19 + (i % 3) * 32 + vf_below(6);
    }
}
static void prepare(void) {
    n = sizeof packed;
    m = sizeof decoded;
}
VF_WORK void work_brotli_tiles(void) {
    VF_CHECK(BrotliEncoderCompress(4, 18, BROTLI_MODE_GENERIC, sizeof input, input, &n, packed));
    VF_CHECK(BrotliDecoderDecompress(n, packed, &m, decoded) == BROTLI_DECODER_RESULT_SUCCESS);
}
static uint64_t digest(void) {
    VF_CHECK(m == sizeof input && !memcmp(input, decoded, m));
    return vf_bytes(vf_bytes(0, decoded, m), packed, n);
}
VF_MAIN(brotli_tiles)
