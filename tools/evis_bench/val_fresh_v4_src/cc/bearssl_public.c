#include "vf.h"
#include <bearssl.h>

/* Fixed test inputs for the portable i31 public-key API. */
enum { N = 8 };
static unsigned char input[N][32], output[N][32];

static void setup(const char *data) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < 32; ++j) input[i][j] = vf_below(256);
}
static void prepare(void) {}
VF_WORK void work_bearssl_public(void) {
    for (int i = 0; i < N; ++i)
        VF_CHECK(br_ec_c25519_i31.mulgen(output[i], input[i], 32, BR_EC_curve25519) == 32);
}
static uint64_t digest(void) { return vf_bytes(0, output, sizeof output); }
VF_MAIN(bearssl_public)
