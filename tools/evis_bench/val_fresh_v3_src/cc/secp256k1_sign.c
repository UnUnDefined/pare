#include "vf.h"
#include <secp256k1.h>

enum { N = 64 };
static secp256k1_context *ctx;
static unsigned char key[32] = {1}, messages[N][32];
static secp256k1_ecdsa_signature signatures[N];
static secp256k1_pubkey pub;

static void setup(const char *data) {
    ctx = secp256k1_context_create(SECP256K1_CONTEXT_NONE);
    VF_CHECK(secp256k1_ec_pubkey_create(ctx, &pub, key));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < 32; j++) messages[i][j] = vf_next();
}
static void prepare(void) {}
VF_WORK void work_secp256k1_sign(void) {
    for (int i = 0; i < N; i++)
        VF_CHECK(secp256k1_ecdsa_sign(ctx, &signatures[i], messages[i], key, NULL, NULL));
}
static uint64_t digest(void) {
    uint64_t sum = 0;
    for (int i = 0; i < N; i++) {
        unsigned char bytes[64];
        VF_CHECK(secp256k1_ecdsa_verify(ctx, &signatures[i], messages[i], &pub));
        VF_CHECK(secp256k1_ecdsa_signature_serialize_compact(ctx, bytes, &signatures[i]));
        sum = vf_bytes(sum, bytes, sizeof bytes);
    }
    return sum;
}
VF_MAIN(secp256k1_sign)
