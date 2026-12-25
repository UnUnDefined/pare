#include "vf.h"
#include <mbedtls/chachapoly.h>
#include <mbedtls/ecdsa.h>

static mbedtls_ecp_group group;
static mbedtls_mpi r, s;
static mbedtls_ecp_point public_key;
static mbedtls_chachapoly_context aead;
static unsigned char message[48], input[131072], ciphertext[sizeof input], output[sizeof input];
static unsigned char key[32], nonce[12], tag[16];
static int verified;

/* Fixed, public test fixtures only. Both the signing and encryption steps
 * are setup. Only signature verification and authenticated decryption run. */
static int fixture_bytes(void *unused, unsigned char *buf, size_t len) {
    for (size_t i = 0; i < len; i++) buf[i] = (unsigned char)vf_next();
    return 0;
}
static void setup(const char *data) {
    mbedtls_mpi secret;
    mbedtls_mpi_init(&secret);
    mbedtls_mpi_init(&r);
    mbedtls_mpi_init(&s);
    mbedtls_ecp_group_init(&group);
    mbedtls_ecp_point_init(&public_key);
    fixture_bytes(NULL, message, sizeof message);
    VF_CHECK(!mbedtls_ecp_group_load(&group, MBEDTLS_ECP_DP_SECP384R1));
    VF_CHECK(!mbedtls_ecp_gen_keypair(&group, &secret, &public_key, fixture_bytes, NULL));
    VF_CHECK(!mbedtls_ecdsa_sign(&group, &r, &s, &secret, message, sizeof message, fixture_bytes, NULL));
    mbedtls_mpi_free(&secret);
    mbedtls_chachapoly_init(&aead);
    fixture_bytes(NULL, key, sizeof key);
    fixture_bytes(NULL, nonce, sizeof nonce);
    fixture_bytes(NULL, input, sizeof input);
    VF_CHECK(!mbedtls_chachapoly_setkey(&aead, key));
    VF_CHECK(!mbedtls_chachapoly_encrypt_and_tag(&aead, sizeof input, nonce, message, sizeof message, input, ciphertext, tag));
}
static void prepare(void) {}
VF_WORK void work_mbedtls_verify(void) {
    verified = mbedtls_ecdsa_verify(&group, message, sizeof message, &public_key, &r, &s);
    VF_CHECK(!mbedtls_chachapoly_auth_decrypt(&aead, sizeof input, nonce, message, sizeof message, tag, ciphertext, output));
}
static uint64_t digest(void) {
    VF_CHECK(!verified && !memcmp(input, output, sizeof input));
    return vf_bytes(0, output, sizeof output);
}
VF_MAIN(mbedtls_verify)
