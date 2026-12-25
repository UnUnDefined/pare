/* Letters for four people: a shared secret for each, a key from it, 64 KB encrypted with a seal, and all of it opened again. */
#include "vf.h"

#include "monocypher.h"

enum { PEOPLE = 4, SIZE = 65536 };

static uint8_t plain[SIZE], sealed[PEOPLE][SIZE], opened[SIZE], macs[PEOPLE][16], hashes[PEOPLE][64];
static uint8_t mine[32], secret[PEOPLE][32], open_keys[PEOPLE][32], nonce[PEOPLE][24];
static int bad;

static void fill(uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)vf_next();
}

static void setup(const char *data) {
    (void)data;
    fill(plain, sizeof plain);
    fill(mine, sizeof mine);
    fill(secret[0], sizeof secret);
    fill(nonce[0], sizeof nonce);
    for (int i = 0; i < PEOPLE; i++) crypto_x25519_public_key(open_keys[i], secret[i]);
}

static void prepare(void) {
    memset(sealed, 0, sizeof sealed);
    bad = 0;
}

VF_WORK void work_monocypher_box(void) {
    for (int i = 0; i < PEOPLE; i++) {
        size_t size = i == 0 ? SIZE : i == 1 ? 1500 : i == 2 ? 20011 : 9000;
        uint8_t shared[32], key[32];
        crypto_x25519(shared, mine, open_keys[i]);
        crypto_blake2b_keyed(key, 32, shared, 32, open_keys[i], 32);
        crypto_aead_lock(sealed[i], macs[i], key, nonce[i], hashes[0], 16, plain, size);
        bad |= crypto_aead_unlock(opened, macs[i], key, nonce[i], hashes[0], 16, sealed[i], size) | memcmp(opened, plain, size);
        crypto_blake2b(hashes[i ? i : 1], 64, sealed[i], size);
    }
}

static uint64_t digest(void) {
    VF_CHECK(!bad);
    uint64_t sum = vf_bytes(0, macs, sizeof macs);
    sum = vf_bytes(sum, hashes, sizeof hashes);
    return vf_bytes(sum, sealed, sizeof sealed);
}

VF_MAIN(monocypher_box)
