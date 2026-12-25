/* What a key exchange and a proof of primes need from big numbers: one power modulo 2048 bits, products of long numbers, and common divisors of 512 bits. */
#include "vf.h"

#include "tommath.h"

enum { LONG = 6, PAIRS = 24, BYTES = 256, LONG_BYTES = 2560, SHORT_BYTES = 64 };

static mp_int base, power, modulus, result, a[LONG], b[LONG], product[LONG], x[PAIRS], y[PAIRS], common[PAIRS];

static void number(mp_int *to, size_t bytes, int odd) {
    unsigned char raw[LONG_BYTES];
    for (size_t i = 0; i < bytes; i++) raw[i] = (unsigned char)vf_next();
    raw[0] |= 0x80;
    raw[bytes - 1] |= (unsigned char)odd;
    VF_CHECK(mp_init(to) == MP_OKAY && mp_from_ubin(to, raw, bytes) == MP_OKAY);
}

static void setup(const char *data) {
    mp_int shared;
    (void)data;
    number(&modulus, BYTES, 1);
    number(&base, BYTES - 1, 0);
    number(&power, BYTES, 0);
    for (int i = 0; i < LONG; i++) {
        number(&a[i], LONG_BYTES, 0);
        number(&b[i], LONG_BYTES - 40 * (size_t)i, 0);
    }
    for (int i = 0; i < PAIRS; i++) {
        size_t n = 4 + vf_below(20);
        number(&shared, n, 0);
        number(&x[i], SHORT_BYTES - n, 0);
        number(&y[i], SHORT_BYTES - n, 0);
        VF_CHECK(mp_mul(&x[i], &shared, &x[i]) == MP_OKAY && mp_mul(&y[i], &shared, &y[i]) == MP_OKAY);
        mp_clear(&shared);
    }
    VF_CHECK(mp_init(&result) == MP_OKAY);
    for (int i = 0; i < LONG; i++) VF_CHECK(mp_init(&product[i]) == MP_OKAY);
    for (int i = 0; i < PAIRS; i++) VF_CHECK(mp_init(&common[i]) == MP_OKAY);
}

static void prepare(void) {
    mp_zero(&result);
    for (int i = 0; i < LONG; i++) mp_zero(&product[i]);
    for (int i = 0; i < PAIRS; i++) mp_zero(&common[i]);
}

VF_WORK void work_libtommath_arith(void) {
    VF_CHECK(mp_exptmod(&base, &power, &modulus, &result) == MP_OKAY);
    for (int i = 0; i < LONG; i++) VF_CHECK(mp_mul(&a[i], &b[i], &product[i]) == MP_OKAY);
    for (int i = 0; i < PAIRS; i++) VF_CHECK(mp_gcd(&x[i], &y[i], &common[i]) == MP_OKAY);
}

static uint64_t limbs(uint64_t sum, const mp_int *n) {
    sum = vf_add(sum, (uint64_t)n->used);
    for (int i = 0; i < n->used; i++) sum = vf_add(sum, n->dp[i]);
    return sum;
}

static uint64_t digest(void) {
    uint64_t sum = limbs(0, &result);
    VF_CHECK(result.used > 30 && mp_cmp(&result, &modulus) == MP_LT);
    for (int i = 0; i < LONG; i++) sum = limbs(sum, &product[i]);
    for (int i = 0; i < PAIRS; i++) {
        VF_CHECK(mp_count_bits(&common[i]) >= 25);
        sum = limbs(sum, &common[i]);
    }
    return sum;
}

VF_MAIN(libtommath_arith)
