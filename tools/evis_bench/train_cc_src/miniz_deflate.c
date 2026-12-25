/* A backup of 256 KB: a service log, a table of binary records and some data that does not get smaller. Compressed at level 6 and read back. */
#include "vf.h"

#include "miniz.h"

enum { SIZE = 262144 };

static unsigned char plain[SIZE], packed[SIZE + SIZE / 8], back[SIZE];
static mz_ulong packed_size, back_size;

static void setup(const char *data) {
    static const char *const level[] = {"INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR"};
    static const char *const what[] = {"accepted connection from", "request finished for", "cache miss, asking", "retrying the upstream", "closed idle session of", "slow query by"};
    static const char *const path[] = {"/api/v2/orders", "/api/v2/customers", "/static/app.js", "/healthz", "/api/v2/orders/search", "/login"};
    (void)data;
    size_t at = 0;
    uint64_t clock = 1766570400000;
    while (at < SIZE * 5 / 8) {
        clock += vf_skewed(4000);
        at += (size_t)snprintf((char *)plain + at, SIZE - at, "%llu %-5s [worker-%u] %s 10.%u.%u.%u path=%s status=%u took=%uus\n", (unsigned long long)clock, level[vf_below(6)], vf_below(16),
                               what[vf_below(6)], vf_below(4), vf_below(32), vf_below(256), path[vf_below(6)], vf_below(12) ? 200 : 503, vf_skewed(90000));
    }
    for (uint32_t id = 70000; at + 16 <= SIZE * 15 / 16; at += 16) {
        uint32_t record[4] = {id += 1 + vf_skewed(5), vf_skewed(1000), 0x3f800000u + (vf_below(64) << 12), vf_below(8) ? 0 : 0x80000000u};
        memcpy(plain + at, record, 16);
    }
    for (; at < SIZE; at++) plain[at] = (unsigned char)vf_next();
}

static void prepare(void) {
    memset(packed, 0, sizeof packed);
    memset(back, 0, sizeof back);
}

VF_WORK void work_miniz_deflate(void) {
    packed_size = sizeof packed;
    VF_CHECK(mz_compress2(packed, &packed_size, plain, SIZE, 6) == MZ_OK);
    back_size = SIZE;
    VF_CHECK(mz_uncompress(back, &back_size, packed, packed_size) == MZ_OK);
}

static uint64_t digest(void) {
    VF_CHECK(back_size == SIZE && !memcmp(plain, back, SIZE));
    VF_CHECK(packed_size > SIZE / 16 && packed_size < SIZE / 2);
    return vf_add(vf_bytes(0, packed, packed_size), mz_crc32(MZ_CRC32_INIT, back, SIZE));
}

VF_MAIN(miniz_deflate)
