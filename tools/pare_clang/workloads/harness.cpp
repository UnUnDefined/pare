// Calls the functions under test, all through one signature: read `in`, write `out`. Compiled once and linked with every candidate, so
// that nothing here can differ between two compilers. The same table serves the timer (`main`) and test_pare_clang.py (as a library).
#include "workloads.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <new>

#ifdef WITH_LIBRARIES
#define JSMN_HEADER
#include "jsmn.h"
#include "lodepng.h"
#include "miniz.h"
extern "C" {
#include "aes.h"
#include "cJSON.h"
}
#endif

namespace {

const uint8_t key[16] = {0x3a, 0x91, 0x5c, 0xe7, 0x08, 0xd4, 0x6f, 0xb2, 0x1d, 0x83, 0x4e, 0xf9, 0x27, 0xa6, 0x70, 0xcb};

uint32_t word(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}

// A vector or string over bytes that belong to somebody else, so that a test may put them where it likes, one over the other as well.
// This is the layout of libstdc++.
struct Vector {
  uint8_t *begin, *end, *room;
  Vector(uint8_t *p, size_t n) : begin(p), end(p + n), room(p + n) {}
  std::vector<uint8_t> &get() { return *std::launder(reinterpret_cast<std::vector<uint8_t> *>(this)); }
};
struct String {
  uint8_t *data;
  size_t size, room[2];
  String(uint8_t *p, size_t n) : data(p), size(n), room{n, 0} {}
  std::string &get() { return *std::launder(reinterpret_cast<std::string *>(this)); }
};
static_assert(sizeof(Vector) == sizeof(std::vector<uint8_t>) && sizeof(String) == sizeof(std::string), "another C++ library");

// An image as wide as a photo in a list. The last row may be shorter than the others, then it is left out.
int width(size_t n) { return n < 256 ? int(n) : 256; }
image picture(uint8_t *p, size_t n, int bytes = 1) {
  int w = width(n / bytes);
  return {w, w ? int(n / bytes / w) : 0, w * bytes, p};
}

struct Entry {
  const char *name;
  uint64_t (*run)(uint8_t *out, const uint8_t *in, size_t n);
  size_t (*room)(size_t n); // bytes of `out`
  bool in_place;            // `out` is input as well
};
size_t none(size_t) { return 0; }
size_t same(size_t n) { return n; }

const Entry entries[] = {
    {"hex_encode", [](uint8_t *o, const uint8_t *i, size_t n) { return hex_encode((char *)o, i, n), uint64_t(0); }, [](size_t n) { return 2 * n; }, false},
    {"hex_decode", [](uint8_t *o, const uint8_t *i, size_t n) { return uint64_t(hex_decode(o, (const char *)i, n)); }, [](size_t n) { return n / 2; }, false},
    {"json_strings", [](uint8_t *, const uint8_t *i, size_t n) { return json_strings((const char *)i, n); }, none, false},
    {"csv_fields", [](uint8_t *, const uint8_t *i, size_t n) { return csv_fields((const char *)i, n); }, none, false},
    {"http_headers", [](uint8_t *, const uint8_t *i, size_t n) { return http_headers((const char *)i, n); }, none, false},
    {"utf8_valid", [](uint8_t *, const uint8_t *i, size_t n) { return uint64_t(utf8_valid(i, n)); }, none, false},
    {"bn_mul", [](uint8_t *o, const uint8_t *i, size_t n) { return bn_mul((uint64_t *)o, (const uint64_t *)i, n / 16, (const uint64_t *)i + n / 16, n / 16), uint64_t(0); }, [](size_t n) { return n / 16 * 16; }, false},
    {"bn_addmul_1", [](uint8_t *o, const uint8_t *i, size_t n) { return bn_addmul_1((uint64_t *)o, (const uint64_t *)i, n / 8, 0xfedcba9876543217u); }, [](size_t n) { return n / 8 * 8; }, true},
    {"bn_add_n", [](uint8_t *o, const uint8_t *i, size_t n) { return bn_add_n((uint64_t *)o, (const uint64_t *)i, (const uint64_t *)i + n / 16, n / 16); }, [](size_t n) { return n / 16 * 8; }, false},
    {"crc32c", [](uint8_t *, const uint8_t *i, size_t n) { return uint64_t(crc32c(0, i, n)); }, none, false},
    {"crc32", [](uint8_t *, const uint8_t *i, size_t n) { return uint64_t(crc32(0, i, n)); }, none, false},
    {"adler32", [](uint8_t *, const uint8_t *i, size_t n) { return uint64_t(adler32(1, i, n)); }, none, false},
    {"base64_encode", [](uint8_t *o, const uint8_t *i, size_t n) { return uint64_t(base64_encode((char *)o, i, n)); }, [](size_t n) { return (n + 2) / 3 * 4; }, false},
    {"image_adjust", [](uint8_t *o, const uint8_t *, size_t n) { image x = picture(o, n); return image_adjust(&x, 290, -12), uint64_t(0); }, same, true},
    {"image_blend", [](uint8_t *o, const uint8_t *i, size_t n) { image x = picture(o, n), y = picture((uint8_t *)i, n); return image_blend(&x, &y, 77), uint64_t(0); }, same, true},
    {"image_gray", [](uint8_t *o, const uint8_t *i, size_t n) { image x = picture(o, n / 3), y = picture((uint8_t *)i, n / 3 * 3, 3); return image_gray(&x, &y), uint64_t(0); }, [](size_t n) { return n / 3; }, false},
    {"xor_stream", [](uint8_t *o, const uint8_t *i, size_t n) { struct xor_stream x = {i, o, n, {}}; memcpy(x.key, key, 16); return xor_stream(&x), uint64_t(0); }, same, false},
    {"ring_write", [](uint8_t *o, const uint8_t *i, size_t n) { size_t m = 1; while (2 * m <= n) m *= 2; ring x = {o, 5, m - 1}; return ring_write(&x, i, n), uint64_t(x.head); }, same, true},
    {"fir_filter", [](uint8_t *o, const uint8_t *i, size_t n) { static const int16_t taps[16] = {-120, 310, -742, 1290, -2100, 3590, 9800, 14800, 14800, 9800, 3590, -2100, 1290, -742, 310, -120}; fir f = {taps, 16}; return fir_filter(&f, (int16_t *)o, (const int16_t *)i, n / 2), uint64_t(0); }, [](size_t n) { return n / 2 < 16 ? 0 : (n / 2 - 15) * 2; }, false},
    {"vec_invert", [](uint8_t *o, const uint8_t *, size_t n) { Vector v(o, n); return vec_invert(v.get()), uint64_t(0); }, same, true},
    {"vec_blend", [](uint8_t *o, const uint8_t *i, size_t n) { Vector v(o, n / 2), a((uint8_t *)i, n / 2), b((uint8_t *)i + n / 2, n / 2); return vec_blend(v.get(), a.get(), b.get(), 99), uint64_t(0); }, [](size_t n) { return n / 2; }, false},
    {"str_lower", [](uint8_t *o, const uint8_t *, size_t n) { String s(o, n); return str_lower(s.get()), uint64_t(0); }, same, true},
#ifdef WITH_LIBRARIES
    // Programs that other people wrote. `in` starts with the size of the result where the caller has to know it.
    {"jsmn", [](uint8_t *, const uint8_t *i, size_t n) { static jsmntok_t t[1 << 16]; jsmn_parser p; jsmn_init(&p); int k = jsmn_parse(&p, (const char *)i, n, t, 1 << 16); return uint64_t(k) << 32 ^ uint64_t(k > 0 ? t[k - 1].end : 0); }, none, false},
    {"cJSON", [](uint8_t *o, const uint8_t *i, size_t n) { cJSON *j = cJSON_ParseWithLength((const char *)i, n); bool ok = j && cJSON_PrintPreallocated(j, (char *)o, int(2 * n + 64), 0); cJSON_Delete(j); return uint64_t(ok ? strlen((char *)o) : 0); }, [](size_t n) { return 2 * n + 64; }, false},
    {"miniz_deflate", [](uint8_t *o, const uint8_t *i, size_t n) { mz_ulong k = mz_compressBound(n); return mz_compress2(o, &k, i, n, 6) == MZ_OK ? uint64_t(k) : 0; }, [](size_t n) { return size_t(mz_compressBound(n)); }, false},
    {"miniz_inflate", [](uint8_t *o, const uint8_t *i, size_t n) { mz_ulong k = word(i); return mz_uncompress(o, &k, i + 4, n - 4) == MZ_OK ? uint64_t(k) : 0; }, [](size_t) { return size_t(1) << 20; }, false},
    {"lodepng_encode", [](uint8_t *o, const uint8_t *i, size_t n) { unsigned char *p = nullptr; size_t k = 0; unsigned w = 128, h = unsigned(n / 4 / w), bad = lodepng_encode32(&p, &k, i, w, h); if (!bad) memcpy(o, p, k); free(p); return bad ? 0 : uint64_t(k); }, [](size_t n) { return 2 * n + 4096; }, false},
    {"lodepng_decode", [](uint8_t *o, const uint8_t *i, size_t n) { unsigned char *p = nullptr; unsigned w = 0, h = 0, bad = lodepng_decode32(&p, &w, &h, i, n); if (!bad) memcpy(o, p, size_t(4) * w * h); free(p); return bad ? 0 : uint64_t(w) << 32 | h; }, [](size_t) { return size_t(1) << 20; }, false},
    {"aes_ctr", [](uint8_t *o, const uint8_t *i, size_t n) { AES_ctx c; AES_init_ctx_iv(&c, key, key); memcpy(o, i, n); return AES_CTR_xcrypt_buffer(&c, o, n), uint64_t(0); }, same, false},
#endif
};
constexpr int count = sizeof entries / sizeof *entries;

uint64_t now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}

} // namespace

extern "C" {
int pare_count() { return count; }
const char *pare_name(int k) { return entries[k].name; }
size_t pare_room(int k, size_t n) { return entries[k].room(n); }
int pare_in_place(int k) { return entries[k].in_place; }
uint64_t pare_run(int k, uint8_t *out, const uint8_t *in, size_t n) { return entries[k].run(out, in, n); }
}

#ifdef WITH_MAIN
// bench <file with one job per line: name, input file, microseconds> -> per job: name, file, nanoseconds of the fastest batch per call, checksum
int main(int argc, char **argv) {
  FILE *jobs = argc == 2 ? fopen(argv[1], "r") : nullptr;
  if (!jobs)
    return 2;
  char name[64], path[512];
  unsigned long limit;
  while (fscanf(jobs, "%63s %511s %lu", name, path, &limit) == 3) {
    const Entry *e = std::find_if(entries, entries + count, [&](const Entry &x) { return !strcmp(x.name, name); });
    FILE *f = fopen(path, "rb");
    if (e == entries + count || !f)
      return 3;
    fseek(f, 0, SEEK_END);
    size_t n = size_t(ftell(f));
    rewind(f);
    size_t room = std::max(e->room(n), n) + 64;
    auto *in = (uint8_t *)aligned_alloc(4096, (n + 4096) & ~size_t(4095)), *out = (uint8_t *)aligned_alloc(4096, (room + 4096) & ~size_t(4095));
    if (fread(in, 1, n, f) != n)
      return 3;
    fclose(f);
    memset(out, 0, room);
    memcpy(out, in, n);
    uint64_t sum = e->run(out, in, n);
    for (size_t k = 0; k < e->room(n); ++k)
      sum = (sum ^ out[k]) * 0x100000001b3u; // the same for every compiler, or the times mean nothing
    unsigned long calls = 1;
    for (;;) { // a batch of at least 20 microseconds
      uint64_t t = now();
      for (unsigned long k = 0; k < calls; ++k)
        e->run(out, in, n);
      if (now() - t >= 20000)
        break;
      calls *= 2;
    }
    double best = 1e30;
    for (uint64_t start = now(); now() - start < limit * 1000;) {
      uint64_t t = now();
      for (unsigned long k = 0; k < calls; ++k)
        e->run(out, in, n);
      best = std::min(best, double(now() - t) / double(calls));
    }
    printf("%s %s %.3f %016llx\n", name, path, best, (unsigned long long)sum);
    free(in), free(out);
  }
  return 0;
}
#endif
