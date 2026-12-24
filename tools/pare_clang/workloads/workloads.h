/* The functions under test. Each .c and .cpp file here is what a program would have, with nothing written for a certain processor.
 * They are called from harness.cpp, which is compiled once and is the same object for every compiler that is compared. */
#ifndef PARE_CLANG_WORKLOADS_H
#define PARE_CLANG_WORKLOADS_H
#include <stddef.h>
#include <stdint.h>

struct image {
  int width, height, stride;
  uint8_t *pixels;
};
struct xor_stream {
  const uint8_t *in;
  uint8_t *out;
  size_t len;
  uint8_t key[16];
};
struct ring {
  uint8_t *buf;
  size_t head, mask;
};
struct fir {
  const int16_t *taps;
  int count;
};

#ifdef __cplusplus
#include <string>
#include <vector>
void vec_invert(std::vector<uint8_t> &v);
void vec_blend(std::vector<uint8_t> &out, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, unsigned alpha);
void str_lower(std::string &s);
extern "C" {
#endif
void hex_encode(char *out, const uint8_t *in, size_t n);
long hex_decode(uint8_t *out, const char *in, size_t n);
uint64_t json_strings(const char *p, size_t n);
uint64_t csv_fields(const char *s, size_t n);
uint64_t http_headers(const char *p, size_t n);
size_t utf8_valid(const uint8_t *s, size_t n);
uint64_t bn_addmul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t w);
void bn_mul(uint64_t *r, const uint64_t *a, size_t na, const uint64_t *b, size_t nb);
uint64_t bn_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n);
uint32_t crc32c(uint32_t crc, const uint8_t *p, size_t n);
uint32_t crc32(uint32_t crc, const uint8_t *p, size_t n);
uint32_t adler32(uint32_t adler, const uint8_t *p, size_t n);
size_t base64_encode(char *out, const uint8_t *in, size_t n);
void image_adjust(struct image *im, int gain, int bias);
void image_blend(struct image *dst, const struct image *src, int alpha);
void image_gray(struct image *dst, const struct image *src);
void xor_stream(struct xor_stream *c);
void ring_write(struct ring *r, const uint8_t *in, size_t n);
void fir_filter(const struct fir *f, int16_t *out, const int16_t *in, size_t n);
#ifdef __cplusplus
}
#endif
#endif
