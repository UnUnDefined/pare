// The loops of image.c, stream.c and vectors.cpp as somebody writes them who knows what clang needs: the lengths and pointers are copied
// into local variables first. For a comparison only: it says how much of what Pare gains there a careful programmer has already.
// If a buffer lies over the struct that describes it, these functions do something else than the originals.
#include "workloads.h"

void image_adjust(image *im, int gain, int bias) {
  const int width = im->width, height = im->height, stride = im->stride;
  uint8_t *const pixels = im->pixels;
  for (int y = 0; y < height; y++)
    for (int x = 0; x < width; x++) {
      int v = (pixels[y * stride + x] * gain >> 8) + bias;
      pixels[y * stride + x] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
    }
}

void image_blend(image *dst, const image *src, int alpha) {
  const int width = dst->width, height = dst->height;
  for (int y = 0; y < height; y++) {
    uint8_t *d = dst->pixels + y * dst->stride;
    const uint8_t *s = src->pixels + y * src->stride;
    for (int x = 0; x < width; x++)
      d[x] = (uint8_t)((s[x] * alpha + d[x] * (256 - alpha)) >> 8);
  }
}

void image_gray(image *dst, const image *src) {
  const int width = dst->width, height = dst->height;
  for (int y = 0; y < height; y++) {
    uint8_t *d = dst->pixels + y * dst->stride;
    const uint8_t *s = src->pixels + y * src->stride;
    for (int x = 0; x < width; x++)
      d[x] = (uint8_t)((77 * s[3 * x] + 150 * s[3 * x + 1] + 29 * s[3 * x + 2]) >> 8);
  }
}

void xor_stream(struct xor_stream *c) {
  const uint8_t *in = c->in;
  uint8_t *out = c->out, key[16];
  const size_t len = c->len;
  for (int i = 0; i < 16; i++)
    key[i] = c->key[i];
  for (size_t i = 0; i < len; i++)
    out[i] = in[i] ^ key[i & 15];
}

void ring_write(ring *r, const uint8_t *in, size_t n) {
  uint8_t *const buf = r->buf;
  size_t head = r->head;
  const size_t mask = r->mask;
  for (size_t i = 0; i < n; i++)
    buf[head++ & mask] = in[i];
  r->head = head;
}

void vec_invert(std::vector<uint8_t> &v) {
  for (uint8_t &x : v)
    x = 255 - x;
}

void vec_blend(std::vector<uint8_t> &out, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, unsigned alpha) {
  uint8_t *o = out.data();
  const uint8_t *x = a.data(), *y = b.data();
  for (size_t i = 0, n = out.size(); i < n; ++i)
    o[i] = (x[i] * alpha + y[i] * (256 - alpha)) >> 8;
}

void str_lower(std::string &s) {
  for (char &c : s)
    c = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
}
