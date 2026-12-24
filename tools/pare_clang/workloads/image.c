#include "workloads.h"

/* contrast and brightness in fixed point, in place */
void image_adjust(struct image *im, int gain, int bias) {
  for (int y = 0; y < im->height; y++)
    for (int x = 0; x < im->width; x++) {
      int v = (im->pixels[y * im->stride + x] * gain >> 8) + bias;
      im->pixels[y * im->stride + x] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
    }
}

/* dst = src * alpha + dst * (1 - alpha) */
void image_blend(struct image *dst, const struct image *src, int alpha) {
  for (int y = 0; y < dst->height; y++) {
    uint8_t *d = dst->pixels + y * dst->stride;
    const uint8_t *s = src->pixels + y * src->stride;
    for (int x = 0; x < dst->width; x++)
      d[x] = (uint8_t)((s[x] * alpha + d[x] * (256 - alpha)) >> 8);
  }
}

/* three bytes per pixel in src, one in dst */
void image_gray(struct image *dst, const struct image *src) {
  for (int y = 0; y < dst->height; y++)
    for (int x = 0; x < dst->width; x++) {
      const uint8_t *p = &src->pixels[y * src->stride + 3 * x];
      dst->pixels[y * dst->stride + x] = (uint8_t)((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
    }
}
