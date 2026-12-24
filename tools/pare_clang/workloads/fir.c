#include "workloads.h"

/* A filter in Q15. `short` may not alias the struct, so C says enough here. */
void fir_filter(const struct fir *f, int16_t *out, const int16_t *in, size_t n) {
  for (size_t i = 0; i + (size_t)f->count <= n; i++) {
    int32_t sum = 1 << 14;
    for (int k = 0; k < f->count; k++)
      sum += f->taps[k] * in[i + (size_t)k];
    sum >>= 15;
    out[i] = (int16_t)(sum < -32768 ? -32768 : sum > 32767 ? 32767 : sum);
  }
}
