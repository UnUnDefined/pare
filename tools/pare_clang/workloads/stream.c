#include "workloads.h"

void xor_stream(struct xor_stream *c) {
  for (size_t i = 0; i < c->len; i++)
    c->out[i] = c->in[i] ^ c->key[i & 15];
}

void ring_write(struct ring *r, const uint8_t *in, size_t n) {
  for (size_t i = 0; i < n; i++)
    r->buf[r->head++ & r->mask] = in[i];
}
