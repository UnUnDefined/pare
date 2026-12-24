#include "workloads.h"

typedef unsigned __int128 u128;

/* r[0..n) += a[0..n) * w, returns the carry */
uint64_t bn_addmul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t w) {
  uint64_t carry = 0;
  for (size_t i = 0; i < n; i++) {
    u128 t = (u128)a[i] * w + r[i] + carry;
    r[i] = (uint64_t)t;
    carry = (uint64_t)(t >> 64);
  }
  return carry;
}

/* r[0..na+nb) = a * b */
void bn_mul(uint64_t *r, const uint64_t *a, size_t na, const uint64_t *b, size_t nb) {
  for (size_t i = 0; i < na + nb; i++)
    r[i] = 0;
  for (size_t j = 0; j < nb; j++)
    r[na + j] = bn_addmul_1(r + j, a, na, b[j]);
}

/* r = a + b, returns the carry */
uint64_t bn_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n) {
  uint64_t carry = 0;
  for (size_t i = 0; i < n; i++) {
    u128 t = (u128)a[i] + b[i] + carry;
    r[i] = (uint64_t)t;
    carry = (uint64_t)(t >> 64);
  }
  return carry;
}
