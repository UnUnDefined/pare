#include "workloads.h"

/* RFC 9110: the bytes that may be in a header name */
static const uint8_t is_token[256] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

/* Walks over the header lines "name: value\r\n" up to an empty line. Returns their number and a sum over their lengths, or ~0. */
uint64_t http_headers(const char *p, size_t n) {
  const char *end = p + n;
  uint64_t count = 0, sum = 0;
  while (p < end && *p != '\r') {
    const char *name = p;
    while (p < end && is_token[(uint8_t)*p])
      p++;
    if (p == name || p == end || *p != ':')
      return ~(uint64_t)0;
    sum += (uint64_t)(p - name);
    p++;
    while (p < end && (*p == ' ' || *p == '\t'))
      p++;
    const char *value = p;
    while (p < end && *p != '\r' && *p != '\n')
      p++;
    if (end - p < 2 || p[0] != '\r' || p[1] != '\n')
      return ~(uint64_t)0;
    sum = sum * 31 + (uint64_t)(p - value);
    p += 2;
    count++;
  }
  return count << 48 ^ sum;
}
