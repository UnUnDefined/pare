#include "workloads.h"

/* The strings of a JSON text: how many, how many bytes in them, how many escapes. Returns a mix of the three. */
uint64_t json_strings(const char *p, size_t n) {
  const char *end = p + n;
  uint64_t strings = 0, bytes = 0, escapes = 0;
  while (p < end) {
    if (*p++ != '"')
      continue;
    const char *start = p;
    for (;;) {
      while (p < end && *p != '"' && *p != '\\' && (unsigned char)*p >= 0x20)
        p++;
      if (p == end || (unsigned char)*p < 0x20)
        return ~(uint64_t)0;
      if (*p == '"')
        break;
      escapes++;
      p += 2;
      if (p > end)
        return ~(uint64_t)0;
    }
    strings++;
    bytes += (uint64_t)(p - start);
    p++;
  }
  return strings << 40 ^ bytes << 16 ^ escapes;
}
