#include "workloads.h"

/* Length of the longest prefix that is valid UTF-8. */
size_t utf8_valid(const uint8_t *s, size_t n) {
  size_t i = 0;
  for (;;) {
    while (i < n && s[i] < 0x80)
      i++;
    if (i == n)
      return i;
    unsigned c = s[i], len = c >= 0xC2 && c <= 0xDF ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    if (!len || n - i < len)
      return i;
    for (unsigned k = 1; k < len; k++)
      if ((s[i + k] & 0xC0) != 0x80)
        return i;
    if ((c == 0xE0 && s[i + 1] < 0xA0) || (c == 0xED && s[i + 1] > 0x9F) || (c == 0xF0 && s[i + 1] < 0x90) || (c == 0xF4 && s[i + 1] > 0x8F))
      return i;
    i += len;
  }
}
