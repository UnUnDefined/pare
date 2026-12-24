#include "workloads.h"

void vec_invert(std::vector<uint8_t> &v) {
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = 255 - v[i];
}

void vec_blend(std::vector<uint8_t> &out, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, unsigned alpha) {
  for (size_t i = 0; i < out.size(); ++i)
    out[i] = (a[i] * alpha + b[i] * (256 - alpha)) >> 8;
}

void str_lower(std::string &s) {
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    s[i] = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
  }
}
