#include "workloads.h"

/* Counts the fields and the lines of a CSV text. Quoted fields may contain anything, "" is a quote. */
uint64_t csv_fields(const char *s, size_t n) {
  uint64_t fields = 0, lines = 0;
  size_t i = 0;
  while (i < n) {
    if (s[i] == '"') {
      for (i++; i < n; i++) {
        if (s[i] != '"')
          continue;
        if (i + 1 < n && s[i + 1] == '"')
          i++;
        else
          break;
      }
      i++;
    }
    while (i < n && s[i] != ',' && s[i] != '\n' && s[i] != '\r')
      i++;
    fields++;
    if (i < n && s[i] == '\r')
      i++;
    if (i < n && s[i] == '\n')
      lines++;
    i++;
  }
  return fields << 32 | lines;
}
