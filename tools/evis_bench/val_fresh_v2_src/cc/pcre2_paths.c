#include "vf.h"
#include <pcre2.h>

enum { N = 5500 };
static char lines[N][80];
static int matches[N];
static pcre2_code *re;
static pcre2_match_data *groups;

static void setup(const char *data) {
    int error;
    uint32_t jit;
    PCRE2_SIZE pos;
    VF_CHECK(!pcre2_config(PCRE2_CONFIG_JIT, &jit) && !jit);
    re = pcre2_compile((PCRE2_SPTR)"^(GET|POST) /([a-z]+)/([0-9]{2,7})/\\2\\?q=([^ ]+) HTTP/1\\.[01]$",
                       PCRE2_ZERO_TERMINATED, 0, &error, &pos, NULL);
    VF_CHECK(re);
    groups = pcre2_match_data_create_from_pattern(re, NULL);
    for (int i = 0; i < N; ++i)
        snprintf(lines[i], sizeof lines[i], "%s /item/%u/%s?q=x%u HTTP/1.1",
                 i % 2 ? "GET" : "POST", vf_below(1000000), i % 3 ? "item" : "items", vf_below(200));
}
static void prepare(void) {}

VF_WORK void work_pcre2_paths(void) {
    for (int i = 0; i < N; ++i)
        matches[i] = pcre2_match(re, (PCRE2_SPTR)lines[i], PCRE2_ZERO_TERMINATED, 0, 0, groups, NULL);
}
static uint64_t digest(void) {
    for (int i = 0; i < N; ++i) VF_CHECK(matches[i] == 5 || matches[i] == PCRE2_ERROR_NOMATCH);
    return vf_bytes(0, matches, sizeof matches);
}
VF_MAIN(pcre2_paths)
