/* A server log is searched line by line: six patterns as they stand in monitoring rules, and two phrases with up to two typing errors in them. */
#include "vf.h"

#include "../local_includes/tre.h"

enum { SIZE = 126 * 1024, MOST = 1 << 17, LINES = 2000, EXACT = 6, NEAR = 2, HITS = LINES * (EXACT + NEAR) };

static const char *const pattern[EXACT] = {
    "(^|[^0-9.])([0-9]{1,3}(\\.[0-9]{1,3}){3})",
    "^[0-9]{4}-[0-9]{2}-[0-9]{2}T([0-9]{2}):[0-9]{2}:[0-9]{2}\\.[0-9]+Z",
    "(error|fatal|panic): ([a-z_]+)",
    "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}",
    "user_id=([0-9]+).*took=([0-9]+)ms",
    "\"(GET|POST|PUT) ((/[a-z0-9_]+)+)\\??[^ ]* HTTP/1",
};
static const char *const phrase[NEAR] = {"connection refused", "certificate"};

static char text[MOST];
static size_t start[LINES + 1];
static size_t lines, near_lines;
static int hit[HITS][3];
static size_t hits;

/* Somebody typed this in a hurry */
static size_t typed(char *to, const char *s) {
    size_t n = strlen(s), at = vf_below((uint32_t)n);
    memcpy(to, s, n + 1);
    switch (vf_below(4)) {
        case 0: to[at] = (char)('a' + vf_below(26)); break;
        case 1: memmove(to + at, to + at + 1, n - at); break;
        case 2: memmove(to + at + 1, to + at, n - at + 1); break;
        default: break;
    }
    return strlen(to);
}

static void setup(const char *data) {
    static const char *const path[] = {"/api/v2/orders", "/login", "/static/img/logo_2x", "/search?q=blue+shoes", "/healthz"};
    static const char *const fault[] = {"error: upstream_timeout", "fatal: out_of_memory", "warning: slow_query", "error: connection refused", "panic: index_out_of_range"};
    size_t at = 0;
    (void)data;
    while (lines < LINES && at < SIZE) {
        start[lines++] = at;
        at += (size_t)sprintf(text + at, "2026-12-%02uT%02u:%02u:%02u.%03uZ web-%u ", 1 + vf_below(28), vf_below(24), vf_below(60), vf_below(60), vf_below(1000), vf_below(12));
        switch (vf_below(5)) {
            case 0:
                at += (size_t)sprintf(text + at, "%s request=%08x-%04x-%04x", fault[vf_below(5)], (unsigned)vf_next(), (unsigned)(vf_next() & 0xffff), (unsigned)(vf_next() & 0xffff));
                break;
            case 1:
                at += (size_t)sprintf(text + at, "note from support: customer sees ");
                at += typed(text + at, phrase[vf_below(NEAR)]);
                at += (size_t)sprintf(text + at, " since this morning");
                break;
            default:
                at += (size_t)sprintf(text + at, "%u.%u.%u.%u \"%s %s HTTP/1.1\" %u user_id=%u took=%ums", 10 + vf_below(200), vf_below(256), vf_below(256), vf_below(256), vf_below(4) ? "GET" : "POST",
                                      path[vf_below(5)], vf_below(9) ? 200 : 500, vf_below(100000), vf_skewed(3000));
        }
        text[at++] = '\n';
    }
    start[lines] = at;
    near_lines = lines / 8;
}

static void prepare(void) {
    memset(hit, 0, sizeof hit);
    hits = 0;
}

static void found(int which, size_t line, const regmatch_t *m) {
    hit[hits][0] = which;
    hit[hits][1] = (int)start[line] + (int)m->rm_so;
    hit[hits++][2] = (int)start[line] + (int)m->rm_eo;
}

VF_WORK void work_tre_regex(void) {
    regmatch_t part[4];
    for (int k = 0; k < EXACT; k++) {
        regex_t re;
        VF_CHECK(tre_regcomp(&re, pattern[k], REG_EXTENDED) == REG_OK);
        for (size_t i = 0; i < lines; i++) {
            if (tre_regnexec(&re, text + start[i], start[i + 1] - start[i] - 1, 4, part, 0) == REG_OK) found(k, i, &part[k == 0 ? 2 : 0]);
        }
        tre_regfree(&re);
    }
    for (int k = 0; k < NEAR; k++) {
        regex_t re;
        regaparams_t how;
        tre_regaparams_default(&how);
        how.max_err = 2;
        VF_CHECK(tre_regcomp(&re, phrase[k], REG_EXTENDED) == REG_OK);
        for (size_t i = 0; i < near_lines; i++) {
            regamatch_t m = {.nmatch = 4, .pmatch = part};
            if (tre_reganexec(&re, text + start[i], start[i + 1] - start[i] - 1, &m, how, 0) == REG_OK) found(EXACT + k, i, part);
        }
        tre_regfree(&re);
    }
}

static uint64_t digest(void) {
    int each[EXACT + NEAR] = {0};
    for (size_t i = 0; i < hits; i++) each[hit[i][0]]++;
    for (int k = 0; k < EXACT + NEAR; k++) VF_CHECK(each[k] > 0);
    return vf_bytes(0, hit, sizeof *hit * hits);
}

VF_MAIN(tre_regex)
