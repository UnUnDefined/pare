/* Patterns for addresses, mails, times and quoted text in a log with words of several languages, by a regex machine that knows UTF-8. */
#include "vf.h"

#include "oniguruma.h"

enum { SIZE = 100000, PATTERNS = 7, MOST = 40000 };

static const char *const patterns[PATTERNS] = {
    "https?://[\\w.-]+(?::\\d+)?(?:/[^\\s?\"]*)?(?:\\?[^\\s\"]*)?",
    "[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+",
    "\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b",
    "(?<year>\\d{4})-(?<month>\\d\\d)-(?<day>\\d\\d)T(\\d\\d):(\\d\\d)",
    "(?i:error|warn(?:ing)?|fatal)\\s+\\[(\\w+)\\]",
    "\"(?:[^\"\\\\]|\\\\.)*\"",
    "(\\p{Lu}\\p{Ll}+)\\s+\\1",
};
static const char *const words[] = {"user",  "order", "cache",   "index", "config", "session", "token",  "stream",  "worker", "queue",  "schema", "render",  "Layout", "theme",   "Socket",  "router",
                                    "Größe", "Straße", "données", "été",   "señal",  "Город",   "поиск",  "Ελλάδα", "東京",   "検索",   "metrics", "billing", "invoice", "search", "upload", "image"};

static char text[SIZE + 1024];
static size_t length;
static regex_t *machines[PATTERNS];
static OnigRegion *region;
static uint32_t found[MOST][3];
static size_t many;

static const char *word(void) { return words[vf_below(sizeof words / sizeof *words)]; }

static void setup(const char *data) {
    (void)data;
    while (length < SIZE) {
        const char *a = word(), *b = word(), *c = word();
        unsigned n = vf_below(100000), m = vf_skewed(4000);
        char *at = text + length;
        size_t room = sizeof text - length;
        int k = 0;
        switch (vf_below(9)) {
        case 0:
        case 1: k = snprintf(at, room, "2026-11-%02uT%02u:%02u:%02uZ 10.%u.%u.%u \"GET /%s/%u?%s=%s HTTP/1.1\" 200 %u\n", 1 + n % 28, n % 24, m % 60, n % 60, n % 256, m % 256, n / 400, a, n, b, c, m); break;
        case 2: k = snprintf(at, room, "see https://www.example.org:%u/%s/%s.html?id=%u for %s\n", 1024 + m, a, b, n, c); break;
        case 3: k = snprintf(at, room, "Warning [%s] %s.%s@mail%u.example.com did not answer after %u ms\n", a, b, c, n % 9, m); break;
        case 4: k = snprintf(at, room, "ERROR   [%s] \"%s \\\"%s\\\" is missing\" in %s, line %u\n", a, b, c, a, m); break;
        case 5: k = snprintf(at, room, "{\"%s\": \"%s %s\", \"at\": \"2026-11-%02uT%02u:%02u\", \"n\": %u}\n", a, b, c, 1 + n % 28, n % 24, m % 60, n); break;
        case 6: k = snprintf(at, room, "%s %s %s %s, %s: %u.%u.%u\n", a, b, b, c, a, n % 9, m % 90, n % 20); break;
        default: k = snprintf(at, room, "%s %s %s %s %s %s %s %u\n", a, b, c, word(), word(), word(), word(), n);
        }
        VF_CHECK(k > 0 && (size_t)k < room);
        length += (size_t)k;
    }
    OnigEncoding used[] = {ONIG_ENCODING_UTF8};
    VF_CHECK(onig_initialize(used, 1) == 0);
    for (int i = 0; i < PATTERNS; i++) {
        OnigErrorInfo why;
        const UChar *p = (const UChar *)patterns[i];
        VF_CHECK(onig_new(&machines[i], p, p + strlen(patterns[i]), ONIG_OPTION_CAPTURE_GROUP, ONIG_ENCODING_UTF8, ONIG_SYNTAX_ONIGURUMA, &why) == ONIG_NORMAL);
    }
    region = onig_region_new();
}

static void prepare(void) { many = 0; }

VF_WORK void work_oniguruma_logs(void) {
    const UChar *s = (const UChar *)text, *end = s + length;
    for (int i = 0; i < PATTERNS; i++)
        for (const UChar *at = s; at < end;) {
            int r = onig_search(machines[i], s, end, at, end, region, ONIG_OPTION_NONE);
            if (r < 0 || many == MOST) break;
            found[many][0] = (uint32_t)i;
            found[many][1] = (uint32_t)region->beg[0];
            found[many++][2] = (uint32_t)region->end[region->num_regs - 1];
            at = s + (region->end[0] > r ? region->end[0] : r + 1);
        }
}

static uint64_t digest(void) {
    VF_CHECK(many > 1000 && many < MOST);
    return vf_bytes(vf_add(0, many), found, many * sizeof *found);
}

VF_MAIN(oniguruma_logs)
