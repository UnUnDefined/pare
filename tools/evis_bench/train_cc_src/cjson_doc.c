/* An export of an issue tracker, 150 KB of JSON: read, looked through, changed in a few places and written again. */
#include "vf.h"

#include "cJSON.h"

enum { MOST = 200000, WANTED = 150000 };

static char text[MOST];
static size_t size;
static char *written;
static uint64_t seen;

static size_t put(size_t at, const char *s) {
    size_t n = strlen(s);
    VF_CHECK(at + n < MOST);
    memcpy(text + at, s, n);
    return at + n;
}

/* Words, now and then with something that JSON has to escape */
static size_t prose(size_t at, int words) {
    static const char *const word[] = {"the", "parser", "crashes", "when", "a", "window", "is", "resized", "after", "login", "expected", "timeout", "on", "startup", "with", "large", "files", "and", "every",
                                       "second", "request", "fails", "see", "attached", "trace", "for", "details", "customer", "reported", "again", "memory", "usage", "grows", "until", "restart"};
    static const char *const odd[] = {"\\n\\n", "\\\"quoted\\\"", "C:\\\\logs\\\\app.txt", "caf\\u00e9", "\\tat main.c:120", "\\u2192", "na\xc3\xafve", "\\ud83d\\udc1b"};
    for (int i = 0; i < words; i++) {
        at = put(at, i ? " " : "");
        at = put(at, vf_below(14) ? word[vf_below(35)] : odd[vf_below(8)]);
    }
    return at;
}

static void setup(const char *data) {
    static const char *const label[] = {"bug", "regression", "ui", "performance", "needs info", "wontfix"};
    char line[256];
    (void)data;
    size = put(0, "{\n  \"project\": \"desktop-client\",\n  \"exported\": 1766570400,\n  \"issues\": [\n");
    for (uint32_t id = 4000; size < WANTED; id += 1 + vf_below(3)) {
        snprintf(line, sizeof line, "%s    {\"id\": %u, \"open\": %s, \"votes\": %u, \"score\": %u.%u, \"title\": \"", id > 4000 ? ",\n" : "", id, vf_below(3) ? "true" : "false", vf_skewed(400), vf_below(100), 1 + vf_below(9));
        size = prose(put(size, line), 5 + (int)vf_below(6));
        size = put(size, "\", \"body\": \"");
        size = prose(size, 30 + (int)vf_below(90));
        size = put(size, "\", \"labels\": [");
        for (uint32_t i = 0, n = vf_below(3); i < n; i++) {
            snprintf(line, sizeof line, "%s\"%s\"", i ? ", " : "", label[vf_below(6)]);
            size = put(size, line);
        }
        size = put(size, "], \"comments\": [");
        for (uint32_t i = 0, n = vf_skewed(5); i < n; i++) {
            snprintf(line, sizeof line, "%s{\"by\": \"user%u\", \"text\": \"", i ? ", " : "", vf_below(300));
            size = put(prose(put(size, line), 12 + (int)vf_below(40)), "\"}");
        }
        size = put(size, "]}");
    }
    size = put(size, "\n  ]\n}\n");
}

static void prepare(void) {
    free(written);
    written = NULL;
    seen = 0;
}

VF_WORK void work_cjson_doc(void) {
    cJSON *doc = cJSON_ParseWithLength(text, size), *issue, *comment;
    VF_CHECK(doc);
    cJSON_ArrayForEach(issue, cJSON_GetObjectItemCaseSensitive(doc, "issues")) {
        const cJSON *title = cJSON_GetObjectItemCaseSensitive(issue, "title"), *body = cJSON_GetObjectItemCaseSensitive(issue, "body");
        cJSON *votes = cJSON_GetObjectItem(issue, "votes");
        VF_CHECK(cJSON_IsString(title) && cJSON_IsString(body) && cJSON_IsNumber(votes));
        seen = vf_add(seen, (uint64_t)votes->valueint ^ (uint64_t)(cJSON_GetObjectItemCaseSensitive(issue, "score")->valuedouble * 16) << 32);
        cJSON_ArrayForEach(comment, cJSON_GetObjectItemCaseSensitive(issue, "comments")) seen += (unsigned char)cJSON_GetObjectItemCaseSensitive(comment, "text")->valuestring[0];
        if (cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(issue, "open"))) cJSON_SetNumberValue(votes, votes->valueint + 1);
    }
    written = cJSON_PrintUnformatted(doc);
    VF_CHECK(written);
    cJSON_Delete(doc);
}

static uint64_t digest(void) {
    size_t n = strlen(written);
    VF_CHECK(n > size / 2 && n < size);
    return vf_add(vf_bytes(0, written, n), seen);
}

VF_MAIN(cjson_doc)
