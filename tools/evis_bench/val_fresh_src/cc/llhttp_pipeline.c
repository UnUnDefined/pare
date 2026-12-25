/* Requests and answers of many connections, one after the other and cut into pieces as they come from a socket. */
#include "vf.h"

#include "llhttp.h"

enum { MESSAGES = 2500, PIECE = 4096 };

static char *bytes[2];
static size_t length[2];
static uint64_t seen[8], sum;

static int add(char *to, size_t room, const char *word, unsigned n) { return snprintf(to, room, word, n); }

static void setup(const char *data) {
    (void)data;
    static const char *const agents[] = {"Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0", "curl/8.9.1", "okhttp/4.12.0", "Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1"};
    static const char *const extra[] = {"Accept: application/json, text/plain, */*\r\n", "Accept-Encoding: gzip, deflate, br, zstd\r\n", "Accept-Language: de-DE,de;q=0.8,en;q=0.5\r\n", "Cache-Control: no-cache\r\n", "Referer: https://shop.example.org/list?page=%u\r\n", "Cookie: session=%08x; theme=dark; seen=1\r\n",
                                        "X-Request-Id: 7f3a%08x\r\n", "Sec-Fetch-Mode: cors\r\n", "DNT: 1\r\n", "If-None-Match: \"%x\"\r\n"};
    for (int side = 0; side < 2; side++) {
        size_t room = (size_t)MESSAGES * 1500, n = 0;
        char *p = bytes[side] = (char *)malloc(room);
        VF_CHECK(p);
        for (int i = 0; i < MESSAGES; i++) {
            VF_CHECK(room - n > 3000);
            unsigned x = vf_below(1000000), body = vf_below(3) ? 0 : 10 + vf_skewed(900);
            if (side == 0) {
                n += (size_t)snprintf(p + n, 600, "%s /api/v%u/%s/%u%s HTTP/1.1\r\nHost: shop%u.example.org\r\nUser-Agent: %s\r\n", body ? "POST" : "GET", 1 + x % 3, x % 2 ? "orders" : "static/img", x, x % 5 ? "" : "?sort=price&limit=50", x % 20, agents[vf_skewed(4)]);
                for (int k = 0; k < 10; k++)
                    if (vf_below(2)) n += (size_t)add(p + n, 200, extra[k], (unsigned)vf_next());
            } else {
                n += (size_t)snprintf(p + n, 600, "HTTP/1.1 %s\r\nServer: nginx\r\nDate: Tue, 03 Nov 2026 11:%02u:%02u GMT\r\nContent-Type: %s\r\nETag: \"%08x\"\r\nVary: Accept-Encoding\r\n", x % 9 ? "200 OK" : "404 Not Found", x % 60, x / 60 % 60, x % 2 ? "application/json; charset=utf-8" : "image/webp", x);
                if (vf_below(2)) n += (size_t)snprintf(p + n, 200, "Strict-Transport-Security: max-age=31536000; includeSubDomains\r\nX-Cache: HIT\r\n");
            }
            int chunked = side == 1 && body && x % 4 == 0;
            if (chunked)
                n += (size_t)snprintf(p + n, 100, "Transfer-Encoding: chunked\r\n\r\n%x\r\n", body);
            else if (body || side == 1)
                n += (size_t)snprintf(p + n, 100, "Content-Length: %u\r\n\r\n", body);
            else
                n += (size_t)snprintf(p + n, 100, "\r\n");
            for (unsigned k = 0; k < body; k++) p[n++] = (char)(32 + vf_below(95));
            if (chunked) n += (size_t)snprintf(p + n, 100, "\r\n0\r\n\r\n");
        }
        length[side] = n;
    }
}

static void prepare(void) {
    memset(seen, 0, sizeof seen);
    sum = 0;
}

static int on_url(llhttp_t *p, const char *at, size_t n) { return (void)p, seen[0] += n, sum = sum * 31 + (unsigned char)at[n - 1], 0; }
static int on_field(llhttp_t *p, const char *at, size_t n) { return (void)p, seen[1] += n, sum = sum * 31 + (unsigned char)at[0], 0; }
static int on_value(llhttp_t *p, const char *at, size_t n) { return (void)p, seen[2] += n, sum = sum * 31 + (unsigned char)at[0], 0; }
static int on_body(llhttp_t *p, const char *at, size_t n) { return (void)p, (void)at, seen[3] += n, 0; }
static int on_headers(llhttp_t *p) { return seen[4] += (uint64_t)llhttp_should_keep_alive(p), sum = sum * 31 + (uint64_t)(p->type == HTTP_REQUEST ? llhttp_get_method(p) : llhttp_get_status_code(p)), 0; }
static int on_message(llhttp_t *p) { return (void)p, seen[5]++, 0; }

VF_WORK void work_llhttp_pipeline(void) {
    llhttp_settings_t calls;
    llhttp_settings_init(&calls);
    calls.on_url = on_url;
    calls.on_header_field = on_field;
    calls.on_header_value = on_value;
    calls.on_body = on_body;
    calls.on_headers_complete = on_headers;
    calls.on_message_complete = on_message;
    for (int side = 0; side < 2; side++) {
        llhttp_t parser;
        llhttp_init(&parser, side ? HTTP_RESPONSE : HTTP_REQUEST, &calls);
        for (size_t at = 0; at < length[side]; at += PIECE) seen[6] += llhttp_execute(&parser, bytes[side] + at, length[side] - at < PIECE ? length[side] - at : PIECE) != HPE_OK;
    }
}

static uint64_t digest(void) {
    VF_CHECK(seen[5] == 2 * MESSAGES && seen[6] == 0);
    return vf_bytes(sum, seen, sizeof seen);
}

VF_MAIN(llhttp_pipeline)
