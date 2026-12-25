#include "vf.h"
#include <duktape.h>

static duk_context *ctx;
static const char script[] =
    "(function() { var x = 17, window = [], sum = 0, peaks = 0;"
    "for (var i = 0; i < 14000; ++i) {"
    "  x = (x * 197 + 31) % 65521;"
    "  var j = i & 31;"
    "  if (i >= 32) sum -= window[j];"
    "  window[j] = x; sum += x;"
    "  if (sum > 1200000) ++peaks;"
    "} return peaks * 100000 + sum; })";

static void setup(const char *data) {}
static void prepare(void) {
    ctx = duk_create_heap_default();
    VF_CHECK(ctx);
    duk_eval_string(ctx, script);
}
VF_WORK void work_duktape_series(void) { duk_call(ctx, 0); }
static uint64_t digest(void) {
    uint64_t sum = vf_add(0, duk_require_uint(ctx, -1));
    duk_destroy_heap(ctx);
    return sum;
}
VF_MAIN(duktape_series)
