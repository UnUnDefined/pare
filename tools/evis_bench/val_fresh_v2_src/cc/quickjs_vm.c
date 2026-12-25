#include "vf.h"
#include <quickjs.h>
static JSRuntime *runtime;
static JSContext *ctx;
static JSValue result;
static const char program[] =
    "(() => { let a = []; for (let i=0; i<512; i++) a.push((i*19)%37);"
    "for (let step=0; step<55; step++) {"
    " for (let i=1; i<a.length; i++) a[i]=(a[i-1]+a[i]*13+step)%65521;"
    "} return a.reduce((x,y)=>x+y,0); })()";
static void setup(const char *data) {}
static void prepare(void) {
    runtime = JS_NewRuntime();
    ctx = JS_NewContext(runtime);
    VF_CHECK(ctx);
}
VF_WORK void work_quickjs_vm(void) {
    result = JS_Eval(ctx, program, sizeof program - 1, "series.js", JS_EVAL_TYPE_GLOBAL);
}
static uint64_t digest(void) {
    int32_t val;
    VF_CHECK(!JS_IsException(result) && !JS_ToInt32(ctx, &val, result));
    JS_FreeValue(ctx, result);
    JS_FreeContext(ctx);
    JS_FreeRuntime(runtime);
    return vf_add(0, val);
}
VF_MAIN(quickjs_vm)
