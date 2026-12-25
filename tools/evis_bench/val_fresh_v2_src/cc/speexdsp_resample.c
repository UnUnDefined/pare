#include "vf.h"
#include <speex_resampler.h>
static SpeexResamplerState *state;
static float input[24000], output[23000];
static spx_uint32_t n, m;
static void setup(const char *data) {
    for (size_t i = 0; i < 24000; i++) input[i] = vf_unit() - 0.5;
    int err;
    state = speex_resampler_init(1, 48000, 44100, 7, &err);
    VF_CHECK(state && !err);
}
static void prepare(void) {
    VF_CHECK(!speex_resampler_reset_mem(state));
    n = 24000;
    m = 23000;
}
VF_WORK void work_speexdsp_resample(void) {
    VF_CHECK(!speex_resampler_process_float(state, 0, input, &n, output, &m));
}
static uint64_t digest(void) {
    VF_CHECK(n == 24000 && m == 22050);
    return vf_bytes(0, output, m * sizeof(float));
}
VF_MAIN(speexdsp_resample)
