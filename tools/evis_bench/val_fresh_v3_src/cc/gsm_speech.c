#include "vf.h"
#include <private.h>
#include <gsm.h>

enum { N = 360 };
static gsm decoder;
static word pcm[N][160];
static struct frame {
    word ratios[8], lag[4], gain[4], grid[4], amplitude[4], pulses[52];
} frames[N];

static void setup(const char *data) {
    /* Unpacked RPE-LTP parameters. Each frame has four 40-sample subframes. */
    const int width[] = {6, 6, 5, 5, 4, 4, 3, 3};
    for (int i = 0; i < N; i++) {
        struct frame *f = &frames[i];
        for (int j = 0; j < 8; j++) f->ratios[j] = vf_below(1 << width[j]);
        for (int j = 0; j < 4; j++) {
            f->lag[j] = 40 + vf_below(81);
            f->gain[j] = vf_below(4);
            f->grid[j] = vf_below(4);
            f->amplitude[j] = vf_below(64);
        }
        for (int j = 0; j < 52; j++) f->pulses[j] = vf_below(8);
    }
}
static void prepare(void) {
    decoder = gsm_create();
    VF_CHECK(decoder);
}
VF_WORK void work_gsm_speech(void) {
    for (int i = 0; i < N; i++) {
        struct frame *f = &frames[i];
        Gsm_Decoder(decoder, f->ratios, f->lag, f->gain, f->grid, f->amplitude, f->pulses, pcm[i]);
    }
}
static uint64_t digest(void) {
    gsm_destroy(decoder);
    return vf_bytes(0, pcm, sizeof pcm);
}
VF_MAIN(gsm_speech)
