/* A filter in the frequency domain: windows that overlap, forward, a curve and a gate over the spectrum, and back. */
#include "vf.h"

#include <math.h>

#include "kiss_fftr.h"

enum { SAMPLES = 65536, SIZE = 1920, STEP = SIZE / 2 };

static float wave[SAMPLES + SIZE], out[SAMPLES + SIZE], window[SIZE], curve[SIZE / 2 + 1];
static kiss_fftr_cfg forward, back;

/* A voice with vowels that change, and hum from the mains */
static void setup(const char *data) {
    (void)data;
    double pitch = 140, phase = 0;
    for (int i = 0; i < SAMPLES; i++) {
        if (i % 4000 == 0) pitch = 100 + 90 * vf_unit();
        phase += pitch / 48000;
        double x = 0;
        for (int k = 1; k < 9; k++) x += sin(6.283185307179586 * k * phase) / (k * (1 + ((i / 4000 + k) % 3)));
        x = x * (0.15 + 0.1 * sin(i / 9000.0)) + 0.05 * sin(6.283185307179586 * 50 * i / 48000) + 0.004 * vf_normal();
        wave[i] = (float)vf_rounded(x);
    }
    for (int i = 0; i < SIZE; i++) window[i] = (float)vf_rounded(sin(3.141592653589793 * (i + 0.5) / SIZE));
    for (int i = 0; i <= SIZE / 2; i++) curve[i] = (float)vf_rounded(i < 4 ? 0.02 : 1.0 / (1 + i / 500.0)) / SIZE;
    forward = kiss_fftr_alloc(SIZE, 0, NULL, NULL);
    back = kiss_fftr_alloc(SIZE, 1, NULL, NULL);
    VF_CHECK(forward && back);
}

static void prepare(void) { memset(out, 0, sizeof out); }

VF_WORK void work_kissfft_filter(void) {
    static float part[SIZE];
    static kiss_fft_cpx spectrum[SIZE / 2 + 1];
    for (int at = 0; at < SAMPLES; at += STEP) {
        for (int i = 0; i < SIZE; i++) part[i] = wave[at + i] * window[i];
        kiss_fftr(forward, part, spectrum);
        for (int i = 0; i <= SIZE / 2; i++) {
            float loud = spectrum[i].r * spectrum[i].r + spectrum[i].i * spectrum[i].i;
            float gain = loud > 0.05f ? curve[i] : 0.25f * curve[i];
            spectrum[i].r *= gain;
            spectrum[i].i *= gain;
        }
        kiss_fftri(back, spectrum, part);
        for (int i = 0; i < SIZE; i++) out[at + i] += part[i] * window[i];
    }
}

static uint64_t digest(void) {
    double loud = 0;
    for (int i = 0; i < SAMPLES; i++) loud += (double)out[i] * out[i];
    VF_CHECK(loud > 1 && loud < SAMPLES);
    return vf_bytes(0, out, sizeof out);
}

VF_MAIN(kissfft_filter)
