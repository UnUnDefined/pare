#include "vf.h"
#define MINIMP3_IMPLEMENTATION
#include <minimp3.h>

/* Synthetic mono MPEG-1 layer III frames at 128 kb/s and 44.1 kHz.
   No reservoir. Each granule uses 64 signed (1,0) pairs in table 1. */
enum { N = 110, BYTES = 417 };
static uint8_t stream[N][BYTES];
static mp3d_sample_t pcm[N][1152];
static mp3dec_t decoder;

static void bits(uint8_t *frame, int *pos, unsigned value, int width) {
    while (width--) {
        int p = (*pos)++;
        frame[p/8] |= ((value >> width) & 1u) << (7 - p%8);
    }
}
static void setup(const char *data) {
    for (int i = 0; i < N; ++i) {
        uint8_t *frame = stream[i];
        int pos = 0;
        bits(frame, &pos, 0xfffb90c0u, 32);
        pos += 18;
        for (int g = 0; g < 2; ++g) {
            bits(frame, &pos, 192, 12);
            bits(frame, &pos, 64, 9);
            bits(frame, &pos, 184 + vf_below(8), 8);
            pos += 5;
            for (int j = 0; j < 3; ++j) bits(frame, &pos, 1, 5);
            pos += 10;
        }
        VF_CHECK(pos == 21*8);
        for (int j = 0; j < 128; ++j) bits(frame, &pos, 2 + vf_below(2), 3);
    }
}
static void prepare(void) { mp3dec_init(&decoder); }
VF_WORK void work_minimp3_frames(void) {
    for (int i = 0; i < N; ++i) {
        mp3dec_frame_info_t info;
        VF_CHECK(mp3dec_decode_frame(&decoder, stream[i], BYTES, pcm[i], &info) == 1152);
        VF_CHECK(info.channels == 1 && info.frame_bytes == BYTES);
    }
}
static uint64_t digest(void) {
    VF_CHECK(memcmp(pcm[0], pcm[N-1], sizeof pcm[0]) != 0);
    return vf_bytes(0, pcm, sizeof pcm);
}
VF_MAIN(minimp3_frames)
