/* A sound effect from a game (target.ogg of raylib, stereo), decoded twice as a player and as an editor do it: to 16 bits and to floats. */
#include "vf.h"

#define STB_VORBIS_HEADER_ONLY
#include "stb_vorbis.c"

enum { MOST = 1 << 18, PART = 4096 };

static unsigned char file[1 << 16];
static int size;
static short pcm[MOST];
static float wave[MOST];
static int shorts, floats;

static void setup(const char *data) {
    char path[4096];
    snprintf(path, sizeof path, "%s/target.ogg", data);
    FILE *f = fopen(path, "rb");
    VF_CHECK(f);
    size = (int)fread(file, 1, sizeof file, f);
    fclose(f);
    VF_CHECK(size > 1000 && size < (int)sizeof file);
}

static void prepare(void) {
    memset(pcm, 0, sizeof pcm);
    memset(wave, 0, sizeof wave);
    shorts = floats = 0;
}

VF_WORK void work_stb_vorbis_audio(void) {
    int n;
    stb_vorbis *v = stb_vorbis_open_memory(file, size, NULL, NULL);
    VF_CHECK(v);
    while ((n = stb_vorbis_get_samples_short_interleaved(v, 2, pcm + shorts, MOST - shorts < PART ? MOST - shorts : PART)) > 0) shorts += 2 * n;
    stb_vorbis_close(v);
    v = stb_vorbis_open_memory(file, size, NULL, NULL);
    VF_CHECK(v);
    while ((n = stb_vorbis_get_samples_float_interleaved(v, 2, wave + floats, MOST - floats < PART ? MOST - floats : PART)) > 0) floats += 2 * n;
    stb_vorbis_close(v);
}

static uint64_t digest(void) {
    double loud = 0;
    for (int i = 0; i < floats; i++) {
        loud += (double)wave[i] * wave[i];
        wave[i] += 0.0f; /* -0 becomes 0: Valgrind 3.22 gives some zeros the other sign when it computes a fused multiply-add. All other samples are the same */
    }
    VF_CHECK(shorts == floats && floats > 40000 && floats < MOST && loud > 1);
    return vf_bytes(vf_bytes(0, pcm, sizeof *pcm * (size_t)shorts), wave, sizeof *wave * (size_t)floats);
}

VF_MAIN(stb_vorbis_audio)
