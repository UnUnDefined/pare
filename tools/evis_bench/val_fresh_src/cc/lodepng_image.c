/* A picture of 512 x 512 with sky, edges, a gradient, noise and flat areas is read from a PNG, and a small one is written. */
#include "vf.h"

#include <math.h>

#include "lodepng.h"

enum { SIDE = 512, SMALL = 72 };

static unsigned char *png, *pixels, *made, small[SMALL * SMALL * 4], picture[SIDE * SIDE * 4];
static size_t png_size, made_size;
static unsigned width, height, bad;

static void setup(const char *data) {
    (void)data;
    double bend[4];
    for (int i = 0; i < 4; i++) bend[i] = 6.28 * vf_unit();
    for (int y = 0; y < SIDE; y++)
        for (int x = 0; x < SIDE; x++) {
            unsigned char *p = picture + 4 * (y * SIDE + x);
            double hill = 260 + 40 * sin(x / 70.0 + bend[0]) + 14 * sin(x / 19.0 + bend[1]);
            int noise = (int)vf_below(9) - 4, r, g, b, a = 255;
            if (y < hill) {
                r = 90 + y / 4, g = 140 + y / 5, b = 235 - y / 9;
                if ((x - 390) * (x - 390) + (y - 90) * (y - 90) < 1600) r = 250, g = 236, b = 150;
            } else {
                double leaf = 20 * sin(x / 5.0 + bend[2]) * sin(y / 7.0 + bend[3]);
                r = 50 + (int)leaf + noise, g = 120 + (int)leaf + 2 * noise, b = 40 + noise;
            }
            if (x > 60 && x < 190 && y > 330 && y < 470) r = g = b = (x / 13 + y / 13) % 2 ? 240 : 30;
            if (y > 490) a = 255 - (y - 490) * 11, r = 200, g = 200, b = 200;
            p[0] = (unsigned char)r, p[1] = (unsigned char)g, p[2] = (unsigned char)b, p[3] = (unsigned char)a;
        }
    for (int y = 0; y < SMALL; y++) memcpy(small + 4 * SMALL * y, picture + 4 * (SIDE * (y + 240) + 150), 4 * SMALL);
    VF_CHECK(!lodepng_encode32(&png, &png_size, picture, SIDE, SIDE));
}

static void prepare(void) {
    free(pixels);
    free(made);
    pixels = made = NULL;
    made_size = 0;
}

VF_WORK void work_lodepng_image(void) {
    bad = lodepng_decode32(&pixels, &width, &height, png, png_size);
    bad |= lodepng_encode32(&made, &made_size, small, SMALL, SMALL);
}

static uint64_t digest(void) {
    VF_CHECK(!bad && width == SIDE && height == SIDE && !memcmp(pixels, picture, sizeof picture));
    return vf_bytes(vf_add(0, png_size), made, made_size);
}

VF_MAIN(lodepng_image)
