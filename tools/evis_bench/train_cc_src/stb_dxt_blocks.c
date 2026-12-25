/* A texture of 256 x 256 pixels, compressed for a graphics card: once as BC1 and once, with its alpha, as BC3. Both with the better of the two qualities. */
#include "vf.h"

#define STB_DXT_IMPLEMENTATION
#include "stb_dxt.h"

enum { SIDE = 256, BLOCKS = SIDE / 4 * (SIDE / 4) };

static unsigned char texture[SIDE][SIDE][4], bc1[BLOCKS][8], bc3[BLOCKS][16];

/* Bricks with mortar, dirt and light from one side. Alpha has a round hole with a soft edge */
static void setup(const char *data) {
    (void)data;
    for (int y = 0; y < SIDE; y++) {
        for (int x = 0; x < SIDE; x++) {
            int row = y / 24, bx = (x + (row & 1) * 20) % 40, mortar = bx < 3 || y % 24 < 3;
            int tint = (row * 37 + (x + (row & 1) * 20) / 40 * 91) % 48, dirt = (int)vf_below(14), light = 60 + x / 4 + y / 8;
            int r = mortar ? 150 : 140 + tint, g = mortar ? 145 : 60 + tint / 2, b = mortar ? 135 : 45 + tint / 3;
            int dx = x - 128, dy = y - 128, far = dx * dx + dy * dy, a = (far - 3600) / 12;
            texture[y][x][0] = (unsigned char)((r * light >> 7) + dirt > 255 ? 255 : (r * light >> 7) + dirt);
            texture[y][x][1] = (unsigned char)((g * light >> 7) + dirt);
            texture[y][x][2] = (unsigned char)((b * light >> 7) + dirt);
            texture[y][x][3] = (unsigned char)(a < 0 ? 0 : a > 255 ? 255 : a);
        }
    }
}

static void prepare(void) {
    memset(bc1, 0, sizeof bc1);
    memset(bc3, 0, sizeof bc3);
}

VF_WORK void work_stb_dxt_blocks(void) {
    unsigned char block[64];
    int n = 0;
    for (int y = 0; y < SIDE; y += 4) {
        for (int x = 0; x < SIDE; x += 4, n++) {
            for (int i = 0; i < 4; i++) memcpy(block + 16 * i, texture[y + i][x], 16);
            stb_compress_dxt_block(bc1[n], block, 0, STB_DXT_HIGHQUAL);
            stb_compress_dxt_block(bc3[n], block, 1, STB_DXT_HIGHQUAL);
        }
    }
}

static uint64_t digest(void) { return vf_bytes(vf_bytes(0, bc1, sizeof bc1), bc3, sizeof bc3); }

VF_MAIN(stb_dxt_blocks)
