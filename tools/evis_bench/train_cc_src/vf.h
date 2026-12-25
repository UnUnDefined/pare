/* The frame of every program of train_cc, the same as that of Val-Fresh (val_fresh_src/cc/vf.h). A program is called as `workload NAME DATA`.
 *
 * Prints `NAME CHECKSUM` on stdout, and on stderr how many nanoseconds the first of REPS runs took and how many the others, in the median, as the
 * Rust half does. Only `work_NAME` is timed and counted. A program defines NAME, setup, prepare, work_NAME and digest, and then says VF_MAIN(NAME). */
#ifndef VF_H
#define VF_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
#define VF_WORK extern "C" __attribute__((noinline, used))
#else
#define VF_WORK __attribute__((noinline, used))
#endif

/* SplitMix64. All inputs come from it, so they are the same everywhere. */
static uint64_t vf_state;

static inline uint64_t vf_next(void) {
    uint64_t z = (vf_state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

/* 0..n */
static inline uint32_t vf_below(uint32_t n) { return (uint32_t)(((vf_next() >> 32) * n) >> 32); }

/* [0, 1) */
static inline double vf_unit(void) { return (double)(vf_next() >> 11) / 9007199254740992.0; }

/* 0..n, and small numbers far more often than large ones */
static inline uint32_t vf_skewed(uint32_t n) {
    double x = vf_unit();
    return (uint32_t)(x * x * x * n);
}

/* About a normal distribution. A sum, since `log` and `cos` need not give the same bits with every libm. */
static inline double vf_normal(void) {
    double s = -6.0;
    for (int i = 0; i < 12; i++) s += vf_unit();
    return s;
}

/* libm may differ in the last bit between processors. Inputs made with it are rounded, so that this is not seen. */
static inline double vf_rounded(double x) { return (double)(int64_t)(x * 1048576.0 + (x < 0 ? -0.5 : 0.5)) / 1048576.0; }

/* The checksum. Not part of what is measured. */
static inline uint64_t vf_add(uint64_t sum, uint64_t x) {
    sum = (sum ^ x) * 0x9e3779b97f4a7c15u;
    return sum ^ (sum >> 29);
}

static inline uint64_t vf_bytes(uint64_t sum, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    sum = vf_add(sum, n);
    for (size_t i = 0; i < n; i += 8) {
        uint64_t w = 0;
        memcpy(&w, b + i, n - i < 8 ? n - i : 8);
        sum = vf_add(sum, w);
    }
    return sum;
}

#define VF_CHECK(x)                                                        \
    do {                                                                   \
        if (!(x)) {                                                        \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);        \
            exit(3);                                                       \
        }                                                                  \
    } while (0)

static int vf_order(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t vf_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

/* `prepare` puts everything back to where it was before each run, and `digest` makes the checksum after it, both off the clock. */
static int vf_drive(int argc, char **argv, const char *name, void (*setup)(const char *), void (*prepare)(void), void (*work)(void), uint64_t (*digest)(void)) {
    if (argc < 2 || strcmp(argv[1], name)) {
        fprintf(stderr, "%s: there is no such workload here\n", argc < 2 ? "" : argv[1]);
        return 2;
    }
    const char *often = getenv("REPS");
    size_t reps = often ? strtoull(often, NULL, 10) : 1;
    if (!reps) reps = 1;
    uint64_t *each = (uint64_t *)malloc(reps * sizeof *each), result = 0;
    vf_state = 0x0a11ce;
    for (const char *c = name; *c; c++) vf_state = vf_state * 31 + (unsigned char)*c;
    setup(argc > 2 ? argv[2] : "");
    for (size_t i = 0; i < reps; i++) {
        prepare();
        uint64_t start = vf_now();
        work();
        __asm__ volatile("" : : : "memory");
        each[i] = vf_now() - start;
        uint64_t sum = digest();
        if (i && sum != result) {
            fprintf(stderr, "%s: a later run in the same process has another result\n", name);
            return 4;
        }
        result = sum;
    }
    printf("%s %016llx\n", name, (unsigned long long)result);
    uint64_t first = each[0], *rest = reps > 1 ? each + 1 : each;
    size_t n = reps > 1 ? reps - 1 : 1;
    qsort(rest, n, sizeof *rest, vf_order);
    fprintf(stderr, "%llu %llu\n", (unsigned long long)first, (unsigned long long)rest[n / 2]);
    free(each);
    return 0;
}

#define VF_MAIN(name) \
    int main(int argc, char **argv) { return vf_drive(argc, argv, #name, setup, prepare, work_##name, digest); }

#endif
