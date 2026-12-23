// Sums of products for two pixels and four filters: s[p][o] = sum of w[o][n] a[p][n] over `runs` runs of `len` bytes (a multiple of 16).
//
// kernel_w8   weights of eight bits. vmull and vmlal put two products into 16 bits (2 * 127 * 128 < 2^15), vpadal folds them into 32 bits:
//             24 instructions for 128 products.
// kernel_w4   weights of four bits. 36 products fit into 16 bits (36 * 7 * 128 < 2^15), so the folds leave the inner loop: 16 instructions.
// kernel_w2a4 weights of two bits, pixels of four: eight products fit into 8 bits (8 * 15 < 2^7), and one instruction multiplies sixteen: 8 instructions.
//
// The orders of the instructions are written for the Cortex-A9: one NEON instruction per clock, in order; a product is ready after six clocks, and
// something else is always there to do in the meantime. The portable versions compute the same numbers and serve for tests on other machines.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__ARM_NEON) && defined(__arm__)
#include <arm_neon.h>
#define Y8_NEON 1
#endif

namespace y8 {

typedef void (*Kernel)(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]);

#ifdef Y8_NEON
__attribute__((noinline)) static void kernel_w8(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    const int8_t *x, *y;
    int n;
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "vmov.i32 q5, #0\n vmov.i32 q6, #0\n"
        "1:\n"
        "ldr %[x], [%[a0]], #4\n"
        "ldr %[y], [%[a1]], #4\n"
        "mov %[n], %[len]\n"
        "2:\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "subs %[n], %[n], #16\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "pld [%[w], #192]\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q11, q5\n"           // filter 3 of the previous pass
        "vpadal.s16 q15, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q8, q3\n"
        "vpadal.s16 q12, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q9, q5\n"
        "vpadal.s16 q13, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q10, q3\n"
        "vpadal.s16 q14, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "bne 2b\n"
        "subs %[runs], %[runs], #1\n"
        "bne 1b\n"
        "vpadal.s16 q11, q5\n"
        "vpadal.s16 q15, q6\n"
        "vpadd.s32 d16, d16, d17\n vpadd.s32 d18, d18, d19\n vpadd.s32 d20, d20, d21\n vpadd.s32 d22, d22, d23\n"
        "vpadd.s32 d24, d24, d25\n vpadd.s32 d26, d26, d27\n vpadd.s32 d28, d28, d29\n vpadd.s32 d30, d30, d31\n"
        "vpadd.s32 d0, d16, d18\n vpadd.s32 d1, d20, d22\n vpadd.s32 d2, d24, d26\n vpadd.s32 d3, d28, d30\n"
        "vst1.32 {d0-d1}, [%[s0]]\n"
        "vst1.32 {d2-d3}, [%[s1]]\n"
        : [x] "=&r"(x), [y] "=&r"(y), [n] "=&r"(n), [a0] "+r"(a0), [a1] "+r"(a1), [w] "+r"(w), [runs] "+r"(runs)
        : [len] "r"(len), [s0] "r"(s0), [s1] "r"(s1)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}

// Eight sums of 16 bits (q8 ... q15) are folded into 32-bit sums in memory after at most `block` bytes.
#define Y8_FOLD                                                                                                                       \
    "mov %[n], %[t]\n"                                                                                                                \
    "vld1.32 {d0-d3}, [%[n]:128]!\n vld1.32 {d4-d7}, [%[n]:128]!\n vld1.32 {d8-d11}, [%[n]:128]!\n vld1.32 {d12-d15}, [%[n]:128]\n"    \
    "vpadal.s16 q0, q8\n vpadal.s16 q1, q9\n vpadal.s16 q2, q10\n vpadal.s16 q3, q11\n"                                                \
    "vpadal.s16 q4, q12\n vpadal.s16 q5, q13\n vpadal.s16 q6, q14\n vpadal.s16 q7, q15\n"                                              \
    "mov %[n], %[t]\n"                                                                                                                \
    "vst1.32 {d0-d3}, [%[n]:128]!\n vst1.32 {d4-d7}, [%[n]:128]!\n vst1.32 {d8-d11}, [%[n]:128]!\n vst1.32 {d12-d15}, [%[n]:128]\n"

static inline void finish(const int32_t *t, int32_t s0[4], int32_t s1[4]) {
    for (int p = 0; p < 2; p++) {
        const int32x4_t a = vld1q_s32(t + 16 * p), b = vld1q_s32(t + 16 * p + 4), c = vld1q_s32(t + 16 * p + 8), d = vld1q_s32(t + 16 * p + 12);
        const int32x2_t e = vpadd_s32(vget_low_s32(a), vget_high_s32(a)), f = vpadd_s32(vget_low_s32(b), vget_high_s32(b));
        const int32x2_t g = vpadd_s32(vget_low_s32(c), vget_high_s32(c)), h = vpadd_s32(vget_low_s32(d), vget_high_s32(d));
        vst1q_s32(p ? s1 : s0, vcombine_s32(vpadd_s32(e, f), vpadd_s32(g, h)));
    }
}

__attribute__((noinline)) static void sum_w4(const int8_t *x, const int8_t *y, const int8_t *&w, int len, int32_t *t) {
    int n = len;
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "2:\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "vld1.8 {d4-d7}, [%[w]:128]!\n"     // filters 0 and 1
        "subs %[n], %[n], #16\n"
        "vmlal.s8 q8, d4, d0\n"
        "vmlal.s8 q12, d4, d2\n"
        "vmlal.s8 q9, d6, d0\n"
        "vmlal.s8 q13, d6, d2\n"
        "vld1.8 {d8-d11}, [%[w]:128]!\n"    // filters 2 and 3
        "pld [%[w], #192]\n"
        "vmlal.s8 q8, d5, d1\n"
        "vmlal.s8 q12, d5, d3\n"
        "vmlal.s8 q10, d8, d0\n"
        "vmlal.s8 q14, d8, d2\n"
        "vmlal.s8 q9, d7, d1\n"
        "vmlal.s8 q13, d7, d3\n"
        "vmlal.s8 q11, d10, d0\n"
        "vmlal.s8 q15, d10, d2\n"
        "vmlal.s8 q10, d9, d1\n"
        "vmlal.s8 q14, d9, d3\n"
        "vmlal.s8 q11, d11, d1\n"
        "vmlal.s8 q15, d11, d3\n"
        "bne 2b\n" Y8_FOLD
        : [x] "+r"(x), [y] "+r"(y), [w] "+r"(w), [n] "+r"(n)
        : [t] "r"(t)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}

static void kernel_w4(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    int32_t t[32] __attribute__((aligned(16))) = {0};
    for (int r = 0; r < runs; r++)
        for (int at = 0; at < len; at += 288) sum_w4(a0[r] + at, a1[r] + at, w, std::min(288, len - at), t);
    finish(t, s0, s1);
}

__attribute__((noinline)) static void sum_w2(const int8_t *x, const int8_t *y, const int8_t *&w, int len, int32_t *t) {
    int n;
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "mov %[n], %[len]\n"
        "2:\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "vld1.8 {d4-d7}, [%[w]:128]!\n"
        "subs %[n], %[n], #16\n"
        "vmla.i8 q8, q2, q0\n"
        "vmla.i8 q12, q2, q1\n"
        "vld1.8 {d8-d11}, [%[w]:128]!\n"
        "vmla.i8 q9, q3, q0\n"
        "vmla.i8 q13, q3, q1\n"
        "vmla.i8 q10, q4, q0\n"
        "vmla.i8 q14, q4, q1\n"
        "vmla.i8 q11, q5, q0\n"
        "vmla.i8 q15, q5, q1\n"
        "bne 2b\n"
        "vpaddl.s8 q8, q8\n vpaddl.s8 q9, q9\n vpaddl.s8 q10, q10\n vpaddl.s8 q11, q11\n"
        "vpaddl.s8 q12, q12\n vpaddl.s8 q13, q13\n vpaddl.s8 q14, q14\n vpaddl.s8 q15, q15\n" Y8_FOLD
        : [x] "+r"(x), [y] "+r"(y), [w] "+r"(w), [n] "=&r"(n)
        : [len] "r"(len), [t] "r"(t)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}

static void kernel_w2a4(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    int32_t t[32] __attribute__((aligned(16))) = {0};
    for (int r = 0; r < runs; r++)
        for (int at = 0; at < len; at += 128) sum_w2(a0[r] + at, a1[r] + at, w, std::min(128, len - at), t);
    finish(t, s0, s1);
}
#else
static inline void kernel_any(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    for (int o = 0; o < 4; o++) s0[o] = s1[o] = 0;
    for (int r = 0; r < runs; r++)
        for (int n = 0; n < len; n += 16)
            for (int o = 0; o < 4; o++, w += 16) {
                int32_t p = 0, q = 0;
                for (int j = 0; j < 16; j++) {
                    p += int16_t(w[j]) * int16_t(a0[r][n + j]);
                    q += int16_t(w[j]) * int16_t(a1[r][n + j]);
                }
                s0[o] += p;
                s1[o] += q;
            }
}
static constexpr Kernel kernel_w8 = kernel_any, kernel_w4 = kernel_any, kernel_w2a4 = kernel_any;
#endif

// t = clamp(((s + b) m) >> shift, 0, 1023) for four outputs. q = m 2^(31 - shift - e), and the sum is moved up by e places: then the upper half of the
// doubled product is the result, and one instruction (vqdmulh) does multiplication, shift and rounding.
static inline void positions(const int32_t s[4], const int32_t *b, const int32_t *q, const int32_t *e, uint16_t t[4]) {
#ifdef Y8_NEON
    const int32x4_t p = vshlq_s32(vaddq_s32(vld1q_s32(s), vld1q_s32(b)), vld1q_s32(e));
    const uint16x4_t u = vqmovun_s32(vqdmulhq_s32(p, vld1q_s32(q)));
    vst1_u16(t, vmin_u16(u, vdup_n_u16(1023)));
#else
    for (int o = 0; o < 4; o++) {
        const int64_t p = int64_t(int32_t(uint32_t(s[o] + b[o]) << e[o])) * q[o] >> 31;
        t[o] = uint16_t(p < 0 ? 0 : p > 1023 ? 1023 : p);
    }
#endif
}

// y = clamp(y + x + c, lo, hi) for a row of codes that are stored with an offset
static inline void add_codes(int8_t *y, const int8_t *x, int n, int c, int lo, int hi) {
#ifdef Y8_NEON
    const int16x8_t k = vdupq_n_s16(int16_t(c));
    const int8x8_t l = vdup_n_s8(int8_t(lo)), h = vdup_n_s8(int8_t(hi));
    for (int i = 0; i < n; i += 8) vst1_s8(y + i, vmax_s8(l, vmin_s8(h, vqmovn_s16(vaddq_s16(vaddl_s8(vld1_s8(y + i), vld1_s8(x + i)), k)))));
#else
    for (int i = 0; i < n; i++) y[i] = int8_t(std::min(hi, std::max(lo, y[i] + x[i] + c)));
#endif
}

static inline void larger(int8_t *y, const int8_t *x, int n) {
    int i = 0;
#ifdef Y8_NEON
    for (; i + 16 <= n; i += 16) vst1q_s8(y + i, vmaxq_s8(vld1q_s8(y + i), vld1q_s8(x + i)));
#endif
    for (; i < n; i++) y[i] = y[i] > x[i] ? y[i] : x[i];
}

}  // namespace y8
