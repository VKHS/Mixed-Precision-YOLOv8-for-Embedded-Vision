// Sums of products for two pixels and four filters: s[p][o] = sum of w[o][n] a[p][n] over `runs` runs of `len` bytes (a multiple of 16).
//
// kernel_w8   weights of eight bits. vmull and vmlal put two products into 16 bits (2 * 127 * 128 < 2^15), vpadal folds them into 32 bits:
//             24 instructions for 128 products.
// kernel_w4   weights of up to four bits. 36 products fit into 16 bits (36 * 7 * 128 < 2^15), or 312 if the pixels have four bits as well. So the folds leave
//             the inner loop: 16 instructions. Fewer bits would not help any more, because the loads take a growing share of the time.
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

// At most 288 inputs, or 2,496 if the pixels have four bits: the 16-bit sums cannot overflow.
__attribute__((noinline)) static void sum_w4(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    const int8_t *x, *y;
    int n;
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "1:\n"
        "ldr %[x], [%[a0]], #4\n"
        "ldr %[y], [%[a1]], #4\n"
        "mov %[n], %[len]\n"
        "2:\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "subs %[n], %[n], #16\n"
        "vld1.8 {d4-d7}, [%[w]:128]!\n"     // filters 0 and 1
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
        "bne 2b\n"
        "subs %[runs], %[runs], #1\n"
        "bne 1b\n"
        "vpaddl.s16 q8, q8\n vpaddl.s16 q9, q9\n vpaddl.s16 q10, q10\n vpaddl.s16 q11, q11\n"
        "vpaddl.s16 q12, q12\n vpaddl.s16 q13, q13\n vpaddl.s16 q14, q14\n vpaddl.s16 q15, q15\n"
        "vpadd.s32 d16, d16, d17\n vpadd.s32 d18, d18, d19\n vpadd.s32 d20, d20, d21\n vpadd.s32 d22, d22, d23\n"
        "vpadd.s32 d24, d24, d25\n vpadd.s32 d26, d26, d27\n vpadd.s32 d28, d28, d29\n vpadd.s32 d30, d30, d31\n"
        "vpadd.s32 d0, d16, d18\n vpadd.s32 d1, d20, d22\n vpadd.s32 d2, d24, d26\n vpadd.s32 d3, d28, d30\n"
        "vst1.32 {d0-d1}, [%[s0]]\n"
        "vst1.32 {d2-d3}, [%[s1]]\n"
        : [x] "=&r"(x), [y] "=&r"(y), [n] "=&r"(n), [a0] "+r"(a0), [a1] "+r"(a1), [w] "+r"(w), [runs] "+r"(runs)
        : [len] "r"(len), [s0] "r"(s0), [s1] "r"(s1)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}

// Weights of four bits, pixels of eight: longer sums in parts of at most 288 inputs.
static void kernel_w4(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    if (runs * len <= 288) return sum_w4(a0, a1, w, runs, len, s0, s1);
    int32x4_t p = vdupq_n_s32(0), q = p;
    for (int r = 0; r < runs; r++)
        for (int at = 0; at < len; at += 288) {
            const int n = std::min(288, len - at);
            const int8_t *x = a0[r] + at, *y = a1[r] + at;
            sum_w4(&x, &y, w, 1, n, s0, s1);
            w += 4 * n;
            p = vaddq_s32(p, vld1q_s32(s0));
            q = vaddq_s32(q, vld1q_s32(s1));
        }
    vst1q_s32(s0, p);
    vst1q_s32(s1, q);
}
static constexpr Kernel kernel_w4a4 = sum_w4;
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
static constexpr Kernel kernel_w8 = kernel_any, kernel_w4 = kernel_any, kernel_w4a4 = kernel_any;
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
