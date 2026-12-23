// Normalisation, SiLU and rounding in one pass over the memory, for tensors with channels last.
// Forward:  v = (x - mean) * g + b,  y = v / (1 + exp(-v)),  and with s > 0 also  y = clamp(round(y / s), lo, hi) * s.
// Backward: gradients for x, the scale and the offset of the normalisation, and the logarithm of s (LSQ).
// On a processor the separate operations of PyTorch spend their time waiting for memory; one pass makes a training step about twice as fast.
#include <math.h>
#include <stdint.h>

enum { MAXC = 1024, BLOCK = 1024 };

// 1 / (1 + exp(-v)). The limit keeps the exponential finite: fast division turns 1 / infinity into not-a-number on some processors.
#pragma omp declare simd
static inline float sigmoid(float v) { return 1 / (1 + expf(v < -60 ? 60 : -v)); }

// mean and (biased) variance of every channel
void moments(const float *x, int64_t n, int c, double *mean, double *var) {
    double s1[MAXC] = {0}, s2[MAXC] = {0};
#pragma omp parallel
    {
        double t1[MAXC] = {0}, t2[MAXC] = {0};
#pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < (n + BLOCK - 1) / BLOCK; b++) {
            float u1[MAXC] = {0}, u2[MAXC] = {0};
            const int64_t end = (b + 1) * BLOCK < n ? (b + 1) * BLOCK : n;
            for (int64_t i = b * BLOCK; i < end; i++) {
                const float *p = x + i * c;
#pragma omp simd
                for (int k = 0; k < c; k++) { u1[k] += p[k]; u2[k] += p[k] * p[k]; }
            }
            for (int k = 0; k < c; k++) { t1[k] += u1[k]; t2[k] += u2[k]; }
        }
#pragma omp critical
        for (int k = 0; k < c; k++) { s1[k] += t1[k]; s2[k] += t2[k]; }
    }
    for (int k = 0; k < c; k++) { mean[k] = s1[k] / n; var[k] = s2[k] / n - mean[k] * mean[k]; if (var[k] < 0) var[k] = 0; }
}

void forward(const float *x, float *y, int64_t n, int c, const float *a, const float *d, float s, float lo, float hi) {
    const float r = s > 0 ? 1 / s : 0;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const float *p = x + i * c;
        float *q = y + i * c;
        if (s > 0) {
#pragma omp simd
            for (int k = 0; k < c; k++) {
                const float v = p[k] * a[k] + d[k];
                float t = v * sigmoid(v) * r;
                t = t < lo ? lo : t > hi ? hi : t;
                q[k] = nearbyintf(t) * s;
            }
        } else {
#pragma omp simd
            for (int k = 0; k < c; k++) { const float v = p[k] * a[k] + d[k]; q[k] = v * sigmoid(v); }
        }
    }
}

// g: gradient of y. inv = 1 / sqrt(var + eps). training: mean and variance belong to this batch and have gradients of their own.
void backward(const float *x, const float *g, float *dx, int64_t n, int c, const float *mean, const float *inv, const float *gam, const float *bet, float s, float lo, float hi,
              int training, float *dgam, float *dbet, double *dlog) {
    const float r = s > 0 ? 1 / s : 0;
    double s0[MAXC] = {0}, s1[MAXC] = {0}, st = 0;
#pragma omp parallel reduction(+ : st)
    {
        double t0[MAXC] = {0}, t1[MAXC] = {0};
#pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < (n + BLOCK - 1) / BLOCK; b++) {
            float u0[MAXC] = {0}, u1[MAXC] = {0}, ut[MAXC] = {0};
            const int64_t end = (b + 1) * BLOCK < n ? (b + 1) * BLOCK : n;
            for (int64_t i = b * BLOCK; i < end; i++) {
                const float *p = x + i * c, *q = g + i * c;
                float *o = dx + i * c;
#pragma omp simd
                for (int k = 0; k < c; k++) {
                    const float h = (p[k] - mean[k]) * inv[k], v = h * gam[k] + bet[k], sg = sigmoid(v);
                    float w = q[k];
                    if (s > 0) {
                        const float t = v * sg * r;
                        const float e = t <= lo ? lo : t >= hi ? hi : nearbyintf(t) - t;
                        ut[k] += w * e;
                        w = t > lo && t < hi ? w : 0;
                    }
                    w *= sg * (1 + v * (1 - sg));
                    o[k] = w;                                  // gradient of v, finished below
                    u0[k] += w;
                    u1[k] += w * h;
                }
            }
            for (int k = 0; k < c; k++) { t0[k] += u0[k]; t1[k] += u1[k]; st += ut[k]; }
        }
#pragma omp critical
        for (int k = 0; k < c; k++) { s0[k] += t0[k]; s1[k] += t1[k]; }
    }
    float m0[MAXC], m1[MAXC], f[MAXC];
    for (int k = 0; k < c; k++) {
        dbet[k] = s0[k]; dgam[k] = s1[k]; f[k] = gam[k] * inv[k];
        m0[k] = training ? s0[k] / n : 0; m1[k] = training ? s1[k] / n : 0;
    }
    *dlog = st * s;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const float *p = x + i * c;
        float *o = dx + i * c;
#pragma omp simd
        for (int k = 0; k < c; k++) o[k] = (o[k] - m0[k] - (p[k] - mean[k]) * inv[k] * m1[k]) * f[k];
    }
}
