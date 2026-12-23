// The convolution as a textbook writes it: seven loops over codes of eight bits. Compiled twice, without vectors and with everything that the compiler finds.
HOW static void NAME(const Op &o, const uint8_t *src, uint8_t *dst, const int8_t *w, const int32_t *b, const int32_t *m, const int32_t *s, const uint8_t *table) {
    const int n = o.src_n, first = o.k == 1 ? 0 : 1;
    for (int y = 0; y < o.dst_n; y++)
        for (int x = 0; x < o.dst_n; x++) {
            uint8_t *out = dst + size_t(y * o.dst_n + x) * o.dst_pitch;
            for (int c2 = 0; c2 < o.dst_c; c2++) {
                int32_t a = 0;
                for (int i = 0; i < o.k; i++)
                    for (int j = 0; j < o.k; j++) {
                        const int v = y * o.stride + i - first, u = x * o.stride + j - first;
                        const int8_t *f = w + (size_t(c2) * o.k * o.k + i * o.k + j) * o.src_c;
                        if (v < 0 || v >= n || u < 0 || u >= n) {
                            for (int c = 0; c < o.src_c; c++) a += f[c] * o.zero_in;
                        } else {
                            const uint8_t *p = src + size_t(v * n + u) * o.src_pitch;
                            for (int c = 0; c < o.src_c; c++) a += f[c] * p[c];
                        }
                    }
                const int64_t t = (int64_t(a + b[c2]) * m[c2]) >> s[c2];
                int r = table[t < 0 ? 0 : t > 1023 ? 1023 : t];
                if (o.skip >= 0) r = std::min(o.top, std::max(0, r + out[c2 + o.skip - o.dst_at] - o.zero_out));
                out[c2] = uint8_t(r);
            }
        }
}
