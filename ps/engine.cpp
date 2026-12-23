// See engine.h. Six decisions make the NEON version fast:
//   - whole numbers of eight bits, four times as many in a register and in a cache as floating point;
//   - maps that meet in a concatenation are written into one buffer from the start;
//   - the rows of a window are copied into lines with a border, so a window is one to three runs of bytes, at the edges too;
//   - two pixels and four filters at a time: every register that is loaded is used several times;
//   - codes of eight bits are stored as x - 128, because the Cortex-A9 cannot multiply signed by unsigned bytes. The offsets b absorb the difference;
//   - weights of up to four bits have a kernel of their own, which folds its sums less often (kernels.h).
#include "engine.h"

#include <atomic>
#include <stdexcept>
#include <thread>

#include "kernels.h"

namespace y8 {

#define NAME conv_plain
#define HOW __attribute__((optimize("O2", "no-tree-vectorize")))
#include "plain.inc"
#undef NAME
#undef HOW
#define NAME conv_compiler
#define HOW __attribute__((optimize("O3")))
#include "plain.inc"
#undef NAME
#undef HOW

// ------------------------------------------------------------------ the second core: a thread that waits for work
struct Engine::Pool {
    std::atomic<int> ticket{0}, done{0};
    std::atomic<bool> stop{false};
    void (*work)(void *, int) = nullptr;
    void *arg = nullptr;
    std::thread helper;
    Pool() : helper([this] {
        for (int seen = 0;;) {
            for (int spin = 0; ticket.load(std::memory_order_acquire) == seen; spin++)
                if (spin > 2000) std::this_thread::yield();
            if (stop) return;
            seen = ticket;
            work(arg, 1);
            done.store(seen, std::memory_order_release);
        }
    }) {}
    ~Pool() { stop = true; ticket++; helper.join(); }
    void both(void (*f)(void *, int), void *a) {
        work = f;
        arg = a;
        const int t = ++ticket;
        f(a, 0);
        while (done.load(std::memory_order_acquire) != t) std::this_thread::yield();
    }
};

template <class T> static T *align(T *p) { return reinterpret_cast<T *>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63)); }

Engine::Engine(const uint8_t *file, size_t bytes, int threads) {
    int32_t h[16];
    if (bytes < 64) throw std::runtime_error("not a model file");
    std::memcpy(h, file, 64);
    if (h[0] != 0x584D3859 || h[1] != 1) throw std::runtime_error("not a model file");      // "Y8MX"
    const int n = h[2], arena = h[3], data = h[4];
    size = h[5], colours = h[6], classes = h[7], folded = h[8], picture_ = h[9], picture_pitch_ = h[10];
    if (bytes < 64 + 128 * size_t(n) + size_t(data)) throw std::runtime_error("the model file is too short");
    ops.resize(size_t(n));
    std::memcpy(ops.data(), file + 64, 128 * size_t(n));
    data_.resize(size_t(data) + 64);
    uint8_t *d = align(data_.data());
    std::memcpy(d, file + 64 + 128 * size_t(n), size_t(data));
    fc_ = reinterpret_cast<const int8_t *>(d + h[11]);
    bias_ = reinterpret_cast<const int32_t *>(d + h[12]);
    arena_.resize(size_t(arena) + 128);
    mem_ = reinterpret_cast<int8_t *>(align(arena_.data()));
    layers_.resize(size_t(n));
    size_t line = 0;
    for (int i = 0; i < n; i++) {
        if (ops[size_t(i)].kind == 0) prepare(ops[size_t(i)], layers_[size_t(i)]);
        line = std::max(line, size_t(ops[size_t(i)].src_n + 2) * ops[size_t(i)].src_c + 64);
    }
    for (auto &l : lines_) l.assign(3 * line + 64, 0);
    if (threads > 1) pool_ = new Pool;
}

Engine::~Engine() { delete pool_; }

// Weights in the order in which the kernels read them: four filters side by side, sixteen inputs each. Offsets, multipliers and table for stored values.
void Engine::prepare(const Op &o, Layer &l) {
    const uint8_t *d = align(data_.data());
    const int8_t *w = reinterpret_cast<const int8_t *>(d + o.w);                             // [filter][row][column][input]
    const int32_t *b = reinterpret_cast<const int32_t *>(d + o.b), *m = reinterpret_cast<const int32_t *>(d + o.m), *s = reinterpret_cast<const int32_t *>(d + o.s);
    const int run = o.k * o.src_c;
    l.len = (run + 15) / 16 * 16;
    l.w.assign(size_t((o.dst_c + 3) / 4 * 4) * o.k * l.len + 64, 0);
    int8_t *t = align(l.w.data());
    l.wa = t;
    for (int c = 0; c < o.dst_c; c++) {
        int32_t sum = 0;
        for (int r = 0; r < o.k; r++)
            for (int i = 0; i < run; i++) {
                const int8_t v = w[(size_t(c) * o.k + r) * run + i];
                t[size_t(c / 4) * o.k * l.len * 4 + size_t(r) * l.len * 4 + (i / 16) * 64 + (c % 4) * 16 + i % 16] = v;
                sum += v;
            }
        const int e = std::max(0, 18 - s[c]);
        l.b.push_back(b[c] + o.src_off * sum);
        l.q.push_back(int32_t(uint32_t(m[c]) << (31 - s[c] - e)));
        l.e.push_back(e);
    }
    while (l.b.size() % 4) { l.b.push_back(0); l.q.push_back(0); l.e.push_back(0); }
    for (int i = 0; i < 1024; i++) l.table[i] = int8_t(int(d[o.table + i]) - o.dst_off);
}

void Engine::rows(const Op &o, const Layer &l, int r0, int r1, int8_t *lines) {
    const int k = o.k, first = k == 1 ? 0 : 1, c1 = o.src_c, n = o.src_n, m = o.dst_n;
    const size_t line = size_t(n + 2) * c1 + 64;
    const int8_t *src = mem_ + o.src + o.src_at, border = int8_t(o.zero_in - o.src_off);
    const Kernel kernel = o.wbits > 4 ? kernel_w8 : o.src_off || o.src_c * k * k > 2496 ? kernel_w4 : kernel_w4a4;
    const size_t block = size_t(k) * l.len * 4;
    int have[3] = {-9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const int8_t *row[3];
        int step = o.src_pitch * o.stride;
        if (k == 1 && (l.len == c1 || o.src_pitch >= l.len)) row[0] = src + size_t(r) * n * o.src_pitch;
        else {
            step = c1 * o.stride;
            for (int q = 0; q < k; q++) {
                const int y = r * o.stride - first + q, slot = (y + 3) % 3;
                int8_t *a = lines + line * slot;
                if (have[slot] != y) {
                    have[slot] = y;
                    if (y < 0 || y >= n) std::memset(a, border, line);
                    else {
                        const int8_t *s = src + size_t(y) * n * o.src_pitch;
                        std::memset(a, border, size_t(c1));
                        if (o.src_pitch == c1) std::memcpy(a + c1, s, size_t(n) * c1);
                        else for (int x = 0; x < n; x++) std::memcpy(a + (x + 1) * c1, s + size_t(x) * o.src_pitch, size_t(c1));
                        std::memset(a + size_t(n + 1) * c1, border, size_t(c1));
                    }
                }
                row[q] = a + (1 - first) * c1;
            }
        }
        int8_t *dst = mem_ + o.dst + o.dst_at + size_t(r) * m * o.dst_pitch;
        for (int g = 0; g < o.dst_c; g += 4) {
            const int8_t *w = l.wa + size_t(g / 4) * block;
            for (int x = 0; x < m; x += 2) {
                const int x1 = std::min(x + 1, m - 1);
                const int8_t *a0[3], *a1[3];
                for (int q = 0; q < k; q++) { a0[q] = row[q] + x * step; a1[q] = row[q] + x1 * step; }
                int32_t s[2][4];
                uint16_t t[4];
                kernel(a0, a1, w, k, l.len, s[0], s[1]);
                for (int p = 0; p < 2; p++) {
                    positions(s[p], &l.b[size_t(g)], &l.q[size_t(g)], &l.e[size_t(g)], t);
                    int8_t *y = dst + size_t(p ? x1 : x) * o.dst_pitch + g;
                    for (int j = 0; j < 4 && g + j < o.dst_c; j++) y[j] = l.table[t[j]];
                }
            }
        }
        if (o.skip >= 0)
            for (int x = 0; x < m; x++) {
                int8_t *y = dst + size_t(x) * o.dst_pitch;
                add_codes(y, y + o.skip - o.dst_at, o.dst_c, o.dst_off - o.zero_out, -o.dst_off, o.top - o.dst_off);
            }
    }
}

void Engine::largest(const Op &o) {                    // first along the rows, then along the columns
    const int n = o.src_n, c = o.src_c;
    const int8_t *src = mem_ + o.src + o.src_at;
    int8_t *dst = mem_ + o.dst + o.dst_at;
    std::vector<int8_t> h(size_t(n) * n * c);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int8_t *q = &h[size_t(y * n + x) * c];
            std::memcpy(q, src + size_t(y * n + x) * o.src_pitch, size_t(c));
            for (int d = std::max(0, x - 2); d <= std::min(n - 1, x + 2); d++) if (d != x) larger(q, src + size_t(y * n + d) * o.src_pitch, c);
        }
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int8_t *q = dst + size_t(y * n + x) * o.dst_pitch;
            std::memcpy(q, &h[size_t(y * n + x) * c], size_t(c));
            for (int d = std::max(0, y - 2); d <= std::min(n - 1, y + 2); d++) if (d != y) larger(q, &h[size_t(d * n + x) * c], c);
        }
}

void Engine::job(void *self, int part) {
    Engine &e = *static_cast<Engine *>(self);
    const Op &o = e.ops[size_t(e.now_)];
    e.rows(o, e.layers_[size_t(e.now_)], o.dst_n * part / 2, o.dst_n * (part + 1) / 2, align(e.lines_[part].data()));
}

void Engine::put_picture(const uint8_t *p) {
    const int n = folded ? size / 2 : size, c = folded ? 4 * colours : colours;
    std::vector<uint8_t> t;
    if (folded) { t.resize(size_t(n) * n * c); picture_words(p, size, colours, true, c, t.data()); p = t.data(); }
    int8_t *q = mem_ + picture_;
    for (size_t i = 0; i < size_t(n) * n * c; i++) q[i] = int8_t(int(p[i]) - 128);
}

void Engine::run(int first, int last, Version v) {
    for (int i = first; i < last; i++) {
        const Op &o = ops[size_t(i)];
        if (o.kind) { largest(o); continue; }
        if (v == NEON) {
            now_ = i;
            if (pool_) pool_->both(job, this);
            else rows(o, layers_[size_t(i)], 0, o.dst_n, align(lines_[0].data()));
            continue;
        }
        const uint8_t *d = align(data_.data());        // the textbook reads and writes codes
        std::vector<uint8_t> x(size_t(o.src_n) * o.src_n * o.src_c), y(size_t(o.dst_n) * o.dst_n * o.dst_pitch);
        get_map(i, x.data(), true);
        const int8_t *q = mem_ + o.dst;
        for (size_t j = 0; j < y.size(); j++) y[j] = uint8_t(q[j] + o.dst_off);
        Op t = o;
        t.src_pitch = o.src_c;
        (v == PLAIN ? conv_plain : conv_compiler)(t, x.data(), y.data() + o.dst_at, reinterpret_cast<const int8_t *>(d + o.w), reinterpret_cast<const int32_t *>(d + o.b),
                                                  reinterpret_cast<const int32_t *>(d + o.m), reinterpret_cast<const int32_t *>(d + o.s), d + o.table);
        std::vector<uint8_t> z(map_bytes(i));
        for (size_t j = 0; j < size_t(o.dst_n) * o.dst_n; j++) std::memcpy(&z[j * o.dst_c], &y[j * o.dst_pitch + o.dst_at], size_t(o.dst_c));
        put_map(i, z.data());
    }
}

void Engine::get_map(int i, uint8_t *out, bool source) const {
    const Op &o = ops[size_t(i)];
    const int n = source ? o.src_n : o.dst_n, c = source ? o.src_c : o.dst_c, pitch = source ? o.src_pitch : o.dst_pitch, off = source ? o.src_off : o.dst_off;
    const int8_t *p = mem_ + (source ? o.src + o.src_at : o.dst + o.dst_at);
    for (int j = 0; j < n * n; j++, p += pitch)
        for (int a = 0; a < c; a++) *out++ = uint8_t(p[a] + off);
}

void Engine::put_map(int i, const uint8_t *in, bool source) {
    const Op &o = ops[size_t(i)];
    const int n = source ? o.src_n : o.dst_n, c = source ? o.src_c : o.dst_c, pitch = source ? o.src_pitch : o.dst_pitch, off = source ? o.src_off : o.dst_off;
    int8_t *p = mem_ + (source ? o.src + o.src_at : o.dst + o.dst_at);
    for (int j = 0; j < n * n; j++, p += pitch)
        for (int a = 0; a < c; a++) p[a] = int8_t(int(*in++) - off);
}

void classify(const uint8_t *f, int cells, int channels, const int8_t *fc, const int32_t *bias, int classes, int32_t *sums) {
    std::vector<uint32_t> total(size_t(channels), 0);
    uint32_t *__restrict__ t = total.data();
    for (int i = 0; i < cells; i++, f += channels)
        for (int c = 0; c < channels; c++) t[c] += f[c];
    for (int k = 0; k < classes; k++) {
        int32_t a = bias[k];
        for (int c = 0; c < channels; c++) a += fc[k * channels + c] * int32_t(t[c]);
        sums[k] = a;
    }
}

void Engine::classify(int32_t *sums) const {
    const int i = int(ops.size()) - 1;
    std::vector<uint8_t> f(map_bytes(i));
    get_map(i, f.data());
    y8::classify(f.data(), ops.back().dst_n * ops.back().dst_n, ops.back().dst_c, fc_, bias_, classes, sums);
}

void picture_words(const uint8_t *p, int size, int colours, bool folded, int pitch, uint8_t *out) {
    if (!folded) {
        for (int i = 0; i < size * size; i++, p += colours, out += pitch) {
            std::memset(out, 0, size_t(pitch));
            for (int c = 0; c < colours; c++) out[c] = p[c];
        }
        return;
    }
    const int row = size * colours;
    for (int y = 0; y < size; y += 2, p += 2 * row)
        for (int x = 0; x < row; x += 2 * colours, out += pitch) {
            for (int c = 0; c < 2 * colours; c++) { out[c] = p[x + c]; out[2 * colours + c] = p[row + x + c]; }
            for (int c = 4 * colours; c < pitch; c++) out[c] = 0;
        }
}

}  // namespace y8
