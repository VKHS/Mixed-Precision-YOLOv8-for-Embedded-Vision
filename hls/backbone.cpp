// The backbone engine in C++ for Vitis HLS.
//
// One call handles the commands up to and including END. The memories are static arrays, so the weights stay loaded from call to call. A layer is one
// loop, and one iteration of it is one clock:
//
//     read     the eight banks of the feature memory give four pixels x eight channels; the weight memory gives a row of 512 bits
//     add up   256, 512 or 1,024 products, into the sums of 8, 16 or 32 outputs
//     finish   four outputs of the group before: offset, multiplier, shift, SiLU table, addition of the bottleneck
//     write    four pixels x eight channels, every second time
//
// So the loop has a single read and a single write of the feature memory, and its iterations can start in every clock. The nested loops of a convolution
// have become counters that the loop body moves on.
#include "backbone.h"

#if !defined(__SYNTHESIS__)
long iterations;
#define CLOCK iterations++
#else
#define CLOCK
#endif

namespace {

struct Layer {                                                         // the RUN command, y8mix/program.py: Run.encode
    bool max, s2, in4, out4, skip, slot;
    int mode, first, k, gi, go, gw, quads, ho, h, w, adds, rest, ib, irow, ipitch, iat, ob, orow, opitch, oat, sat, zin, zout, wb, cb;
};
struct Quad { u<8> x[4][8]; };                                         // four pixels, eight channels
struct Sums { s<25> a[4][32]; };                                       // four pixels, up to 32 outputs

uint64_t feature[8][2048], weight[8][4096], constant[3][512];
uint32_t table[16][512];                                               // one copy per lane: four codes per row, two tables of 256 rows

int outputs(int mode) {
#pragma HLS INLINE
    return mode < 2 ? 8 : mode == 2 ? 16 : 32;
}

// ------------------------------------------------------------------ arithmetic
// Eight inputs, two pixels that share their weights, in eight DSP slices. One output of any precision, or (two) two outputs with four-bit numbers.
void chain(bool two, const u<8> b[8], const s<8> w[8], const u<8> x0[8], const u<8> x1[8], s<19> &a0, s<19> &a1, s<12> &b0, s<12> &b1) {
#pragma HLS INLINE
    s<48> p = 0;
    unsigned c = 0, p1 = 0, p2 = 0, p3 = 0;
    for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
        const int byte = int(b[i]), low = signed_field(byte, 0, 4), high = signed_field(byte, 4, 4);
        const s<18> v = two ? high * 1024 + (low & 1023) : int(w[i]);
        const s<25> a = two ? int64_t(x1[i]) << 20 | int64_t(x0[i]) : int64_t(x1[i]) << 16 | int64_t(x0[i]);
        const s<43> m = int64_t(a) * int64_t(v);
#pragma HLS BIND_OP variable=m op=mul impl=dsp
        p = int64_t(p) + int64_t(m);
        c += (unsigned(int(x1[i])) & 7) * (unsigned(int(w[i])) & 7);   // the upper sum once more, modulo 8
        const unsigned odd = (byte >> 4 ^ byte >> 3) & 1;              // lowest bit of the upper weight
        p1 ^= unsigned(int(x0[i])) & odd;                              // parities of the three upper sums
        p2 ^= unsigned(int(x1[i])) & unsigned(byte) & 1;
        p3 ^= unsigned(int(x1[i])) & odd;
    }
    const int64_t q = int64_t(p);
    if (two) {
        const int l0 = int(q >> 10 & 1) ^ int(p1), l1 = int(q >> 20 & 1) ^ int(p2), l2 = int(q >> 30 & 1) ^ int(p3);      // which field lacks one
        a0 = int(q & 1023) - 1024 * l0;
        b0 = int(q >> 10 & 1023) - 1024 * l1 + l0;
        a1 = int(q >> 20 & 1023) - 1024 * l2 + l1;
        b1 = int(q >> 30) + l2;
    } else {
        const int hi = int(q >> 16), k = signed_field(unsigned(hi) - c, 0, 3);
        a0 = k * 65536 + int(q & 0xFFFF);
        a1 = hi - k;
        b0 = 0;
        b1 = 0;
    }
}

// One clock of the array: a row of weights meets four pixels. add: the products of every output.
void multiply(int mode, bool odd, const uint64_t row[8], const Quad &x, Sums &add) {
#pragma HLS INLINE
#if ARRAY == 2
    // Without multipliers: every column of bits selects among eight inputs, and a tree of adders sums them up.
    for (int j = 0; j < 4; j++)
        for (int o = 0; o < 8; o++) {
#pragma HLS UNROLL
            s<14> d[4];
            for (int c = 0; c < 4; c++) {
#pragma HLS UNROLL
                u<11> t[2];
                for (int b = 0; b < 2; b++) {
#pragma HLS UNROLL
                    int sum = 0;
                    for (int i = 0; i < 8; i++) sum += (row[i] >> (8 * o + 2 * c + b) & 1) ? int(x.x[j][i]) : 0;
                    t[b] = sum;
                }
                const bool minus = mode == 3 || (mode == 2 && c % 2 == 1) || c == 3;       // the highest bit of a weight counts negative
                d[c] = int(t[0]) + (minus ? -2 * int(t[1]) : 2 * int(t[1]));
            }
            const s<16> h0 = int(d[0]) + 4 * int(d[1]), h1 = int(d[2]) + 4 * int(d[3]);
            add.a[j][o] = mode == 3 ? int(d[0]) : mode == 2 ? int(h0) : int(h0) + 16 * int(h1);
            add.a[j][o + 8] = mode == 3 ? int(d[1]) : mode == 2 ? int(h1) : 0;
            add.a[j][o + 16] = mode == 3 ? int(d[2]) : 0;
            add.a[j][o + 24] = mode == 3 ? int(d[3]) : 0;
        }
#else
    const bool two = ARRAY == 1 && mode == 2;
    for (int o = 0; o < 8; o++)
        for (int j = 0; j < 4; j += 2) {
#pragma HLS UNROLL
            u<8> b[8];
            s<8> w[8];
            for (int i = 0; i < 8; i++) {
#pragma HLS UNROLL
                b[i] = field(row[i], 8 * o, 8);
                w[i] = mode == 0 ? signed_field(row[i], 8 * o, 8) : signed_field(row[i], 8 * o + (odd ? 4 : 0), 4);
            }
            s<19> a0, a1;
            s<12> b0, b1;
            chain(two, b, w, x.x[j], x.x[j + 1], a0, a1, b0, b1);
            add.a[j][o] = int(a0);
            add.a[j + 1][o] = int(a1);
            add.a[j][o + 8] = int(b0);
            add.a[j + 1][o + 8] = int(b1);
        }
    for (int j = 0; j < 4; j++)
        for (int o = 16; o < 32; o++) add.a[j][o] = 0;
#endif
}

// clamp(((a + b) m) >> (13 + s), 0, 1023): one DSP slice and a shifter
u<10> lane(s<25> a, uint64_t k) {
#pragma HLS INLINE
    const s<25> d = int(a) + signed_field(k, 0, 25);
    const s<43> p = int64_t(d) * int64_t(field(k, 25, 17));
#pragma HLS BIND_OP variable=p op=mul impl=dsp
    const int64_t q = int64_t(p) >> (13 + field(k, 42, 4));
    return q < 0 ? 0 : q > 1023 ? 1023 : int(q);
}

// ------------------------------------------------------------------ one layer
void run(const Layer &l) {
    static Sums sum, wait;                                             // sums at work, sums on their way out
#pragma HLS ARRAY_PARTITION variable=sum.a complete dim=0
#pragma HLS ARRAY_PARTITION variable=wait.a complete dim=0
    static Quad top;                                                   // the maximum filter
#pragma HLS ARRAY_PARTITION variable=top.x complete dim=0
    static uint64_t addend[4][4];                                      // up to four words of the bottleneck's input, for the group that is on its way out
#pragma HLS ARRAY_PARTITION variable=addend complete dim=0
    static u<8> half[4][4];                                            // outputs 0 to 3 of a group of eight
#pragma HLS ARRAY_PARTITION variable=half complete dim=0
    const int po = outputs(l.mode), phases = l.max ? 0 : po / 4, steps = l.k * l.k * (l.max ? 1 : l.gi), length = steps + l.adds + l.rest;
    const int total = l.ho * l.quads * l.go * length + (l.max ? 1 : phases), last = l.go * (l.max ? 1 : po / 8) - 1;
    const bool halves = l.out4 && l.mode < 2;                          // a word of the addend serves two groups
    int y = 0, q = 0, o = 0, n = 0, i = 0, j = 0, g = 0;               // row, quad, group of outputs, clock of the group, kernel row and column, group of inputs
    int wrow = l.wb, out = -1, c = l.cb, co = 0;                       // out: phase that leaves; c: row of the constants
    bool odd = false, turn = false;
    int wy = 0, wq = 0, wg = 0;                                        // where the results go
    bool full = false;                                                 // a maximum is complete
LAYER:
    for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=feature type=inter false
        CLOCK;
        // ---------------------------------------------------------- finish what the clocks before have summed up
        const int phase = out;
        const bool leave = phase >= 0, turned = turn;
        Sums away = wait;
        if (leave) {
            if (++out == phases) { out = -1; turn = !turn; }
        }
        // ---------------------------------------------------------- read
        const bool work = y < l.ho, step = work && n < steps, plus = work && n >= steps && n < steps + l.adds;
        const int px = 4 * q * (l.s2 ? 2 : 1) + j - l.first, py = y * (l.s2 ? 2 : 1) + i - l.first, group = l.iat + (l.max ? o : g);
        const int a = n - steps, at = halves ? (l.sat + o) >> 1 : l.out4 ? (l.sat >> 1) + o * l.adds + a : l.sat + o * l.adds + a;
        const int lo = plus ? 4 * (q & 1) : px & 7;
        const int row = plus ? l.ob + y * l.orow + (q >> 1) * l.opitch + at : l.ib + py * l.irow + (px >> 3) * l.ipitch + (l.in4 ? group >> 1 : group);
        uint64_t word[8];
        for (int b = 0; b < 8; b++) {                                  // banks before the first pixel hold pixels of the next block
#pragma HLS UNROLL
            word[b] = feature[b][(!plus && b < lo ? row + l.ipitch : row) & 2047];
        }
        Quad x;
        for (int p = 0; p < 4; p++) {
#pragma HLS UNROLL
            const int u = px + p * (l.s2 ? 2 : 1);
            const uint64_t w = word[(lo + p * (l.s2 && !plus ? 2 : 1)) & 7];
            const bool outside = py < 0 || py >= l.h || u < 0 || u >= l.w;
            for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
                x.x[p][e] = outside ? l.zin : l.in4 ? field(w, 4 * e + (group & 1 ? 32 : 0), 4) : field(w, 8 * e, 8);
            }
            if (plus) addend[a][p] = w;
        }
        // ---------------------------------------------------------- add up
        uint64_t weights[8];
        for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
            weights[e] = weight[e][wrow & 4095];
        }
        Sums add;
        multiply(l.mode, odd, weights, x, add);
        const bool begin = n == 0, end = n == steps - 1;
        if (step && !l.max)
            for (int p = 0; p < 4; p++)
                for (int e = 0; e < 32; e++) {
#pragma HLS UNROLL
                    const s<25> v = int(add.a[p][e]) + (begin ? 0 : int(sum.a[p][e]));
                    sum.a[p][e] = v;
                    if (end) wait.a[p][e] = v;
                }
        Quad largest = top;
        const bool complete = full;
        if (step && l.max) {
            for (int p = 0; p < 4; p++)
                for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
                    if (begin || int(x.x[p][e]) > int(top.x[p][e])) top.x[p][e] = x.x[p][e];
                }
        }
        full = step && l.max && end;
        if (step && !l.max && end) out = 0;
        // ---------------------------------------------------------- finish, write
        uint64_t k[3];
        for (int e = 0; e < 3; e++) {
#pragma HLS UNROLL
            k[e] = constant[e][c & 511];
        }
        const uint64_t scale[4] = {k[0], k[0] >> 48 | k[1] << 16, k[1] >> 32 | k[2] << 32, k[2] >> 16};
        u<8> r[4][4];
        for (int p = 0; p < 4; p++)
            for (int e = 0; e < 4; e++) {
#pragma HLS UNROLL
                const int position = int(lane(away.a[p][4 * (leave ? phase : 0) + e], scale[e]));
                int v = field(table[4 * p + e][l.slot * 256 + (position >> 2)], 8 * (position & 3), 8);
                if (l.skip) {
                    const int f = leave ? phase : 0;
                    const uint64_t w = addend[l.out4 && !halves ? f >> 2 : f >> 1][p];
                    v += l.out4 ? field(w, 4 * e + 16 * (halves ? (f & 1) + (turned ? 2 : 0) : f & 3), 4) : field(w, 8 * e + 32 * (f & 1), 8);
                    v -= l.zout;
                    v = v < 0 ? 0 : v > (l.out4 ? 15 : 255) ? (l.out4 ? 15 : 255) : v;
                }
                r[p][e] = v;
            }
        const bool store = l.max ? complete : leave && (phase & 1);
        const int to = l.oat + wg, address = l.ob + wy * l.orow + (wq >> 1) * l.opitch + (l.out4 ? to >> 1 : to);
        for (int b = 0; b < 8; b++) {
#pragma HLS UNROLL
            uint64_t w = 0, old = 0;
            for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
                const uint64_t v = uint64_t(int(l.max ? largest.x[b & 3][e] : e < 4 ? half[b & 3][e] : r[b & 3][e - 4]));
                w |= l.out4 ? (v & 15) << (4 * e) : v << (8 * e);
            }
            if (l.out4) {                                              // half a word: in hardware a write enable for four bytes
                old = feature[b][address & 2047];
                w = to & 1 ? (old & 0xFFFFFFFFull) | w << 32 : (old & ~0xFFFFFFFFull) | w;
            }
            if (store && wg < l.gw && (b >> 2) == (wq & 1)) feature[b][address & 2047] = w;
        }
        if (leave && !(phase & 1))
            for (int p = 0; p < 4; p++)
                for (int e = 0; e < 4; e++) {
#pragma HLS UNROLL
                    half[p][e] = r[p][e];
                }
        if (leave) {
            c++;
            if (phase == phases - 1 && ++co == l.go) { co = 0; c = l.cb; }
        }
        if (store) {
            if (++wg > last) {
                wg = 0;
                if (++wq == l.quads) { wq = 0; wy++; }
            }
        }
        // ---------------------------------------------------------- move the counters on
        if (step) {
            const bool eg = l.max || g == l.gi - 1, ej = j == l.k - 1;
            g = eg ? 0 : g + 1;
            if (eg) {
                j = ej ? 0 : j + 1;
                if (ej) i = i == l.k - 1 ? 0 : i + 1;
            }
            if (l.mode != 1 || odd || end) wrow = end && o == l.go - 1 ? l.wb : wrow + 1;
            odd = !odd && !end;
        }
        if (work && ++n == length) {
            n = 0;
            if (++o == l.go) {
                o = 0;
                if (++q == l.quads) { q = 0; y++; }
            }
        }
    }
}

// ------------------------------------------------------------------ tables and maps
void load(hls::stream<axis_t> &in, int memory, int row, int words) {
    int beat = 0;
    const int beats = memory == 0 ? 8 : memory == 1 ? 3 : 1;
LOAD:
    for (int n = 0; n < words; n++) {
#pragma HLS PIPELINE II=2
        CLOCK;
        const uint64_t d = in.read().data;
        if (memory == 0) weight[beat][row & 4095] = d;
        if (memory == 1) constant[beat][row & 511] = d;
        if (memory == 2)
            for (int e = 0; e < 16; e++) {
#pragma HLS UNROLL
                table[e][row & 511] = uint32_t(d);
                table[e][(row + 1) & 511] = uint32_t(d >> 32);
            }
        if (++beat == beats) { beat = 0; row += memory == 2 ? 2 : 1; }
    }
}

// Through a map word by word: pictures in, results out.
void walk(hls::stream<axis_t> &in, hls::stream<axis_t> &out, uint64_t h, bool write) {
    const int base = field(h, 4, 11), rowwords = field(h, 15, 11), pitch = field(h, 26, 7), words = field(h, 33, 7), width = field(h, 40, 8), height = field(h, 48, 8);
    int x = 0, y = 0, w = 0;
WALK:
    for (int n = 0; n < width * height * words; n++) {
#pragma HLS PIPELINE II=1
        CLOCK;
        const int at = (base + y * rowwords + (x >> 3) * pitch + w) & 2047;
        if (write) feature[x & 7][at] = in.read().data;
        else out.write(axis(feature[x & 7][at], false));
        if (++w == words) {
            w = 0;
            if (++x == width) { x = 0; y++; }
        }
    }
}

Layer decode(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
#pragma HLS INLINE
    Layer l;
    l.max = field(a, 4, 1); l.s2 = field(a, 5, 1); l.in4 = field(a, 6, 1); l.out4 = field(a, 7, 1); l.mode = field(a, 8, 2); l.skip = field(a, 10, 1); l.slot = field(a, 11, 1);
    l.first = field(a, 12, 2); l.k = field(a, 14, 3) + 1; l.gi = field(a, 17, 6) + 1; l.go = field(a, 23, 5) + 1; l.gw = field(a, 28, 6) + 1; l.quads = field(a, 34, 5) + 1;
    l.ho = field(a, 39, 8) + 1; l.h = field(a, 47, 8); l.adds = field(a, 55, 3); l.rest = field(a, 58, 3);
    l.ib = field(b, 0, 11); l.irow = field(b, 11, 11); l.ipitch = field(b, 22, 7); l.iat = field(b, 29, 7); l.ob = field(b, 36, 11); l.orow = field(b, 47, 11);
    l.opitch = field(c, 0, 7); l.oat = field(c, 7, 7); l.sat = field(c, 14, 7); l.zin = field(c, 24, 8); l.zout = field(c, 32, 8); l.w = field(c, 40, 8);
    l.wb = field(d, 0, 12); l.cb = field(d, 16, 9);
    return l;
}

}  // namespace

void backbone(hls::stream<axis_t> &in, hls::stream<axis_t> &out) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS ARRAY_PARTITION variable=feature complete dim=1
#pragma HLS ARRAY_PARTITION variable=weight complete dim=1
#pragma HLS ARRAY_PARTITION variable=constant complete dim=1
#pragma HLS ARRAY_PARTITION variable=table complete dim=1
#pragma HLS BIND_STORAGE variable=feature type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=weight type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=table type=ram_2p impl=bram
#if !defined(__SYNTHESIS__)
    const long before = iterations;
#endif
    uint32_t clocks = 0;
COMMANDS:
    for (bool more = true; more;) {
        const uint64_t h = in.read().data;
        switch (field(h, 0, 4)) {
        case 1: load(in, field(h, 4, 2), field(h, 16, 12), field(h, 32, 24)); break;
        case 2: walk(in, out, h, true); break;
        case 3: {
            const uint64_t b = in.read().data, c = in.read().data, d = in.read().data;
            run(decode(h, b, c, d));
            break;
        }
        case 4: walk(in, out, h, false); break;
        case 5: more = false; break;
        default: break;
        }
    }
#if !defined(__SYNTHESIS__)
    clocks = uint32_t(iterations - before);
#endif
    out.write(axis(clocks, true));
}
