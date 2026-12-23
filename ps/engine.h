// The backbone of YOLOv8n on the processor alone: whole numbers, any precision per section, the same results as the logic.
// Maps lie in one arena, pixel by pixel; a layer reads and writes ranges of channels, so concatenation and split cost nothing.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace y8 {

struct Op {                                      // one record of the model file (y8mix/export_ps.py)
    int32_t kind;                                // 0 convolution, 1 maximum of 5 x 5
    int32_t src, src_n, src_pitch, src_at, src_c, src_off;      // buffer (byte offset), size, channels per pixel, first channel, channels, code - stored value
    int32_t dst, dst_n, dst_pitch, dst_at, dst_c, dst_off;
    int32_t k, stride, wbits, skip;              // skip: first channel of the addend in the result's buffer, or -1
    int32_t zero_in, zero_out, top;
    int32_t w, b, m, s, table;                   // offsets into the data
    int32_t section;
    int32_t reserved[6];
};
static_assert(sizeof(Op) == 128, "operation record");

enum Version { PLAIN = 0, COMPILER = 1, NEON = 2 };

class Engine {
public:
    Engine(const uint8_t *file, size_t bytes, int threads = 1);
    ~Engine();
    // picture: size x size x colours bytes
    void put_picture(const uint8_t *picture);
    // layers first ... last - 1
    void run(int first, int last, Version v = NEON);
    // The channels that layer i writes (or, with source, reads) as codes, pixel by pixel. For handing maps over between processor and logic.
    void get_map(int i, uint8_t *out, bool source = false) const;
    void put_map(int i, const uint8_t *in, bool source = false);
    size_t map_bytes(int i, bool source = false) const { const Op &o = ops[size_t(i)]; return source ? size_t(o.src_n) * o.src_n * o.src_c : size_t(o.dst_n) * o.dst_n * o.dst_c; }
    // sums of the classes from the last map
    void classify(int32_t *sums) const;

    std::vector<Op> ops;
    int size, colours, classes, folded;

private:
    struct Layer { std::vector<int8_t> w; std::vector<int32_t> b, q, e; int8_t table[1024]; const int8_t *wa; int len; };
    struct Pool;
    void prepare(const Op &o, Layer &l);
    void rows(const Op &o, const Layer &l, int r0, int r1, int8_t *lines);
    void largest(const Op &o);
    static void job(void *self, int part);
    std::vector<uint8_t> data_, arena_;
    std::vector<Layer> layers_;
    std::vector<int8_t> lines_[2];
    int8_t *mem_;
    int picture_, picture_pitch_;
    const int8_t *fc_;
    const int32_t *bias_;
    Pool *pool_ = nullptr;
    int now_ = 0;
};

// n features [size x size x channels] of codes -> sums of the classes; for the maps that come back from the logic
void classify(const uint8_t *features, int cells, int channels, const int8_t *fc, const int32_t *bias, int classes, int32_t *sums);
// a picture -> the words that the logic reads: squares of 2 x 2 pixels become one pixel, every pixel is filled up to `pitch` bytes
void picture_words(const uint8_t *picture, int size, int colours, bool folded, int pitch, uint8_t *out);

}  // namespace y8
