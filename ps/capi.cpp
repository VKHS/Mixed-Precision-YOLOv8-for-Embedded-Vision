// The engine for Python (ctypes): used by y8mix/engine.py and by the driver of the board.
#include <exception>

#include "engine.h"
#include "frame.h"

using y8::Engine;
extern "C" {
void *y8_open(const uint8_t *file, long bytes, int threads) {
    try {
        return new Engine(file, size_t(bytes), threads);
    } catch (const std::exception &) {
        return nullptr;
    }
}
void y8_close(void *e) { delete static_cast<Engine *>(e); }
int y8_layers(void *e) { return int(static_cast<Engine *>(e)->ops.size()); }
// n pictures one behind the other -> sums [n, classes]
void y8_run(void *e, const uint8_t *pictures, int n, int32_t *sums, int version) {
    auto *g = static_cast<Engine *>(e);
    const size_t bytes = size_t(g->size) * g->size * g->colours;
    for (int i = 0; i < n; i++) {
        g->put_picture(pictures + size_t(i) * bytes);
        g->run(0, int(g->ops.size()), y8::Version(version));
        g->classify(sums + size_t(i) * g->classes);
    }
}
void y8_picture(void *e, const uint8_t *picture) { static_cast<Engine *>(e)->put_picture(picture); }
void y8_part(void *e, int first, int last, int version) { static_cast<Engine *>(e)->run(first, last, y8::Version(version)); }
long y8_map_bytes(void *e, int layer, int source) { return long(static_cast<Engine *>(e)->map_bytes(layer, source)); }
void y8_get(void *e, int layer, int source, uint8_t *out) { static_cast<Engine *>(e)->get_map(layer, out, source); }
void y8_put(void *e, int layer, int source, const uint8_t *in) { static_cast<Engine *>(e)->put_map(layer, in, source); }
void y8_sums(void *e, int32_t *sums) { static_cast<Engine *>(e)->classify(sums); }
void y8_classify(const uint8_t *f, int n, int cells, int channels, const int8_t *fc, const int32_t *bias, int classes, int32_t *sums) {
    for (int i = 0; i < n; i++) y8::classify(f + size_t(i) * cells * channels, cells, channels, fc, bias, classes, sums + size_t(i) * classes);
}
void y8_words(const uint8_t *picture, int size, int colours, int folded, int pitch, uint8_t *out) { y8::picture_words(picture, size, colours, folded, pitch, out); }
void y8_prepare(const uint8_t *frame, int h, int w, int channels, long row, long pixel, long colour, int size, int colours, uint8_t *out) {
    y8::prepare_frame(frame, h, w, channels, row, pixel, colour, size, colours, out);
}
}
