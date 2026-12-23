// y8ps model.bin pictures.raw [--count N] [--threads T] [--version plain|compiler|neon] [--repeat R] [--sums file] [--maps file] [--from L] [--to L]
// Classifies raw pictures (size x size x colours bytes each) and prints the best classes and the time per picture. --maps keeps what every layer has written.
// --from and --to run only some layers, for measurements.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.h"

static std::vector<uint8_t> read(const char *path) {
    std::vector<uint8_t> v;
    if (FILE *f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END);
        v.resize(size_t(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
        std::fclose(f);
    }
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::puts("usage: y8ps model.bin pictures.raw [--count N] [--threads T] [--version plain|compiler|neon] [--repeat R] [--sums file] [--maps file] [--from L] [--to L]");
        return 2;
    }
    int count = 1, threads = 1, repeat = 1, from = 0, to = 1 << 30;
    y8::Version version = y8::NEON;
    const char *out = nullptr, *maps = nullptr;
    for (int i = 3; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!std::strcmp(a, "--count")) count = std::atoi(v);
        else if (!std::strcmp(a, "--threads")) threads = std::atoi(v);
        else if (!std::strcmp(a, "--repeat")) repeat = std::atoi(v);
        else if (!std::strcmp(a, "--sums")) out = v;
        else if (!std::strcmp(a, "--maps")) maps = v;
        else if (!std::strcmp(a, "--from")) from = std::atoi(v);
        else if (!std::strcmp(a, "--to")) to = std::atoi(v);
        else if (!std::strcmp(a, "--version")) version = !std::strcmp(v, "plain") ? y8::PLAIN : !std::strcmp(v, "compiler") ? y8::COMPILER : y8::NEON;
    }
    const std::vector<uint8_t> model = read(argv[1]), x = read(argv[2]);
    y8::Engine e(model.data(), model.size(), threads);
    const size_t bytes = size_t(e.size) * e.size * e.colours;
    if (x.size() < bytes * size_t(count)) { std::puts("cannot read the pictures"); return 2; }
    to = std::min(to, int(e.ops.size()));
    std::vector<int32_t> sums(size_t(count) * e.classes);
    FILE *m = maps ? std::fopen(maps, "wb") : nullptr;
    const auto t = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; r++)
        for (int i = 0; i < count; i++) {
            if (from == 0) e.put_picture(x.data() + size_t(i) * bytes);
            if (!m) e.run(from, to, version);
            else for (int l = from; l < to; l++) {
                e.run(l, l + 1, version);
                std::vector<uint8_t> y(e.map_bytes(l));
                e.get_map(l, y.data());
                std::fwrite(y.data(), 1, y.size(), m);
            }
            if (to == int(e.ops.size())) e.classify(sums.data() + size_t(i) * e.classes);
        }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    if (m) std::fclose(m);
    for (int i = 0; i < count && i < 16; i++) {
        int best = 0;
        for (int k = 1; k < e.classes; k++) if (sums[size_t(i) * e.classes + k] > sums[size_t(i) * e.classes + best]) best = k;
        std::printf("%d ", best);
    }
    std::printf("\n%.3f ms per picture\n", 1e3 * s / repeat / count);
    if (out) {
        FILE *g = std::fopen(out, "wb");
        std::fwrite(sums.data(), 4, sums.size(), g);
        std::fclose(g);
    }
    return 0;
}
