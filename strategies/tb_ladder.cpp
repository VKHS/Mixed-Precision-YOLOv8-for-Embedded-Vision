// Fills the memories of strategies/ladder.v, starts it, writes all sums to a file and prints the clocks.
//   tb_ladder input.bin output.bin       input: zero, bytes of a map word, bytes of a weight row, banks, words per bank, weight rows; then the bytes
#include <cstdint>
#include <cstdio>
#include <vector>

#include "Vladder.h"
#include "verilated.h"
double sc_time_stamp() { return 0; }

template <class T> static void put(T &port, const uint8_t *from, int bytes) {
    for (int i = 0; i < bytes; i++) reinterpret_cast<uint8_t *>(&port)[i] = from[i];
}

int main(int argc, char **argv) {
    std::vector<uint8_t> file;
    FILE *f = std::fopen(argv[1], "rb");
    for (int c; (c = std::fgetc(f)) != EOF;) file.push_back(uint8_t(c));
    std::fclose(f);
    const int32_t *h = reinterpret_cast<const int32_t *>(file.data());
    const int zero = h[0], xb = h[1], wb = h[2], banks = h[3], words = h[4], rows = h[5];
    const uint8_t *p = file.data() + 24;
    auto *top = new Vladder;
    auto tick = [&] { top->clk = 0; top->eval(); top->clk = 1; top->eval(); };
    top->zero = zero, top->start = 0, top->rst = 1, top->we_w = 0, top->we_x = 0;
    for (int i = 0; i < 10; i++) tick();
    top->rst = 0;
    for (int b = 0; b < banks; b++)
        for (int a = 0; a < words; a++, p += xb) { put(top->data, p, xb); top->addr = a; top->we_x = 1 << b; tick(); }
    top->we_x = 0, top->we_w = 1;
    for (int a = 0; a < rows; a++, p += wb) { put(top->data, p, wb); top->addr = a; tick(); }
    top->we_w = 0, top->start = 1;
    tick();
    top->start = 0;
    long clocks = 0, end = 0, idle = 0;
    f = std::fopen(argv[2], "wb");
    while (idle < 20) {
        tick();
        clocks++;
        idle = top->busy || top->valid ? 0 : idle + 1;
        if (top->valid) { std::fwrite(&top->sums, 1, sizeof top->sums, f); end = clocks; }
    }
    std::fclose(f);
    std::printf("%ld\n", end);
}
