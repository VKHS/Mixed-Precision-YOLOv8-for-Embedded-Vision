"""The accelerator: which loops run side by side, the engine, its memory of maps."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import ALERT, BASE, BITS, DARK, EDGE, FAINT, FIXED, INK, NOTE, ON_BITS, PACKED, PAPER, PLANES, SOFT, TICK, TINT, W, Canvas

LOOP = {"inputs": "#2370cd", "outputs": "#b03a7a", "pixels": "#8a5f00"}


def loops():
    c = Canvas(W, 5.2)
    c.text(0.1, 5.0, "A convolution is six loops. Three of them become hardware.", size=BASE, bold=True, ha="left")
    code = [(0, "for every row", None), (1, "for every group of 4 pixels", "pixels"), (2, "for every group of 8, 16 or 32 outputs", "outputs"), (3, "for every row of the kernel", None), (4, "for every column of the kernel", None),
            (5, "for every group of 8 inputs", "inputs")]
    for i, (d, t, k) in enumerate(code):
        y = 4.52 - 0.34 * i
        c.text(0.15 + 0.22 * d, y, t, size=NOTE, ha="left", bold=k is not None, color=LOOP.get(k, SOFT))
    c.block(1.47, 2.12, 3.0, 0.42, "sum [pixel] [output] += x · w", kind="mem", size=NOTE, bold=False)
    # block of products
    ox, oy, s = 6.1, 1.55, 0.27
    dx, dy = 0.17, 0.12
    for o in range(8):
        for i in range(8):
            c.rect(ox + i * s, oy + o * s, s, s, "#ffffff", "#9aa7b5", 0.7)
    for p in range(4):
        for i in range(8):
            c.ax.add_patch(Polygon([(ox + i * s + p * dx, oy + 8 * s + p * dy), (ox + (i + 1) * s + p * dx, oy + 8 * s + p * dy), (ox + (i + 1) * s + (p + 1) * dx, oy + 8 * s + (p + 1) * dy),
                                    (ox + i * s + (p + 1) * dx, oy + 8 * s + (p + 1) * dy)], fc="#edf1f5", ec="#9aa7b5", lw=0.7, zorder=3))
        for o in range(8):
            c.ax.add_patch(Polygon([(ox + 8 * s + p * dx, oy + o * s + p * dy), (ox + 8 * s + (p + 1) * dx, oy + o * s + (p + 1) * dy), (ox + 8 * s + (p + 1) * dx, oy + (o + 1) * s + (p + 1) * dy),
                                    (ox + 8 * s + p * dx, oy + (o + 1) * s + p * dy)], fc="#d5dde5", ec="#9aa7b5", lw=0.7, zorder=3))
    c.arrow([(ox, oy - 0.13), (ox + 8 * s, oy - 0.13)], color=LOOP["inputs"], lw=1.8)
    c.text(ox + 4 * s, oy - 0.3, "8 inputs", size=NOTE, bold=True, color=LOOP["inputs"])
    c.arrow([(ox - 0.13, oy + 8 * s), (ox - 0.13, oy)], color=LOOP["outputs"], lw=1.8)
    c.text(ox - 0.3, oy + 4 * s, "8 outputs", size=NOTE, bold=True, color=LOOP["outputs"], rotation=90)
    c.arrow([(ox + 8 * s + 0.1, oy - 0.07), (ox + 8 * s + 4 * dx + 0.1, oy + 4 * dy - 0.07)], color=LOOP["pixels"], lw=1.8)
    c.text(ox + 8 * s + 0.55, oy + 0.03, "4 pixels", size=NOTE, bold=True, color=LOOP["pixels"], ha="left")
    c.text(ox + 4 * s + 0.3, oy + 8 * s + 0.72, "256 products in every clock", size=NOTE, bold=True)
    # what the copies share
    rows = [("8 inputs", "inputs", "The products go into one sum.", "An adder behind every multiplier: the DSP slices have one."),
            ("8 outputs", "outputs", "They share the pixel.", "Every output needs a weight of its own: 64 weights, 512 bits per clock."),
            ("4 pixels", "pixels", "They share the weights.", "Four pixels per clock from the memory of the maps: 256 bits.")]
    for i, (n, k, a, b) in enumerate(rows):
        y = 0.86 - 0.3 * i
        c.text(0.15, y, n, size=NOTE, bold=True, ha="left", color=LOOP[k])
        c.text(1.2, y, a, size=NOTE, ha="left")
        c.text(3.65, y, b, size=NOTE, ha="left", color=SOFT)
    c.save("loops")


def engine():
    c = Canvas(W, 6.75)
    c.frame(0.1, 0.1, 9.8, 6.1, "", "pl", fill=TINT["pl"])
    b = lambda x, y, w, h, t, s, k="none", **kw: c.block(x, y, w, h, t, s, kind=k, **{"fill": PAPER if k == "none" else None, **kw})
    # control
    b(0.3, 4.88, 1.75, 1.0, "Control", "reads commands:\nload, data, run,\nread, end")
    b(2.75, 4.88, 1.75, 1.0, "Loops", "row, pixels, outputs,\nkernel, inputs:\na step per clock")
    c.arrow([(0.75, 6.42), (0.75, 5.9)], color=INK, lw=2.0)
    c.text(0.3, 6.56, "commands, pixels, weights: 64 bits per clock", size=TICK, color=SOFT, ha="left")
    c.arrow([(1.6, 5.88), (1.6, 6.32), (3.4, 6.32)], color=INK, lw=2.0)
    c.text(3.5, 6.32, "maps and clocks: 64 bits per clock", size=TICK, color=SOFT, ha="left")
    c.arrow([(2.05, 5.38), (2.75, 5.38)], color=INK, label="a layer", off=(0, 0.13))
    # maps
    b(0.3, 2.95, 1.75, 1.2, "Memory of maps", "8 banks × 64 bits,\n128 KB, a read and a\nwrite in every clock", "mem")
    b(2.75, 2.95, 1.75, 1.2, "Window", "picks four pixels,\nputs the border in,\n4 bits to 8 channels")
    c.arrow([(3.62, 4.88), (3.62, 4.52), (1.18, 4.52), (1.18, 4.15)], color=INK, label="8 addresses", at=0.5, off=(0, 0.13))
    c.arrow([(2.05, 3.55), (2.75, 3.55)], color=INK, lw=2.4, label="512", off=(0, 0.13))
    c.arrow([(4.5, 3.55), (5.03, 3.55)], color=INK, lw=2.4, label="256", off=(0, 0.13))
    # array with the weights
    c.frame(5.05, 2.55, 2.5, 3.4, "Array", "none", fill=PAPER, lw=1.4)
    b(5.2, 4.93, 2.2, 0.68, "Weights", "8 lanes × 64 bits, 256 KB", "mem")
    for i, (k, t) in enumerate((("fixed", "128 DSP slices"), ("packed", "128 DSP slices"), ("planes", "256 adder trees"))):
        c.block(5.2, 4.15 - 0.6 * i, 2.2, 0.5, "", "", kind=k)
        c.text(5.3, 4.4 - 0.6 * i, k, size=NOTE, bold=True, ha="left", color=DARK[k])
        c.text(7.3, 4.4 - 0.6 * i, t, size=TICK, color=SOFT, ha="right")
    c.arrow([(6.3, 4.93), (6.3, 4.65)], color=INK, lw=2.4)
    c.text(6.45, 4.79, "512", size=TICK, color=SOFT, ha="left")
    c.text(6.3, 2.74, "one of the three, by synthesis", size=TICK, color=SOFT)
    # lanes
    c.arrow([(7.55, 3.55), (8.2, 3.55)], color=INK, lw=2.4, label="16 × 25", off=(0, 0.14))
    b(8.22, 2.95, 1.53, 1.2, "16 lanes", "+ b, × m, >> s:\nposition 0 … 1,023,\n16 DSP slices")
    b(8.22, 1.25, 1.53, 0.95, "SiLU tables", "8 memories, two\nreads each", "bits")
    c.arrow([(8.98, 2.95), (8.98, 2.2)], color=INK, lw=2.0)
    c.text(9.07, 2.57, "16 × 10", size=TICK, color=SOFT, ha="left")
    b(5.8, 1.25, 1.75, 0.95, "Bottleneck", "adds the input of the\nblock, 0 … 255 or 15")
    c.arrow([(8.22, 1.72), (7.55, 1.72)], color=INK, lw=2.0, label="16 × 8", off=(0, 0.13))
    b(3.35, 1.25, 1.75, 0.95, "Words", "collects 8 or 16\nchannels of 4 pixels")
    c.arrow([(5.8, 1.72), (5.1, 1.72)], color=INK, lw=2.0)
    c.arrow([(3.35, 1.72), (0.75, 1.72), (0.75, 2.95)], color=INK, lw=2.4)
    c.text(1.9, 1.86, "four words of 64 bits", size=TICK, color=SOFT)
    # maximum and skip
    b(3.35, 0.28, 1.75, 0.62, "Maximum", "5 × 5, for SPPF")
    c.arrow([(3.02, 2.95), (3.02, 0.59), (3.35, 0.59)], color=SOFT)
    c.arrow([(4.22, 0.9), (4.22, 1.25)], color=SOFT)
    c.arrow([(4.2, 2.95), (4.2, 2.42), (6.67, 2.42), (6.67, 2.2)], color=SOFT)
    c.text(5.45, 2.3, "input of the block", size=TICK, color=SOFT)
    c.text(5.4, 0.72, "A step enters the array in every clock. Its result is written", size=TICK, color=SOFT, ha="left")
    c.text(5.4, 0.52, "about 34 clocks later; meanwhile the next steps follow.", size=TICK, color=SOFT, ha="left")
    c.save("engine")


def memory():
    c = Canvas(W, 5.35)
    c.text(0.1, 5.15, "Neighbouring pixels live in different banks", size=BASE, bold=True, ha="left")
    s, x0, y0 = 0.3, 0.35, 2.92
    ramp = ["#dbe6f2", "#c2d5ea", "#a9c4e2", "#90b3da", "#f0f0f0", "#e4e4e4", "#d8d8d8", "#cccccc"]
    for r in range(6):
        for q in range(12):
            c.rect(x0 + q * s, y0 + (5 - r) * s, s, s, ramp[q % 8], PAPER, 0.8)
            c.text(x0 + (q + 0.5) * s, y0 + (5.5 - r) * s, str(q % 8), size=TICK, color=SOFT)
    c.text(x0 + 6 * s, y0 + 6 * s + 0.15, "a map, seen from above: bank = column modulo 8", size=TICK, color=SOFT)
    # the four pixels of a step for kernel column 0: columns 3 to 6
    c.rect(x0 + 3 * s, y0 + 2 * s, 4 * s, s, "none", ALERT, 2.2, zorder=6)
    c.text(x0 + 5 * s, y0 - 0.17, "four pixels of a step: four different banks, one clock", size=TICK, color="#a82324")
    # banks and words
    X = 4.75
    c.text(X, 5.15, "A pixel is a row of words, a layer is a view", size=BASE, bold=True, ha="left")
    parts = [("first half", "#ffffff", 2), ("second half", "#ffffff", 2), ("bottleneck", "#ffffff", 2)]
    cw, yy = 0.72, 3.62
    names = ["0–7", "8–15", "16–23", "24–31", "32–39", "40–47"]
    for i, n in enumerate(names):
        c.rect(X + i * cw, yy, cw * 0.94, 0.5, TINT["mem"], EDGE["mem"], 1.0)
        c.text(X + (i + 0.47) * cw, yy + 0.25, n, size=TICK)
    c.text(X, yy + 0.92, "one pixel of the collecting buffer in the first C2f: 48 channels, 6 words", size=TICK, color=SOFT, ha="left")
    c.text(X, yy + 0.68, "channels", size=TICK, color=SOFT, ha="left")

    def view(y, a, n, text, col, up=False):
        x1, x2 = X + a * cw, X + (a + n) * cw - 0.06 * cw
        c.ax.plot([x1, x1, x2, x2], [y + 0.1, y, y, y + 0.1], color=col, lw=2.0, zorder=5, solid_joinstyle="miter")
        c.text((x1 + x2) / 2, y - 0.13, text, size=TICK, color=col if col != SOFT else INK)

    view(3.42, 0, 4, "first 1 × 1 convolution writes 32", DARK["fixed"])
    view(3.42, 4, 2, "bottleneck writes 16", DARK["packed"])
    view(2.98, 2, 2, "bottleneck reads 16", DARK["packed"])
    view(2.54, 0, 6, "last 1 × 1 convolution reads 48", DARK["planes"])
    # consequences
    c.frame(0.1, 0.1, 9.8, 1.95, "What this saves", "pl", fill=TINT["pl"])
    items = [("Split and concatenation", "cost nothing: no map is", "ever copied. A command", "says at which word a layer", "starts, and how many words", "a pixel has."),
             ("Strides", "every bank gets its own", "address, so steps of two", "read four pixels per clock", "as well."),
             ("Four bits", "a word holds 16 channels:", "half the memory, half the", "transfers, and additions", "with the bottleneck take", "half the clocks."),
             ("Room", "a result may overwrite its", "source while it is read, as", "long as the rows stay ahead.", "The addresses are found", "by a small search.")]
    for i, (t, *l) in enumerate(items):
        x = 0.3 + 2.42 * i
        c.text(x, 1.55, t, size=NOTE, bold=True, ha="left", color=DARK["pl"])
        c.lines(x, 1.31, l, size=TICK, color=INK, ha="left", gap=0.19)
    c.save("memory")


if __name__ == "__main__":
    loops()
    engine()
    memory()
