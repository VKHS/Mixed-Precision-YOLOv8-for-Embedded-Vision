"""What the classifier is: the way of a picture, the detector it comes from, and the backbone in detail."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import ALERT, ARRAY, BASE, BITS, DARK, EDGE, FAINT, INK, NOTE, ON_BITS, PAPER, PL, PS, ROOT, SOFT, TICK, TINT, W, Canvas

from y8mix import data
from y8mix.integers import Network, classify, run


def slab(c, x, y, w, h, d, face="#d9e0e7", edge="#8296ab", zorder=3, lw=0.8):
    """A stack of maps: front face w x h, depth d (channels) to the upper right."""
    dx, dy = d * 0.62, d * 0.42
    shade = lambda f: tuple(np.clip(np.array(__import__("matplotlib.colors", fromlist=["x"]).to_rgb(face)) * f, 0, 1))
    c.ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=shade(1.05), ec=edge, lw=lw, zorder=zorder))
    c.ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=shade(0.86), ec=edge, lw=lw, zorder=zorder))
    c.ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=face, ec=edge, lw=lw, zorder=zorder))
    return x + w + dx, y + dy + h / 2


def pictures():
    """One easily recognised test picture of the three sets that may be shown."""
    out = []
    for task, i in (("mnist", 0), ("fashion", 0), ("cifar10", 1)):
        x = data.load(task, "test").x_test[i]
        out.append(np.repeat(x, 3, 2) if x.shape[2] == 1 else x)
    return out


def chip(c, x, y, bits, w=0.52, h=0.24, size=TICK):
    """The precision of a section: weights / activations, each on the colour of its number of bits."""
    for i, b in enumerate(bits):
        c.rect(x + i * w / 2, y, w / 2, h, BITS[b], PAPER, 1.0, zorder=6)
        c.text(x + (i + 0.5) * w / 2, y + h / 2 - 0.005, str(b), size=size, color=ON_BITS[b], bold=True, zorder=7)


def overview():
    c = Canvas(W, 4.9)
    net = Network.load("cifar10_packed")                               # its bits, and its answer for the third picture
    z = classify(net, run(net, pictures()[2][None]))[0] * net.logit
    p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    answer = [(data.CLASSES["cifar10"][k], p[k]) for k in np.argsort(-p)[:3]]
    # processor: picture
    c.frame(0.1, 1.55, 2.0, 3.2, "Processor", "ps", fill=TINT["ps"])
    for (x, y, n), p in zip(((0.28, 3.55, 0.75), (1.17, 3.55, 0.75), (0.62, 2.52, 0.95)), pictures()):
        c.ax.imshow(p, extent=(x, x + n, y, y + n), zorder=4, interpolation="nearest")
        c.rect(x, y, n, n, "none", PAPER, 2.0, zorder=5)
    c.ax.set_xlim(0, c.w), c.ax.set_ylim(0, c.h), c.ax.set_aspect("auto")
    c.lines(1.1, 2.27, ["pictures of 32 × 32", "or 160 × 160 pixels,", "one transfer each"], size=TICK, color=SOFT)
    # logic: backbone
    c.frame(2.55, 1.55, 5.35, 3.2, "Programmable logic: the backbone of YOLOv8n", "pl", fill=TINT["pl"])
    names = [("Conv", 0.62, 1.45, 0.10), ("Conv\nC2f", 0.62, 1.2, 0.16), ("Conv\nC2f", 0.62, 0.95, 0.24), ("Conv\nC2f", 0.62, 0.7, 0.34), ("SPPF", 0.62, 0.7, 0.34)]
    bits, x = net.net.precision(net.precision), 2.78
    for (n, w, h, d), b in zip(names, bits):
        y = 3.2 - h / 2
        ex, ey = slab(c, x, y, w, h, d, "#ffffff", EDGE["pl"])
        c.lines(x + w / 2, 3.2 + (0.09 if "\n" in n else 0.0), n.split("\n"), size=NOTE, bold_first=False, gap=0.2)
        chip(c, x + w / 2 - 0.26, 2.02, b)
        if x > 2.8:
            c.arrow([(px, 3.2), (x - 0.02, 3.2)], color=SOFT)
        px = ex + 0.02
        x += 1.02
    c.text(2.68, 1.78, "bits of the weights / bits of the maps, chosen for every section", size=TICK, color=DARK["bits"], ha="left")
    # processor: classes
    c.frame(8.35, 1.55, 1.55, 3.2, "Processor", "ps", fill=TINT["ps"])
    c.block(8.52, 3.45, 1.21, 0.62, "average", "+ linear layer", kind="ps", fill=PAPER)
    for i, (n, v) in enumerate(answer):
        y = 2.75 - 0.36 * i
        c.text(8.52, y + 0.14, n, size=TICK, ha="left", color=INK if i == 0 else SOFT)
        c.rect(8.52, y - 0.045, 1.2, 0.09, "#d8d0f5", zorder=4)
        c.rect(8.52, y - 0.045, 1.2 * max(v, 0.008), 0.09, PS, zorder=5)
        c.text(9.72, y + 0.14, f"{100 * v:.0f} %" if v > 0.01 else f"{100 * v:.1f} %", size=TICK, ha="right", color=INK if i == 0 else SOFT)
    c.arrow([(2.1, 3.2), (2.74, 3.2)], color=INK, lw=1.8)
    c.arrow([(px, 3.2), (8.33, 3.2)], color=INK, lw=1.8)
    # arithmetic: three interchangeable arrays
    c.text(2.55, 1.2, "Three kinds of arithmetic for the same program:", size=NOTE, ha="left", bold=True)
    cards = [("fixed", "8 bits, two products", "per DSP slice"), ("packed", "4 bits, four products", "per DSP slice"), ("planes", "no multipliers: adders", "for every bit of a weight")]
    for i, (k, a, b) in enumerate(cards):
        x = 2.55 + 1.82 * i
        c.block(x, 0.12, 1.71, 0.86, k, a + "\n" + b, kind=k)
    c.text(0.1, 1.2, "The same integers everywhere:", size=NOTE, ha="left", bold=True)
    c.lines(0.1, 0.87, ["NumPy = C++ and NEON", "= Verilog = HLS C++", "= gates of the bitstream"], size=TICK, color=SOFT, ha="left", gap=0.19)
    c.text(8.1, 0.87, "One control, one memory,", size=TICK, color=SOFT, ha="left")
    c.text(8.1, 0.68, "one driver, one format", size=TICK, color=SOFT, ha="left")
    c.text(8.1, 0.49, "of commands", size=TICK, color=SOFT, ha="left")
    c.save("overview")


def task():
    c = Canvas(W, 5.2)
    sizes = [("P1", 1.5, 0.08), ("P2", 1.22, 0.12), ("P3", 0.98, 0.18), ("P4", 0.76, 0.26), ("P5", 0.56, 0.36)]

    def backbone(y0, label, used):
        x, out = 1.35, []
        c.frame(1.12, y0 - 0.95, 4.45, 1.98, label, "pl", fill=TINT["pl"])
        for n, h, d in sizes:
            h = h * 0.85
            ex, ey = slab(c, x, y0 - 0.12 - h / 2, 0.3, h, d, "#ffffff", EDGE["pl"])
            c.text(x + 0.15, y0 - 0.12, n, size=TICK, bold=n in used, color=INK if n in used else SOFT)
            if out:
                c.arrow([(out[-1][0], y0 - 0.12), (x - 0.01, y0 - 0.12)], color=SOFT, lw=1.1)
            out.append((ex + 0.02, y0 - 0.12, y0 - 0.12 + h / 2 + d * 0.42, x + 0.15 + d * 0.31))
            x += 0.78 + d * 0.4
        return out

    # detector
    y = 3.75
    c.text(0.1, y + 1.27, "Detector (YOLOv8n)", size=BASE, ha="left", bold=True)
    c.text(0.98, y - 0.17, "photograph", size=NOTE, ha="right")
    o = backbone(y - 0.05, "Backbone", ("P3", "P4", "P5"))
    c.arrow([(1.0, y - 0.17), (1.33, y - 0.17)], color=INK)
    c.block(6.1, y - 0.95, 1.25, 1.6, "Neck", "joins maps of\nthree sizes", kind="none")
    c.block(7.65, y - 0.95, 1.05, 1.6, "Head", "a box and\n80 classes\nper cell", kind="none")
    for k, yy in ((2, 0.62), (3, 0.4), (4, -0.17)):
        ex, ym, top, xm = o[k]
        if k < 4:
            c.arrow([(xm + 0.05, top), (xm + 0.05, y + yy), (6.08, y + yy)], color=DARK["pl"], lw=1.3)
        else:
            c.arrow([(ex, ym), (6.08, ym)], color=DARK["pl"], lw=1.3)
    c.arrow([(7.35, y - 0.15), (7.63, y - 0.15)], color=INK)
    c.arrow([(8.7, y - 0.15), (8.98, y - 0.15)], color=INK)
    c.lines(9.45, y + 0.1, ["what, and", "where:", "boxes"], size=NOTE, gap=0.2)
    # classifier
    y = 1.2
    c.text(0.1, y + 1.27, "Classifier (this repository)", size=BASE, ha="left", bold=True)
    c.text(0.98, y - 0.14, "photograph", size=NOTE, ha="right")
    o = backbone(y - 0.02, "The same backbone", ("P5",))
    c.arrow([(1.0, y - 0.14), (1.33, y - 0.14)], color=INK)
    c.block(6.1, y - 0.55, 1.25, 0.8, "Average", "over all cells", kind="ps")
    c.block(7.65, y - 0.55, 1.05, 0.8, "Linear", "one row\nper class", kind="ps")
    c.arrow([(o[4][0], y - 0.14), (6.08, y - 0.14)], color=DARK["pl"], lw=1.3)
    c.arrow([(7.35, y - 0.14), (7.63, y - 0.14)], color=INK)
    c.arrow([(8.7, y - 0.14), (8.98, y - 0.14)], color=INK)
    c.lines(9.45, y - 0.04, ["what:", "one class"], size=NOTE, gap=0.2)
    c.save("task")


def network():
    c = Canvas(W, 6.3)
    # the sections and their sizes in the four networks
    head = ["Conv", "Conv + C2f", "Conv + C2f", "Conv + C2f", "Conv + C2f", "SPPF"]
    layers = ["layer 0", "1, 2", "3, 4", "5, 6", "7, 8", "9"]
    rows = [("MNIST, Fashion-MNIST", ["16² × 16", "8² × 32", "4² × 64", None, None, "4² × 64"]),
            ("CIFAR-10", ["32² × 16", "32² × 32", "16² × 64", "8² × 128", None, "8² × 128"]),
            ("Imagenette", ["80² × 16", "40² × 32", "20² × 64", "10² × 128", "5² × 256", "5² × 256"])]
    x0, dx = 2.15, 1.3
    c.text(0.1, 6.08, "Sections of the backbone", size=BASE, bold=True, ha="left")
    for i, (h, l) in enumerate(zip(head, layers)):
        c.block(x0 + i * dx, 5.35, 1.18, 0.5, h, l, kind="pl", size=NOTE)
        if i:
            c.arrow([(x0 + i * dx - 0.12, 5.6), (x0 + i * dx, 5.6)], color=SOFT, lw=1.1)
    for k, (name, cells) in enumerate(rows):
        y = 4.88 - 0.42 * k
        c.text(0.1, y, name, size=NOTE, ha="left")
        for i, t in enumerate(cells):
            if t:
                c.rect(x0 + i * dx, y - 0.16, 1.18, 0.32, "#ffffff", "#c7d0da", 0.8)
                c.text(x0 + i * dx + 0.59, y, t, size=NOTE)
            elif cells[i - 1]:
                n = next(j for j in range(i, 6) if cells[j])
                c.arrow([(x0 + (i - 1) * dx + 1.2, y), (x0 + n * dx - 0.02, y)], color=SOFT, lw=1.1)
    # the blocks from inside
    y0 = 0.1
    c.frame(0.1, y0, 2.0, 3.35, "Conv", "pl", fill=TINT["pl"])
    for i, (t, s) in enumerate((("3 × 3 convolution", "steps of 1 or 2"), ("normalisation", "a scale and an offset"), ("SiLU", "x · sigmoid(x)"))):
        c.block(0.3, y0 + 2.25 - 0.92 * i, 1.6, 0.6, t, s, kind="none")
        if i < 2:
            c.arrow([(1.1, y0 + 2.25 - 0.92 * i), (1.1, y0 + 1.93 - 0.92 * i)], color=SOFT)
    c.frame(2.3, y0, 4.55, 3.35, "C2f: split, bottlenecks, collect", "pl", fill=TINT["pl"])
    c.block(2.45, y0 + 1.2, 0.72, 0.62, "Conv", "1 × 1", kind="none")
    ys = [y0 + 2.35, y0 + 1.65]
    c.block(3.42, ys[0], 0.52, 0.42, "half", kind="mem", size=TICK, bold=False)
    c.block(3.42, ys[1], 0.52, 0.42, "half", kind="mem", size=TICK, bold=False)
    c.arrow([(3.17, y0 + 1.6), (3.28, y0 + 1.6), (3.28, ys[0] + 0.21), (3.42, ys[0] + 0.21)], color=SOFT, lw=1.1)
    c.arrow([(3.17, y0 + 1.6), (3.28, y0 + 1.6), (3.28, ys[1] + 0.21), (3.42, ys[1] + 0.21)], color=SOFT, lw=1.1)
    c.frame(3.42, y0 + 0.42, 2.1, 1.05, "", "none", fill=PAPER, dashed=True)
    c.text(3.5, y0 + 0.57, "bottleneck, once or twice", size=TICK, color=SOFT, ha="left")
    c.block(3.52, y0 + 0.78, 0.62, 0.52, "Conv", "3 × 3", kind="none", size=TICK)
    c.block(4.3, y0 + 0.78, 0.62, 0.52, "Conv", "3 × 3", kind="none", size=TICK)
    c.arrow([(3.68, ys[1]), (3.68, y0 + 1.3)], color=SOFT, lw=1.1)
    c.arrow([(4.14, y0 + 1.04), (4.3, y0 + 1.04)], color=SOFT, lw=1.1)
    c.arrow([(4.92, y0 + 1.04), (5.1, y0 + 1.04)], color=SOFT, lw=1.1)
    c.text(5.2, y0 + 1.035, "+", size=BASE, bold=True)
    c.ax.add_patch(__import__("matplotlib.patches", fromlist=["x"]).Circle((5.2, y0 + 1.04), 0.1, fc=PAPER, ec=SOFT, lw=1.1, zorder=4))
    c.arrow([(3.94, ys[1] + 0.12), (5.2, ys[1] + 0.12), (5.2, y0 + 1.14)], color=SOFT, lw=1.1)
    c.block(5.65, y0 + 0.92, 0.3, 1.85, "", kind="mem")
    c.text(5.8, y0 + 1.85, "side by side", size=TICK, rotation=90, color=SOFT)
    c.arrow([(3.94, ys[0] + 0.21), (5.65, ys[0] + 0.21)], color=SOFT, lw=1.1)
    c.arrow([(3.94, ys[1] + 0.3), (5.65, ys[1] + 0.3)], color=SOFT, lw=1.1)
    c.arrow([(5.3, y0 + 1.04), (5.65, y0 + 1.04)], color=SOFT, lw=1.1)
    c.block(6.07, y0 + 1.5, 0.67, 0.62, "Conv", "1 × 1", kind="none")
    c.arrow([(5.95, y0 + 1.81), (6.07, y0 + 1.81)], color=SOFT, lw=1.1)
    c.frame(7.05, y0, 2.85, 3.35, "SPPF: see further", "pl", fill=TINT["pl"])
    c.block(7.2, y0 + 1.3, 0.62, 0.62, "Conv", "1 × 1", kind="none", size=TICK)
    for i in range(3):
        yy = y0 + 1.95 - 0.66 * i
        c.block(8.12, yy - 0.2, 0.72, 0.42, "max", "5 × 5", kind="none", size=TICK, gap=0.15)
        if i:
            c.arrow([(8.48, yy + 0.46), (8.48, yy + 0.22)], color=SOFT, lw=1.1)
        c.arrow([(8.84, yy), (9.0, yy)], color=SOFT, lw=1.1)
    c.arrow([(7.82, y0 + 1.61), (7.95, y0 + 1.61), (7.95, y0 + 2.6), (9.0, y0 + 2.6)], color=SOFT, lw=1.1)
    c.arrow([(7.95, y0 + 1.95), (8.12, y0 + 1.95)], color=SOFT, lw=1.1)
    c.block(9.0, y0 + 0.42, 0.2, 2.4, "", kind="mem")
    c.block(9.3, y0 + 1.3, 0.52, 0.62, "Conv", "1 × 1", kind="none", size=TICK)
    c.arrow([(9.2, y0 + 1.61), (9.3, y0 + 1.61)], color=SOFT, lw=1.1)
    c.save("network")


if __name__ == "__main__":
    overview()
    task()
    network()
