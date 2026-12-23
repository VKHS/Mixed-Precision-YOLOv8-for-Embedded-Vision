"""The arithmetic: one number on its way, what a word holds, packed products, planes of bits."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import ALERT, ARRAY, BASE, BITS, DARK, EDGE, FAINT, GRID, INK, NOTE, ON_BITS, PACKED, PAPER, PL, PLANES, PS, ROOT, SOFT, TICK, TINT, W, Canvas

from y8mix import data
from y8mix.integers import Network, convolve, run


def example(name="mnist_w8a8", layer="2.m.0.cv2"):
    """The numbers of one output of a real network for a real picture."""
    net = Network.load(name)
    x = data.load(net.task, "test").x_test[:1]
    trace = {}
    run(net, x, trace)
    o = next(o for o in net.ops if o.name == layer)
    before = trace["2.m.0.cv1"]
    c = net.conv[layer]
    a = convolve(before, c.w, o.stride, net.zero(o.src))[0]
    t = np.clip((a + c.b) * c.m.astype(np.int64) >> c.s, 0, 1023)
    y = net.tables[o.dst.scale][t]
    y0, x0, ch = 3, 3, int(np.argmax(np.where((t[3, 3] > 200) & (t[3, 3] < 900), y[3, 3].astype(int), -1)))
    skip = trace["2.cv1"][0][y0, x0, o.skip_at + ch]
    z = net.zero(o.dst)
    out = trace[layer][0][y0, x0, ch]
    assert out == np.clip(int(y[y0, x0, ch]) + int(skip) - z, 0, 255)
    return dict(a=int(a[y0, x0, ch]), b=int(c.b[ch]), m=int(c.m[ch]), s=int(c.s[ch]), t=int(t[y0, x0, ch]), y=int(y[y0, x0, ch]), skip=int(skip), z=int(z), out=int(out), n=o.c1 * o.k * o.k)


def integers():
    e = example()
    c = Canvas(W, 5.75)
    n = lambda v: f"{v:,}".replace("-", "−")
    y, h = 4.15, 0.78
    c.text(0.1, 5.55, "One output of a layer, from left to right", size=BASE, ha="left", bold=True)
    xs = [0.1, 1.62, 2.86, 4.1, 5.34, 6.72, 8.1]
    steps = [("sum of products", "weight × input", "25 bits", f"{e['n']} products:\n{n(e['a'])}"), ("+ b", "offset", "25 bits", f"{n(e['b'])}\n→ {n(e['a'] + e['b'])}"),
             ("× m", "factor", "17 bits", f"{n(e['m'])}\n→ {n((e['a'] + e['b']) * e['m'])}"), (">> s", "shift", "13 … 28", f"{e['s']}\n→ {n((e['a'] + e['b']) * e['m'] >> e['s'])}"),
             ("limit", "0 … 1,023", "10 bits", f"position\n{e['t']}"), ("table", "SiLU, rounding", "8 or 4 bits", f"code\n{e['y']}"), ("+ x′ − z", "after a bottleneck", "8 or 4 bits", f"+ {e['skip']} − {e['z']}\n→ {e['out']}")]
    ws = [1.36, 1.08, 1.08, 1.08, 1.22, 1.22, 1.72]
    for i, ((t, s, bits, ex), x, w) in enumerate(zip(steps, xs, ws)):
        kind = "none" if i not in (5, 6) else "bits" if i == 5 else "none"
        c.block(x, y, w, h, t, s, kind=kind, size=NOTE, dashed=i == 6)
        c.text(x + w / 2, y + h + 0.17, bits, size=TICK, color=SOFT)
        c.lines(x + w / 2, y - 0.2, ex.split("\n"), size=TICK, color=DARK["bits"], gap=0.19)
        if i:
            c.arrow([(xs[i - 1] + ws[i - 1], y + h / 2), (x, y + h / 2)], color=INK)
    c.text(0.1, 3.5, "Numbers in colour: one output of the second bottleneck convolution, MNIST network with eight bits, first test picture", size=TICK, color=DARK["bits"], ha="left")
    # the tables of two real networks
    for k, (name, bits) in enumerate((("mnist_w8a8", 8), ("mnist_w4a4", 4))):
        net = Network.load(name)
        scale = "2.y"
        scale = next(o.dst.scale for o in net.ops if o.name == "2.m.0.cv2")
        step, z, b = net.maps[scale]
        table = net.tables[scale]
        ax = c.fig.add_axes([0.075 + 0.5 * k, 0.095, 0.395, 0.375])
        ax.step(np.arange(1024), table.astype(int), where="mid", color=BITS[bits], lw=1.6)
        ax.axhline(z, color=FAINT, lw=0.8, ls=(0, (4, 3)))
        ax.text(1015, z + (2 ** bits - 1) * 0.025, f"z = {z}: the code of 0", fontsize=TICK, color=SOFT, ha="right", va="bottom")
        ax.set_xlim(-10, 1033)
        ax.set_ylim(-(2 ** bits) * 0.03, 2 ** bits * 1.03)
        ax.set_xticks([0, 256, 512, 768, 1023])
        ax.set_yticks([0, 64, 128, 192, 255] if bits == 8 else [0, 4, 8, 12, 15])
        ax.set_xlabel("position in the table")
        ax.set_ylabel("code")
        ax.set_title(f"The table with {'eight' if bits == 8 else 'four'} bits: {len(np.unique(table))} different codes", fontsize=NOTE, pad=6)
    c.save("integers")


def words():
    c = Canvas(W, 4.55)
    x0, w = 2.55, 5.1
    bit = w / 64

    def bar(y, bits, label, note, h=0.42):
        n = 64 // bits
        for i in range(n):
            c.rect(x0 + i * bits * bit, y, bits * bit, h, BITS[bits], PAPER, 1.1)
            if bits > 2:
                c.text(x0 + (i + 0.5) * bits * bit, y + h / 2, str(i), size=TICK, color=ON_BITS[bits])
        c.text(x0 - 0.15, y + h / 2, label, size=NOTE, ha="right")
        c.text(x0 + w + 0.15, y + h / 2, note, size=NOTE, ha="left")

    c.text(0.1, 4.35, "One word of the weights: 64 bits for one input channel, a new one in every clock", size=BASE, bold=True, ha="left")
    bar(3.68, 8, "weights of 8 bits", "8 outputs at once")
    bar(3.12, 4, "weights of 4 bits", "16 outputs at once")
    bar(2.56, 2, "weights of 2 bits", "32 outputs at once")
    c.text(0.1, 2.02, "One word of a map: one pixel", size=BASE, bold=True, ha="left")
    bar(1.38, 8, "codes of 8 bits", "8 channels")
    bar(0.82, 4, "codes of 4 bits", "16 channels")
    c.text(0.1, 0.32, "The wires and the memories stay the same. Fewer bits per number mean more numbers per clock, and half or a quarter of the memory.", size=NOTE, color=SOFT, ha="left")
    c.save("words")


def packing():
    c = Canvas(W, 6.1)

    def ruler(x, y, bits, fields, h=0.3, unit=0.14, label="", zero=True):
        """A register, bit 0 on the right. fields: (lowest bit, bits, text, colour, text colour)."""
        w = bits * unit
        c.rect(x, y, w, h, "#f7f7f7", FAINT, 0.9, zorder=3)
        for b in range(1, bits):
            c.ax.plot([x + b * unit] * 2, [y, y + 0.05], color="#d0d0d0", lw=0.5, zorder=4)
        for at, n, t, f, tc in fields:
            c.rect(x + (bits - at - n) * unit, y, n * unit, h, f, PAPER, 1.0, zorder=5)
            if t:
                c.text(x + (bits - at - n / 2) * unit, y + h / 2 - 0.005, t, size=TICK, color=tc, bold=True)
        if label:
            c.text(x - 0.1, y + h / 2, label, size=NOTE, ha="right")
        return w

    def ticks(x, y, bits, at, unit=0.14):
        for b in at:
            c.text(x + (bits - b - 0.5) * unit, y - 0.1, str(b), size=TICK, color=SOFT)

    a, b, b2 = "#5b7fb0", "#93b0d6", PACKED
    # two products
    c.frame(0.1, 3.32, 9.8, 2.68, "Two products in one slice: two pixels, one weight of up to eight bits", "fixed", fill=PAPER)
    y = 5.2
    ruler(1.25, y, 25, [(16, 8, "x₁", BITS[8], PAPER), (0, 8, "x₀", BITS[8], PAPER)], label="25 bits")
    c.text(4.975, y + 0.15, "×", size=BASE + 4)
    ruler(5.2, y, 18, [(0, 8, "w", PL, PAPER), (8, 10, "sign", "#c6cfd9", INK)])
    c.text(7.82, y + 0.15, "18 bits", size=NOTE, ha="left")
    ticks(1.25, y, 25, [0, 8, 16, 24])
    ticks(5.2, y, 18, [0, 8, 17])
    c.text(0.3, 4.72, "The slice adds what comes from the slice above. After eight slices:", size=TICK, color=SOFT, ha="left")
    ruler(1.25, 4.2, 48, [(16, 19, "Σ x₁ w   (19 bits)", "#8a96a5", PAPER), (0, 16, "Σ x₀ w   (lower 16 bits)", PL, PAPER)], label="48 bits")
    ticks(1.25, 4.2, 48, [0, 16, 34, 47])
    c.text(0.3, 3.72, "The lower sum has 19 bits in a field of 16 and reaches into the upper one. Its overlap is known as soon as the upper sum is known modulo 8:", size=TICK, color=SOFT, ha="left")
    c.text(0.3, 3.52, "three bits, computed once more beside the slice in a few look-up tables. Then both sums are exact.", size=TICK, color=SOFT, ha="left")
    # four products
    c.frame(0.1, 0.1, 9.8, 3.02, "Four products in the same slice: two pixels, two weights, four bits each", "packed", fill=PAPER)
    y = 2.32
    ruler(1.25, y, 25, [(20, 4, "x₁", BITS[4], PAPER), (0, 4, "x₀", BITS[4], PAPER)], label="25 bits")
    c.text(4.975, y + 0.15, "×", size=BASE + 4)
    ruler(5.2, y, 18, [(10, 4, "w₁", PACKED, PAPER), (0, 4, "w₀", "#b8460f", PAPER)])
    c.text(7.82, y + 0.15, "18 bits", size=NOTE, ha="left")
    ticks(1.25, y, 25, [0, 20, 24])
    ticks(5.2, y, 18, [0, 10, 17])
    c.text(0.3, 1.84, "x₀, x₁: codes from 0 to 15. w₀, w₁: −7 to 7. After eight slices:", size=TICK, color=SOFT, ha="left")
    ruler(1.25, 1.32, 48, [(30, 12, "Σ x₁ w₁", "#f7a273", INK), (20, 10, "Σ x₁ w₀", "#dc7f52", PAPER), (10, 10, "Σ x₀ w₁", PACKED, PAPER), (0, 10, "Σ x₀ w₀", "#b8460f", PAPER)], label="48 bits")
    ticks(1.25, 1.32, 48, [0, 10, 20, 30, 41, 47])
    c.text(0.3, 0.82, "No sum is larger than 8 × 15 × 7 = 840, so a field can lack at most one: the one that a negative sum below has borrowed. Whether it does is told", size=TICK, color=SOFT, ha="left")
    c.text(0.3, 0.62, "by the lowest bit of the field, compared with the parity of the products, one exclusive-or per slice. The four sums are exact as well.", size=TICK, color=SOFT, ha="left")
    c.text(0.3, 0.3, "128 slices: 256 products per clock above, 512 below.", size=NOTE, ha="left", bold=True)
    c.save("packing")


def planes():
    up = 1.95                                          # room for the third part
    c = Canvas(W, 5.3 + up)
    x = [3, 12, 0, 7, 15, 1, 9, 4]
    w = [5, -3, 2, -6, 1, 7, -1, 4]
    bits = [[(v & 15) >> b & 1 for b in (3, 2, 1, 0)] for v in w]
    col = [sum(p * q[k] for p, q in zip(x, bits)) for k in range(4)]
    total = -8 * col[0] + 4 * col[1] + 2 * col[2] + col[3]
    assert total == sum(p * q for p, q in zip(x, w))
    minus = lambda v: str(v).replace("-", "−")
    c.text(0.1, 5.1 + up, "Eight products without a multiplier, weights of four bits", size=BASE, bold=True, ha="left")
    y0, dy = 4.35 + up, 0.3
    c.text(0.55, y0 + 0.34, "input x", size=NOTE)
    c.text(1.6, y0 + 0.34, "weight w", size=NOTE)
    for k, t in enumerate(("−8", "4", "2", "1")):
        c.text(2.92 + 0.62 * k, y0 + 0.34, t, size=NOTE, bold=True, color=DARK["planes"])
    for i in range(8):
        y = y0 - dy * i
        c.rect(0.3, y - 0.12, 0.5, 0.24, BITS[4])
        c.text(0.55, y, str(x[i]), size=TICK, color=PAPER, bold=True)
        c.text(1.6, y, minus(w[i]), size=NOTE)
        c.text(2.3, y, "=", size=NOTE, color=SOFT)
        for k in range(4):
            on = bits[i][k]
            c.rect(2.72 + 0.62 * k, y - 0.12, 0.4, 0.24, PLANES if on else "#f1f1f1", "#cfcfcf" if not on else PLANES, 0.8)
            c.text(2.92 + 0.62 * k, y, str(x[i]) if on else "0", size=TICK, color=PAPER if on else FAINT, bold=bool(on))
    yb = y0 - dy * 7 - 0.12
    for k in range(4):
        xx = 2.92 + 0.62 * k
        c.ax.add_patch(Polygon([(xx - 0.24, yb - 0.08), (xx + 0.24, yb - 0.08), (xx + 0.1, yb - 0.42), (xx - 0.1, yb - 0.42)], fc=TINT["planes"], ec=PLANES, lw=1.1, zorder=4))
        c.text(xx, yb - 0.25, "+", size=NOTE, bold=True, color=DARK["planes"])
        c.arrow([(xx, yb - 0.42), (xx, yb - 0.62)], color=SOFT)
        c.text(xx, yb - 0.74, str(col[k]), size=NOTE, bold=True)
    c.text(2.5, yb - 0.25, "adder trees", size=TICK, color=SOFT, ha="right")
    c.text(0.3, yb - 1.1, f"−8 × {col[0]} + 4 × {col[1]} + 2 × {col[2]} + {col[3]} = {minus(total)}  = Σ x w", size=NOTE, ha="left", bold=True)
    c.lines(0.3, yb - 1.42, ["Multiplying by a power of two is a shift, and a shift is only wires.", "Every column of bits has its own adder tree."], size=TICK, color=SOFT, ha="left", gap=0.2)
    # the 64 columns
    X = 5.65
    c.text(X, 5.1 + up, "64 trees per pixel, put together in three ways", size=BASE, bold=True, ha="left")
    unit = 4.2 / 64
    for r, (b, t, s) in enumerate(((8, "weights of 8 bits", "8 outputs"), (4, "weights of 4 bits", "16 outputs"), (2, "weights of 2 bits", "32 outputs"))):
        y = 3.9 + up - 1.25 * r
        c.text(X, y + 0.72, t, size=NOTE, ha="left", bold=True, color=DARK["bits"])
        c.text(X + 4.2, y + 0.72, s + " per clock", size=NOTE, ha="right")
        for i in range(64):
            c.rect(X + i * unit, y + 0.32, unit * 0.78, 0.22, PLANES)
        for g in range(64 // b):
            x1, x2 = X + g * b * unit, X + (g + 1) * b * unit - 0.22 * unit
            c.ax.plot([x1, x1, x2, x2], [y + 0.28, y + 0.2, y + 0.2, y + 0.28], color=BITS[b], lw=1.3, zorder=4, solid_joinstyle="miter")
            c.rect((x1 + x2) / 2 - min(0.2, b * unit * 0.36), y - 0.02, 2 * min(0.2, b * unit * 0.36), 0.16, BITS[b])
    c.lines(X, 0.95 + up, ["The inputs may have eight bits in every mode: only the", "bits of the weights cost trees. With 64 trees for each of", "four pixels: 256, 512 or 1,024 products per clock."], size=TICK, color=SOFT, ha="left", gap=0.2)
    # one tree: the sums of neighbouring inputs are shared, two bits of the weights choose
    c.text(0.1, 1.72, "One tree needs three adders, because the sums of pairs exist once for all 64: the column of the 4", size=BASE, bold=True, ha="left")
    column, chosen = [q[1] for q in bits], []
    for i in range(4):
        u, v, s0, s1 = x[2 * i], x[2 * i + 1], column[2 * i], column[2 * i + 1]
        X0, pick = 0.3 + 1.62 * i, 2 * s1 + s0
        c.text(X0 + 0.62, 1.36, f"bits {s0} {s1}", size=NOTE, bold=True, color=DARK["planes"])
        for k, t in enumerate(("0", str(u), str(v), str(u + v))):
            on = k == pick
            c.rect(X0 + 0.32 * k, 1.0, 0.28, 0.22, PLANES if on else "#f1f1f1", PLANES if on else "#cfcfcf", 0.8)
            c.text(X0 + 0.32 * k + 0.14, 1.11, t, size=TICK, color=PAPER if on else FAINT, bold=on)
        chosen.append((0, u, v, u + v)[pick])
    assert sum(chosen) == col[1]
    mid = [0.3 + 1.62 * i + 0.62 for i in range(4)]
    c.lines(0.3 + 1.62 * 4 + 0.05, 1.3, ["0, a, b or a + b: the four numbers", "from which two bits choose. One", "look-up table per bit does it."], size=TICK, color=SOFT, ha="left", gap=0.2)
    for j, (l, r) in enumerate(((0, 1), (2, 3))):
        m = (mid[l] + mid[r]) / 2
        for q in (l, r):
            c.arrow([(mid[q], 0.98), (mid[q], 0.62), (m + (-0.14 if q == l else 0.14), 0.62)], color=SOFT)
        c.ax.add_patch(Circle((m, 0.62), 0.13, fc=TINT["planes"], ec=PLANES, lw=1.1, zorder=5))
        c.text(m, 0.62, "+", size=NOTE, bold=True, color=DARK["planes"])
        c.text(m, 0.84, str(chosen[l] + chosen[r]), size=TICK, color=SOFT)
    m = [(mid[0] + mid[1]) / 2, (mid[2] + mid[3]) / 2]
    e = sum(m) / 2
    for q, d in zip(m, (-0.14, 0.14)):
        c.arrow([(q, 0.49), (q, 0.24), (e + d, 0.24)], color=SOFT)
    c.ax.add_patch(Circle((e, 0.24), 0.13, fc=TINT["planes"], ec=PLANES, lw=1.1, zorder=5))
    c.text(e, 0.24, "+", size=NOTE, bold=True, color=DARK["planes"])
    c.text(e, 0.46, str(sum(chosen)), size=NOTE, bold=True)
    c.save("planes")


if __name__ == "__main__":
    integers()
    words()
    packing()
    planes()
