"""The processor engine: how two cores share a layer, and what the innermost loop does with eight and with four bits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import BASE, BITS, DARK, EDGE, FAINT, INK, NOTE, PAPER, PS, SOFT, TICK, TINT, W, Canvas, load

CORE = {0: "#7b5cf0", 1: "#b9a8f8"}


def ps_engine():
    c = Canvas(W, 4.4)
    c.text(0.1, 4.2, "One layer on two cores", size=BASE, bold=True, ha="left")
    # result map: rows
    n, s, x0, y0 = 16, 0.165, 0.35, 0.95
    for r in range(n):
        for q in range(n):
            c.rect(x0 + q * s, y0 + (n - 1 - r) * s, s, s, CORE[0] if r < n // 2 else CORE[1], PAPER, 0.7)
    c.text(x0 + n * s / 2, y0 + n * s + 0.17, "rows of the result", size=NOTE)
    c.text(x0 + n * s / 2, y0 + 0.75 * n * s, "core 0", size=BASE, bold=True, color=PAPER)
    c.text(x0 + n * s / 2, y0 + 0.25 * n * s, "core 1", size=BASE, bold=True, color=INK)
    c.rect(x0 + 11 * s, y0 + 14 * s, 2 * s, s, "#191919", PAPER, 0.7, zorder=5)
    c.lines(x0 + n * s / 2, 0.72, ["two neighbouring pixels", "at the same time"], size=TICK, color=SOFT, gap=0.18)
    c.arrow([(x0 + 13 * s, y0 + 14.5 * s), (3.55, y0 + 14.5 * s)], color=INK)
    # three lines
    c.frame(3.57, 0.25, 6.33, 3.72, "What a core does for a row", "ps", fill=TINT["ps"])
    c.block(3.75, 2.62, 1.75, 0.92, "Three lines", "of the source, with a\nborder, side by side", kind="ps", fill=PAPER)
    c.block(3.75, 1.42, 1.75, 0.92, "Four filters", "weights in the order\nin which they are read", kind="ps", fill=PAPER)
    c.block(5.95, 1.92, 1.6, 1.12, "NEON loop", "2 pixels × 4 filters\n= 8 sums", kind="ps", fill=PS, color=PAPER)
    c.block(8.0, 2.62, 1.75, 0.92, "Position", "(a + b) m >> s\nfor four sums at once", kind="ps", fill=PAPER)
    c.block(8.0, 1.42, 1.75, 0.92, "Table", "SiLU and rounding,\none look-up per value", kind="ps", fill=PAPER)
    c.arrow([(5.5, 3.08), (5.72, 3.08), (5.72, 2.68), (5.95, 2.68)], color=INK)
    c.arrow([(5.5, 1.88), (5.72, 1.88), (5.72, 2.28), (5.95, 2.28)], color=INK)
    c.arrow([(7.55, 2.48), (7.78, 2.48), (7.78, 3.08), (8.0, 3.08)], color=INK)
    c.arrow([(8.87, 2.62), (8.87, 2.34)], color=INK)
    c.text(3.75, 1.12, "Where the numbers wait:", size=TICK, bold=True, ha="left", color=DARK["ps"])
    for i, (a, b) in enumerate((("level 1, 32 KB per core", "lines, four filters, table"), ("level 2, 512 KB", "maps and weights of the layer"), ("DRAM", "everything else"))):
        c.block(3.75 + 2.04 * i, 0.4, 1.92, 0.56, "", f"{a}\n{b}", kind="mem", bold=False)
    c.save("ps_engine")


def neon():
    code = load("ps_profile")["inner_loop"]
    kinds = [("vld", "load", "#a5a5a5"), ("vmull", "multiply", "#7b5cf0"), ("vmlal", "multiply and add", "#4a30b8"), ("vpadal", "fold 16 bits into 32", "#c4548f"), ("", "count, address", "#dcdcdc")]
    kind = lambda t: next(k for k, (p, _, _) in enumerate(kinds) if t.startswith(p))
    loops = {b: code[b][next(i for i, t in enumerate(code[b]) if t.startswith("vld")):] for b in ("8", "4")}
    c = Canvas(W, 5.5)
    c.text(0.1, 5.3, "The innermost loop: 16 inputs of two pixels, four filters, 128 products", size=BASE, bold=True, ha="left")
    x0, w = 0.1, 0.268
    for i, (bits, y) in enumerate((("8", 4.28), ("4", 3.32))):
        l = loops[bits]
        neon_ = sum(kind(t) < 4 for t in l)
        c.text(x0, y + 0.55, f"weights of {'eight' if bits == '8' else 'four'} bits", size=NOTE, bold=True, ha="left", color=DARK["bits"])
        c.text(x0 + 1.85, y + 0.55, f"{neon_} NEON instructions, {128 / neon_:.1f} products per instruction", size=NOTE, ha="left", color=SOFT)
        for k, t in enumerate(l):
            c.rect(x0 + k * w, y, w * 0.9, 0.36, kinds[kind(t)][2])
    x = x0
    for p, t, col in kinds:
        c.rect(x, 2.88, 0.17, 0.17, col)
        c.text(x + 0.25, 2.965, t, size=TICK, ha="left", color=SOFT)
        x += 0.42 + 0.082 * len(t)
    # why the folds disappear
    c.text(0.1, 2.42, "How many products fit into a sum of 16 bits?", size=BASE, bold=True, ha="left")
    full = 32768
    rows = [("8 bits × 8 bits", 127 * 128, 2, BITS[8]), ("4 bits × 8 bits", 7 * 128, 36, BITS[4]), ("4 bits × 4 bits", 7 * 15, 312, BITS[2])]
    X, L = 1.45, 6.1
    for i, (t, one, n, col) in enumerate(rows):
        y = 1.82 - 0.56 * i
        c.text(X - 0.12, y + 0.14, t, size=NOTE, ha="right")
        c.rect(X, y, L, 0.28, "#f3f3f3", "#cfcfcf", 0.8)
        c.rect(X, y, L * one * n / full, 0.28, col, zorder=4)
        if n <= 36:
            for k in range(1, n):
                c.ax.plot([X + L * one * k / full] * 2, [y, y + 0.28], color=PAPER, lw=0.9, zorder=5)
        c.text(X + L + 0.12, y + 0.14, f"{n} products, then a fold", size=NOTE, ha="left")
    c.text(X, 0.42, "0", size=TICK, color=SOFT, ha="left")
    c.text(X + L, 0.42, "2¹⁵", size=TICK, color=SOFT, ha="right")
    c.text(0.1, 0.16, "With four bits the folds leave the loop. A third of the instructions goes; the loads stay.", size=NOTE, color=SOFT, ha="left")
    c.save("neon")


if __name__ == "__main__":
    ps_engine()
    neon()
