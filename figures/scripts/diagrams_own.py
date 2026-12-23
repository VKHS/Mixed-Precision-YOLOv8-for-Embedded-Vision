"""An array of your own: what it has to do, clock by clock (rtl/mx_array_own.v)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import BASE, INK, NOTE, PAPER, SOFT, TICK, W, Canvas

STAGES, STEPS = 4, 3
A, B = ("#d9e7f8", "#1d5fae"), ("#f8dcea", "#9a2f69")                    # two sums, one after the other; not the colours of the arrays


def own():
    c = Canvas(W, 4.75)
    c.text(0.1, 4.55, "What an array has to do, clock by clock", size=BASE, bold=True, ha="left")
    x0, s, h = 1.95, 0.418, 0.36
    at = lambda clock: x0 + (clock + 7) * s
    rows = {"wrow": 3.62, "x": 2.72, "pre": 1.28, "a": 0.52}
    # the grid of clocks
    for k in range(-7, 13):
        c.ax.plot([at(k), at(k)], [0.42, 4.08], color="#e4e4e4", lw=0.7, zorder=0)
    for k in range(-7, 12):
        c.text(at(k) + s / 2, 4.17, str(k), size=TICK, color=SOFT)
    c.text(0.1, 4.17, "clock", size=TICK, color=SOFT, ha="left")

    def label(y, name, *lines):
        c.text(0.1, y + h / 2 + 0.07 * len(lines), name, size=NOTE, bold=True, ha="left")
        c.lines(0.1, y + h / 2 + 0.07 * len(lines) - 0.18, lines, color=SOFT, ha="left", gap=0.155)

    label(rows["wrow"], "wrow", "row of the weights")
    label(rows["x"], "x, valid", "four pixels ×", "eight inputs")
    label(rows["pre"], "pre", "the sums are ready")
    label(rows["a"], "a, phase, run", "four outputs of", "four pixels")
    cell = lambda k, y, t, col, n=1: (c.rect(at(k) + 0.02, y, n * s - 0.04, h, col[0], col[1], 0.9), c.text(at(k) + n * s / 2, y + h / 2, t, size=TICK, color=INK))
    for g, col in enumerate((A, B)):
        for i in range(STEPS):
            cell(STEPS * g + i - 7, rows["wrow"], "AB"[g] + str(i), col)
            cell(STEPS * g + i, rows["x"], "AB"[g] + str(i), col)
        c.text(at(STEPS * g) + s / 2, rows["x"] + h + 0.1, "first", size=TICK, color=col[1], bold=True)
        end = STEPS * g + STEPS - 1
        c.text(at(end) + s / 2, rows["x"] + h + 0.1, "last", size=TICK, color=col[1], bold=True)
        ready = end + STAGES
        cell(ready, rows["pre"], "1", col)
        cell(ready + 1, rows["a"], "0–3", col)
        cell(ready + 2, rows["a"], "4–7", col)
        y = 1.86 + 0.42 * g
        c.arrow([(at(end) + s / 2, rows["x"] - 0.02), (at(end) + s / 2, y), (at(ready) + s / 2, y), (at(ready) + s / 2, rows["pre"] + h + 0.02)], color=col[1], lw=1.6)
        c.text(at(end + 2) + s / 2, y + 0.13, "STAGES clocks", size=TICK, color=col[1], bold=True, box=True)
    # seven clocks from the row to the pixels
    c.arrow([(at(-7) + s / 2, rows["wrow"] - 0.02), (at(-7) + s / 2, rows["x"] + h / 2), (at(0) - 0.02, rows["x"] + h / 2)], color=SOFT, lw=1.4)
    c.text(at(-3.5), rows["x"] + h / 2 + 0.13, "seven clocks: time to read the weights", size=TICK, color=SOFT)
    c.rect(at(-7) - 0.02, 0.92, 3.3, 1.18, PAPER, zorder=1)
    c.lines(at(-7), 1.95, ["Between x and pre everything is yours:", "multipliers, tables, adders, registers.", "Every step has 256 products, eight for each of", "32 sums. The sums over all steps, here three,", "have to be right. Nothing else counts."], size=NOTE, ha="left", gap=0.2)
    c.save("own")


if __name__ == "__main__":
    own()
