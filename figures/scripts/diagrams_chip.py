"""The placed designs: where every look-up table, flip-flop, memory and DSP slice sits on the XC7Z020.

    python figures/scripts/diagrams_chip.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from style import *

PART = {"DMA and registers": "#191919", "control and loops": "#e0b000", "memory of maps": "#9b9b9b", "window": "#74aef0", "lanes and tables": "#1c4f9c"}
TITLE = {"fixed": "fixed: two products per slice", "packed": "packed: two or four per slice", "planes": "planes: adder trees, no slice"}
N, H = 5, 6.0                                           # a tile of two slices is drawn with N x N points


def draw(ax, name):
    z = np.load(RESULTS / f"overlay_cells_{name}.npz")
    cells, chip, parts = z["cells"], z["chip"], [str(p) for p in z["parts"]]
    colour = PART | {"array and weights": ARRAY[name]}
    chip = chip[chip[:, 1] != 9]
    at = {x: i for i, x in enumerate(sorted(set(chip[:, 0].tolist())))}         # only the columns with logic, memory or DSP slices; the wires between them are left out
    w, h = len(at), int(chip[:, 3].max()) + 2
    img = np.ones((h * N, w * N, 3), np.float32)
    back = {0: "#f3f3f3", 3: "#e3e9f2", 4: "#e6e6e6"}
    for x, k, y0, y1 in chip:
        img[y0 * N:(y1 + 1) * N, at[x] * N:(at[x] + 1) * N] = to_rgb(back[int(k)])
    logic = cells[np.isin(cells[:, 2], (0, 1, 2, 5))]
    fill = {}
    for x, y, _, p in logic[np.lexsort((logic[:, 3], logic[:, 1], logic[:, 0]))]:
        n = fill.get((x, y), 0)
        if n < N * N and int(x) in at:
            img[y * N + N - 1 - n // N, at[int(x)] * N + n % N] = to_rgb(colour[parts[p]])
            fill[x, y] = n + 1
    ax.imshow(img, extent=(0, w, h, 0), interpolation="nearest", aspect="auto")
    side = next(i for i, x in enumerate(sorted(at)) if chip[chip[:, 0] == x][:, 2].min() < 50)      # the processor takes the upper left corner
    ax.add_patch(Rectangle((0.1, 0), side - 0.4, 103, fc=TINT["ps"], ec=PS, lw=0.8, zorder=2))
    ax.text((side - 0.2) / 2, 52, "Processor", ha="center", va="center", fontsize=TICK, fontweight="bold", color=DARK["ps"], rotation=90, zorder=4)
    for x, y, k, p in cells[np.isin(cells[:, 2], (3, 4, 6))]:
        tall = {3: 2.5, 4: 5, 6: 2.5}[int(k)]
        ax.add_patch(Rectangle((at[int(x)] + 0.08, y + 1 - tall), 0.84, tall - 0.5, fc=colour[parts[p]], ec="none", zorder=3))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return parts, colour


def floorplan():
    b = load("overlay_build")
    names = [n for n in ("fixed", "packed", "planes") if n in b]
    fig = plt.figure(figsize=(W, H))
    fig.text(0.2 / W, 1 - 0.2 / H, "Three designs on the same chip: every placed look-up table, flip-flop, memory and DSP slice", fontsize=BASE, va="center")
    for k, n in enumerate(names):
        x, wide = 0.2 + 3.28 * k, 3.04
        ax = fig.add_axes([x / W, 1.3 / H, wide / W, 4.05 / H])
        parts, colour = draw(ax, n)
        d = b[n]
        fig.text(x / W, 5.52 / H, f"{'abc'[k]}   {TITLE[n]}", fontsize=NOTE, fontweight="bold", va="center", color=DARK[n])
        for i, p in enumerate(parts):
            at = x + 1.52 * (i % 2), 1.1 - 0.2 * (i // 2)
            fig.add_artist(Rectangle(((at[0]) / W, (at[1] - 0.055) / H), 0.11 / W, 0.11 / H, fc=colour[p], ec="none", transform=fig.transFigure))
            fig.text((at[0] + 0.17) / W, at[1] / H, p, fontsize=TICK, va="center")
        fig.text(x / W, 0.42 / H, f"{d['lut']:,} LUT   {d['ff']:,} FF   {d['dsp']} DSP   {d['bram36']:g} BRAM", fontsize=TICK, color=SOFT, va="center")
        fig.text(x / W, 0.22 / H, f"{d['wires']:,} wires, up to {int(d['mhz'])} MHz", fontsize=TICK, color=SOFT, va="center")
    DIAGRAMS.mkdir(exist_ok=True)
    fig.savefig(DIAGRAMS / "floorplan.png", dpi=200)
    plt.close(fig)
    print("floorplan.png")


if __name__ == "__main__":
    floorplan()
