"""The picture that other sites show with a link to this repository (Settings, Social preview), 1280 x 640. The numbers are those of race.py.

    python figures/scripts/social.py                  # -> figures/social.png
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from race import font, lanes
from style import ARRAY, INK, SOFT

W, H, LEFT = 1280, 640, 64


def main():
    im = Image.new("RGB", (W, H), "white")
    g = ImageDraw.Draw(im)
    accuracy = {r["name"]: r["accuracy"] for r in json.loads((ROOT / "results" / "accuracy.json").read_text())}
    g.text((LEFT, 50), "Mixed-Precision YOLOv8", font=font(62, True), fill=INK)
    g.text((LEFT, 126), "for Embedded Vision, on a PYNQ-Z2", font=font(40), fill=SOFT)
    rows = lanes()
    slowest, top, high = max(r[4] for r in rows), 238, 76
    g.text((LEFT + 330, top - 34), "right", font=font(24), fill=SOFT)
    g.text((LEFT + 470, top - 34), "time for a picture of CIFAR-10", font=font(24), fill=SOFT)
    for i, (title, _, kind, name, ms) in enumerate(rows):
        y = top + i * high
        long = max(8, int((W - 2 * LEFT - 640) * ms / slowest))
        g.text((LEFT, y + 6), title, font=font(32, True), fill=INK)
        g.text((LEFT + 330, y + 8), f"{100 * accuracy[name]:.1f} %", font=font(30), fill=SOFT)
        g.rounded_rectangle((LEFT + 470, y, LEFT + 470 + long, y + 48), 6, fill=ARRAY[kind])
        g.text((LEFT + 470 + long + 16, y + 3), f"{ms:.1f} ms" if ms > 10 else f"{ms:.2f} ms", font=font(36, True), fill=INK)
    g.text((LEFT, 556), "Bitstreams, Verilog, HLS, notebooks, 16 illustrated chapters. Every integer checked.", font=font(28), fill=SOFT)
    im.save(ROOT / "figures" / "social.png", optimize=True)
    print("figures/social.png", im.size)


if __name__ == "__main__":
    main()
