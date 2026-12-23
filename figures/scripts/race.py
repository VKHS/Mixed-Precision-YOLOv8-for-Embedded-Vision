"""The animation at the top of the README: the same pictures, four ways to compute the same network, in slow motion.

    python figures/scripts/race.py                    # -> figures/race.gif, needs the test pictures of CIFAR-10

Every lane runs for the time that the processor needs for one picture. The clocks come from results/transfers.json, the time of the processor (the middle of
its range) from results/ps_profile.json, and every answer from the integer network of its lane: a picture with a red frame got a wrong one.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from style import ALERT, ARRAY, DARK, INK, SOFT
from y8mix import data
from y8mix.engine import Engine
from y8mix.integers import Network

W, H, LANE, TOP, TRACK, SIDE, GAP = 1200, 432, 80, 76, 372, 34, 2
SECONDS, DELAY = 6.6, 60                                               # length of the run; milliseconds per frame


def font(size, bold=False):
    import matplotlib.font_manager as fm

    return ImageFont.truetype(fm.findfont(fm.FontProperties(family=["Liberation Sans", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal")), size)


def lanes():
    load = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text())
    clocks = {(r["task"], r["array"], r["precision"]): r["clocks"] for r in load("transfers")["networks"]}
    ps = load("ps_profile")
    out = [("Two ARM cores", "NEON, 8 bits", "processor", "cifar10_w8a8", sum(ps["engine"]["cifar10 8/8 neon"]["ms"]) / 2 / ps["two_core_speedup"])]
    for title, sub, array, name in (("Logic, 8 bits", "2 products per DSP slice", "fixed", "cifar10_w8a8"), ("Logic, 4 bits", "4 products per DSP slice", "packed", "cifar10_packed"),
                                    ("Logic, 4 and 2 bits", "adder trees, no multiplier", "planes", "cifar10_planes")):
        out.append((title, sub, array, name, clocks["cifar10", array, Network.load(name).precision] / 1e5))
    return out


def main():
    d, rows = data.load("cifar10", "test"), lanes()
    accuracy = {r["name"]: r["accuracy"] for r in json.loads((ROOT / "results" / "accuracy.json").read_text())}
    end = rows[0][4]
    n = int(end / min(r[4] for r in rows)) + 1
    small = [Image.fromarray(x).resize((SIDE, SIDE), Image.LANCZOS) for x in d.x_test[:n]]
    pale = [Image.blend(p, Image.new("RGB", p.size, "white"), 0.72) for p in small]
    right = {r[3]: Engine(Network.load(r[3]))(d.x_test[:n]).argmax(1) == d.y_test[:n] for r in rows}
    answers = ": all are recognised" if all(right[r[3]][:int(end / r[4])].all() for r in rows) else "; red frame: wrong answer"
    big, middle, text, note = font(23, True), font(21, True), font(17), font(15)

    def frame(ms):
        im = Image.new("RGB", (W, H), "white")
        g = ImageDraw.Draw(im)
        g.text((24, 22), "The same pictures, the same network: YOLOv8n's backbone on a PYNQ-Z2", font=big, fill=INK)
        g.text((W - 24, 22), f"{ms:4.1f} ms", font=big, fill=INK, anchor="ra")
        for i, (title, sub, kind, name, each) in enumerate(rows):
            y, colour = TOP + i * LANE, ARRAY[kind]
            g.rectangle((0, y, 7, y + LANE - 14), fill=colour)
            g.text((24, y + 5), title, font=middle, fill=DARK.get(kind, DARK["ps"]))
            g.text((24, y + 34), f"{sub}, {100 * accuracy[name]:.1f} %", font=text, fill=SOFT)
            done = min(int(ms / each + 1e-9), n)
            g.text((TRACK - 18, y + 16), str(done), font=font(32, True), fill=colour, anchor="ra")
            g.line((TRACK, y + 58, W - 24, y + 58), fill="#e4e4e4", width=1)
            for k in range(done):
                x = TRACK + k * (SIDE + GAP)
                im.paste(small[k], (x, y + 14))
                if not right[name][k]:
                    g.rectangle((x, y + 14, x + SIDE - 1, y + 13 + SIDE), outline=ALERT, width=3)
            if done < n and ms < end and TRACK + (done + 1) * (SIDE + GAP) < W:
                x, part = TRACK + done * (SIDE + GAP), ms / each - done
                im.paste(pale[done], (x, y + 14))
                g.rectangle((x, y + 52, x + max(1, round(part * SIDE)), y + 57), fill=colour)
        g.text((24, H - 27), f"CIFAR-10, the first pictures of the test set, in slow motion{answers}. Logic at 100 MHz, clocks of the simulated Verilog; processor: model of the Cortex-A9.", font=note,
               fill=SOFT)
        return im

    steps = round(1000 * SECONDS / DELAY)
    frames = [frame(end * k / steps) for k in range(steps + 1)]
    palette = Image.new("RGB", (W, 3 * H))
    for i, k in enumerate((steps // 3, 2 * steps // 3, steps)):
        palette.paste(frames[k], (0, i * H))
    palette = palette.quantize(127, dither=Image.Dither.NONE)
    colours = np.array(palette.getpalette()[:127 * 3]).reshape(-1, 3)
    white = colours.sum(1).argmax()                                    # the paper is white, not nearly white
    colours[white] = 255
    same = 127                                                         # one more index: the pixel of the frame before stays
    table = [int(v) for v in colours.reshape(-1)] + [255, 255, 255]
    palette.putpalette(table)
    codes = [np.where((np.asarray(f) == 255).all(2), white, np.asarray(f.quantize(palette=palette, dither=Image.Dither.NONE))) for f in frames]
    images = []
    for k, c in enumerate(codes):
        im = Image.fromarray(np.where((c == codes[k - 1]) & (k > 0), same, c).astype(np.uint8), "P")
        im.putpalette(table)
        images.append(im)
    out = ROOT / "figures" / "race.gif"
    images[0].save(out, save_all=True, append_images=images[1:], duration=[DELAY] * steps + [3500], loop=0, optimize=False, disposal=1, transparency=same)
    print(f"{out.relative_to(ROOT)}: {len(frames)} frames, {out.stat().st_size / 1e6:.2f} MB; pictures in {end:.1f} ms: {[int(end / r[4] + 1e-9) for r in rows]}")


if __name__ == "__main__":
    main()
