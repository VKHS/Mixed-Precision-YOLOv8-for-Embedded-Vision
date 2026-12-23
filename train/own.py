"""Your own pictures: from a folder to a classifier in the logic, with one command.

    python train/own.py --demo                                  # a first try: draws four classes of shapes, trains, checks; some minutes
    python train/own.py my_pictures --published                 # my_pictures/<class>/*.jpg, or my_pictures/train/<class> and my_pictures/test/<class>
    python train/own.py signs --size 32 --grey --no-mirror      # small grey pictures whose left and right differ

--published begins with what YOLOv8n has learnt on COCO. That is the better start for less than some thousand pictures per class; the published weights are
licensed under AGPL-3.0, and so is what you derive from them. Without it the network begins with random numbers.

The steps are those of chapter 4: training in floating point, then once more for every precision with the rounding in the loop, then the export to integers.
The result, weights/<name>_w8a8.npz and weights/<name>_w4a4.npz, runs with the overlays as they are, because the engine is not built for one network:

    python pynq/run.py <name>_w4a4 --images 50 --compare --simulate       # on this computer, in the simulated logic
    python3 pynq/run.py <name>_w4a4 --photos picture.jpg                  # on the board; copy weights/<name>_*.npz and data/<name>_test.npz there

Needs PyTorch and OpenCV (pip install torch opencv-python-headless).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
from y8mix import data
from y8mix.clocks import frame_clocks
from y8mix.engine import Engine
from y8mix.integers import WEIGHTS, classify
from y8mix.integers import run as reference
from y8mix.program import Program


def draw(folder, each=1500, side=80, seed=1):
    """Pictures for a first try: a circle, a square, a star or a triangle, of any size, colour and angle, on a cloudy background."""
    from PIL import Image, ImageDraw, ImageFilter

    g = np.random.default_rng(seed)
    for name, corners, inner in (("circle", 72, 1), ("square", 4, 1), ("star", 10, 0.42), ("triangle", 3, 1)):
        (folder / name).mkdir(parents=True, exist_ok=True)
        for k in range(each):
            base = g.uniform(50, 205, 3)
            clouds = (base + g.normal(0, 28, (4, 4, 3))).clip(0, 255).astype(np.uint8)
            colour = (base + np.where(base < 128, 1, -1) * g.uniform((90, 40, 40), (150, 120, 120))[g.permutation(3)]).clip(0, 255)
            r, turn = g.uniform(0.2, 0.42) * side, g.uniform(0, 2 * math.pi)
            x, y = g.uniform(r, side - r, 2)
            t = turn + np.arange(corners) * 2 * math.pi / corners
            q = r * np.where(np.arange(corners) % 2, inner, 1)
            picture = Image.fromarray(clouds).resize((side, side), Image.BICUBIC)
            ImageDraw.Draw(picture).polygon([*zip(x + q * np.cos(t), y + q * np.sin(t))], fill=tuple(int(v) for v in colour))
            noise = g.normal(0, 8, (side, side, 3))
            Image.fromarray((np.asarray(picture.filter(ImageFilter.GaussianBlur(0.6))) + noise).clip(0, 255).astype(np.uint8)).save(folder / name / f"{k:04d}.png")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="one subfolder of pictures per class")
    ap.add_argument("--demo", action="store_true", help="draw the pictures")
    ap.add_argument("--name", help="name of the network (default: that of the folder)")
    ap.add_argument("--size", type=int, help="side of the square that the network reads: 32, 64, 96, 128 or 160 (default 160)")
    ap.add_argument("--grey", action="store_true", help="read the pictures without colour")
    ap.add_argument("--no-mirror", action="store_true", help="left and right matter: letters, digits, traffic signs")
    ap.add_argument("--shape", choices=["small", "middle", "whole"], help="how much of the backbone (default: whole from 64 pixels on, middle for 32)")
    ap.add_argument("--published", action="store_true", help="begin with the published weights of YOLOv8n (AGPL-3.0)")
    ap.add_argument("--precisions", nargs="+", default=["8/8", "4/4"], help="weight bits / map bits; one pair, or one per section")
    ap.add_argument("--steps", type=int, help="training steps in floating point (default 3,000; 800 with --published)")
    ap.add_argument("--quantised-steps", type=int, help="training steps with rounding, for every precision (default: a fifth, at least 300)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0, help="default: all")
    a = ap.parse_args()
    if a.demo:
        a.name, a.size, a.steps = a.name or "shapes", a.size or 64, a.steps or 1500
        a.folder = draw(data.DATA / "pictures" / a.name)
    if not a.folder:
        ap.error("which folder? Or --demo")
    name = re.sub(r"\W+", "_", a.name or a.folder.resolve().name).strip("_").lower()
    size = a.size or 160
    if size % 32 or not 32 <= size <= 160:
        ap.error("--size: 32, 64, 96, 128 or 160. The memory of the maps in the chip ends there")
    shape = a.shape or ("middle" if size == 32 else "whole")
    if a.published and shape != "whole":
        ap.error("--published needs the whole backbone")
    if size > 32 and shape == "middle":
        ap.error("--shape middle keeps the full resolution in its first two layers, and these maps fit into the chip only for 32 pixels")

    import torch
    from export import export
    from train import run

    counts = data.collect(a.folder, name, size, 1 if a.grey else 3, shape, not a.no_mirror)
    classes, n = data.CLASSES[name], int(counts["train"].sum())
    print(f"{name}: {len(classes)} classes, {n:,} pictures to train, {int(counts['test'].sum()):,} to test, {size} x {size} {'grey' if a.grey else 'in colour'}")
    for c, i, k in zip(classes, counts["train"], counts["test"]):
        print(f"    {c[:40]:40s} {i:6,d} {k:6,d}")
    batch = max(4, min(a.batch, n // 8))
    each = max(1, (n - min(1000, n // 8)) // batch)                 # steps per epoch: an eighth of the pictures is held out
    epochs = lambda steps: max(1, math.ceil(steps / each))
    steps = a.steps or (800 if a.published else 3000)
    folder = ROOT / "build" / "train"
    for old in folder.glob(f"{name}*.pt"):
        old.unlink()
    run(argparse.Namespace(task=name, epochs=epochs(steps), quantised=epochs(a.quantised_steps or max(300, steps // 5)), precisions=a.precisions, published=a.published, resume=None, tag="",
                           batch=batch, lr=(0.03 if a.published else 0.1) * batch / 128, lr_quantised=0.01 * batch / 128, decay=5e-4, smooth=0.1, check=max(1, epochs(steps) // 5), limit=0, seed=1,
                           threads=a.threads or torch.get_num_threads()))

    d = data.load(name, "test")
    rows = [["precision", "test pictures", "file", "packed", "planes"]]
    checkpoints = sorted(folder.glob(f"{name}_w*.pt"), key=lambda p: p.stat().st_mtime)
    for p in checkpoints:
        net, c = export(p, WEIGHTS / f"{p.stem}.npz")
        if len(rows) == 1:
            rows.append(["float", f"{100 * next(r for r in reversed(c['log']) if r.get('precision') == 'float')['test']:.1f} %", "", "", ""])
        sums = Engine(net)(d.x_test)
        assert (classify(net, reference(net, d.x_test[:10])) == sums[:10]).all(), "engine and reference differ"
        ms = [f"{frame_clocks(Program(net, array)) / 1e5:.2f} ms" for array in ("packed", "planes")]
        rows.append([net.net.precision(net.precision)[0] == net.net.precision(net.precision)[-1] and net.precision.split()[0] or net.precision, f"{100 * (sums.argmax(1) == d.y_test).mean():.1f} %",
                     f"weights/{p.stem}.npz", *ms])
        (folder / f"{p.stem}.json").write_text(json.dumps(c["log"], indent=1) + "\n")
    width = [max(len(r[i]) for r in rows) for i in range(5)]
    print("\n" + "\n".join("  ".join(v.ljust(w) if i in (0, 2) else v.rjust(w) for i, (v, w) in enumerate(zip(r, width))) for r in rows))
    print(f"\nin the simulated logic:  python pynq/run.py {checkpoints[-1].stem} --images 50 --compare --simulate")
    print(f"on the board:            python3 pynq/run.py {checkpoints[-1].stem} --compare        (copy weights/{name}_*.npz and data/{name}_test.npz there)")


if __name__ == "__main__":
    main()
