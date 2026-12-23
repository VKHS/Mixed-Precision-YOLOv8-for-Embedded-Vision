"""Two minutes with your board: are the sums right, do the clocks of the simulation hold, what does Python see, and how fast may the clock run?

    python3 pynq/report.py                       # all three overlays; pynq/setup_board.py comes first, once
    python3 pynq/report.py --arrays packed       # one of them; also own, for overlay/y8mix_own.bit, with --mhz 80 if your design needs a slower clock
    python3 pynq/report.py --simulate            # the same questions to the simulated overlay, as far as it can answer them

The answer is a page in Markdown, on the screen and in build/report.md. Reports from boards are welcome: they become part of chapter 14.

    https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new?template=board.yml

It contains the names and versions of board, PYNQ, Linux and Python, and the measurements. Nothing is sent by itself.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
NETWORKS = dict(fixed=["mnist_w8a8", "cifar10_w8a8"], packed=["mnist_w8a8", "mnist_w4a4", "cifar10_w8a8", "cifar10_packed", "imagenette_w8a8", "imagenette_packed"],
                planes=["mnist_planes", "cifar10_planes", "imagenette_planes"], own=["mnist_w8a8", "cifar10_w8a8"])
STEPS = (100, 111, 125, 143, 167)                                      # 1,000 MHz divided by 10, 9, 8, 7, 6
clock = time.perf_counter


def pictures(net, n):
    """Real pictures, as far as there are some here, then noise. For equal sums any picture will do, and noise reaches every corner of the arithmetic."""
    from PIL import Image

    size, colours, task = net.net.size, net.net.colours, net.net.task
    out = np.random.default_rng(1).integers(0, 256, (n, size, size, colours)).astype(np.uint8)
    if task == "cifar10":
        real = [np.asarray(Image.open(p).convert("RGB")) for p in sorted((ROOT / "pynq" / "pictures").glob("*.png"))]
    else:
        file = next((f for f in (ROOT / "data" / f"{task}.npz", ROOT / "data" / f"{task}_test.npz") if f.exists()), None)
        from y8mix import data

        real = [p for p in data.resize(data.load(task, "test").x_test[:n // 2], size)] if file else []
    for i, p in enumerate(real[:max(1, n // 2)]):
        out[i] = p
    return out


def network(board, name, n):
    """One network: every sum against the processor's, the clocks against the model's, and the times."""
    from y8board import Classifier
    from y8mix.clocks import frame_clocks

    c, processor = Classifier(board, name), Classifier(None, name)
    x = pictures(c.net, n)
    want, slow = [], []
    for p in x:
        t = clock()
        want.append(processor.run(p))
        slow.append(clock() - t)
    want, seen, clocks, equal = np.stack(want), [], [], 0
    for p, w in zip(x, want):
        t = clock()
        s = c.run(p)
        seen.append(clock() - t)
        clocks.append(c.logic.clocks)
        equal += bool((s == w).all())
    t = clock()
    together = bool((c.run_batch(x) == want).all())
    t = clock() - t
    row = dict(array=c.logic.array, network=name, precision=c.net.precision, mhz=c.logic.mhz, pictures=n, equal=equal, batch_equal=together, clocks=float(np.median(clocks)),
               model=frame_clocks(c.logic.program), seen_ms=1e3 * float(np.median(seen)), per_second=n / t, processor_ms=1e3 * float(np.median(slow)))
    return row, (c, x, want)


def fastest(board, trials, limit, steps, usual):
    """The clock goes up step by step, as long as every sum stays right, and then back to the usual one. Returns [(MHz, right)]."""
    out = []
    for f in steps:
        if f > limit:
            break
        real, right = board.clock(f), True
        for c, x, want in trials:
            try:
                c.logic.reset()
                c.logic.load()                                          # the weights, too, travel with this clock
                right &= bool((c.run_batch(x) == want).all()) and all((c.run(p) == w).all() for p, w in zip(x, want))
            except (RuntimeError, TimeoutError):
                right = False
        out.append((real, right))
        if not right:
            break
    board.clock(usual)
    for c, _, _ in trials:
        c.logic.reset()
    return out


def about(simulated):
    """Names and versions, nothing that identifies the machine or its owner."""
    def run(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):                # no git, or a copy that did not come through git
            return ""

    d = dict(board="simulated overlay" if simulated else os.environ.get("BOARD", ""), python=platform.python_version(), linux=platform.release(), repository=run("git", "rev-parse", "--short", "HEAD") or "?")
    if not simulated:
        import pynq

        model = Path("/proc/device-tree/model")
        d.update(board=d["board"] or (model.read_text().strip("\0 \n") if model.exists() else "?"), pynq=getattr(pynq, "__version__", "?"))
    return d


def page(d, simulated):
    ms = lambda v: "" if simulated else ("%.3f ms" if v < 1 else "%.2f ms") % v
    versions = " · ".join("%s %s" % (k, v) for k, v in d["about"].items() if k != "board")
    lines = ["**%s** · %s" % (d["about"]["board"], versions), ""]
    if simulated:
        lines += ["This page comes from the simulated overlay: sums and clocks are those of the Verilog, and there are no times.", ""]
    lines += ["| overlay | network | bits | sums | clocks | simulation says | logic | until Python has the sums | in one transfer | ARM cores |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in d["networks"]:
        sums = "all equal" if r["equal"] == r["pictures"] and r["batch_equal"] else "**DIFFERENT**"
        each = r["precision"].split()
        cells = [f"`{r['array']}`", f"`{r['network']}`", each[0] if len(set(each)) == 1 else f"`{r['precision']}`", f"{sums}, {r['equal']} of {r['pictures']} pictures", f"{r['clocks']:,.0f}", f"{r['model']:,}",
                 f"{r['clocks'] / r['mhz'] / 1e3:.3f} ms", ms(r["seen_ms"]), "" if simulated else f"{r['per_second']:,.0f}/s", ms(r["processor_ms"])]
        lines.append("| " + " | ".join(cells) + " |")
    if d["clocks"]:
        lines += ["", "| overlay | file | highest clock with right sums | possible after the analysis |", "|---|---|---:|---:|"]
        for array, c in d["clocks"].items():
            best, wrong = max([f for f, right in c["steps"] if right], default=0), [f for f, right in c["steps"] if not right]
            text = (f"**{best:.0f} MHz**" if best else "none") + "".join(f", wrong at {f:.0f} MHz" for f in wrong)
            lines.append(f"| `{array}` | `{c['file']}` | {text} | " + (f"{c['analysis']:.0f} MHz |" if c["analysis"] else "|"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrays", nargs="+", default=["fixed", "packed", "planes"], choices=list(NETWORKS))
    ap.add_argument("--networks", nargs="+", help="names of files in weights/ (default: a choice for every array)")
    ap.add_argument("--pictures", type=int, help="per network (default: 40, simulated 4)")
    ap.add_argument("--mhz", type=float, default=100, help="clock of the logic for the first table")
    ap.add_argument("--fast", action="store_true", help="also try clocks beyond the timing analysis. A wrong address would then write into the memory of Linux: save your work first")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args(argv)
    if a.simulate:
        os.environ["Y8MIX_SIMULATE"] = "1"
    from y8board import open_board

    n, build = a.pictures or (4 if a.simulate else 40), json.loads((ROOT / "results" / "overlay_build.json").read_text())
    d = dict(about=about(a.simulate), networks=[], clocks={})
    for array in a.arrays:
        print(f"{array}: loading ...", flush=True)
        board, trials = open_board(array, **({} if a.simulate else {"mhz": a.mhz})), []
        for name in a.networks or NETWORKS[array]:
            row, trial = network(board, name, n)
            d["networks"].append(row)
            if len(trials) < 2:                                         # two networks for the trials with a faster clock
                trials.append(trial)
            print(f"    {name}: {row['equal']} of {n} pictures equal, {row['clocks']:,.0f} clocks", flush=True)
        if not board.simulated:
            file, limit = ROOT / "overlay" / f"y8mix_{array}.bit", build[array]["mhz"] if array != "own" else None          # nobody here knows the limit of your array
            steps = fastest(board, trials, 1e3 if a.fast else limit or a.mhz, sorted({a.mhz, *(f for f in STEPS if f > a.mhz)}), a.mhz)
            d["clocks"][array] = dict(file=hashlib.sha256(file.read_bytes()).hexdigest()[:8], analysis=limit, steps=steps)
    text = page(d, a.simulate)
    out = ROOT / "build" / "report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    out.with_suffix(".json").write_text(json.dumps(d, indent=1) + "\n")
    print(f"\n{text}\n-> {out.relative_to(ROOT)}, report.json" + ("" if a.simulate else "\nThank you for a copy: https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new?template=board.yml"))
    return not all(r["equal"] == r["pictures"] and r["batch_equal"] for r in d["networks"])


if __name__ == "__main__":
    sys.exit(main())
