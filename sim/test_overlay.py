"""The board program on the simulated board: pynq/y8board.py drives the Verilog of an overlay through registers and DRAM, as on the PYNQ-Z2.

    python sim/test_overlay.py                                      # three overlays, MNIST and Fashion-MNIST
    python sim/test_overlay.py --tasks cifar10 imagenette --pictures 2 --arrays packed

Per overlay and network: pictures one by one, a batch in one transfer, every map in between, and the backbone cut into a part for the logic and a part
for the processor. Every sum of the classes and every code of the maps has to be the one of y8mix/integers.py, on a quiet bus and on a slow one.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT)]
from board import Board
import vectors
from y8board import Classifier
from y8mix import data
from y8mix.clocks import frame_clocks
from y8mix.integers import WEIGHTS, Network, classify, run
from y8mix.program import ARRAYS, KINDS

# networks of the tests: a file in weights/ if it is there, otherwise random weights with the same shapes and precisions
PRECISIONS = {"mnist": ["8/8", "4/4"], "fashion": ["8/8", "4/4"], "cifar10": ["8/8", "4/4"], "imagenette": ["8/8", "8/8 4/8 4/4 4/4 4/4 8/8"]}


def network(task, precision):
    name = f"{task}_{tag(precision)}"
    return Network.load(name) if (WEIGHTS / f"{name}.npz").exists() else vectors.network(task, precision)


def tag(precision):
    p = precision.split()
    return "mixed" if len(p) > 1 else "w{}a{}".format(*p[0].split("/"))


def pictures(net, n):
    """The first test pictures of the dataset, or random ones on a machine without it."""
    here = any((data.DATA / f"{net.net.task}{e}.npz").exists() for e in ("", "_test"))
    if not here and net.net.task == "imagenette":
        return vectors.pictures(net, n)
    return data.resize(data.load(net.net.task, "test").x_test[:n], net.net.size)


def exercise(board, net, x, batch=0, maps=True, cuts=True, sections=None):
    """One network on one board. Returns a row with the number of values that differ from the reference."""
    trace = {}
    want_maps = run(net, x, trace)
    want = classify(net, want_maps)
    c = Classifier(board, net, sections)
    values = different = 0
    for i, p in enumerate(x):
        sums = c.run(p)
        values, different = values + sums.size, different + int((sums != want[i]).sum())
    clocks = c.logic.clocks
    row = dict(task=net.net.task, precision=net.precision, array=c.logic.array, sections=c.sections, pictures=len(x), clocks=clocks, setup=c.logic.setup_clocks,
               model=frame_clocks(c.logic.program), resident=c.logic.program.resident)
    if batch:
        reps = np.concatenate([x] * (batch // len(x) + 1))[:batch]
        got = c.run_batch(reps)
        values, different = values + got.size, different + int((got != np.concatenate([want] * (batch // len(x) + 1))[:batch]).sum())
        row["clocks_in_batch"] = c.logic.clocks / batch
    if maps:
        got = c.logic.maps(x[0])
        for name, y in got.items():
            w = trace[name][0]
            values, different = values + w.size, different + int((y[..., :w.shape[2]] != w).sum())
    row.update(values=values, different=different, answer=repr(c(x[0])))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arrays", nargs="+", default=list(ARRAYS), choices=list(KINDS))
    ap.add_argument("--tasks", nargs="+", default=["mnist", "fashion"])
    ap.add_argument("--pictures", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--quiet", action="store_true", help="only the quiet bus")
    a = ap.parse_args()
    out, wrong = [], 0
    for array in a.arrays:
        for bus, options in (("quiet", {}), ("slow", dict(latency=90, duty=0.4, seed=3)))[:1 if a.quiet else 2]:
            for task in a.tasks:
                t = time.time()
                board = Board(array, **options)
                for precision in PRECISIONS[task]:
                    net = network(task, precision)
                    x = pictures(net, a.pictures)
                    for cut in ([None] if bus == "slow" else [None, 1, net.net.sections - 1]):
                        r = exercise(board, net, x, a.batch if cut is None else 0, maps=cut is None, sections=cut)
                        # a cut returns a large map, and the write port of the memory then takes part in the time; the model knows only the logic
                        bad = r["different"] + (bus == "quiet" and (r["clocks"] != r["model"] if cut is None else r["clocks"] < r["model"]))
                        wrong += bad
                        out.append(dict(bus=bus, **r))
                        print(f"{array:7s} {bus:5s} {task:10s} {precision:24s} sections in the logic: {r['sections']}  {r['values']:8,d} values, {r['different']} differ, "
                              f"{r['clocks']:9,d} clocks (model {r['model']:9,d})   {r['answer']}", flush=True)
                c = board.counters()
                wrong += c["errors"] + (board.close() != 0)
                print(f"        {c['clocks']:,} clocks, {c['read']:,} words read, {c['written']:,} written, {c['errors']} violations of the bus protocol, {time.time() - t:.0f} s", flush=True)
    file = ROOT / "results" / "overlay.json"
    old = json.loads(file.read_text()) if file.exists() else []
    key = lambda r: (r["array"], r["bus"], r["task"], r["precision"], r["sections"])
    new = {key(r) for r in out}
    file.write_text(json.dumps([r for r in old if key(r) not in new] + [r for r in out if r["array"] in ARRAYS], indent=1) + "\n")
    print("all values equal" if not wrong else f"{wrong} ERRORS")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
