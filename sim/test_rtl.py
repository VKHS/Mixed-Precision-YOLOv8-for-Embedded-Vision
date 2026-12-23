"""Every word of every map of the accelerator against the integer reference.

    python sim/test_rtl.py                                     # random networks, three arrays, several precisions
    python sim/test_rtl.py --arrays packed --tasks cifar10
    python sim/test_rtl.py --trained mnist_w8a8 --images 2      # trained networks and test pictures

The accelerator sends back every map behind its layer. Interruptions of both streams must not change anything. Without them the clocks have to be those of
the model y8mix/clocks.py.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import rtl
import vectors
from y8mix import clocks, data
from y8mix.integers import Network, run
from y8mix.program import Program, map_words

ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = {"mnist": ["8/8", "4/4", "4/8 4/4 8/4 4/4", "2/8", "2/4 4/4 8/8 2/4"], "cifar10": ["8/8", "4/4", "8/8 4/8 4/4 4/4 8/8"], "imagenette": ["8/8", "8/8 4/8 4/4 4/4 4/4 8/8"]}


def compare(net, array, picture, exe=None, **options):
    """Returns the number of words compared, of wrong words, and the clocks. exe: another program with the same streams, for example the HLS version."""
    p, trace = Program(net, array), {}
    run(net, picture[None], trace)
    answers, _ = rtl.run(np.concatenate([p.setup, p.frame(picture, read_all=True)]), exe=exe or rtl.compile_core(array), **options)
    a, at, words, wrong, first = answers[0], 0, 0, 0, None
    maps = {}
    for r in p.runs:
        o = next(o for o in net.ops if o.name == r.name.split(",")[0])
        m = maps.setdefault(o.dst.name, np.zeros((o.dst.size, o.dst.size, o.dst.channels), np.uint8))
        known = maps.setdefault(o.dst.name + "?", np.zeros(o.dst.channels, bool))
        c0 = r.dst_at * 8
        c2 = min(r.gw * 8, o.dst_at + o.c2 - c0)
        m[..., c0:c0 + c2] = trace[o.name][0][..., c0 - o.dst_at:c0 - o.dst_at + c2]
        known[c0:c0 + c2] = True
        n = r.dst.size ** 2 * r.dst.pitch
        got, want = a[at:at + n], map_words(m, r.dst)
        full = map_words(np.broadcast_to(known * 255, m.shape).astype(np.uint8) & (15 if r.dst.bits <= 4 else 255), r.dst)     # channels that have been written
        bad = (got ^ want) & full != 0
        if bad.any() and first is None:
            i = int(np.flatnonzero(bad)[0])
            first = f"{r.name}: word {i} (row {i // r.dst.pitch // r.dst.size}, column {i // r.dst.pitch % r.dst.size}, word {i % r.dst.pitch}) is {int(got[i]):016x}, expected {int(want[i]):016x}; {bad.sum()} of {n}"
        at, words, wrong = at + n, words + n, wrong + int(bad.sum())
    if first:
        print("   ", first)
    return words, wrong, int(a[-1]) & 0xFFFFFFFF


def duration(net, array, picture):
    """Clocks of one picture without interruptions: those of the Verilog, and those of the model."""
    p = Program(net, array)
    answer = rtl.run(np.concatenate([p.setup, p.frame(picture)]), exe=rtl.compile_core(array))[0][0]
    return (int(answer[-1]) & 0xFFFFFFFF) - len(p.setup), clocks.frame_clocks(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arrays", nargs="+", default=["fixed", "packed", "planes"])
    ap.add_argument("--tasks", nargs="+", default=["mnist", "cifar10", "imagenette"])
    ap.add_argument("--trained", nargs="+", default=[])
    ap.add_argument("--images", type=int, default=1)
    a = ap.parse_args()
    rows, bad = [], 0
    jobs = [(n, None) for n in a.trained] or [(t, p) for t in a.tasks for p in PRECISIONS[t]]
    for array in a.arrays:
        for k, (t, precision) in enumerate(jobs):
            start = time.time()
            if precision is None:
                net = Network.load(t)
                x = data.load(net.task, "test").x_test[:a.images]
            else:
                net = vectors.network(t, precision, k)
                x = vectors.pictures(net, a.images, k)
            total, wrong = 0, 0
            for i, q in enumerate(x):
                for options in [{}, dict(gap=0.3, block=0.3, seed=i)][: 2 if net.task == "mnist" else 1]:
                    n, w, _ = compare(net, array, q, **options)
                    total, wrong = total + n, wrong + w
            bad += wrong
            rows.append(dict(array=array, network=t, precision=net.precision, words=total, wrong=wrong))
            print(f"{array:7s} {t:14s} {net.precision:28s} {total:9,} words, {wrong} wrong, {time.time() - start:.0f} s", flush=True)
    for array in a.arrays:
        net = vectors.network("mnist", "4/4", 0)
        real, model = duration(net, array, vectors.pictures(net)[0])
        print(f"{array}: {real:,} clocks for a picture of 32 x 32, {'as' if real == model else f'not {model:,} as'} the model says")
        if real != model:                                           # an array of your own with a longer or shorter way through it
            for n in range(200):
                clocks.WAY[array] = dict.fromkeys(range(4), n)
                if clocks.frame_clocks(Program(net, array)) == real:
                    print(f'    the way of a sum takes {n} clocks: write WAY["{array}"] = {{0: {n}, 1: {n}}} into y8mix/clocks.py')
            bad += 1
    rtl.store("rtl_trained.json" if a.trained else "rtl_random.json", rows, ("array", "network", "precision"))
    print(f"{sum(r['words'] for r in rows):,} words compared, {bad} wrong")
    sys.exit(bad > 0)
