"""Does the comparison see an error? One bit is changed in what goes to the chip, the reference stays as it is.

    python sim/test_negative.py

The number of words that differ must be the one that the reference itself predicts for the changed network: an error is seen everywhere it arrives, and
nowhere else.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
import rtl
import vectors
from y8mix.integers import run
from y8mix.program import Program, map_words


def chip(net, x):
    """The words of every map behind every layer, from the Verilog."""
    p = Program(net, "packed")
    return rtl.run(np.concatenate([p.setup, p.frame(x, read_all=True)]), exe=rtl.compile_core("packed"))[0][0][:-1]


def reference(net, x):
    """The same words from NumPy. Channels that no layer has written yet are those of the chip's memory: they are left out by the caller."""
    trace, maps, out, known = {}, {}, [], []
    run(net, x[None], trace)
    p = Program(net, "packed")
    for o in net.ops:
        r = p.places[o.dst.name]
        m = maps.setdefault(o.dst.name, np.zeros((r.size, r.size, r.channels), np.uint8))
        k = maps.setdefault(o.dst.name + "?", np.zeros((r.size, r.size, r.channels), np.uint8))
        m[..., o.dst_at:o.dst_at + o.c2] = trace[o.name][0]
        k[..., o.dst_at:o.dst_at + o.c2] = 15 if r.bits <= 4 else 255
        out.append(map_words(m, r)), known.append(map_words(k, r))
    return np.concatenate(out), np.concatenate(known)


def main():
    net = vectors.network("mnist", "8/8 4/4 4/4 8/8", seed=1)
    x = vectors.pictures(net, 1, 1)[0]
    right, known = reference(net, x)
    g, rows, bad = np.random.default_rng(1), [], 0

    def check(text, change):
        nonlocal bad
        while True:                                                    # some bits do not matter for some pictures; take one that does
            n = copy.deepcopy(net)
            change(n)
            want = int((((reference(n, x)[0] ^ right) & known) != 0).sum())
            if want or text == "nothing":
                break
        got = int((((chip(n, x) ^ right) & known) != 0).sum())
        bad += got != want
        rows.append(dict(change=text, words=len(right), different=got, predicted=want))
        print(f"{text:46s} {got:6,d} of {len(right):,} words differ, {want:6,d} predicted")

    def weight(layer):
        def change(n):
            w = n.conv[layer].w
            w[tuple(g.integers(0, s) for s in w.shape)] ^= 1
        return change

    def offset(n):
        n.conv["4.cv1"].b[g.integers(0, 64)] ^= 1 << 9

    def code(n):
        n.tables["1"][g.integers(0, 1024)] ^= 1

    check("nothing", lambda n: None)
    check("lowest bit of a weight in the first layer", weight("0"))
    check("lowest bit of a weight in a bottleneck", weight("2.m.0.cv1"))
    check("lowest bit of a weight in SPPF", weight("5.cv2"))
    check("bit 9 of one offset", offset)
    check("lowest bit of one code in a SiLU table", code)
    (ROOT / "results" / "negative.json").write_text(json.dumps(rows, indent=1) + "\n")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
