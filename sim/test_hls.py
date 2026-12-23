"""The HLS C++ engine (hls/backbone.cpp) in C simulation against the integer reference: the same programs and words as sim/test_rtl.py.

    python sim/test_hls.py                          # random networks, three arrays, native numbers and numbers that check their width
    python sim/test_hls.py --keep build/hls.bin      # writes the words of one picture for Vitis HLS (hls/run_hls.tcl)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
import rtl
import vectors
from test_rtl import PRECISIONS, compare
from y8mix.program import Program


def compile_hls(array, checked=False):
    out = ROOT / "build" / "hls" / f"{array}{'_checked' if checked else ''}"
    files = [ROOT / "hls" / f for f in ("backbone.cpp", "tb_backbone.cpp")]
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in (ROOT / "hls").rglob("*.*")):
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["g++", "-O2", "-std=c++14", "-Wall", "-Wno-unknown-pragmas", "-Wno-unused-label", "-I", str(ROOT / "hls"), "-I", str(ROOT / "hls" / "csim"),
                            f"-DARRAY={rtl.KINDS[array]}", *(["-DCHECK_WIDTHS"] if checked else []), *map(str, files), "-o", str(out)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[:3000])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", help="only write the test words to this file")
    ap.add_argument("--tasks", nargs="+", default=["mnist", "cifar10"])
    a = ap.parse_args()
    if a.keep:
        net = vectors.network("mnist", "8/8 4/4 4/4 8/8", 1)
        p = Program(net, "packed")
        Path(a.keep).parent.mkdir(exist_ok=True)
        np.concatenate([p.setup, p.frame(vectors.pictures(net, 1, 1)[0], read_all=True), np.array([1], np.uint64)]).tofile(a.keep)
        print(a.keep)
        sys.exit()
    rows, total, wrong = [], 0, 0
    for array in ("fixed", "packed", "planes"):
        for k, (t, precision) in enumerate((t, p) for t in a.tasks for p in PRECISIONS[t]):
            net = vectors.network(t, precision, 20 + k)
            x = vectors.pictures(net, 1, k)[0]
            n, bad, _ = compare(net, array, x, exe=compile_hls(array))
            if t == "mnist":
                m, worse, _ = compare(net, array, x, exe=compile_hls(array, True))
                n, bad = n + m, bad + worse
            p = Program(net, array)
            once = rtl.run(np.concatenate([p.setup, p.frame(x), p.frame(x)]), 2, compile_hls(array))[0][1]
            total, wrong = total + n, wrong + bad
            rows.append(dict(array=array, task=t, precision=net.precision, words=n, wrong=bad, iterations=int(once[-1]) & 0xFFFFFFFF, checked=t == "mnist"))
            print(f"{array:7s} {t:8s} {net.precision:28s} {n:7,} words, {bad} wrong, {rows[-1]['iterations']:8,} loop iterations per picture" + (", widths checked" if t == "mnist" else ""), flush=True)
    print(f"{total:,} words compared, {wrong} wrong")
    (ROOT / "results" / "hls.json").write_text(json.dumps(rows, indent=1) + "\n")
    sys.exit(wrong > 0)
