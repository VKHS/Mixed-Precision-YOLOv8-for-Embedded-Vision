"""The processor engine against the NumPy reference: every map of every layer, as a program for the PC and as machine code of the Cortex-A9 in QEMU.

    python sim/test_ps.py                             # random networks with several precisions, all versions, one and two threads
    python sim/test_ps.py --trained mnist_w8a8 ...     # trained networks and test pictures
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
import vectors
from y8mix import data, export_ps
from y8mix.integers import Network, classify, run

ARM = ["arm-linux-gnueabihf-g++", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-marm", "-static", "-Wno-psabi"]
PRECISIONS = {"mnist": ["8/8", "4/4", "4/8 4/4 8/4 4/4", "2/8", "2/4 4/4 8/8 2/4", "6/6"], "cifar10": ["8/8 4/8 4/4 4/4 8/8", "2/4"], "imagenette": ["8/8 8/8 4/4 4/4 4/4 8/8"]}


def build(arm):
    out = ROOT / "build" / "ps" / ("y8ps_arm" if arm else "y8ps")
    src = [ROOT / "ps" / f for f in ("engine.cpp", "main.cpp")]
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*")):
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([*(ARM if arm else ["g++", "-O3", "-march=native"]), "-std=c++17", "-Wall", "-pthread", *map(str, src), "-o", str(out)], check=True)
    return [shutil.which("qemu-arm") or "qemu-arm", "-cpu", "cortex-a9", str(out)] if arm else [str(out)]


def outputs(program, model, pictures, version, threads, net):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "x").write_bytes(np.ascontiguousarray(pictures).tobytes())
        subprocess.run([*program, str(model), f"{d}/x", "--count", str(len(pictures)), "--threads", str(threads), "--version", version, "--sums", f"{d}/y", "--maps", f"{d}/m"], check=True,
                       capture_output=True)
        return np.fromfile(f"{d}/y", np.int32).reshape(len(pictures), -1), np.fromfile(f"{d}/m", np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trained", nargs="+", default=[])
    a = ap.parse_args()
    programs = {"PC": build(False)}
    if shutil.which("qemu-arm") and shutil.which(ARM[0]):
        programs["Cortex-A9"] = build(True)
    total = wrong = 0
    rows = []
    for name, p in [(n, None) for n in a.trained] or [(t, p) for t in PRECISIONS for p in PRECISIONS[t]]:
        net = Network.load(name) if p is None else vectors.network(name, p, 3)
        x = data.load(net.task, "test").x_test[:1] if p is None else vectors.pictures(net, 1, 3)
        model = export_ps.write(net, ROOT / "build" / "ps" / "test.bin")
        trace = {}
        want = classify(net, run(net, x, trace))
        maps = np.concatenate([trace[o.name].reshape(-1) for o in net.ops])
        bad, runs, seen = 0, 0, 0
        for machine, program in programs.items():
            for version, threads in (("plain", 1), ("compiler", 1), ("neon", 1), ("neon", 2)):
                if version != "neon" and machine != "PC" and net.task != "mnist":
                    continue
                s, m = outputs(program, model, x, version, threads, net)
                w = int((s != want).sum()) + int((m != maps).sum())
                if w:
                    at = np.flatnonzero(m != maps)
                    ends = np.cumsum([trace[o.name].size for o in net.ops])
                    print(f"    {machine} {version}, {threads} threads: {w} wrong, first in layer {net.ops[int(np.searchsorted(ends, at[0], 'right'))].name if len(at) else 'classes'}")
                bad, runs, seen = bad + w, runs + 1, seen + s.size + m.size
        total, wrong = total + seen, wrong + bad
        rows.append(dict(network=name, precision=net.precision, runs=runs, values=seen, wrong=bad))
        print(f"{name:14s} {net.precision:28s} {runs} runs, {seen:10,} values, {bad} wrong", flush=True)
    (ROOT / "results" / ("ps_trained.json" if a.trained else "ps_random.json")).write_text(json.dumps(dict(machines=list(programs), rows=rows), indent=1) + "\n")
    print(f"{total:,} values compared on {' and '.join(programs)}, {wrong} differ")
    sys.exit(wrong > 0)
