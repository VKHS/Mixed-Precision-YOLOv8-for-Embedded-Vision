"""How long the networks take on the Cortex-A9 cores of the PYNQ-Z2, without a board, and what fewer bits change there.

The ARM program runs in QEMU with the plugin of ps/profile, which counts every executed block and simulates the two data caches of the Zynq-7000.
ps/profile/a9model.py turns the counts into clocks; cache misses are charged with latencies measured on Zynq-7000 boards (low: linear reads, AMD "System
Performance Analysis" guide; high: LMBench on the ZC702). Plain Python and NumPy run in the same emulator with the Python of an ARM system; there the number
of instructions is turned into a range with 0.5 to 1 instructions per clock.

Needs a qemu-arm built with --enable-plugins (QEMU_ARM), the compiled plugin, and for the Python versions a folder with an ARM system (ARM_ROOT), see ps/README.md.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ps" / "profile"), str(ROOT / "sim")]
import vectors
from a9model import analyse, read_disassembly
from test_ps import build
from y8mix import export_ps
from y8mix.nets import Net

CLK = 650e6
L2_NS = (11.82, 50.8)        # level-1 miss that hits in level 2: linear reads of 64 KiB; LMBench at 48 KiB, stride 128
DDR_NS = (33.88, 136.6)      # level-2 miss: linear reads of 1 MiB; LMBench at 512 KiB, stride 128
THREADS2 = 1.92              # speed-up of 8-bit convolutions on two cores, mean of four networks (PYNQ-Z1, arXiv 2110.00478)
B = ROOT / "build" / "ps"
QEMU = os.environ.get("QEMU_ARM", "qemu-arm")


def emulate(command, cache=1, extra=()):
    out = B / "profile.txt"
    subprocess.run([QEMU, "-cpu", "cortex-a9", *extra, "-plugin", f"{B}/libtbcount.so,out={out},cache={cache}", *map(str, command)], check=True, capture_output=True)
    return out


def clocks(a):
    """(pipeline, stall low, stall high) in clocks on one core."""
    m = a["cache"]
    hit, miss = m["l1_misses"] - m["l2_misses"], m["l2_misses"]
    return np.array([a["clocks"], (hit * L2_NS[0] + miss * DDR_NS[0]) * CLK * 1e-9, (hit * L2_NS[1] + miss * DDR_NS[1]) * CLK * 1e-9])


def engine(net, version="neon", first=0, last=None):
    """Some layers of one picture: the difference between three and two rounds, so start-up and cold caches do not count."""
    last = len(net.ops) if last is None else last
    model = export_ps.write(net, B / f"profile_{net.task}.bin")
    (B / "x.raw").write_bytes(vectors.pictures(net, 1, 2).tobytes())
    runs = [analyse(emulate([B / "y8ps_arm", model, B / "x.raw", "--version", version, "--repeat", r, "--from", first, "--to", last]), *CODE) for r in (2, 3)]
    c = clocks(runs[1]) - clocks(runs[0])
    f = {k: runs[1]["functions"].get(k, 0) - runs[0]["functions"].get(k, 0) for k in runs[1]["functions"]}
    return dict(macs=sum(o.macs for o in net.ops[first:last]), pipeline=c[0], stall_low=c[1], stall_high=c[2], instructions=runs[1]["instructions"] - runs[0]["instructions"],
                ms=[1e3 * (c[0] + c[1]) / CLK, 1e3 * (c[0] + c[2]) / CLK], functions={k.split("(")[0]: round(v) for k, v in sorted(f.items(), key=lambda t: -t[1])[:6] if v > 0.005 * c[0]})


def instructions(path):
    return sum(int(f[2]) * int(f[3]) for f in map(str.split, open(path)) if f[0] == "T")


def python_version(*args):
    root = Path(os.environ["ARM_ROOT"])
    lib = root / "usr/lib/arm-linux-gnueabihf"
    extra = ["-L", str(root), "-E", f"LD_LIBRARY_PATH={lib}:{lib}/blas:{lib}/lapack", "-E", f"PYTHONHOME={root}/usr", "-E", "PYTHONPATH=", "-E", "OPENBLAS_NUM_THREADS=1"]
    return instructions(emulate([root / "usr/bin/python3.12", ROOT / "ps/profile/python_versions.py", *args], 0, extra))


def inner_loop(code, names, function):
    """The instructions of the innermost loop of a kernel, for the schedule in figures/scripts/diagrams_ps.py."""
    pcs = [a for a in sorted(code) if function in names.get(a, "")]
    ends = [a for a in pcs if code[a].startswith("bne")]
    last = max(ends, key=lambda a: a - int(code[a].split("\t")[1].split()[0], 16) if a - int(code[a].split("\t")[1].split()[0], 16) < 400 else -1)
    first = int(code[last].split("\t")[1].split()[0], 16)
    return [code[a] for a in pcs if first <= a <= last]


def rounded(o):
    return {k: rounded(v) for k, v in o.items()} if isinstance(o, dict) else [rounded(v) for v in o] if isinstance(o, (list, tuple)) else float(f"{o:.6g}") if isinstance(o, (float, np.floating)) else o


if __name__ == "__main__":
    build(True)
    (B / "dis.txt").write_text(subprocess.run(["arm-linux-gnueabihf-objdump", "-d", "-C", "--no-show-raw-insn", str(B / "y8ps_arm")], check=True, capture_output=True, text=True).stdout)
    CODE = read_disassembly(B / "dis.txt")
    res = dict(clock_hz=CLK, l2_ns=L2_NS, ddr_ns=DDR_NS, two_core_speedup=THREADS2, engine={}, sections={}, head={}, python={},
               inner_loop={k: inner_loop(*CODE, f) for k, f in (("8", "kernel_w8"), ("4", "sum_w4"))})

    def show(k, r):
        print(f"{k:34s} {r['macs'] / 1e6:6.2f} M products, one core {r['ms'][0]:8.2f} to {r['ms'][1]:8.2f} ms, {r['macs'] / r['pipeline']:.2f} per clock, {r['functions']}", flush=True)

    for task in ("mnist", "cifar10", "imagenette"):
        for precision in ("8/8", "4/8", "4/4"):
            r = res["engine"][f"{task} {precision} neon"] = engine(vectors.network(task, precision, 1))
            show(f"{task} {precision} neon", r)
    for task in ("mnist", "cifar10"):
        for version in ("compiler", "plain"):
            r = res["engine"][f"{task} 8/8 {version}"] = engine(vectors.network(task, "8/8", 1), version)
            show(f"{task} 8/8 {version}", r)
    for task in ("mnist", "cifar10", "imagenette"):                          # section by section, for the question of where to cut
        for precision in ("8/8", "4/4"):
            net, rows = vectors.network(task, precision, 1), []
            for s in range(Net(task).sections):
                i = [k for k, o in enumerate(net.ops) if o.section == s]
                rows.append(engine(net, "neon", i[0], i[-1] + 1))
            res["sections"][f"{task} {precision}"] = rows
            print(task, precision, "sections, ms on one core:", [[round(v, 2) for v in r["ms"]] for r in rows], flush=True)
    for task in ("mnist", "cifar10", "imagenette"):                          # average and linear layer: what stays on the processor in every version
        net = vectors.network(task, "8/8", 1)
        res["head"][task] = engine(net, "neon", len(net.ops), len(net.ops))["ms"]
        print(task, "classes, ms on one core:", res["head"][task], flush=True)
    if "ARM_ROOT" in os.environ:
        python_version("loops", "8")                                      # leaves the compiled modules behind
        a, b = python_version("loops", "8"), python_version("loops", "264")
        res["python"]["loops"] = dict(instructions_per_mac=(b - a) / 256 / 144)
        print("loops", res["python"]["loops"], flush=True)
        for task in ("mnist", "cifar10"):
            net = vectors.network(task, "8/8", 1)
            net.save(B / f"{task}_random.npz")
            python_version("numpy", str(B / f"{task}_random.npz"), "1")
            a, b = (python_version("numpy", str(B / f"{task}_random.npz"), str(n)) for n in (1, 2))
            macs = sum(o.macs for o in net.ops)
            res["python"][f"numpy {task}"] = dict(macs=macs, instructions=b - a, ms=[1e3 * (b - a) / CLK / ipc for ipc in (1.0, 0.5)])
            res["python"][f"loops {task}"] = dict(macs=macs, ms=[1e3 * macs * res["python"]["loops"]["instructions_per_mac"] / CLK / ipc for ipc in (1.0, 0.5)])
            print("numpy", task, res["python"][f"numpy {task}"], flush=True)
    (ROOT / "results" / "ps_profile.json").write_text(json.dumps(rounded(res), indent=1) + "\n")
