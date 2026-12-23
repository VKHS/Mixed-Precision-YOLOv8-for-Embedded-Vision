"""The accelerator's Verilog as a function: 64-bit words in, 64-bit words out (Verilator, tb/tb_core.cpp)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8mix.program import ARRAYS, KINDS

FLAGS = ["-O3", "--x-assign", "fast", "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTH", "-Wno-DECLFILENAME"]


def compile_core(array="packed", sources=None, name=None, top="mx_core", bench="tb_core.cpp", params=None):
    """Compile a top level with its C++ test bench; returns the program."""
    out = ROOT / "build" / "rtl" / (name or array)
    exe = out / top
    sources = [str(p) for p in sources or sorted((ROOT / "rtl").glob("mx_*.v"))]
    files = [*sources, str(ROOT / "tb" / bench)]
    params = {"ARRAY": KINDS[array]} if params is None else params
    if not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in files):
        out.mkdir(parents=True, exist_ok=True)
        cmd = ["verilator", "--cc", "--exe", "--build", "-j", "2", "-CFLAGS", "-O3 -march=native -std=c++17", "--prefix", "Vtop", *FLAGS, *[f"-G{k}={v}" for k, v in params.items()],
               "--Mdir", str(out), "--top-module", top, *files, "-o", top]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


def run(words, answers=1, exe=None, **options):
    """words [n] of uint64, with `answers` END commands among them. Returns (list of answers, clocks)."""
    exe = exe or compile_core()
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "in"), os.path.join(d, "out")
        np.concatenate([np.asarray(words, np.uint64), np.array([answers], np.uint64)]).tofile(a)
        r = subprocess.run([str(exe), a, b, *[str(x) for k, v in options.items() for x in (f"--{k}", v)]], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
        w = np.fromfile(b, np.uint64).reshape(-1, 2)
    ends = np.flatnonzero(w[:, 1]) + 1
    return [p[:, 0].copy() for p in np.split(w, ends)[:-1]], int(r.stdout.split()[0])


def store(name, rows, key):
    """Rows into results/<name>: a run of a part of the tests replaces its own rows and leaves the others. Results of an array of your own are not kept there."""
    path = ROOT / "results" / name
    rows = [r for r in rows if r["array"] in ARRAYS]
    new = {tuple(r[k] for k in key): r for r in rows}
    old = json.loads(path.read_text()) if path.exists() else []
    out = [new.pop(tuple(r[k] for k in key), r) for r in old] + [r for r in rows if tuple(r[k] for k in key) in new]
    path.write_text(json.dumps(out, indent=1) + "\n")
