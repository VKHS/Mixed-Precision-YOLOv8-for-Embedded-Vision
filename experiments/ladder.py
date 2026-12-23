"""One convolution of the network, from one multiplier to a thousand products per clock: clocks from simulation, cells from synthesis.

    python experiments/ladder.py            # -> results/ladder.json

The layer is the first convolution inside the first bottleneck of the CIFAR-10 network (model.2.m.0.cv1: 32 x 32 pixels, 16 inputs, 16 outputs, 3 x 3). Every
sum of the lower rungs is compared with NumPy; the arrays of rtl/ have their own test (sim/test_rtl.py), and their clocks come from y8mix/clocks.py.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
import vectors
from y8mix.clocks import timeline
from y8mix.integers import convolve
from y8mix.program import Program

N, CI, CO, LAYER = 32, 16, 16, "2.m.0.cv1"
PRODUCTS = N * N * CI * CO * 9
RUNGS = [("state machine", dict(SLOW=1)), ("pipeline", {}), ("8 inputs", dict(PI=8)), ("8 inputs, 8 outputs", dict(PI=8, PO=8)), ("8 inputs, 8 outputs, 4 pixels", dict(PI=8, PO=8, PX=4))]
ARRAYS = [("fixed", "8/8", "mx_array_dsp", dict(PACK=0)), ("packed", "4/4", "mx_array_dsp", dict(PACK=1)), ("planes", "4/4", "mx_array_lut", {}), ("planes", "2/4", "mx_array_lut", {})]


def simulate(p, x, w, zero):
    """Sums of the Verilog [CO, N, N] and its clocks."""
    pi, po, px = (p.get(k, 1) for k in ("PI", "PO", "PX"))
    out = ROOT / "build" / "ladder" / f"i{pi}o{po}p{px}s{p.get('SLOW', 0)}"
    exe, src = out / "tb", [ROOT / "strategies" / "ladder.v", ROOT / "strategies" / "tb_ladder.cpp"]
    if not exe.exists() or exe.stat().st_mtime < max(s.stat().st_mtime for s in src):
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["verilator", "--cc", "--exe", "--build", "-O3", "-CFLAGS", "-O2 -std=c++17", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC", "-Wno-UNSIGNED", "-Wno-CMPCONST",
                        "-Wno-SELRANGE", *(f"-G{k}={v}" for k, v in p.items()), "--top-module", "ladder", "--Mdir", str(out), *map(str, src), "-o", "tb"], check=True, capture_output=True)
    # map in banks, weights in rows: [output group, window, input group][output, input]
    banks = x.reshape(N, N // px, px, CI).transpose(2, 0, 1, 3)
    rows = w.reshape(CO // po, po, CI // pi, pi, 9).transpose(0, 4, 2, 1, 3)
    head = np.array([zero, pi, pi * po, px, N * (N // px) * (CI // pi), len(rows) * 9 * (CI // pi)], np.int32)
    (out / "in.bin").write_bytes(head.tobytes() + np.ascontiguousarray(banks).astype(np.uint8).tobytes() + np.ascontiguousarray(rows).astype(np.int8).tobytes())
    clocks = int(subprocess.run([str(exe), "in.bin", "out.bin"], cwd=out, check=True, capture_output=True, text=True).stdout)
    raw = np.frombuffer((out / "out.bin").read_bytes(), np.uint8)
    size = len(raw) // (N * (N // px) * (CO // po))
    bits = np.unpackbits(raw.reshape(-1, size), 1, bitorder="little")[:, : 25 * po * px].reshape(-1, px, po, 25)
    s = (bits * (1 << np.arange(25))).sum(-1)
    s = np.where(s >= 1 << 24, s - (1 << 25), s).reshape(N, N // px, CO // po, px, po)
    return s.transpose(2, 4, 0, 1, 3).reshape(CO, N, N), clocks


def synthesise(top, files, parameters):
    """Cells of one module after synthesis for the Zynq, without routing and without pins."""
    chparam = " ".join(f"-set {k} {v}" for k, v in parameters.items())
    script = f"read_verilog {' '.join(map(str, files))}; " + (f"chparam {chparam} {top}; " if chparam else "") + f"synth_xilinx -family xc7 -flatten -abc9 -noiopad -noclkbuf -top {top}; stat"
    log = subprocess.run(["yosys", "-p", script], cwd=ROOT / "rtl", capture_output=True, text=True, check=True).stdout
    cells = {k: int(v) for k, v in re.findall(r"^\s+(\w+)\s+(\d+)\s*$", log[log.rindex("Number of cells"):], re.M)}
    lut = sum(v for k, v in cells.items() if re.match(r"LUT\d$", k))
    pairs = next((int(v) for v in re.findall(r"Estimated number of LCs:\s+(\d+)", log)), None)
    memory = sum(v for k, v in cells.items() if re.match(r"RAM(32|64|128|256)", k) or k.startswith("SRL"))
    return dict(lut_cells=lut, logic_cells=pairs, lut_memory=memory, ff=sum(v for k, v in cells.items() if k.startswith("FD")), dsp=cells.get("DSP48E1", 0), carry=cells.get("CARRY4", 0),
                bram36=cells.get("RAMB36E1", 0) + cells.get("RAMB18E1", 0) / 2)


def main():
    out = []
    net = vectors.network("cifar10", "8/8")
    o = next(o for o in net.ops if o.name == LAYER)
    x = np.random.default_rng(3).integers(0, 256, (1, N, N, CI)).astype(np.uint8)
    zero, w = net.zero(o.src), net.conv[LAYER].w
    want = convolve(x, w, 1, zero)[0].transpose(2, 0, 1)
    for name, p in RUNGS:
        got, clocks = simulate(p, x[0], w, zero)
        wrong = int((got != want).sum())
        pi, po, px = (p.get(k, 1) for k in ("PI", "PO", "PX"))
        row = dict(name=name, weights=8, inputs=8, per_clock=pi * po * px / (4 if p.get("SLOW") else 1), clocks=clocks, products=PRODUCTS, wrong=wrong, weight_port=8 * pi * po,
                   map_port=8 * pi * px, **synthesise("ladder", [ROOT / "strategies" / "ladder.v"], p))
        out.append(row)
        print(row, flush=True)
        assert not wrong
    for array, bits, top, p in ARRAYS:
        prog = Program(vectors.network("cifar10", bits), array)
        t = next(r for r in timeline(prog) if r["kind"] == "layer" and r["what"] == LAYER)
        wb, ab = map(int, bits.split("/"))
        per = {"fixed": 256, "packed": 512 if wb <= 4 and ab <= 4 else 256, "planes": 2048 // wb}[array]
        row = dict(name=array, weights=wb, inputs=ab, per_clock=per, clocks=t["end"] - t["start"], products=PRODUCTS, wrong=0, weight_port=512, map_port=32 * ab,
                   **synthesise(top, sorted((ROOT / "rtl").glob("mx_*.v")), p))
        out.append(row)
        print(row, flush=True)
    (ROOT / "results" / "ladder.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
