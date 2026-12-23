"""The bits themselves: a bitstream is read back into gates and wires, and the board program runs on them.

    python sim/test_bitstream.py overlay/y8mix_packed.bit --database prjxray-db

overlay/readback.py turns configuration bits into a netlist of look-up tables, flip-flops, memories and DSP slices without looking at any file of
synthesis or placement. The same bus, driver and pictures as in sim/test_overlay.py follow: every sum of the classes, every code of the maps and the
number of clocks have to be those of the Verilog. Needs the database of Project X-Ray (git clone https://github.com/openXC7/prjxray-db) and 8 GB of memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "pynq"), str(ROOT), str(ROOT / "overlay")]
from board import Board, compile_overlay
from readback import LEDS, readback
from test_overlay import exercise, pictures
from y8mix.integers import Network


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bit", type=Path)
    ap.add_argument("--database", required=True)
    ap.add_argument("--networks", nargs="+", help="default: eight bits, four bits, four and eight, and for the array without multipliers two bits as well")
    ap.add_argument("--pictures", type=int, default=2)
    a = ap.parse_args()
    name, t = a.bit.stem, time.time()
    a.networks = a.networks or ["mnist_w8a8", "mnist_w4a4", "fashion_w4a8"] + ["fashion_planes"] * ("planes" in name)
    net = ROOT / "build" / f"readback_{name}.v"
    net.parent.mkdir(exist_ok=True)
    info = readback(a.bit, a.database, net, LEDS)
    print(f"{a.bit.name}: {info['switches']:,} switches, cells {info['cells']}, {info['bits_without_meaning']} bits without a meaning, {time.time() - t:.0f} s", flush=True)
    t = time.time()
    exe = compile_overlay(sources=[net, ROOT / "tb" / "readback_cells.v"], name=f"readback_{name}")
    print(f"compiled in {time.time() - t:.0f} s", flush=True)
    board, rows, bad = Board(exe=exe), [], info["bits_without_meaning"]
    for n in a.networks:
        t = time.time()
        net = Network.load(n)
        r = exercise(board, net, pictures(net, a.pictures))
        wrong = r["different"] + (r["clocks"] != r["model"])
        bad += wrong
        rows.append(dict(network=n, **r))
        print(f"    {n:16s} {r['values']:8,d} values, {r['different']} differ, {r['clocks']:9,d} clocks (model {r['model']:9,d})   {r['answer']}   {time.time() - t:.0f} s", flush=True)
    c = board.counters()
    c["violations"] = c.pop("errors")
    bad += c["violations"]
    file = ROOT / "results" / "bitstream.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    if "own" not in name:                                              # results of an array of your own are not kept there
        file.write_text(json.dumps({**old, name: dict(errors=int(bad), rows=rows, **info, **c)}, indent=1) + "\n")
    print(f"{sum(r['values'] for r in rows):,} values, {bad} errors")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
