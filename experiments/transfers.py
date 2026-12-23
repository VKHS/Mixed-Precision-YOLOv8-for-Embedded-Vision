"""What moves between processor and logic, and what it costs.

    python experiments/transfers.py             # -> results/transfers.json

    networks    clocks per picture for every array and precision, split into sections; words in and out; how well the array is used
    cuts        the first k sections in the logic, the others on the processor: the map at the cut travels through the DRAM
    travelling  the opposite of keeping maps in the chip: every layer gets its maps from the DRAM and sends its result back (Verilog, simulated)

Clocks are those of the Verilog: y8mix/clocks.py equals the simulation clock for clock (sim/test_rtl.py). Processor times come from results/ps_profile.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
import rtl
import vectors
from y8mix.clocks import frame_clocks, section_clocks, timeline
from y8mix.integers import run
from y8mix.nets import TASKS
from y8mix.program import ARRAYS, DATA, END, READ, Program, map_words, unpack

MHZ = 100


def mixed(task, array):
    """Assignments with bits of their own for every section that have been trained for this array."""
    rows = json.loads((ROOT / "results" / "accuracy.json").read_text())
    return list(dict.fromkeys(r["precision"] for r in rows if r["task"] == task and r["name"].endswith("_" + array)))


def peak(array, wbits, abits):
    """Products per clock of an array, if it is always full."""
    return {"fixed": 256, "packed": 512 if wbits <= 4 and abits <= 4 else 256, "planes": 256 if wbits > 4 else 512 if wbits > 2 else 1024}[array]


def networks():
    out = []
    for task in TASKS:
        for array in ARRAYS:
            texts = ["8/8", "4/8", "4/4"] + (["2/8", "2/4"] if array == "planes" else []) + mixed(task, array)
            for text in texts:
                net = vectors.network(task, text)
                p = Program(net, array)
                c, s = frame_clocks(p), section_clocks(p)
                full = sum(o.macs / peak(array, o.wbits, o.src.bits) for o in net.ops if o.kind != "max")
                pw = p.places["picture"]
                out.append(dict(task=task, array=array, precision=net.precision, clocks=c, sections=[int(v) for v in s], macs=sum(o.macs for o in net.ops), resident=p.resident, weight_rows=p.weight_rows if p.resident else None,
                                weight_bytes=sum(o.wbits * o.c1 * o.c2 * o.k * o.k for o in net.ops if o.kind != "max") // 8, words_in=1 + pw.size ** 2 * pw.pitch + len(p.commands()), words_picture=pw.size ** 2 * pw.pitch,
                                words_out=p.answer_words + 1, setup_words=len(p.setup), full=full / c, waited=int(sum(r.get("waited", 0) for r in timeline(p) if r["kind"] == "layer"))))
    return out


def cuts():
    ps, out = json.loads((ROOT / "results" / "ps_profile.json").read_text()), []
    for task in ("mnist", "cifar10", "imagenette"):
        for bits in ("8/8", "4/4"):
            net, rest, two = vectors.network(task, bits), ps["sections"][f"{task} {bits}"], ps["two_core_speedup"]
            whole, head = ps["engine"][f"{task} {bits} neon"]["ms"], ps["head"][task]
            for k in range(net.net.sections + 1):                      # the sections were profiled one by one; together they take the time of the whole program
                ms = [(whole[e] / two - head[e]) * sum(r["ms"][e] for r in rest[k:]) / sum(r["ms"][e] for r in rest) + head[e] for e in (0, 1)]
                row = dict(task=task, precision=bits, sections=k, processor_ms=ms, logic_ms=0.0, words_in=0, words_out=0)
                if k:
                    p = Program(net, "packed", None if k == net.net.sections else k)
                    pw = p.places["picture"]
                    row.update(logic_ms=frame_clocks(p) / MHZ / 1e3, words_in=1 + pw.size ** 2 * pw.pitch + len(p.commands()), words_out=p.answer_words + 1)
                out.append(row)
    return out


def travelling(task, bits, array="packed"):
    """Every layer as a journey: its source (and the addend of a bottleneck) from the DRAM, its result back. The last map has to come out right."""
    net = vectors.network(task, bits)
    p = Program(net, array)
    x = vectors.pictures(net)[0]
    trace = {}
    want = run(net, x[None], trace)[0]
    maps = {"picture": p.pixels(x)}
    codes = {}
    words, moved, transfers = [p.setup], 0, 0
    for r, l, t in zip(p.runs, p.loads, p.table_loads):
        o = next(o for o in net.ops if o.name == r.name)
        per = 16 if r.src.bits <= 4 else 8
        n_in, n_out = -(-o.c1 // per) if o.src.name != "picture" else r.src.pitch, -(-o.c2 // (16 if r.dst.bits <= 4 else 8))
        if o.src.name == "picture":
            words += [np.array([Program._walk(DATA, r.src)], np.uint64), maps["picture"]]
            moved += r.src.size ** 2 * r.src.pitch
        else:
            m = map_words(codes[o.src.name], r.src).reshape(r.src.size ** 2, r.src.pitch)[:, o.src_at // per:o.src_at // per + n_in]
            words += [np.array([Program._walk(DATA, r.src, o.src_at // per, n_in)], np.uint64), m.reshape(-1)]
            moved += m.size
        transfers += 1
        full = codes.setdefault(o.dst.name, np.zeros((o.dst.size, o.dst.size, o.dst.channels), np.uint8))
        if o.skip_at is not None:                                          # the addend lies in the buffer of the result
            q = 16 if r.dst.bits <= 4 else 8
            m = map_words(full, r.dst).reshape(r.dst.size ** 2, r.dst.pitch)[:, o.skip_at // q:o.skip_at // q + n_out]
            words += [np.array([Program._walk(DATA, r.dst, o.skip_at // q, n_out)], np.uint64), m.reshape(-1)]
            moved, transfers = moved + m.size, transfers + 1
        full[..., o.dst_at:o.dst_at + o.c2] = trace[o.name][0]
        q = 16 if r.dst.bits <= 4 else 8
        words += [*l, *t, np.array(r.encode(), np.uint64), np.array([Program._walk(READ, r.dst, o.dst_at // q, n_out)], np.uint64)]
        moved, transfers = moved + r.dst.size ** 2 * n_out, transfers + 1
    words.append(np.array([END], np.uint64))
    a = rtl.run(np.concatenate(words), exe=rtl.compile_core(array))[0][0]
    last = unpack(a[-1 - p.answer_words:-1], p.last)
    assert (last == want).all()
    return dict(task=task, precision=bits, array=array, clocks=int(a[-1]) & 0xFFFFFFFF, words=int(moved), transfers=transfers, at_home=frame_clocks(p), layers=len(p.runs), words_at_home=p.places["picture"].size ** 2 * p.places["picture"].pitch + p.answer_words)


def main():
    out = dict(mhz=MHZ, networks=networks(), cuts=cuts(), travelling=[travelling(t, b) for t in ("mnist", "cifar10") for b in ("8/8", "4/4")])
    (ROOT / "results" / "transfers.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out["networks"]:
        print(f"{r['task']:10s} {r['array']:7s} {r['precision'][:23]:24s} {r['clocks']:9,d} clocks, {100 * r['full']:.0f} % of the array, in {r['words_in']:7,d} out {r['words_out']:6,d} words, {'in the chip' if r['resident'] else 'weights travel'}, waited {r['waited']:,}")
    for r in out["cuts"]:
        print(f"{r['task']:10s} {r['precision']} {r['sections']} sections in the logic: {r['logic_ms']:.2f} + {r['processor_ms'][0]:.2f} to {r['processor_ms'][1]:.2f} ms, {8 * (r['words_in'] + r['words_out']) / 1e3:.0f} KB")
    for r in out["travelling"]:
        print(r)


if __name__ == "__main__":
    main()
