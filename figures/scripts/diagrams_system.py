"""The board: processor and logic with their wires, one picture on its way, and the chain of checks."""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from style import ALERT, BASE, BITS, DARK, EDGE, FAINT, INK, NOTE, PACKED, PAPER, PL, PLANES, PS, RESULTS, SOFT, TICK, TINT, W, Canvas, load


def zynq():
    c = Canvas(W, 5.6)
    c.frame(0.1, 0.95, 9.8, 4.55, "Zynq XC7Z020: one chip, two worlds", "none", fill=PAPER)
    # processing system
    c.frame(0.3, 1.15, 3.95, 3.85, "Processing system (PS)", "ps", fill=TINT["ps"])
    for i in range(2):
        c.block(0.48 + 1.84 * i, 3.45, 1.72, 1.1, f"Cortex-A9 core {i}", "650 MHz, NEON:\n16 bytes at once,\n32 KB of level 1", kind="ps", fill=PAPER, size=NOTE)
    c.block(0.48, 2.62, 3.56, 0.58, "Level 2 cache, 512 KB", kind="mem", bold=False)
    c.block(0.48, 1.35, 1.72, 0.95, "Memory", "controller of the\nDRAM", kind="ps", fill=PAPER)
    c.block(2.32, 1.35, 1.72, 0.95, "Ethernet, USB", "Linux, Jupyter,\nPython", kind="ps", fill=PAPER)
    c.arrow([(1.34, 3.45), (1.34, 3.2)], color=PS, both=True)
    c.arrow([(3.18, 3.45), (3.18, 3.2)], color=PS, both=True)
    c.arrow([(1.34, 2.62), (1.34, 2.3)], color=PS, both=True)
    # programmable logic with budgets
    c.frame(5.75, 1.15, 3.95, 3.85, "Programmable logic (PL)", "pl", fill=TINT["pl"])
    rows = [("Look-up tables", "53,200", "any function of 6 bits"), ("Flip-flops", "106,400", "one bit, one clock"), ("DSP slices", "220", "25 × 18 bits, then an adder"), ("Block memories", "140", "36 Kbit, two ports: 630 KB")]
    for i, (n, v, s) in enumerate(rows):
        y = 3.98 - 0.78 * i
        c.block(5.93, y - 0.32, 3.58, 0.68, "", kind="none")
        c.text(6.05, y + 0.12, n, size=NOTE, ha="left", bold=True)
        c.text(6.05, y - 0.12, s, size=TICK, ha="left", color=SOFT)
        c.text(9.38, y + 0.02, v, size=BASE + 3, ha="right", bold=True, color=DARK["pl"])
    # ports between
    c.arrow([(4.25, 3.72), (5.75, 3.72)], color=SOFT, both=True, lw=1.6)
    c.lines(5.0, 4.18, ["GP: registers", "32 bits"], size=TICK, gap=0.18)
    c.arrow([(4.25, 1.82), (5.75, 1.82)], color=INK, both=True, lw=4.0)
    c.lines(5.0, 2.62, ["HP: four ports", "of 64 bits,", "800 MB/s each", "way at 100 MHz"], size=TICK, gap=0.18)
    # outside
    c.block(0.48, 0.12, 1.72, 0.6, "DDR3, 512 MB", kind="mem", bold=False)
    c.arrow([(1.34, 1.35), (1.34, 0.72)], color=INK, both=True, lw=2.4)
    c.block(2.32, 0.12, 1.72, 0.6, "network, webcam", kind="mem", bold=False)
    c.arrow([(3.18, 1.35), (3.18, 0.72)], color=INK, both=True, lw=1.4)
    c.block(6.8, 0.12, 1.85, 0.6, "LEDs, HDMI, buttons", kind="mem", bold=False)
    c.arrow([(7.72, 1.15), (7.72, 0.72)], color=SOFT, lw=1.4, both=True)
    c.save("zynq")


def system():
    c = Canvas(W, 5.75)
    c.frame(0.1, 3.55, 5.0, 2.1, "Python on the processor", "ps", fill=TINT["ps"])
    c.block(0.28, 4.3, 1.45, 0.85, "Classifier", "prepares, names\nthe class", kind="ps", fill=PAPER)
    c.block(1.95, 4.3, 1.45, 0.85, "Accelerator", "buffers, one\ntransfer each way", kind="ps", fill=PAPER)
    c.block(3.62, 4.3, 1.3, 0.85, "Channel", "address, length,\nwait", kind="ps", fill=PAPER)
    c.arrow([(1.73, 4.72), (1.95, 4.72)], color=PS, both=True)
    c.arrow([(3.4, 4.72), (3.62, 4.72)], color=PS, both=True)
    c.lines(0.28, 4.02, ["pynq/y8board.py: the same file drives", "the board and its simulation"], size=TICK, color=SOFT, ha="left", gap=0.19)
    # DRAM
    c.frame(0.1, 0.1, 5.0, 3.1, "DRAM: two buffers, allocated once", "mem", fill="#fafafa")
    c.text(0.28, 2.55, "to the logic", size=TICK, bold=True, ha="left")
    parts = [("header", 0.62, "#dcdcdc", INK), ("pixels", 1.3, BITS[8], PAPER), ("commands, tables", 1.35, PL, PAPER), ("weights*", 1.05, "#8a96a5", PAPER)]
    x = 0.28
    for t, w, f, tc in parts:
        c.rect(x, 1.98, w, 0.42, f, PAPER, 1.2)
        c.text(x + w / 2, 2.19, t, size=TICK, color=tc, bold=tc == PAPER)
        x += w
    c.text(0.28, 1.78, "Only the pixels change from one picture to the next.", size=TICK, color=SOFT, ha="left")
    c.text(0.28, 1.38, "from the logic", size=TICK, bold=True, ha="left")
    x = 0.28
    for t, w, f, tc in (("last map", 1.6, BITS[4], PAPER), ("clocks", 0.7, "#dcdcdc", INK)):
        c.rect(x, 0.81, w, 0.42, f, PAPER, 1.2)
        c.text(x + w / 2, 1.02, t, size=TICK, color=tc, bold=tc == PAPER)
        x += w
    c.text(0.28, 0.42, "* only where they do not fit into the chip", size=TICK, color=SOFT, ha="left")
    c.arrow([(3.1, 4.3), (3.1, 3.2)], color=PS, both=True)
    # logic
    c.frame(6.35, 0.1, 3.55, 5.55, "Overlay in the logic", "pl", fill=TINT["pl"])
    c.block(6.55, 4.3, 3.15, 0.72, "Registers", "those of AMD's AXI DMA, and six more", kind="pl", fill=PAPER)
    c.block(6.55, 2.1, 1.35, 1.0, "DMA, read", "bursts of up\nto 16 words", kind="pl", fill=PAPER)
    c.block(6.55, 0.62, 1.35, 1.0, "DMA, write", "collects whole\nbursts first", kind="pl", fill=PAPER)
    c.block(8.45, 0.62, 1.25, 2.48, "Engine", "backbone,\nlayer by layer;\none array\nof three", kind="pl", fill=PL, color=PAPER)
    c.arrow([(7.22, 4.3), (7.22, 3.1)], color=SOFT)
    c.text(7.32, 3.7, "addresses, lengths", size=TICK, color=SOFT, ha="left")
    c.arrow([(7.9, 2.6), (8.45, 2.6)], color=INK, lw=2.4)
    c.arrow([(8.45, 1.12), (7.9, 1.12)], color=INK, lw=2.4)
    c.text(8.17, 2.76, "64", size=TICK, color=SOFT)
    c.text(8.17, 1.28, "64", size=TICK, color=SOFT)
    # wires
    c.arrow([(4.92, 4.66), (6.55, 4.66)], color=INK, lw=1.4)
    c.text(5.72, 4.82, "GP0, 32 bits", size=TICK, color=SOFT)
    c.text(5.72, 4.5, "4 writes", size=TICK, color=SOFT)
    c.arrow([(5.1, 2.6), (6.55, 2.6)], color=INK, lw=3.2)
    c.arrow([(6.55, 1.12), (5.1, 1.12)], color=INK, lw=3.2)
    c.text(5.72, 1.86, "HP0, 64 bits", size=TICK, color=SOFT)
    c.text(5.72, 1.67, "each way", size=TICK, color=SOFT)
    c.save("system")


def count(name, get):
    p = RESULTS / f"{name}.json"
    return get(json.loads(p.read_text())) if p.exists() else 0


def checks():
    ps = count("ps_random", lambda d: sum(r["values"] for r in d["rows"]))
    rtl = count("rtl_random", lambda d: sum(r["words"] for r in d))
    hls = count("hls", lambda d: sum(r["words"] for r in d))
    over = count("overlay", lambda d: sum(r["values"] for r in d))
    bits = count("bitstream", lambda d: sum(r["values"] for v in d.values() for r in v["rows"]))
    c = Canvas(W, 5.2)
    c.block(0.1, 2.2, 1.95, 1.25, "Training", "PyTorch, rounding\nin the loop", kind="bits")
    c.block(3.15, 1.85, 2.0, 1.95, "Reference", "NumPy, integers only:\nthe definition of\nwhat is right", kind="none", lw=2.0, edge=INK)
    c.arrow([(2.05, 2.82), (3.15, 2.82)], color=INK, lw=1.8)
    c.lines(2.6, 3.3, ["one code apart", "at most"], size=TICK, color=SOFT, gap=0.18)
    rows = [("Processor program", "three versions, on a PC and as code of the Cortex-A9 in an emulator", ps, "values of maps", "ps"),
            ("Verilog, three arrays", "random networks with extreme weights, every map of every layer", rtl, "words of maps", "pl"),
            ("HLS C++, three arrays", "the same streams; every declared width is checked", hls, "words of maps", "pl"),
            ("Board program and overlay", "driver, registers, DMA, a quiet and a slow memory bus", over, "values, maps and sums", "ps"),
            ("The bitstream itself", "read back into gates and wires, driven by the board program", bits, "values, maps and sums", "pl")]
    for i, (t, s, n, u, k) in enumerate(rows):
        y = 4.25 - 1.02 * i
        c.frame(5.9, y, 4.0, 0.88, "", k, fill=TINT[k])
        c.text(6.05, y + 0.68, t, size=NOTE, bold=True, ha="left")
        words = s.split(" ")
        half = next(i for i in range(len(words)) if len(" ".join(words[:i + 1])) > 38 or i == len(words) - 1)
        c.lines(6.05, y + 0.42, [" ".join(words[:half]), " ".join(words[half:])], size=TICK, color=SOFT, ha="left", gap=0.18)
        c.text(9.75, y + 0.68, f"{n:,}", size=NOTE, bold=True, ha="right")
        c.arrow([(5.15, 2.82), (5.5, 2.82), (5.5, y + 0.44), (5.9, y + 0.44)], color=INK, lw=1.4)
    c.lines(4.15, 1.45, ["compared, bit by bit;", "0 differences"], size=NOTE, bold_first=False, gap=0.21)
    c.lines(0.1, 0.62, ["Numbers on the right: values or 64-bit words that were compared", "in the stored test runs (results/)."], size=TICK, color=SOFT, ha="left", gap=0.19)
    c.save("checks")


if __name__ == "__main__":
    zynq()
    system()
    checks()
