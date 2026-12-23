"""How many clocks a picture takes, from the sizes alone. The result equals the counter in the Verilog, to the clock, as long as the stream never pauses.

    timeline(program)            # one row per command: when it starts, when it ends, what it does
    frame_clocks(program)        # from the first word of a picture to its status

Two things run side by side: the control takes words from the stream, one per clock, and the engine computes. Tables may arrive while the engine is at work;
everything else waits for it. So a layer costs the longer of the two: its own computation, or the weights of the next one.
"""
from __future__ import annotations

import numpy as np

from .program import DATA, END, LOAD, READ, RUN, Program

# clocks from the last step of a layer to the end of its last write: array, lanes, table, write port; the maximum filter has a shorter way
WAY = {"fixed": {0: 34, 1: 34}, "packed": {0: 34, 1: 34, 2: 36}, "planes": {0: 28, 2: 29, 3: 32}, "own": {0: 27, 1: 27}}
WAY_MAX = 10


def tail(run, array):
    """Clocks between the last clock of a layer and the moment at which the engine is free."""
    return WAY_MAX if run.max else WAY[array][run.mode] - run.adds - run.rest


def timeline(p: Program):
    rows, t, free = [], 0, 0                                         # t: the clock in which the control takes its next word; free: the engine is idle from here on
    words = p.places["picture"].size ** 2 * p.places["picture"].pitch
    start = max(t + 1, free)
    rows.append(dict(what="picture", kind="data", start=t, end=start + words + 1))
    t = start + words + 1
    for r, loads, tables in zip(p.runs, p.loads, p.table_loads):
        for l in [*loads, *tables]:
            memory = int(l[0]) >> 4 & 3
            n = 1 + (len(l) - 1) * (2 if memory == 2 else 1)
            rows.append(dict(what=r.name, kind=("weights", "constants", "SiLU table")[memory], start=t, end=t + n))
            t += n
        go = max(t + 4, free)
        first = go + 2
        free = first + r.clocks + tail(r, p.array)
        rows.append(dict(what=r.name, kind="layer", start=first, end=free, issue=r.clocks, waited=go - (t + 4), section=r.section))
        t = go + 1
    start = max(t + 1, free)
    rows.append(dict(what="last map", kind="read", start=start, end=start + p.answer_words + 6))
    t = start + p.answer_words + 6
    rows.append(dict(what="end", kind="end", start=t, end=t + 2))
    return rows


def frame_clocks(p: Program):
    return timeline(p)[-1]["end"]


def section_clocks(p: Program):
    """Clocks per section: from the end of the section before to its own end, so that waiting for weights counts for the layer that needs them."""
    out, before = np.zeros(p.net.net.sections, int), None
    for r in timeline(p):
        if r["kind"] == "data":
            before = r["end"]
        if r["kind"] == "layer":
            out[r["section"]] += r["end"] - before
            before = r["end"]
    return out


def setup_clocks(p: Program):
    return len(p.setup)
