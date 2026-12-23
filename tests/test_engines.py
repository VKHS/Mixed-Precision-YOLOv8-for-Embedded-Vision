"""One small network through every version of the arithmetic: processor, Verilog with three arrays, HLS C++."""
import shutil

import numpy as np
import pytest

import vectors
from y8mix.clocks import frame_clocks
from y8mix.engine import Engine, prepare, words
from y8mix.integers import classify, run
from y8mix.program import Program

ARRAYS = ("fixed", "packed", "planes")
verilator = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.mark.parametrize("text", ["8/8", "4/8 4/4 2/8 2/4"])
@pytest.mark.parametrize("version", ["plain", "compiler", "neon"])
def test_processor(text, version):
    net = vectors.network("mnist", text, seed=3)
    x = vectors.pictures(net, 3)
    want = classify(net, run(net, x))
    for threads in (1, 2):
        assert (Engine(net, threads, version)(x) == want).all()


def test_processor_in_two_parts():
    net = vectors.network("mnist", "4/8 4/4 8/8 4/4")
    x = vectors.pictures(net)[0]
    a, b, trace = Engine(net), Engine(net), {}
    run(net, x[None], trace)
    cut = next(i for i, o in enumerate(net.ops) if o.section == 2)
    a.picture(x), a.part(0, cut)
    m = a.get(cut - 1)
    assert (m == trace[net.ops[cut - 1].name][0]).all()
    b.put(cut, m, source=True), b.part(cut, len(net.ops))
    assert (b.sums() == Engine(net)(x[None])[0]).all()


def test_pictures_for_the_logic():
    from y8mix import data

    net = vectors.network("mnist", "8/8")
    x = vectors.pictures(net)[0]
    p = Program(net)
    assert (words(net, x, 8 * p.places["picture"].pitch).reshape(-1).view(np.uint64) == p.pixels(x)).all()
    frame = np.random.default_rng(0).integers(0, 256, (90, 120, 3)).astype(np.uint8)
    for size, colours in ((32, 1), (32, 3), (45, 3)):
        assert (prepare(frame, size, colours) == data.prepare(frame, size, colours)).all()


@verilator
@pytest.mark.parametrize("array", ARRAYS)
def test_verilog(array):
    from test_rtl import compare

    for text in ("8/8", "4/4 4/8 4/4 8/4") + (("2/8 2/4 4/4 2/4",) if array == "planes" else ()):
        net = vectors.network("mnist", text, seed=5)
        n, wrong, _ = compare(net, array, vectors.pictures(net, seed=1)[0])
        assert n > 2000 and not wrong


@verilator
def test_clock_model():
    import rtl

    net = vectors.network("mnist", "4/4", seed=6)
    for array in ARRAYS:
        p = Program(net, array)
        answer = rtl.run(np.concatenate([p.setup, p.frame(vectors.pictures(net)[0])]), exe=rtl.compile_core(array))[0][0]
        setup = len(p.setup)
        assert (int(answer[-1]) & 0xFFFFFFFF) - setup == frame_clocks(p)


def test_hls():
    from test_hls import compile_hls
    from test_rtl import compare

    net = vectors.network("mnist", "4/8 4/4 4/4 8/8", seed=7)
    n, wrong, _ = compare(net, "packed", vectors.pictures(net)[0], exe=compile_hls("packed", True))
    assert n > 2000 and not wrong
