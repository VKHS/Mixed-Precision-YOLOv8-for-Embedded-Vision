"""From a network to commands: memory of the maps, order of the weights, clocks."""
import numpy as np
import pytest

import vectors
from y8mix.clocks import frame_clocks, section_clocks, timeline
from y8mix.nets import TASKS, Net
from y8mix.program import ARRAYS, BANK_WORDS, END, LOAD, RUN, Program, map_words, mode, place, unpack, weight_rows


@pytest.mark.parametrize("task", TASKS)
def test_maps_that_live_together_do_not_touch(task):
    ops = Net(task).ops("8/8")
    places = place(ops)
    first, last = {"picture": -1}, {}
    for i, o in enumerate(ops):
        first.setdefault(o.dst.name, i)
        last[o.src.name] = last[o.dst.name] = i
    for a in places:
        assert 0 <= places[a].base and places[a].base + places[a].words <= BANK_WORDS
        for b in places:
            if a < b and first[a] < last[b] and first[b] < last[a]:               # alive at the same time, more than as source and result
                p, q = places[a], places[b]
                assert p.base + p.words <= q.base or q.base + q.words <= p.base, (a, b)


@pytest.mark.parametrize("array,wbits,abits,outputs", [("fixed", 4, 4, 8), ("packed", 4, 4, 16), ("packed", 4, 8, 8), ("planes", 4, 8, 16), ("planes", 2, 8, 32), ("planes", 8, 8, 8)])
def test_outputs_per_clock(array, wbits, abits, outputs):
    from y8mix.program import OUTPUTS

    assert OUTPUTS[mode(array, wbits, abits)] == outputs


def test_rows_of_two_bit_weights():
    w = np.random.default_rng(0).integers(-1, 2, (32, 8, 1, 1)).astype(np.int8)
    rows, per = weight_rows(w, 3, "planes")
    assert rows.shape == (1, 64) and per == 1
    for i in range(8):
        for o in range(32):
            crumb = int(rows[0, 8 * i + o % 8]) >> 2 * (o // 8) & 3
            assert (crumb ^ 2) - 2 == w[o, i, 0, 0]


def test_map_words_there_and_back():
    from y8mix.program import Place

    for bits, channels in ((8, 24), (4, 48), (4, 8)):
        p = Place(6, channels, bits)
        x = np.random.default_rng(1).integers(0, 2 ** bits, (6, 6, channels)).astype(np.uint8)
        assert (unpack(map_words(x, p), p) == x).all()


def test_a_frame_is_the_same_program_for_every_picture():
    net = vectors.network("mnist", "8/8")
    p = Program(net)
    a, b = (p.frame(x) for x in vectors.pictures(net, 2))
    n = 1 + len(p.pixels(vectors.pictures(net)[0]))
    assert len(a) == len(b) and (a[n:] == b[n:]).all() and (a[1:n] != b[1:n]).any()
    assert a[-1] == END and (p.commands() == a[n:]).all()


def test_weights_travel_only_if_they_must():
    assert Program(vectors.network("cifar10", "4/4")).resident
    big = Program(vectors.network("cifar10", "8/8"))
    assert not big.resident and len(big.setup) == 0
    assert sum(len(w) for l in big.loads for w in l) > 49000


@pytest.mark.parametrize("array", ARRAYS)
def test_fewer_bits_are_never_slower(array):
    c = [frame_clocks(Program(vectors.network("cifar10", t), array)) for t in ("8/8", "4/8", "4/4")]
    assert c[0] >= c[1] >= c[2]


def test_sections_add_up():
    p = Program(vectors.network("mnist", "4/4"))
    rows = timeline(p)
    begin = next(r["end"] for r in rows if r["kind"] == "data")
    end = max(r["end"] for r in rows if r["kind"] == "layer")
    assert section_clocks(p).sum() == end - begin
