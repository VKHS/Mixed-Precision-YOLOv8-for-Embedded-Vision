"""The program of the board on the simulated overlay: registers, errors, sections, batches."""
import shutil

import numpy as np
import pytest

import vectors
from y8mix.integers import classify, run

pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.fixture(scope="module")
def board():
    from board import Board

    return Board("packed")


@pytest.fixture(scope="module")
def net():
    return vectors.network("mnist", "4/8 4/4 4/4 8/8", seed=8)


def test_identification(board):
    assert board.read(0x60) == 0x4D583802
    a, b = board.read(0x64), board.read(0x64)
    assert b > a


def test_whole_backbone_and_its_parts(board, net):
    from y8board import Classifier

    x = vectors.pictures(net, 2)
    want = classify(net, run(net, x))
    for sections in (None, 1, 3):
        c = Classifier(board, net, sections)
        assert (np.stack([c.run(p) for p in x]) == want).all(), sections


def test_batch_and_processor(board, net):
    from y8board import Classifier

    x = vectors.pictures(net, 5, seed=2)
    assert (Classifier(board, net).run_batch(x) == Classifier(None, net).run_batch(x)).all()


def test_simulated_memory_is_given_back(board, net):
    from y8board import Classifier

    c, x = Classifier(board, net), vectors.pictures(net, 3, seed=6)
    before = list(board.free)
    for _ in range(3):
        c.run_batch(x)
    assert board.free == before
    a, b = board.allocate((600,)), board.allocate((5,), np.uint8)
    assert b.physical_address == a.physical_address + 8192
    a.freebuffer(), b.freebuffer()
    assert board.free == before


def test_two_networks_take_turns(board, net):
    """Both keep their weights in the chip, in the same places. The one that comes back has to load them again."""
    from y8board import Classifier

    other = vectors.network("mnist", "2/8", seed=9)
    a, b, x = Classifier(board, net), Classifier(board, other), vectors.pictures(net, 3, seed=5)
    assert a.logic.program.resident and b.logic.program.resident
    want = [classify(n, run(n, x)) for n in (net, other)]
    for k in range(3):
        assert (a.run(x[k]) == want[0][k]).all() and (b.run(x[k]) == want[1][k]).all()
    assert (a.run_batch(x) == want[0]).all() and (b.run_batch(x) == want[1]).all()


def test_a_long_batch_is_divided(board, net, monkeypatch):
    """The length register of the DMA has 23 bits. Twenty colour pictures with their weights are longer than that."""
    from y8board import Channel, Classifier

    c, x = Classifier(board, net), vectors.pictures(net, 5, seed=4)
    whole, clocks = c.run_batch(x), c.logic.clocks
    transfers = []
    start = Channel.start
    monkeypatch.setattr(Channel, "MOST", 2 * len(c.logic.frame) + 1)
    monkeypatch.setattr(Channel, "start", lambda self, b, n: (transfers.append(n), start(self, b, n))[1])
    assert (c.run_batch(x) == whole).all()
    assert len(transfers) == 6 and max(transfers) <= Channel.MOST                 # 2 + 2 + 1 pictures, there and back
    assert abs(c.logic.clocks - clocks) < 0.02 * clocks
    with pytest.raises(ValueError):
        c.logic.send.start(c.logic.frame, Channel.MOST + 1)


def test_answer(board, net):
    from y8board import Classifier

    c = Classifier(board, net)
    photo = np.random.default_rng(1).integers(0, 256, (70, 100, 3)).astype(np.uint8)
    a = c(photo)
    assert a.name in c.names and abs(a.probabilities.sum() - 1) < 1e-6 and a.clocks > 0
    assert len(a.top) == 5 and a.top[0][0] == a.name


def test_a_transfer_that_hangs_and_the_way_back(board, net):
    from y8board import Accelerator

    logic = Accelerator(board, net)
    x = vectors.pictures(net, 1, seed=3)[0]
    want = logic(x).copy()
    with pytest.raises(TimeoutError):                                     # an answer is expected, but nothing was sent
        logic.receive.start(logic.answer, len(logic.answer))
        logic.receive.wait(0.2)
    logic.reset()
    assert (logic(x) == want).all()
    assert logic.status()["state"] == "ready"
