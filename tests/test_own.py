"""Sets of pictures that do not belong to this repository: from folders to arrays, into a network file, and through the engine."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

import vectors
from test_rtl import compare
from y8mix import data, nets
from y8mix.engine import Engine
from y8mix.integers import Network, classify, run


@pytest.fixture
def clean():
    """The register of datasets as it was before."""
    kept = [dict(d) for d in (data.OWN, data.CLASSES, data.TITLES, data.SIZE, nets.TASKS)]
    yield
    for d, k in zip((data.OWN, data.CLASSES, data.TITLES, data.SIZE, nets.TASKS), kept):
        d.clear(), d.update(k)


def folder(root, names, each=10, side=(70, 90)):
    g = np.random.default_rng(1)
    for n in names:
        (root / n).mkdir(parents=True)
        for k in range(each):
            Image.fromarray(g.integers(0, 256, (*side, 3)).astype(np.uint8)).save(root / n / f"{k}.png")
    return root


def test_collect(tmp_path, monkeypatch, clean):
    monkeypatch.setattr(data, "DATA", tmp_path / "data")
    counts = data.collect(folder(tmp_path / "a", ["cat", "dog", "owl"]), "zoo", size=64, colours=1, mirror=False)
    assert counts["train"].tolist() == [8, 8, 8] and counts["test"].tolist() == [2, 2, 2]
    data.OWN.clear(), data.CLASSES.pop("zoo"), nets.TASKS.pop("zoo")                       # another program, or the board, which has the test pictures alone
    (tmp_path / "data" / "zoo.npz").unlink()
    d = data.load("zoo", "test")
    assert d.x_test.shape == (6, 64, 64, 1) and d.classes == ["cat", "dog", "owl"] and nets.Net("zoo").classes == 3 and not data.OWN["zoo"]["mirror"]


def test_folders_for_training_and_test(tmp_path, monkeypatch, clean):
    monkeypatch.setattr(data, "DATA", tmp_path / "data")
    folder(tmp_path / "b" / "train", ["left", "right"], 5), folder(tmp_path / "b" / "val", ["left", "right"], 3)
    counts = data.collect(tmp_path / "b", "signs", size=32, shape="small")
    assert counts["train"].tolist() == [5, 5] and counts["test"].tolist() == [3, 3]
    assert data.load("signs").x_train.shape == (10, 38, 38, 3)


def test_names_of_this_repository_are_taken(clean):
    with pytest.raises(ValueError):
        data.register("mnist", dict(size=32, colours=1, classes=["a", "b"], shape="small", mirror=True))


@pytest.mark.parametrize("size, colours, shape", [(32, 3, "small"), (64, 3, "whole"), (96, 1, "whole")])
def test_every_size_in_the_engine(tmp_path, clean, size, colours, shape):
    """File, reference, processor and Verilog agree for a network with another picture size, another number of colours and seven classes."""
    data.register("other", dict(size=size, colours=colours, classes=list("abcdefg"), shape=shape, mirror=True))
    net = vectors.network("other", "4/8" if size == 64 else "4/4", size)
    net.save(tmp_path / "other.npz")
    data.OWN.clear(), nets.TASKS.pop("other")
    net = Network.load(tmp_path / "other.npz")
    assert net.net.classes == 7 and json.dumps(data.OWN["other"])
    x = vectors.pictures(net, 1, 1)
    assert (Engine(net)(x) == classify(net, run(net, x))).all()
    if shutil.which("verilator"):
        words, wrong, _ = compare(net, "packed", x[0])
        assert words and not wrong
