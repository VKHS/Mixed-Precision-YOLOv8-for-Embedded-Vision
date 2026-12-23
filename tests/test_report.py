"""pynq/report.py, on the simulated overlay and with a stand-in for the pynq package, so that the part for the real board runs here too."""
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("verilator"), reason="needs Verilator")


@pytest.fixture
def pynq(monkeypatch):
    """What pynq/y8board.py uses of the package, in front of the simulated overlay."""
    from board import Board

    here, ports = {}, []

    class Generator(type):
        mhz = 100.0
        fclk0_mhz = property(lambda c: Generator.mhz, lambda c, f: setattr(Generator, "mhz", 1000 / round(1000 / f)))

    class Clocks(metaclass=Generator):
        pass

    class Overlay:
        def __init__(self, path):
            assert Path(path).with_suffix(".hwh").exists()
            here["board"] = Board(Path(path).stem.split("_")[1])
            self.dma = types.SimpleNamespace(mmio=here["board"])

    class MMIO:
        def __init__(self, base, length):
            self.values = {0x00: 1, 0x14: 1}
            ports.append(self)

        read = lambda self, at: self.values[at]
        write = lambda self, at, v: self.values.update({at: v})

    fake = types.ModuleType("pynq")
    fake.__version__, fake.Clocks, fake.Overlay, fake.MMIO = "3.0.1", Clocks, Overlay, MMIO
    fake.allocate = lambda shape, dtype: here["board"].allocate(shape, dtype)
    monkeypatch.setitem(sys.modules, "pynq", fake)
    monkeypatch.setenv("BOARD", "Pynq-Z2")
    monkeypatch.delenv("Y8MIX_SIMULATE", raising=False)
    Generator.mhz = 100.0
    return types.SimpleNamespace(ports=ports, clocks=Clocks)


def result():
    return json.loads((ROOT / "build" / "report.json").read_text()), (ROOT / "build" / "report.md").read_text()


def test_simulated_report(monkeypatch):
    import report

    monkeypatch.setenv("Y8MIX_SIMULATE", "1")
    assert report.main(["--simulate", "--arrays", "packed", "--networks", "mnist_w4a4", "--pictures", "2"]) == 0
    d, page = result()
    assert "simulated overlay" in page and "all equal, 2 of 2 pictures" in page and " ms | " in page and "/s" not in page
    assert d["networks"][0]["clocks"] == d["networks"][0]["model"] and not d["clocks"]


def test_report_of_a_board(pynq, monkeypatch):
    import report
    from y8board import Classifier

    right = Classifier.run_batch
    monkeypatch.setattr(Classifier, "run_batch", lambda self, x: right(self, x) + (self.logic is not None and self.logic.board.mhz > 130))      # too fast for this board
    assert report.main(["--arrays", "packed", "--networks", "mnist_w4a4", "cifar10_packed", "--pictures", "2"]) == 0
    d, page = result()
    assert page.startswith("**Pynq-Z2** · ") and "pynq 3.0.1" in page and page.count("all equal, 2 of 2 pictures") == 2
    assert [(round(f), ok) for f, ok in d["clocks"]["packed"]["steps"]] == [(100, True), (111, True), (125, True), (143, False)]
    assert "**125 MHz**, wrong at 143 MHz" in page
    assert pynq.clocks.fclk0_mhz == 100 and all(p.values == {0x00: 0, 0x14: 0} for p in pynq.ports)          # the slow clock again; 64 bits on both sides
