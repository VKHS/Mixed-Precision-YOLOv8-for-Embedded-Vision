"""The files that go to the board: parts, addresses, clock, and whether PYNQ's own parser understands them."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

OVERLAYS = sorted((Path(__file__).resolve().parents[1] / "overlay").glob("*.bit"))


@pytest.mark.parametrize("bit", OVERLAYS, ids=lambda p: p.stem)
def test_bitstream_is_for_this_chip(bit):
    head = bit.read_bytes()[:200]
    assert b"7z020clg400" in head
    assert b"\xaa\x99\x55\x66" in head                                 # the word with which a configuration begins
    assert 4_000_000 < bit.stat().st_size < 4_100_000


@pytest.mark.parametrize("bit", OVERLAYS, ids=lambda p: p.stem)
def test_description_belongs_to_the_bitstream(bit):
    text = bit.with_suffix(".hwh").read_text()
    root = ET.fromstring(text)
    assert root.find("SYSTEMINFO").get("DEVICE") == "7z020"
    assert re.search(r'BASEVALUE="0x40400000"', text, re.I)
    names = {r.get("NAME") for r in root.iter("REGISTER")}
    assert {"MM2S_DMACR", "MM2S_SA", "MM2S_LENGTH", "S2MM_DMACR", "S2MM_DA", "S2MM_LENGTH", "IDENT", "CLOCKS"} <= names


@pytest.mark.parametrize("bit", OVERLAYS, ids=lambda p: p.stem)
def test_pynq_reads_the_description(bit):
    frontends = pytest.importorskip("pynqmetadata.frontends")
    m = frontends.Metadata(str(bit.with_suffix(".hwh")))
    port = m.blocks["dma"].ports["S_AXI"]
    assert port.baseaddr == 0x40400000 and port.registers["S2MM_LENGTH"].offset == 0x58
