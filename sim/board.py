"""A simulated PYNQ-Z2 for the board driver: DRAM, registers and the overlay's Verilog behind the PS7 block.

    board = Board()                          # compiles tb/tb_overlay.cpp with Verilator
    c = Classifier(board, "mnist_w8a8")

`allocate` and `mmio` behave like pynq.allocate and pynq.MMIO as far as pynq/y8board.py uses them. Processor and logic share the
DRAM: it is a file that this process and the simulator map into memory.
"""
import mmap
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8mix.program import KINDS

BASE, REGISTERS = 0x10000000, 0x40400000


def compile_overlay(array="packed", sources=None, name=None):
    """Verilator model of the overlay with the PS7 block replaced by tb/ps7_model.v. sources: other files, for example the gates of a bitstream."""
    out = ROOT / "build" / "rtl" / (name or f"overlay_{array}")
    exe = out / "tb_overlay"
    files = [str(p) for p in sources or [*sorted((ROOT / "rtl").glob("mx_*.v")), *sorted((ROOT / "overlay" / "rtl").glob("*.v"))]]
    bench = [str(ROOT / "tb" / "ps7_model.v"), str(ROOT / "tb" / "tb_overlay.cpp")]
    if not exe.exists() or exe.stat().st_mtime < max(Path(p).stat().st_mtime for p in files + bench):
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "-CFLAGS", "-O3 -march=native -std=c++17", "--prefix", "Vtop", "--x-assign", "fast",
                            "--x-initial", "fast", "--noassert", "-Wno-fatal", "-Wno-WIDTH", "-Wno-BLKSEQ", "-Wno-DECLFILENAME", "-Wno-SELRANGE",
                            *([] if sources else [f"-GARRAY={KINDS[array]}"]), "--Mdir", str(out), "--top-module", "mx_overlay", *files, *bench, "-o", "tb_overlay"],
                           capture_output=True, text=True, cwd=ROOT / "rtl")
        if r.returncode:
            raise RuntimeError("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l)[:3000])
    return exe


class Buffer(np.ndarray):
    """As pynq.buffer.PynqBuffer: an array that knows its physical address. The simulation has no caches."""

    release = staticmethod(lambda: None)

    def flush(self): pass

    def invalidate(self): pass

    def freebuffer(self):
        self.release()


class Board:
    simulated, mhz, patience = True, 100, 600.0                          # the gates of a bitstream need seconds for a picture

    def __init__(self, array="packed", megabytes=64, exe=None, **options):
        self.array = array
        file = ROOT / "build" / f"dram_{os.getpid()}_{id(self):x}.bin"
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"")
        os.truncate(file, megabytes << 20)
        with open(file, "r+b") as f:
            self.dram = np.frombuffer(mmap.mmap(f.fileno(), 0), np.uint8)
        self.free = [(0, len(self.dram))]                   # (first byte, bytes) of what nobody uses
        args = [str(x) for k, v in options.items() for x in (f"--{k}", v)]
        self.p = subprocess.Popen([str(exe or compile_overlay(array)), str(file), hex(BASE), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT / "rtl")
        self.mmio = self
        try:
            self.counters()                             # the first answer: the simulator has the file open
        finally:
            file.unlink()                               # the name can go, the memory stays until both processes end

    def _ask(self, replies, *words):
        self.p.stdin.write(np.array(words, np.uint64).tobytes())
        self.p.stdin.flush()
        if replies:
            raw = self.p.stdout.read(8 * replies)
            if len(raw) < 8 * replies:
                raise RuntimeError("the simulation stopped")
            return [int(v) for v in np.frombuffer(raw, np.uint64)]

    # as pynq.MMIO
    def write(self, offset, value):
        self._ask(0, 1, REGISTERS + offset, int(value) & 0xFFFFFFFF)

    def read(self, offset):
        return self._ask(1, 2, REGISTERS + offset)[0]

    # as pynq.allocate
    def allocate(self, shape, dtype=np.uint64, **_):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape)) * dtype.itemsize
        pages = max(1, -(-n // 4096)) * 4096
        k = next((k for k, (_, size) in enumerate(self.free) if size >= pages), None)
        if k is None:
            raise MemoryError("simulated DRAM is full")
        at, size = self.free[k]
        self.free[k:k + 1] = [(at + pages, size - pages)] if size > pages else []
        b = self.dram[at:at + n].view(dtype).reshape(shape).view(Buffer)
        b.physical_address, b.release = BASE + at, lambda: self._release(at, pages)
        return b

    def _release(self, at, pages):
        self.free = sorted([*self.free, (at, pages)])
        joined = []
        for a, n in self.free:
            if joined and sum(joined[-1]) == a:
                joined[-1] = (joined[-1][0], joined[-1][1] + n)
            else:
                joined.append((a, n))
        self.free = joined

    def run(self, clocks):
        self._ask(0, 3, clocks)

    def counters(self):
        """Clocks since the start, words read, words written, violations of the bus protocol."""
        return dict(zip(("clocks", "read", "written", "errors"), self._ask(4, 4)))

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait()
        return self.p.returncode

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
