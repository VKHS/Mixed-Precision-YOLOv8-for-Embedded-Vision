"""Image classification on the PYNQ-Z2 with the backbone of YOLOv8n: pictures and commands go to the logic, a map of features comes back.

    from y8board import Classifier, open_board

    c = Classifier(open_board("packed"), "cifar10_w4a4")      # loads overlay/y8mix_packed.bit, PYNQ reads the .hwh next to it
    a = c(picture)                                            # an array of bytes [h, w, 3] or [h, w]
    print(a.name, a.confidence, a.ms)

    c = Classifier(None, "cifar10_w8a8")                      # the same network on the two processor cores alone
    c = Classifier(open_board(), "cifar10_w8a8", sections=2)   # the first two sections in the logic, the rest on the processor

From the metal up:

    Board         bitstream, clock, data port, registers, memory. The only class that needs the pynq package; sim/board.py offers the same members
                  for the simulated overlay (Y8MIX_SIMULATE=1)
    Channel       one direction of the DMA: address, length, wait
    Accelerator   weights and command list of a network; one picture is two transfers, one out and one back
    Classifier    preparation of the picture, backbone in the logic or on the processor, classes
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from y8mix import data, engine
from y8mix.data import CLASSES
from y8mix.integers import Network
from y8mix.program import END, KINDS, Program, unpack


def open_board(array="packed", **options):
    """The board with one of the three overlays, or its simulation when the environment variable Y8MIX_SIMULATE is set."""
    if os.environ.get("Y8MIX_SIMULATE"):
        sys.path.insert(0, str(ROOT / "sim"))
        from board import Board as Simulated

        return Simulated(array, **options)
    return Board(array, **options)


class Board:
    """The overlay in the chip. `mhz` is the clock of the logic; the .hwh asks for 100. `patience`: seconds after which a transfer counts as lost."""
    simulated, patience = False, 5.0

    def __init__(self, array="packed", mhz=None, bitfile=None):
        try:
            from pynq import MMIO, Clocks, Overlay, allocate
        except ImportError as e:
            raise ImportError("This Python does not have the pynq package. On the board: sudo -i, then source /etc/profile.d/pynq_venv.sh, or use a "
                              "terminal of Jupyter. On a PC: set Y8MIX_SIMULATE=1.") from e
        self.array = array
        self.overlay = Overlay(str(bitfile or ROOT / "overlay" / f"y8mix_{array}.bit"))
        self.clocks = Clocks
        self.clock(mhz)
        # The logic uses the high-performance port 0 with 64 bits. Its width is a setting of the processing system that the
        # boot image has made, and loading an overlay does not touch it: bit 0 of two control registers means 32 bits.
        port = MMIO(0xF8008000, 0x1000)
        for control in (0x00, 0x14):                                     # read side, write side
            port.write(control, port.read(control) & ~1)
        self.mmio = self.overlay.dma.mmio                                # registers of the DMA
        self.allocate = allocate                                         # physically contiguous memory

    def clock(self, mhz=None):
        """Another clock for the logic, while it rests. Returns the one that the generator can make: 1,000 MHz divided by a whole number."""
        if mhz:
            self.clocks.fclk0_mhz = mhz
        self.mhz = self.clocks.fclk0_mhz
        return self.mhz


class Channel:
    """One direction of the DMA. Registers of AMD's AXI DMA in direct mode (PG021); overlay/rtl/mx_dma.v has the same ones."""
    CONTROL, STATUS, ADDRESS, LENGTH = 0x00, 0x04, 0x18, 0x28
    MOST = ((1 << 23) - 1) // 8                                        # words of one transfer: the length register has 23 bits for the bytes

    def __init__(self, mmio, base, patience=5.0):
        self.mmio, self.base, self.patience = mmio, base, patience

    def run(self):
        self.mmio.write(self.base + self.CONTROL, 1)

    def start(self, buffer, words):
        if words > self.MOST:
            raise ValueError(f"{words:,} words are too many for one transfer, the length register ends at {self.MOST:,}")
        self.mmio.write(self.base + self.ADDRESS, buffer.physical_address)
        self.mmio.write(self.base + self.LENGTH, 8 * words)                # this write starts the transfer

    def wait(self, seconds=None):
        end = time.monotonic() + (seconds or self.patience)
        while True:
            s = self.mmio.read(self.base + self.STATUS)
            if s & 2:                                                    # idle: complete
                return
            if s & 0x70:
                raise RuntimeError(f"DMA error, status {s:#x}: {'answer longer than the buffer' if s & 0x10 else 'bad address'}")
            if time.monotonic() > end:
                raise TimeoutError(f"the transfer did not end, status {s:#x}; Accelerator.status() tells more")


class Accelerator:
    """A network in the chip. One buffer holds the complete transfer of a picture: header, pixels, commands, and the weights if they do not fit the chip.
    Only the pixels change, so a picture costs two register writes per direction.
    """
    STATES = ("ready", "tables", "tables", "picture", "map", "command", "command", "command", "start of a layer", "waiting for the layer", "end", "map", "", "", "", "layer at work")

    def __init__(self, board, net, sections=None):
        self.board, self.mmio, self.mhz, self.net = board, board.mmio, board.mhz, net
        ident = self.mmio.read(0x60)
        if ident and ident >> 8 != 0x4D5838:
            raise RuntimeError(f"no backbone accelerator at the registers (identification {ident:#x})")
        self.array = list(KINDS)[(ident & 255) - 1] if ident else board.array  # AMD's DMA has no such register and answers 0
        self.send, self.receive = (Channel(self.mmio, base, board.patience) for base in (0x00, 0x30))
        p = self.program = Program(net, self.array, sections)
        self.reset()
        self.answer = self._buffer(p.answer_words + 1)
        self.tables, self.setup_clocks = None, 0
        if len(p.setup):
            self.tables = self._buffer(len(p.setup) + 1)
            self.tables[:-1] = p.setup
            self.tables[-1] = END                                       # the chip answers when everything has arrived
            self.tables.flush()
        self.load()
        commands = p.commands()
        self.words = p.places["picture"].size ** 2 * p.places["picture"].pitch
        self.frame = self._buffer(1 + self.words + len(commands))
        self.frame[:1], self.frame[1 + self.words:] = p.head, commands
        self.frame.flush()
        self.pixels = np.asarray(self.frame)[1:1 + self.words].view(np.uint8)
        self.clocks = self.work = 0

    def _buffer(self, words):
        return self.board.allocate(shape=(int(words),), dtype=np.uint64)

    def _transfer(self, data, words, answer=None):
        answer = self.answer if answer is None else answer
        self.receive.start(answer, len(answer))
        self.send.start(data, len(data))
        self.receive.wait()
        answer.invalidate()
        return np.array(answer[:words])

    def load(self):
        """The weights go into the chip, if they fit. This happens again by itself when another network has been at work there."""
        if self.tables is not None:
            self.setup_clocks = int(self._transfer(self.tables, 1)[0]) & 0xFFFFFFFF
        self.board.network = self

    def reset(self):
        """Back to the state after loading, also when a transfer hangs. The tables in the chip survive."""
        self.mmio.write(0x00, 4)
        while self.mmio.read(0x00) & 4:
            pass
        self.send.run()
        self.receive.run()

    def status(self):
        s = self.mmio.read(0x6C)
        return dict(state=self.STATES[s & 15], sending=bool(s & 16), receiving=bool(s & 32), words_to_logic=s >> 8 & 127, words_to_memory=s >> 16 & 127)

    def __call__(self, picture):
        """A picture [size, size, colours] of bytes -> the last map as codes [n, n, channels]. self.clocks: clocks in the logic."""
        if self.board.network is not self:
            self.load()
        engine.words(self.net, picture, 8 * self.program.places["picture"].pitch, self.pixels)
        self.frame.flush()
        features, self.clocks, self.work = self.program.features(self._transfer(self.frame, len(self.answer)))
        return features

    def batch(self, pictures):
        """Many pictures in one transfer, for datasets: no work for the processor between them. Returns maps [k, n, n, channels]. What is too long for one
        transfer of the DMA, for example sixteen colour pictures whose weights travel with them, is divided."""
        most = max(1, min((Channel.MOST - 1) // (len(self.frame) - 1), (Channel.MOST - 1) // self.program.answer_words))
        if len(pictures) > most:
            parts, clocks = [], 0
            for k in range(0, len(pictures), most):
                parts.append(self.batch(pictures[k:k + most]))
                clocks += self.clocks
            self.clocks = clocks
            return np.concatenate(parts)
        if self.board.network is not self:
            self.load()
        words, n = self.program.batch(pictures), self.program.answer_words
        data_, answer = self._buffer(len(words)), self._buffer(n * len(pictures) + 1)
        data_[:] = words
        data_.flush()
        out = self._transfer(data_, len(answer), answer)
        self.clocks = int(out[-1]) & 0xFFFFFFFF
        maps = np.stack([unpack(out[k * n:(k + 1) * n], self.program.last) for k in range(len(pictures))])
        for b in (data_, answer):
            getattr(b, "freebuffer", lambda: None)()
        return maps

    def maps(self, picture):
        """For checks: after every layer the buffer that it writes comes back. Returns {layer: codes [n, n, channels of the layer]}."""
        if self.board.network is not self:
            self.load()
        p = self.program
        words, sizes = p.frame(picture, read_all=True), [r.dst.size ** 2 * r.dst.pitch for r in p.runs]
        data_, answer = self._buffer(len(words)), self._buffer(sum(sizes) + 1)
        data_[:] = words
        data_.flush()
        got, at, out = self._transfer(data_, len(answer), answer), 0, {}
        for r, n in zip(p.runs, sizes):
            m, at = unpack(got[at:at + n], r.dst), at + n
            name = r.name.split(",")[0]
            part = m[..., 8 * r.dst_at:8 * (r.dst_at + r.gw)]
            out[name] = part if name not in out else np.concatenate([out[name], part], 2)
        for b in (data_, answer):
            getattr(b, "freebuffer", lambda: None)()
        return out


class Answer:
    """What the classifier says about one picture."""

    def __init__(self, sums, names, scale, ms, clocks):
        z = sums * scale
        p = np.exp(z - z.max())
        self.sums, self.probabilities = sums, p / p.sum()
        order = np.argsort(-self.probabilities, kind="stable")
        self.index, self.name, self.confidence = int(order[0]), names[order[0]], float(self.probabilities[order[0]])
        self.top = [(names[i], float(self.probabilities[i])) for i in order[:5]]
        self.ms, self.clocks = ms, clocks

    def __repr__(self):
        where = f"{self.ms['logic']:.2f} ms in the logic" if self.clocks else f"{self.ms['answer']:.1f} ms on the processor"
        return f"{self.name} ({100 * self.confidence:.0f} %), {where}"


class Classifier:
    """board: what open_board() returns, or None for the processor alone. net: a name in weights/ or a Network.
    sections: how many sections of the backbone run in the logic (default: all); the others and the classes are computed by the processor."""

    def __init__(self, board, net, sections=None, threads=2, version="neon"):
        self.net = Network.load(net) if isinstance(net, (str, Path)) else net
        n = self.net.net
        self.names, self.size, self.colours = CLASSES[self.net.task], n.size, n.colours
        self.sections = 0 if board is None else n.sections if sections is None else sections
        self.logic = Accelerator(board, self.net, None if self.sections == n.sections else self.sections) if self.sections else None
        self.first = len(self.logic.program.ops) if self.logic else 0          # the first layer on the processor
        self.processor = engine.Engine(self.net, threads, version) if self.first < len(self.net.ops) else None

    def prepare(self, picture):
        """Middle square, area average down to the input size of the network, grey or colour as the task wants it."""
        x = np.asarray(picture, np.uint8)
        x = x[..., None] if x.ndim == 2 else x
        return x if x.shape == (self.size, self.size, self.colours) else engine.prepare(x, self.size, self.colours)

    def run(self, x):
        """A prepared picture -> sums of the classes."""
        if not self.logic:
            return self.processor(x[None])[0]
        features = self.logic(x)
        if not self.processor:
            return engine.classify(self.net, features[None])[0]
        self.processor.put(self.first, features, source=True)
        self.processor.part(self.first, len(self.net.ops))
        return self.processor.sums()

    def run_batch(self, x):
        """Prepared pictures [k, size, size, colours] -> sums [k, classes]."""
        if self.logic and not self.processor:
            return engine.classify(self.net, self.logic.batch(x))
        return np.stack([self.run(p) for p in x])

    def __call__(self, picture):
        t0 = time.perf_counter()
        x = self.prepare(picture)
        t1 = time.perf_counter()
        sums = self.run(x)
        t2 = time.perf_counter()
        clocks = self.logic.clocks if self.logic else 0
        ms = dict(prepare=1e3 * (t1 - t0), answer=1e3 * (t2 - t1), logic=clocks / self.logic.mhz / 1e3 if self.logic else 0.0)
        return Answer(sums, self.names, self.net.logit, ms, clocks)
