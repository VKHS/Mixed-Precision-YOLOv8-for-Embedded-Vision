"""From an integer network to the 64-bit words that the accelerator reads. Everything goes through one stream: tables, pictures, layers.

    p = Program(net, "packed")
    p.setup                  # words that fill the memories of the chip, once (empty if the weights travel with every picture)
    p.frame(picture)         # words of one picture: pixels, layers, the request for the last map, end
    p.features(answer)       # the last map [n, n, channels] and the clocks

Commands (bits 3:0 of the first word):

    1 LOAD   5:4 memory (0 weights, 1 constants, 2 SiLU tables), 27:16 first row, 55:32 words that follow. May run beside a layer.
    2 DATA   14:4 base, 25:15 words per row, 32:26 words per pixel, 39:33 words to write per pixel, 47:40 width, 55:48 height; the pixels follow, row by row
    3 RUN    one layer: three more words, see Run.encode
    4 READ   like DATA; the accelerator answers with the words of the map
    5 END    the accelerator answers with a status word: clocks 31:0, clocks in which a layer was at work 63:32

The feature memory has eight banks of 2,048 words of 64 bits; bank = column modulo 8. A word holds eight channels of a pixel with eight bits, or sixteen
with four. All loops of the hardware work on *quads*, four neighbouring pixels of a row, and on *groups* of eight channels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .integers import SHIFT_MIN, first_map

BANK_WORDS, WEIGHT_ROWS, CONSTANT_ROWS, SLOTS = 2048, 4096, 512, 2
LOAD, DATA, RUN, READ, END = 1, 2, 3, 4, 5
ARRAYS = ("fixed", "packed", "planes")
KINDS = {"fixed": 0, "packed": 1, "planes": 2, "own": 3}                # the parameter ARRAY of rtl/mx_core.v; own: a template, rtl/mx_array_own.v
OUTPUTS = {0: 8, 1: 8, 2: 16, 3: 32}                                   # outputs per clock of the four ways to read a row of weights
U = np.uint64


def pack(*fields):
    """(value, lowest bit, bits) ... -> one 64-bit word."""
    w = 0
    for v, at, n in fields:
        assert 0 <= v < 1 << n, (v, at, n)
        w |= int(v) << at
    return w


def mode(array, wbits, abits):
    """How an array reads the weights of a layer: 0 eight bits, 1 four bits at the speed of eight, 2 four bits and 16 outputs, 3 two bits and 32 outputs."""
    if array == "planes":
        return 0 if wbits > 4 else 2 if wbits > 2 else 3
    return 0 if wbits > 4 else 2 if array == "packed" and abits <= 4 else 1


# ---------------------------------------------------------------------- weights
def weight_rows(w, m, array):
    """Weights [outputs, inputs, k, k] -> rows of 64 bytes and the rows per group of outputs. Byte 8 i + o of a row: input i of the group, output o.

    The steps of a group run over kernel rows, kernel columns and groups of eight inputs, in this order from the outside to the inside.
    """
    c2, c1, k, _ = w.shape
    po, gi = OUTPUTS[m], -(-c1 // 8)
    go, steps = -(-c2 // po), k * k * gi
    f = np.zeros((go * po, gi * 8, k, k), np.int16)
    f[:c2, :c1] = w
    f = f.reshape(go, po, gi, 8, k, k).transpose(0, 4, 5, 2, 3, 1).reshape(go, steps, 8, po)      # [group, step, input, output]
    if m == 0:
        rows = f
    elif m == 1:                                                    # two steps share a row
        if steps % 2:
            f = np.concatenate([f, np.zeros((go, 1, 8, po), np.int16)], 1)
        rows = f[:, 0::2] & 15 | (f[:, 1::2] & 15) << 4
    elif m == 2:
        lo, hi = f[..., :8], f[..., 8:]
        if array == "packed":                                       # one multiplier gets hi 2^10 + lo; the borrow of a negative lo is taken from hi here
            hi = hi - (lo < 0)
        rows = lo & 15 | (hi & 15) << 4
    else:
        rows = sum((f[..., 8 * j:8 * j + 8] & 3) << 2 * j for j in range(4))
    return (rows & 255).astype(np.uint8).reshape(-1, 64), rows.shape[1]


def constant_rows(c):
    """Offset, multiplier and shift of four channels per row, 48 bits each."""
    v = (c.b.astype(np.int64) & (1 << 25) - 1) | c.m.astype(np.int64) << 25 | (c.s.astype(np.int64) - SHIFT_MIN) << 42
    out = np.zeros((-(-len(v) // 4), 4, 6), np.uint8)
    for k in range(6):
        out.reshape(-1, 6)[:len(v), k] = v >> 8 * k & 255
    return out.reshape(-1, 24)


def load(memory, row, data):
    """One LOAD command with its words."""
    data = np.frombuffer(np.ascontiguousarray(data).tobytes(), U)
    return np.concatenate([[U(pack((LOAD, 0, 4), (memory, 4, 2), (row, 16, 12), (len(data), 32, 24)))], data])


# ---------------------------------------------------------------------- maps
@dataclass
class Place:
    """A buffer in the feature memory. Sizes in words per bank."""
    size: int                                     # pixels per side
    channels: int
    bits: int
    base: int = 0

    @property
    def pitch(self):                              # words per pixel
        return -(-self.channels * (1 if self.bits > 4 else 0.5) // 8).__int__()

    @property
    def row(self):
        return -(-self.size // 8) * self.pitch

    @property
    def words(self):
        return self.size * self.row


def distance(src, dst, stride, reach):
    """How far the source has to stand above the result if the result may overwrite it: while row y is written, the rows from stride y - reach on are needed."""
    return max((y + 1) * dst.row - max(0, stride * y - reach) * src.row for y in range(dst.size))


def place(ops, words=BANK_WORDS):
    """Addresses for all buffers, found by trying: every new buffer goes to an end of the memory, next to another one, or over the source that ends here."""
    places, first, last = {}, {}, {}
    for i, o in enumerate(ops):
        for b in (o.src, o.dst):
            places.setdefault(b.name, Place(b.size, b.channels, b.bits))
            first.setdefault(b.name, i if b is o.dst else -1)
            last[b.name] = i
    last[ops[-1].dst.name] = len(ops)
    order, budget = sorted(places, key=lambda n: first[n]), [200000]

    def fits(n, at):
        p = places[n]
        if at < 0 or at + p.words > words:
            return False
        for m in order[:order.index(n)]:
            q = places[m]
            if last[m] < first[n] or at + p.words <= q.base or q.base + q.words <= at:
                continue
            o = ops[first[n]] if first[n] >= 0 else None
            if o is None or o.src.name != m or last[m] != first[n] or q.base - at < distance(q, p, o.stride, 0 if o.k == 1 else 1):
                return False
        return True

    def search(i):
        budget[0] -= 1
        if i == len(order) or budget[0] < 0:
            return i == len(order)
        n = order[i]
        p, near = places[n], {0, words - places[n].words}
        for m in order[:i]:
            if last[m] >= first[n]:
                q = places[m]
                near |= {q.base + q.words, q.base - p.words}
                if first[n] >= 0 and ops[first[n]].src.name == m:
                    near.add(q.base - distance(q, p, ops[first[n]].stride, 0 if ops[first[n]].k == 1 else 1))
        for at in sorted(near, key=lambda a: (min(a, words - a - p.words), a)):
            if fits(n, at):
                p.base = at
                if search(i + 1):
                    return True
        return False

    if not search(0):
        raise ValueError(f"the maps do not fit {words} words per bank; the largest pair needs {max(places[o.src.name].words + places[o.dst.name].words for o in ops)}")
    return places


# ---------------------------------------------------------------------- layers
@dataclass
class Run:
    """One RUN command, a layer or a part of its outputs. Sizes in groups of eight channels, quads and rows."""
    name: str
    section: int
    max: bool
    src: Place
    dst: Place
    stride: int
    k: int
    gi: int                                       # groups of inputs
    go: int                                       # groups of outputs that are computed at once (8, 16 or 32 outputs)
    gw: int                                       # groups of eight outputs to write
    mode: int
    src_at: int                                   # first group of the source, of the result, of the addend
    dst_at: int
    skip_at: int
    skip: bool
    slot: int = 0
    zero_in: int = 0
    zero_out: int = 0
    wbase: int = 0
    cbase: int = 0
    rows: int = 0                                 # rows of weights
    macs: int = 0

    @property
    def quads(self):
        return -(-self.dst.size // 4)

    @property
    def steps(self):
        """Clocks that read inputs, per group of outputs."""
        return self.k * self.k * (1 if self.max else self.gi)

    @property
    def adds(self):
        """Clocks that read the addend: one word holds eight channels, or sixteen with four bits."""
        return -(-OUTPUTS[self.mode] // (16 if self.dst.bits <= 4 else 8)) if self.skip else 0

    @property
    def rest(self):
        """Idle clocks: sixteen lanes need a clock for four outputs of a quad."""
        return max(0, (2 if self.max else OUTPUTS[self.mode] // 4) - self.steps - self.adds)

    @property
    def clocks(self):
        """Clocks in which the layer issues work."""
        return self.dst.size * self.quads * self.go * (self.steps + self.adds + self.rest)

    def encode(self):
        first = {1: 0, 2: 1, 3: 1, 5: 2}[self.k]
        s, d = self.src, self.dst
        return [pack((RUN, 0, 4), (self.max, 4, 1), (self.stride == 2, 5, 1), (s.bits <= 4, 6, 1), (d.bits <= 4, 7, 1), (self.mode, 8, 2), (self.skip, 10, 1), (self.slot, 11, 1),
                     (first, 12, 2), (self.k - 1, 14, 3), (self.gi - 1, 17, 6), (self.go - 1, 23, 5), (self.gw - 1, 28, 6), (self.quads - 1, 34, 5), (d.size - 1, 39, 8),
                     (s.size, 47, 8), (self.adds, 55, 3), (self.rest, 58, 3)),
                pack((s.base, 0, 11), (s.row, 11, 11), (s.pitch, 22, 7), (self.src_at, 29, 7), (d.base, 36, 11), (d.row, 47, 11)),
                pack((d.pitch, 0, 7), (self.dst_at, 7, 7), (self.skip_at, 14, 7), (self.zero_in, 24, 8), (self.zero_out, 32, 8), (s.size, 40, 8)),
                pack((self.wbase, 0, 12), (self.cbase, 16, 9), (self.steps - 1, 32, 10))]


class Program:
    """Commands and tables of one network for one kind of array.

    If all weights and constants fit, they are loaded once. Otherwise every layer brings them along, and they arrive while the layer before is at work;
    layers with more than half a memory of weights are split into parts.

    sections: only the first sections run in the logic; the map that comes back is then the one behind them, and the processor goes on.
    """

    def __init__(self, net, array="packed", sections=None, weight_rows_available=WEIGHT_ROWS):
        assert array in KINDS
        self.net, self.array = net, array
        ops = self.ops = net.ops if sections is None else [o for o in net.ops if o.section < sections]
        self.places, self.runs, tables = place(ops), [], []
        blocks = []                                                 # weights and constants of every run
        half = weight_rows_available // 2
        total = 0
        for o in ops:
            if o.kind != "max":
                m = mode(array, o.wbits, o.src.bits)
                total += len(weight_rows(net.conv[o.name].w, m, array)[0])
        channels = sum(-(-o.c2 // 4) for o in ops if o.kind != "max")
        self.resident = total <= weight_rows_available and channels <= CONSTANT_ROWS
        for o in ops:
            s, d = self.places[o.src.name], self.places[o.dst.name]
            common = dict(section=o.section, src=s, dst=d, stride=o.stride, k=o.k, src_at=o.src_at // 8, zero_in=0 if o.kind == "max" else net.zero(o.src),
                          zero_out=0 if o.kind == "max" else net.zero(o.dst))
            if o.kind == "max":
                g = o.c1 // 8
                self.runs.append(Run(o.name, max=True, gi=1, go=g, gw=g, mode=0, dst_at=o.dst_at // 8, skip_at=0, skip=False, **common))
                blocks.append(None), tables.append(None)
                continue
            m = mode(array, o.wbits, o.src.bits)
            po, c = OUTPUTS[m], net.conv[o.name]
            rows, per = weight_rows(c.w, m, array)
            groups = len(rows) // per
            part = groups if self.resident or len(rows) <= half else half // per
            for g in range(0, groups, part):
                n = min(part, groups - g)
                c2 = min(o.c2, (g + n) * po) - g * po
                name = o.name if part == groups else f"{o.name}, outputs {g * po} to {g * po + c2 - 1}"
                self.runs.append(Run(name, max=False, gi=-(-o.c1 // 8), go=n, gw=-(-c2 // 8), mode=m, dst_at=(o.dst_at + g * po) // 8, skip_at=((o.skip_at or 0) + g * po) // 8, skip=o.skip_at is not None, rows=n * per,
                                     macs=o.macs * c2 // o.c2, **common))
                cut = slice(g * po, g * po + c2)
                from .integers import Constants

                blocks.append((rows[g * per:(g + n) * per], constant_rows(Constants(None, c.b[cut], c.m[cut], c.s[cut]))))
                tables.append(o.dst.scale)
        self._memory(blocks, weight_rows_available)
        self._tables(tables)
        p = self.places["picture"]
        self.head = np.array([self._walk(DATA, p)], U)
        body = []
        for r, w, t in zip(self.runs, self.loads, self.table_loads):
            body += [*w, *t, np.array(r.encode(), U)]
        self.body = body
        self.last = self.places[ops[-1].dst.name]
        self.tail = np.array([self._walk(READ, self.last)], U)
        self.answer_words = self.last.size ** 2 * self.last.pitch

    # -------------------------------------------------------------- memories
    def _memory(self, blocks, available):
        """Rows for weights and constants: one after the other, or in turn at the bottom and at the top, so that the part at work stays untouched."""
        self.setup, self.loads, w, c, turn = [], [], 0, 0, 0
        for r, b in zip(self.runs, blocks):
            if b is None:
                self.loads.append([])
                continue
            nw, nc = len(b[0]), len(b[1])
            if not self.resident:
                assert nw <= available // 2 and nc <= CONSTANT_ROWS // 2
                w, c = (available - nw, CONSTANT_ROWS - nc) if turn else (0, 0)
                turn ^= 1
            r.wbase, r.cbase = w, c
            words = [load(0, w, b[0]), load(1, c, b[1])]
            w, c = w + nw, c + nc
            if self.resident:
                self.setup += words
                self.loads.append([])
            else:
                self.loads.append(words)
        self.weight_rows, self.constant_rows = w, c
        self.setup = np.concatenate(self.setup) if self.setup else np.zeros(0, U)

    def _tables(self, wanted):
        """Two slots: a table that the run before does not use is replaced; one that is still there is not loaded again."""
        slots, self.table_loads, before = [None] * SLOTS, [], None
        for i, (r, t) in enumerate(zip(self.runs, wanted)):
            self.table_loads.append([])
            if t is None:
                continue
            if t not in slots:
                s = next(j for j in range(SLOTS) if j != before)
                slots[s] = t
                self.table_loads[-1].append(load(2, s * 256, self.net.tables[t]))
            r.slot = before = slots.index(t)

    @staticmethod
    def _walk(op, p, first=0, words=None):
        """A map, or `words` words of every pixel from word `first` on."""
        return pack((op, 0, 4), (p.base + first, 4, 11), (p.row, 15, 11), (p.pitch, 26, 7), (words or p.pitch, 33, 7), (p.size, 40, 8), (p.size, 48, 8))

    # -------------------------------------------------------------- one picture
    def pixels(self, picture):
        """A picture of bytes [h, w, colours] -> the words of its first map: every pixel is filled up to eight or sixteen channels."""
        x = first_map(self.net, picture[None])[0]
        p = self.places["picture"]
        out = np.zeros((p.size, p.size, 8 * p.pitch), np.uint8)
        out[..., :x.shape[2]] = x
        return out.reshape(-1).view(U)

    def frame(self, picture, read_all=False):
        """All words of one picture. read_all: every map is sent back behind its layer, for the tests."""
        parts = [self.head, self.pixels(picture)]
        n = 0
        for r, w, t in zip(self.runs, self.loads, self.table_loads):
            parts += [*w, *t, self.body[n + len(w) + len(t)]]
            n += len(w) + len(t) + 1
            if read_all:
                parts.append(np.array([self._walk(READ, r.dst)], U))
        if not read_all:
            parts.append(self.tail)
        return np.concatenate(parts + [np.array([END], U)])

    def batch(self, pictures):
        """Several pictures and one END: the answer holds all last maps, one behind the other, then one status."""
        return np.concatenate([w for x in pictures for w in (self.head, self.pixels(x), *self.body, self.tail)] + [np.array([END], U)])

    def commands(self):
        """The words behind the pixels, the same for every picture."""
        return np.concatenate([*self.body, self.tail, np.array([END], U)])

    def features(self, answer):
        """Words of an answer -> last map [n, n, channels], clocks from the first word to the last, clocks with a layer at work."""
        a = np.asarray(answer, U)
        return unpack(a[:self.answer_words], self.last), int(a[-1]) & 0xFFFFFFFF, int(a[-1]) >> 32


def unpack(words, p):
    """Words of a map in the order of READ -> codes [n, n, channels]."""
    b = np.ascontiguousarray(words).view(np.uint8).reshape(p.size, p.size, -1)
    if p.bits <= 4:
        b = np.stack([b & 15, b >> 4], -1).reshape(p.size, p.size, -1)
    return b[..., :p.channels]


def map_words(x, p):
    """The other way round: codes [n, n, channels] -> words of the feature memory in the order of READ."""
    f = np.zeros((p.size, p.size, p.pitch * (16 if p.bits <= 4 else 8)), np.uint8)
    f[..., :x.shape[2]] = x
    if p.bits <= 4:
        f = f[..., 0::2] | f[..., 1::2] << 4
    return np.ascontiguousarray(f).reshape(-1).view(U)
