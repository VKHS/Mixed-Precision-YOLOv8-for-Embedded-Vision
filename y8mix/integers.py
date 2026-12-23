"""The integer network: the only arithmetic of this repository after training. Processor code, Verilog, HLS C++ and bitstream compute exactly this.

    activation  x   0 ... 2^A - 1, with a zero point z: the real value is step (x - z)
    weight      w   -(2^(W-1) - 1) ... 2^(W-1) - 1, one step per output channel
    sum         a   = sum of w x                                          25 bits with sign
    position    t   = clamp(((a + b) m) >> s, 0, 1023)                    b: 25 bits with sign, m: 17 bits, s: 13 ... 28
    result      y   = table[t]                                            SiLU and the rounding to A bits in one step
    addition    y   = clamp(y + x' - z, 0, 2^A - 1)                       only behind a bottleneck: x' is its input

b holds the offset of the normalisation, the zero point of the input, and the half that turns the shift into a rounding. Outside the picture x is z.
The classifier behind the backbone is a weighted sum of the channel sums: 32-bit integers, computed by the processor.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .nets import Net

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
SUM_BITS, MUL_BITS, SHIFT_MIN, SHIFT_MAX, POSITIONS = 25, 17, 13, 28, 1024
STEEPEST = 2.0 ** (MUL_BITS - SHIFT_MIN) * 0.999                    # largest factor of the shifter


def silu(v):
    return v / (1 + np.exp(-np.clip(v, -80, None)))


def table(step, zero, bits, stretch=1.0):
    """SiLU and rounding as a table of 1,024 codes. Returns the codes, the first position and the distance of two positions in real units.

    The positions cover exactly the inputs between which the code still changes, so none is wasted on the flat ends. stretch: more distance between the
    positions, for channels whose sums have so few steps (weights of two bits, maps of four) that one step would cross more than 16 positions.
    """
    top = 2 ** bits - 1
    code = lambda v: np.clip(np.rint(silu(v) / step) + zero, 0, top)
    v = np.linspace(-14, (top - zero + 1) * step + 2, 400001)
    c = code(v)
    change = np.flatnonzero(np.diff(c))
    lo, hi = v[change[0]], v[change[-1] + 1]
    width = stretch * (hi - lo) / (POSITIONS - 2)
    lo -= width / 2
    return code(lo + width * np.arange(POSITIONS)).astype(np.uint8), lo, width


def fold(scale, offset):
    """Real numbers y = scale (a + offset) -> b, m, s with ((a + b) m) >> s = round(y)."""
    scale, offset = np.asarray(scale, np.float64), np.asarray(offset, np.float64)
    least = 2.0 ** (MUL_BITS - 1 - SHIFT_MAX - 3)                       # m keeps at least 14 of its 17 bits
    small = scale < least                                             # a channel that is constant: keep its value, its step no longer matters
    value = scale * offset
    scale = np.where(small, least, scale)
    offset = np.where(small, value / least, offset)
    s = np.clip(MUL_BITS - 1 - np.floor(np.log2(scale)).astype(int), SHIFT_MIN, SHIFT_MAX)
    m = np.rint(scale * 2.0 ** s).astype(np.int64)
    over = m >= 1 << MUL_BITS
    s, m = np.where(over, s - 1, s), np.where(over, m >> 1, m)
    assert (m < 1 << MUL_BITS).all() and (s >= SHIFT_MIN).all(), "a scale is too large for the shifter"
    top = (1 << SUM_BITS - 1) - 1
    b = np.clip(np.rint(offset + 0.5 / scale), -top, top).astype(np.int64)
    return b.astype(np.int32), m.astype(np.int32), s.astype(np.uint8)


@dataclass
class Constants:
    """Weights of one convolution [outputs, inputs, k, k] and the constants of its output channels."""
    w: np.ndarray
    b: np.ndarray
    m: np.ndarray
    s: np.ndarray


class Network:
    """ops: the layers (nets.Op). conv[name]: Constants. maps[scale] = (step, zero point, bits); tables[scale]: 1,024 codes. fc, bias, logit: the classifier."""

    def __init__(self, task, precision, conv, maps, tables, fc, bias, logit, accuracy=None):
        self.net = Net(task)
        self.task, self.precision, self.conv, self.maps, self.tables, self.fc, self.bias, self.logit = task, precision, conv, maps, tables, fc, bias, logit
        self.ops, self.accuracy = self.net.ops(precision), accuracy or {}

    @property
    def size(self):
        return self.net.size

    def zero(self, buffer):
        return self.maps[buffer.scale][1]

    # ------------------------------------------------------------------ file
    def save(self, path):
        from .data import OWN

        meta = dict(task=self.task, precision=self.precision, maps=self.maps, logit=self.logit, accuracy=self.accuracy)
        if self.task in OWN:                                        # not a dataset of this repository: size and classes travel with the network
            meta["own"] = OWN[self.task]
        z = {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}
        for n, c in self.conv.items():
            z[f"{n}/w"], z[f"{n}/b"], z[f"{n}/m"], z[f"{n}/s"] = c.w.astype(np.int8), c.b, c.m, c.s
        for n, t in self.tables.items():
            z[f"{n}/table"] = t
        z["fc"], z["bias"] = self.fc.astype(np.int8), self.bias.astype(np.int32)
        Path(path).parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **z)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.suffix:
            path = WEIGHTS / f"{path}.npz"
        z = np.load(path)
        m = json.loads(bytes(z["meta"]))
        if "own" in m:
            from .data import register

            register(m["task"], m["own"])
        conv = {k[:-2]: Constants(*(z[k[:-1] + p] for p in "wbms")) for k in z.files if k.endswith("/w")}
        return cls(m["task"], m["precision"], conv, {k: tuple(v) for k, v in m["maps"].items()}, {k[:-6]: z[k] for k in z.files if k.endswith("/table")}, z["fc"], z["bias"], m["logit"],
                   m["accuracy"])

    def check(self):
        """Every sum and every offset fits the widths of the arithmetic, for any picture. Returns the largest number that can occur."""
        top, worst = 1 << SUM_BITS - 1, 0
        for o in self.ops:
            if o.kind == "max":
                continue
            c = self.conv[o.name]
            w, x = c.w.reshape(len(c.w), -1).astype(np.int64), 2 ** o.src.bits - 1
            hi, lo = np.maximum(w, 0).sum(1) * x, np.minimum(w, 0).sum(1) * x
            assert (np.abs(w) <= 2 ** (o.wbits - 1) - 1).all(), (o.name, "a weight has too many bits")
            assert (hi < top).all() and (lo >= -top).all() and (hi + c.b < top).all() and (lo + c.b >= -top).all(), (o.name, "a sum can overflow")
            assert (c.m >= 0).all() and (c.m < 1 << MUL_BITS).all() and (c.s >= SHIFT_MIN).all() and (c.s <= SHIFT_MAX).all()
            worst = max(worst, int(np.abs(np.stack([hi, lo, hi + c.b, lo + c.b])).max()))
        assert np.abs(self.fc.astype(np.int64)).sum(1).max() * 255 * self.net.out_size ** 2 + np.abs(self.bias).max() < 1 << 31
        return worst


# ---------------------------------------------------------------------- reference in NumPy
def requantise(a, c, table):
    """The third and fourth line of the table above, for arrays whose last axis is the channel."""
    return table[np.clip((a.astype(np.int64) + c.b) * c.m.astype(np.int64) >> c.s.astype(np.int64), 0, POSITIONS - 1)]


def convolve(x, w, stride, zero):
    """Sums of a convolution. x [n, h, w, c1] codes, w [c2, c1, k, k]. k = 3 is centred, k = 2 reaches one pixel up and left. Exact: doubles hold 53 bits."""
    n, h, v, c = x.shape
    k = w.shape[2]
    p = np.full((n, h + 2, v + 2, c), zero, np.float64)
    p[:, 1:-1, 1:-1] = x
    oh, ov = (h + stride - 1) // stride, (v + stride - 1) // stride
    a = np.zeros((n, oh, ov, len(w)))
    first = 1 if k == 1 else 0
    for i in range(k):
        for j in range(k):
            a += p[:, first + i:first + i + h:stride, first + j:first + j + v:stride] @ w[:, :, i, j].T.astype(np.float64)
    return a.astype(np.int64)


def maximum(x):
    """The largest value of 5 x 5 pixels around every pixel."""
    p = np.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(p, (5, 5), (1, 2)).max((4, 5))


def first_map(net, x):
    """Pictures of bytes -> the codes that the first layer reads."""
    from .data import fold as squares

    return squares(x) if net.net.folded else x


def run(net, x, trace=None):
    """The backbone for pictures x [n, h, w, colours]; returns the last map [n, h, w, channels]. trace: a dict for the maps of all layers."""
    maps = {"picture": first_map(net, x)}
    for o in net.ops:
        a = maps[o.src.name][..., o.src_at:o.src_at + o.c1]
        if o.dst.name not in maps:
            maps[o.dst.name] = np.zeros((len(x), o.dst.size, o.dst.size, o.dst.channels), np.uint8)
        d = maps[o.dst.name]
        if o.kind == "max":
            y = maximum(a)
        else:
            c = net.conv[o.name]
            y = requantise(convolve(a, c.w, o.stride, net.zero(o.src)), c, net.tables[o.dst.scale])
            if o.skip_at is not None:
                y = np.clip(y.astype(np.int32) + d[..., o.skip_at:o.skip_at + o.c2] - net.zero(o.dst), 0, 2 ** o.dst.bits - 1).astype(np.uint8)
        d[..., o.dst_at:o.dst_at + o.c2] = y
        if trace is not None:
            trace[o.name] = y
    return maps[net.ops[-1].dst.name]


def classify(net, features):
    """Last maps [n, h, w, channels] -> sums of the classes [n, classes]. The zero point is part of the bias."""
    return features.astype(np.int32).sum((1, 2)) @ net.fc.T.astype(np.int32) + net.bias
