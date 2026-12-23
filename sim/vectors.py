"""Random networks and pictures. They reach the corners of the arithmetic better than trained ones: extreme weights, sums of both signs, all zero points."""
import numpy as np

from y8mix.integers import POSITIONS, SHIFT_MIN, Constants, Network
from y8mix.nets import Net, Op


def network(task, precision, seed=0, ops=None):
    """A network of the given shape with random numbers. ops: other layers instead of those of the task."""
    g = np.random.default_rng(seed)
    net = Net(task)
    text = " ".join("/".join(map(str, p)) for p in net.precision(precision))
    layers = ops or net.ops(text)
    maps, tables, conv = {"picture": (1 / 255, 0, 8)}, {}, {}
    for o in layers:
        if o.dst.scale not in maps:
            top = 2 ** o.dst.bits - 1
            maps[o.dst.scale] = 0.03, int(g.integers(0, top // 4 + 1)), o.dst.bits
            tables[o.dst.scale] = np.sort(g.integers(0, top + 1, POSITIONS)).astype(np.uint8) if g.random() < 0.5 else g.integers(0, top + 1, POSITIONS).astype(np.uint8)
    for o in layers:
        if o.kind == "max":
            continue
        t, x = 2 ** (o.wbits - 1) - 1, 2 ** o.src.bits - 1
        n = o.c1 * o.k * o.k
        w = g.integers(-t, t + 1, (o.c2, o.c1, o.k, o.k))
        kind = g.integers(0, 6, o.c2)                                  # some outputs with only the largest weights, of one sign or of both
        w[kind == 0] = t
        w[kind == 1] = -t
        w[kind == 2] = np.where(g.random((int((kind == 2).sum()), o.c1, o.k, o.k)) < 0.5, t, -t)
        limit = (1 << 24) // (t * x)                                  # 25-bit sums: leave out inputs if they could overflow
        if n > limit:
            keep = np.zeros(n, bool)
            keep[g.permutation(n)[:limit - 1]] = True
            w = (w.reshape(o.c2, n) * keep).reshape(w.shape)
        spread = np.abs(w).reshape(o.c2, -1).sum(1) * x / 2 + 1
        scale = POSITIONS / spread * g.uniform(0.3, 2.5, o.c2)          # the sums cover the table and leave it on both sides
        s = np.clip(16 - np.floor(np.log2(scale)).astype(int), SHIFT_MIN, SHIFT_MIN + 15)
        m = np.clip(np.rint(scale * 2.0 ** s), 1, (1 << 17) - 1).astype(np.int32)
        room = (1 << 24) - 1 - np.abs(w).reshape(o.c2, -1).sum(1) * x
        b = np.clip(g.integers(-1, 2, o.c2) * spread * g.random(o.c2), -room, room).astype(np.int32)
        conv[o.name] = Constants(w.astype(np.int8), b, m, s.astype(np.uint8))
    r = Network(task, text, conv, maps, tables, g.integers(-127, 128, (net.classes, net.channels)).astype(np.int8), g.integers(-9999, 9999, net.classes).astype(np.int32), 1e-4)
    if ops:
        r.ops = ops
    r.check()
    return r


def pictures(net, n=1, seed=0):
    g = np.random.default_rng(seed + 1000)
    return g.integers(0, 256, (n, net.size, net.size, net.net.colours)).astype(np.uint8)
