"""The model file of the processor engine (ps/engine.h): one record per layer, then weights, constants and tables.

    python -m y8mix.export_ps cifar10_w8a8 model.bin
"""
from __future__ import annotations

import struct
import sys

import numpy as np

from .integers import Network


def arrange(ops):
    """Byte offsets of the buffers in the arena: buffers that are never alive at the same time share their place. Returns {name: offset}, bytes."""
    size, first, last = {}, {}, {}
    for i, o in enumerate(ops):
        for b in (o.src, o.dst):
            size[b.name] = (b.size * b.size * b.channels + 63) // 64 * 64
            first.setdefault(b.name, i if b is o.dst else -1)
            last[b.name] = i
    last[ops[-1].dst.name] = len(ops)
    at = {}
    for n in sorted(size, key=lambda n: -size[n]):
        others = sorted((at[m], size[m]) for m in at if first[m] <= last[n] and first[n] <= last[m])
        p = 0
        for a, s in others:
            if p + size[n] <= a:
                break
            p = max(p, a + s)
        at[n] = p
    return at, max(at[n] + size[n] for n in at)


def model(net: Network) -> bytes:
    data = bytearray()

    def put(a):
        while len(data) % 64:
            data.append(0)
        p = len(data)
        data.extend(np.ascontiguousarray(a).tobytes())
        return p

    at, arena = arrange(net.ops)
    off = lambda b: 128 if b.bits > 7 else 0                         # eight-bit codes are stored as x - 128, smaller ones as they are
    tables = {k: put(t.astype(np.uint8)) for k, t in net.tables.items()}
    records = b""
    for o in net.ops:
        c = net.conv.get(o.name)
        w = [0] * 4 if c is None else [put(c.w.transpose(0, 2, 3, 1).astype(np.int8)), put(c.b.astype(np.int32)), put(c.m.astype(np.int32)), put(c.s.astype(np.int32))]
        r = [o.kind == "max", at[o.src.name], o.src.size, o.src.channels, o.src_at, o.c1, off(o.src), at[o.dst.name], o.dst.size, o.dst.channels, o.dst_at, o.c2, off(o.dst),
             o.k, o.stride, o.wbits, -1 if o.skip_at is None else o.skip_at, net.zero(o.src), net.zero(o.dst), 2 ** o.dst.bits - 1, *w, tables.get(o.dst.scale, 0), o.section, *[0] * 6]
        records += struct.pack("<32i", *map(int, r))
    fc, bias = put(net.fc.astype(np.int8)), put(net.bias.astype(np.int32))
    p = net.ops[0].src
    head = [0x584D3859, 1, len(net.ops), arena, len(data), net.size, net.net.colours, net.net.classes, net.net.folded, at[p.name], p.channels, fc, bias, 0, 0, 0]
    return struct.pack("<16i", *map(int, head)) + records + bytes(data)


def write(net, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model(net))
    return path


if __name__ == "__main__":
    from pathlib import Path

    write(Network.load(sys.argv[1]), Path(sys.argv[2]))
