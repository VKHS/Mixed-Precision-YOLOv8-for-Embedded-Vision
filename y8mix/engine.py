"""The processor engine (ps/engine.cpp) from Python: whole pictures, or some layers of the network, with maps handed over in between.

    e = Engine(net, threads=2)
    sums = e(pictures)                                  # [n, classes]
    e.picture(x); e.part(0, 5); y = e.get(4)            # the first five layers; the map that layer 4 has written

The library is compiled on first use, on the board as well as on a PC.
"""
from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

import numpy as np

from .export_ps import model

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"plain": 0, "compiler": 1, "neon": 2}
_lib = None


def library():
    global _lib
    if _lib is None:
        out = ROOT / "build" / "ps" / "liby8ps.so"
        src = [ROOT / "ps" / "engine.cpp", ROOT / "ps" / "capi.cpp"]
        if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in (ROOT / "ps").glob("*.*")):
            out.parent.mkdir(parents=True, exist_ok=True)
            how = ["-mcpu=cortex-a9", "-mfpu=neon", "-Wno-psabi"] if platform.machine().startswith("armv7") else ["-march=native"]
            subprocess.run(["g++", "-O3", *how, "-std=c++17", "-shared", "-fPIC", "-pthread", *map(str, src), "-o", str(out)], check=True)
        _lib = ctypes.CDLL(str(out))
        _lib.y8_open.restype, _lib.y8_map_bytes.restype = ctypes.c_void_p, ctypes.c_long
    return _lib


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Engine:
    def __init__(self, net, threads=2, version="neon"):
        self.lib, self.net, self.version = library(), net, VERSIONS[version]
        m = model(net)
        self.handle = ctypes.c_void_p(self.lib.y8_open(m, ctypes.c_long(len(m)), threads))
        if not self.handle:
            raise RuntimeError("the engine does not accept the model")
        self.layers = self.lib.y8_layers(self.handle)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.y8_close(self.handle)

    def __call__(self, pictures):
        x = np.ascontiguousarray(pictures, np.uint8)
        out = np.zeros((len(x), self.net.net.classes), np.int32)
        self.lib.y8_run(self.handle, _p(x), len(x), _p(out), self.version)
        return out

    def picture(self, x):
        self.lib.y8_picture(self.handle, _p(np.ascontiguousarray(x, np.uint8)))

    def part(self, first, last):
        self.lib.y8_part(self.handle, first, last, self.version)

    def get(self, layer, source=False):
        """The channels that a layer has written, or those that it reads: codes [n, n, channels]."""
        o = self.net.ops[layer]
        n, c = (o.src.size, o.c1) if source else (o.dst.size, o.c2)
        y = np.zeros((n, n, c), np.uint8)
        self.lib.y8_get(self.handle, layer, int(source), _p(y))
        return y

    def put(self, layer, codes, source=False):
        self.lib.y8_put(self.handle, layer, int(source), _p(np.ascontiguousarray(codes, np.uint8)))

    def sums(self):
        out = np.zeros(self.net.net.classes, np.int32)
        self.lib.y8_sums(self.handle, _p(out))
        return out


def classify(net, features):
    """Last maps [n, h, w, channels] of codes -> sums of the classes, as integers.classify, but fast enough for the board."""
    f = np.ascontiguousarray(features, np.uint8)
    n, h, w, c = f.shape
    out, fc, bias = np.zeros((n, net.net.classes), np.int32), np.ascontiguousarray(net.fc, np.int8), np.ascontiguousarray(net.bias, np.int32)
    library().y8_classify(_p(f), n, h * w, c, _p(fc), _p(bias), net.net.classes, _p(out))
    return out


def words(net, picture, pitch, out=None):
    """A picture of bytes -> the bytes that the accelerator reads: every pixel of the first map filled up to `pitch` bytes."""
    n = net.net.size // (2 if net.net.folded else 1)
    out = np.zeros((n, n, pitch), np.uint8) if out is None else out
    library().y8_words(_p(np.ascontiguousarray(picture, np.uint8)), net.net.size, net.net.colours, int(net.net.folded), pitch, _p(out))
    return out


def prepare(frame, size, colours):
    """The middle square of a photograph [h, w, 1 or 3], averaged down to [size, size, colours]: data.prepare in C++ (ps/frame.h)."""
    f = np.ascontiguousarray(frame, np.uint8)
    h, w, c = f.shape
    out = np.zeros((size, size, colours), np.uint8)
    library().y8_prepare(_p(f), h, w, c, ctypes.c_long(w * c), ctypes.c_long(c), ctypes.c_long(1), size, colours, _p(out))
    return out
