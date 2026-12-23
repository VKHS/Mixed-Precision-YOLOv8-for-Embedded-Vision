"""The datasets of the project, from simple to average, as arrays of bytes.

    from y8mix import data
    d = data.load("cifar10")            # d.x_train [50000, 32, 32, 3], d.y_train, d.x_test, d.y_test, d.classes

| name       | pictures                   | content                                          |
|------------|----------------------------|--------------------------------------------------|
| mnist      | 60,000 + 10,000, 28 x 28   | handwritten digits, grey                         |
| fashion    | 60,000 + 10,000, 28 x 28   | clothes, grey                                    |
| cifar10    | 50,000 + 10,000, 32 x 32   | animals and vehicles, colour                     |
| imagenette | 9,469 + 3,925, photographs | ten classes of ImageNet, the middle 160 x 160    |

Files are downloaded on first use into data/ and unpacked into one .npz per set; load(name, "test") fetches and stores the test pictures alone, which
is enough for the board. Every source (the official server, a mirror on GitHub) has to give the same bytes: the SHA-256 of the arrays is checked. The
two grey sets get a black border of two pixels and become 32 x 32.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import pickle
import shutil
import struct
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = "https://raw.githubusercontent.com"

CLASSES = {
    "mnist": list("0123456789"),
    "fashion": ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "imagenette": ["tench", "English springer", "cassette player", "chain saw", "church", "French horn", "garbage truck", "gas pump", "golf ball", "parachute"],
}
FOLDERS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
TITLES = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "imagenette": "Imagenette"}
SIZE = {"mnist": 32, "fashion": 32, "cifar10": 32, "imagenette": 160}
# SHA-256 over the arrays x_train, y_train, x_test, y_test
DIGEST = {
    "mnist": "06b0d1f124c4e5fa796686ade41a9b778edacc8622f2195a352ef479ad44fc16",
    "fashion": "ca3ab2a37f845e1b8ae23cab1b51749a3011ba3bf1d9016176d75cbaabac376f",
    "cifar10": "80387ddb9a0edf3fc4a964ee3770296169bb26a651050df20035579673099660",
}
TEST_DIGEST = {                                                    # the same for the test pictures and labels alone; for Imagenette over the JPEG files
    "mnist": "c3f9adf9c66efb572b1f9326c3a511b45910c7173b97be66ceceeeeaef6b802b",
    "fashion": "9f1ec356a747bfe4ebab3cfb722d3694c9ca737e2570f6f90cf31d7b6fd689d4",
    "cifar10": "8193b3fbce55bec361cd1b8fd4880cb1649832dc4d6de6da1e7a21847a4843aa",
    "imagenette": "4598c4dd6561a548eb6ebbb53ae21b798d285a1fcbf8cd0dd1aa362e566fe0c8",
}
TRAIN_SIZE = 192                                                   # training photographs are kept a little larger, so that crops can move and zoom


@dataclass
class Dataset:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    classes: list

    @property
    def channels(self):
        return self.x_test.shape[3]


def _get(urls, limit=600):
    """The first address that answers, as a file object. Large files go to the disk: the board has 512 MB of memory."""
    error = None
    for u in urls:
        try:
            print(f"  {u}", file=sys.stderr, flush=True)
            f = tempfile.SpooledTemporaryFile(max_size=32 << 20, dir=DATA)
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=limit) as r:
                shutil.copyfileobj(r, f, 1 << 20)
            f.seek(0)
            return f
        except Exception as e:                                     # next mirror
            error = e
    raise RuntimeError(f"none of the sources answered: {error}")


# ------------------------------------------------------------------ the two grey sets: IDX files
def _idx(raw):
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    _, kind, dims = struct.unpack(">HBB", raw[:4])
    shape = struct.unpack(f">{dims}I", raw[4:4 + 4 * dims])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * dims).reshape(shape)


def _grey(name, test_only):
    out = []
    for f in ["train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"][2 * test_only:]:
        if name == "mnist":
            urls = [f"https://ossci-datasets.s3.amazonaws.com/mnist/{f}.gz", f"https://storage.googleapis.com/cvdf-datasets/mnist/{f}.gz",
                    f"{RAW}/wichtounet/mnist/master/{f}"]
        else:
            urls = [f"{RAW}/zalandoresearch/fashion-mnist/master/data/fashion/{f}.gz", f"http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/{f}.gz"]
        out.append(_idx(_get(urls).read()))
    return [a[..., None] if a.ndim == 3 else a for a in out]


# ------------------------------------------------------------------ CIFAR-10
def _bigarray(raw):
    """An array of 32-bit floats that OCaml has written (the format of the mirror owlbarn/owl_dataset)."""
    raw = gzip.decompress(raw)
    at = raw.index(b"_bigarr02\0") + 10 + 12
    dims, _flags = struct.unpack(">II", raw[at:at + 8])
    at += 8
    shape = struct.unpack(f">{dims}H", raw[at:at + 2 * dims])
    return np.frombuffer(raw, ">f4", int(np.prod(shape)), at + 2 * dims).reshape(shape)


def _cifar10(test_only):
    x, y = [], []
    try:
        wanted = [f"cifar-10-batches-py/{b}" for b in [f"data_batch_{i}" for i in range(1, 6)] * (not test_only) + ["test_batch"]]
        with tarfile.open(fileobj=_get(["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"]), mode="r:gz") as t:
            found = {m.name: pickle.load(t.extractfile(m), encoding="bytes") for m in t if m.name in wanted}
        for b in wanted:
            x.append(found[b][b"data"])
            y.append(np.array(found[b][b"labels"], np.uint8))
    except RuntimeError:
        base, x, y = f"{RAW}/owlbarn/owl_dataset/master/cifar10_", [], []
        for b in [f"train{i}" for i in range(1, 6)] * (not test_only) + ["test"]:
            x.append(np.rint(_bigarray(_get([f"{base}{b}_data.gz"]).read()) * 255).astype(np.uint8))
            y.append(_bigarray(_get([f"{base}{b}_labels.gz"]).read()).astype(np.uint8).reshape(-1))
    x = [v.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1) for v in x]
    return [x[0], y[0]] if test_only else [np.concatenate(x[:5]), np.concatenate(y[:5]), x[5], y[5]]


# ------------------------------------------------------------------ Imagenette
def _photo(raw, size):
    """A JPEG file -> its middle square, averaged down to size x size."""
    from PIL import Image

    im = Image.open(io.BytesIO(raw)).convert("RGB")
    s = min(im.size)
    if s > size:                                                    # shorter side to size, then the middle
        im = im.resize((round(im.width * size / s), round(im.height * size / s)), Image.BOX)
    x, y = (im.width - size) // 2, (im.height - size) // 2
    return np.asarray(im.crop((x, y, x + size, y + size)))


def _imagenette(test_only):
    """Test pictures from the archive with a shorter side of 160 pixels, training pictures from the one with 320."""
    base, out = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2", []
    for archive, part, size in [("320", "train", TRAIN_SIZE)] * (not test_only) + [("160", "val", 160)]:
        with tarfile.open(fileobj=_get([f"{base}-{archive}.tgz"]), mode="r:gz") as t:
            files = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t if m.isfile() and f"/{part}/" in m.name and m.name.endswith(".JPEG")}
        names = sorted(files, key=lambda n: (FOLDERS.index(n.split("/")[1]), n))
        if part == "val":
            h = hashlib.sha256()
            for n in names:
                h.update(files[n])
            if TEST_DIGEST["imagenette"] and h.hexdigest() != TEST_DIGEST["imagenette"]:
                raise RuntimeError(f"imagenette: the files are not the expected ones (SHA-256 {h.hexdigest()})")
            print(f"  SHA-256 of the {len(names):,} test files {h.hexdigest()}", file=sys.stderr)
        out += [np.stack([_photo(files[n], size) for n in names]), np.array([FOLDERS.index(n.split("/")[1]) for n in names], np.uint8)]
    return out


# ------------------------------------------------------------------ interface
SOURCES = {"mnist": lambda t: _grey("mnist", t), "fashion": lambda t: _grey("fashion", t), "cifar10": _cifar10, "imagenette": _imagenette}


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def fetch(name, test_only=False):
    """Download, check and store one dataset; returns the path of its .npz. The complete set serves both purposes."""
    path, small = DATA / f"{name}.npz", DATA / f"{name}_test.npz"
    if path.exists():
        return path
    if test_only:
        path = small
        if path.exists():
            return path
    DATA.mkdir(exist_ok=True)
    arrays = SOURCES[name](test_only)
    if name != "imagenette" and digest(arrays) != (TEST_DIGEST if test_only else DIGEST)[name]:
        raise RuntimeError(f"{name}: the files are not the expected ones (SHA-256 {digest(arrays)})")
    np.savez(path, **dict(zip(("x_train", "y_train", "x_test", "y_test")[2 * test_only:], arrays)))
    return path


def load(name, split="both"):
    z = np.load(fetch(name, split == "test"))
    x = {}
    for part in ("train", "test"):
        if split in ("both", part):
            a = z[f"x_{part}"]
            pad = max(0, (SIZE[name] - a.shape[1]) // 2)
            x[part] = (np.pad(a, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else a), z[f"y_{part}"].astype(np.int64)
        else:
            x[part] = (None, None)
    return Dataset(name, *x["train"], *x["test"], CLASSES[name])


def resize(x, size):
    """Area average of square pictures [n, s, s, c] of bytes, in integers: the same result on every machine.

    Output pixel j covers the interval [j s, (j + 1) s) on a line where every input pixel is `size` long, so all weights are whole numbers.
    """
    s = x.shape[1]
    if s == size:
        return x
    j, i = np.arange(size)[:, None], np.arange(s)[None]
    w = np.clip(np.minimum((i + 1) * size, (j + 1) * s) - np.maximum(i * size, j * s), 0, None).astype(np.int32)      # rows sum to s
    t = np.tensordot(x.astype(np.int32), w, ([1], [1]))                        # [n, s, c, size]
    t = np.tensordot(t, w, ([1], [1]))                                         # [n, c, size, size]
    return ((t + s * s // 2) // (s * s)).astype(np.uint8).transpose(0, 2, 3, 1)


def prepare(frame, size, colours):
    """A frame of the camera -> what the network reads: the middle square, grey or in colour, as an area average. ps/frame.h does the same faster."""
    h, w, c = frame.shape
    s = min(h, w)
    x = frame[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if c > colours:
        x = ((x.astype(np.uint16) * np.array([77, 150, 29], np.uint16)).sum(2, dtype=np.uint16) >> 8).astype(np.uint8)[..., None]
    x = resize(x[None], size)[0]
    return np.repeat(x, 3, 2) if c < colours else x


def fold(x):
    """Squares of 2 x 2 pixels become one pixel with four times the channels: [n, 2h, 2w, c] -> [n, h, w, 4c]. Channel = colour + c (column + 2 row)."""
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(n, h // 2, w // 2, 4 * c)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fetch datasets into data/")
    ap.add_argument("names", nargs="*", default=["mnist", "fashion", "cifar10"])
    ap.add_argument("--test", action="store_true", help="only the test pictures")
    a = ap.parse_args()
    for n in a.names:
        d = load(n, "test" if a.test else "both")
        print(f"{TITLES[n]}: " + ("" if a.test else f"{len(d.x_train):,} training and ") + f"{len(d.x_test):,} test pictures of {d.x_test.shape[1:]}, {len(d.classes)} classes")
