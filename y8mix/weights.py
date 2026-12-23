"""Read the published YOLOv8n checkpoint without PyTorch and without running any code from it.

The checkpoint is a zip archive that holds one pickle and one raw buffer per tensor. The pickle is
read with a restricted unpickler: the only callables it can reach are the tensor re-builders defined
here; every other class in the file becomes an inert record. No code of the checkpoint is executed.
"""
from __future__ import annotations

import hashlib
import pickle
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
WEIGHTS_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"

_DTYPES = {
    "FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _Record:
    """Stands in for any class of the checkpoint: keeps the state, runs nothing."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class _Storage:
    def __init__(self, dtype, raw):
        self.array = np.frombuffer(raw, dtype=dtype)


def _rebuild_tensor(storage, offset, size, stride, *_):
    a = storage.array[offset:]
    if len(size) == 0:
        return a[:1].reshape(()).copy()
    strides = tuple(s * a.itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(a, shape=tuple(size), strides=strides).copy()


def _rebuild_parameter(data, *_):
    return data


class _Unpickler(pickle.Unpickler):
    _known = {
        ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
        ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
        ("collections", "OrderedDict"): OrderedDict,
    }

    def __init__(self, f, archive, root):
        super().__init__(f)
        self._zip, self._root = archive, root

    def find_class(self, module, name):
        if (module, name) in self._known:
            return self._known[(module, name)]
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        return type(name, (_Record,), {"origin": f"{module}.{name}"})

    def persistent_load(self, pid):
        kind, dtype, key, _, _ = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unexpected persistent id {kind!r}")
        return _Storage(dtype, self._zip.read(f"{self._root}/data/{key}"))


def _walk(module, prefix, out):
    d = module.__dict__
    for group in ("_parameters", "_buffers"):
        for k, v in d.get(group, {}).items():
            if v is not None:
                out[prefix + k] = np.asarray(v)
    if "running_mean" in d.get("_buffers", {}):
        out[prefix + "eps"] = float(d.get("eps", 1e-3))
    for k, v in d.get("_modules", {}).items():
        _walk(v, f"{prefix}{k}.", out)


def load_checkpoint(path) -> tuple[dict, dict]:
    """Return ({tensor name: array}, {class index: class name})."""
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("data.pkl")).rsplit("/", 1)[0]
        with z.open(f"{root}/data.pkl") as f:
            ckpt = _Unpickler(f, z, root).load()
    model = ckpt.get("ema") or ckpt["model"]
    tensors: dict = {}
    _walk(model, "", tensors)
    return tensors, dict(model.__dict__["names"])


def ensure_weights(path="data/yolov8n.pt") -> Path:
    """Download the checkpoint from its release page if it is not there, and check its digest."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"{path}: unexpected SHA-256 {digest}")
    return path


def load_yolov8n(path="data/yolov8n.pt") -> tuple[dict, list]:
    """{tensor name: array} of the whole detector, for example "model.0.conv.weight", and the 80 class names."""
    tensors, names = load_checkpoint(ensure_weights(path))
    return tensors, [names[i] for i in range(len(names))]
