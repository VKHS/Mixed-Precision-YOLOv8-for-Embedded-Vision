"""Train a network in floating point, then once more for every precision with rounding in the loop.

    python train/train.py mnist --epochs 12 --quantised 4 --precisions "8/8" "4/4"
    python train/train.py cifar10 --epochs 40 --quantised 0                          # floating point only
    python train/train.py cifar10 --resume build/train/cifar10.pt --precisions "8/8 4/8 4/4 4/4 8/8" --quantised 6 --tag mixed
    python train/train.py imagenette --published                                     # starts from the backbone of the published YOLOv8n

For pictures of your own: train/own.py.

A part of the training pictures is held out. Every decision about precision is made on these pictures; the test pictures only report.
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from model import Model, accuracy, calibrate
from y8mix import data

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = dict(mnist=5000, fashion=5000, cifar10=5000, imagenette=1000)


def split(task, seed=1):
    """Training pictures, held-out pictures: always the same division."""
    d = data.load(task)
    order, n = np.random.default_rng(seed).permutation(len(d.x_train)), HELD_OUT.get(task, min(1000, len(d.x_train) // 8))
    h, t = np.sort(order[:n]), np.sort(order[n:])
    x = d.x_train[h]
    if x.shape[1] != data.SIZE[task]:                              # training photographs are larger: the middle, as in the test
        x = np.stack([_scale(p, data.SIZE[task]) for p in x])
    return d, (d.x_train[t], d.y_train[t]), (x, d.y_train[h])


def _scale(x, size):
    import cv2

    y = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
    return y if y.ndim == 3 else y[..., None]                      # OpenCV drops the last axis of grey pictures


class Loader:
    """Batches with random shifts, mirrored pictures (not for digits) and one grey square; for photographs random crops of random size."""

    def __init__(self, x, y, task, batch, seed):
        self.x, self.y, self.batch, self.task = x, torch.from_numpy(y), batch, task
        own, self.size = data.OWN.get(task), data.SIZE[task]
        self.crops = task == "imagenette" or own is not None       # these pictures are stored larger than the network reads them
        self.mirror, self.shift = own["mirror"] if own else task != "mnist", dict(mnist=3, fashion=2, cifar10=4).get(task, 0)
        self.hole = 0 if task == "mnist" else self.size // 4
        self.g = np.random.default_rng(seed)
        self.pool = ThreadPoolExecutor(4)

    def __len__(self):
        return len(self.x) // self.batch

    def _crop(self, a):
        i, s, x, y = a
        return _scale(self.x[i][y:y + s, x:x + s], self.size)

    def __iter__(self):
        g, n, order = self.g, self.size, self.g.permutation(len(self.x))
        for k in range(len(self)):
            i = order[k * self.batch:(k + 1) * self.batch]
            b = len(i)
            if self.crops:
                full = self.x.shape[1]
                s = np.minimum(full, (full * np.sqrt(g.uniform(0.35 if self.task == "imagenette" else 0.5, 1, b))).astype(int))
                at = [(j, t, g.integers(0, full - t + 1), g.integers(0, full - t + 1)) for j, t in zip(i, s)]
                x = np.stack(list(self.pool.map(self._crop, at)))
            else:
                dy, dx = g.integers(-self.shift, self.shift + 1, (2, b))
                rows, cols = np.arange(n)[None] + dy[:, None], np.arange(n)[None] + dx[:, None]
                inside = ((rows >= 0) & (rows < n))[:, :, None] & ((cols >= 0) & (cols < n))[:, None]
                x = self.x[i][np.arange(b)[:, None, None], rows.clip(0, n - 1)[:, :, None], cols.clip(0, n - 1)[:, None]] * inside[..., None]
            if self.mirror:
                f = g.random(b) < 0.5
                x[f] = x[f][:, :, ::-1]
            if self.hole:
                cy, cx = g.integers(0, n, (2, b))
                a = np.arange(n)
                x[(np.abs(a[None] - cy[:, None]) < self.hole // 2)[:, :, None] & (np.abs(a[None] - cx[:, None]) < self.hole // 2)[:, None]] = 128
            yield torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last), self.y[i]


def fill(net):
    """The published backbone of YOLOv8n, trained on COCO, into the network."""
    from y8mix.weights import load_yolov8n

    published, state, n = load_yolov8n(ROOT / "data" / "yolov8n.pt")[0], net.state_dict(), 0
    for k in state:
        if k.startswith("model.") and k in published:
            v = torch.from_numpy(np.asarray(published[k]).astype(np.float32))
            if k == "model.0.conv.weight" and net.net.colours == 1:
                v = v.sum(1, keepdim=True)                          # a grey picture is a colour picture with three equal colours
            state[k].copy_(v)
            n += 1
    print(f"{n} tensors of the published YOLOv8n")


@torch.no_grad()
def settle(net, loader, batches=60):
    """Statistics of every normalisation from fresh batches: a plain mean instead of a moving one."""
    norms = [m.bn for m in net.convs()]
    for m in norms:
        m.momentum = None
        m.reset_running_stats()
    net.train()
    done = 0
    while done < batches:
        for x, _ in loader:
            net(x)
            done += 1
            if done == batches:
                break
    for m in norms:
        m.momentum = 0.03


def phase(net, loader, epochs, lr, a, log, name, held):
    conv = [p for n, p in net.named_parameters() if n.endswith("conv.weight") or n == "fc.weight"]
    ids = {id(p) for p in conv}
    rest = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.SGD([dict(params=conv, weight_decay=a.decay), dict(params=rest, weight_decay=0.0)], lr=lr, momentum=0.9, nesterov=True)
    steps, k = epochs * len(loader), 0
    warm = min(len(loader), steps // 10)
    for e in range(epochs):
        t, total, seen, hit = time.time(), 0.0, 0, 0
        net.train()
        for x, y in loader:
            f = (k + 1) / warm if k < warm else 0.5 + 0.5 * math.cos(math.pi * (k - warm) / max(1, steps - warm))
            for g in opt.param_groups:
                g["lr"] = lr * f
            z = net(x)
            loss = F.cross_entropy(z, y, label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            net.keep_signs()
            total, hit, seen, k = total + loss.item() * len(y), hit + int((z.argmax(1) == y).sum()), seen + len(y), k + 1
            if a.limit and k % len(loader) == a.limit:
                break
        row = dict(phase=name, epoch=e + 1, loss=total / seen, train=hit / seen, seconds=time.time() - t)
        if e == epochs - 1 or (e + 1) % a.check == 0:
            row["held_out"] = accuracy(net, *held)
        log.append(row)
        print(json.dumps({q: round(v, 4) if isinstance(v, float) else v for q, v in row.items()}), flush=True)


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    d, train, held = split(a.task)
    print(f"{a.task}: {len(train[0]):,} pictures to train, {len(held[0]):,} held out, {len(d.x_test):,} to test")
    net = Model(a.task)
    loader = Loader(*train, a.task, a.batch, a.seed)
    folder = ROOT / "build" / "train"
    folder.mkdir(parents=True, exist_ok=True)
    log = []

    def save(path):
        torch.save(dict(state=net.state_dict(), task=a.task, precision=net.text, log=log, args=vars(a)), path)

    def report(name):
        row = dict(phase=name, precision=net.text or "float", held_out=accuracy(net, *held), test=accuracy(net, d.x_test, d.y_test))
        log.append(row)
        print(json.dumps(row), flush=True)

    base = folder / f"{a.task}{'_' + a.tag if a.tag and a.epochs else ''}.pt"
    if a.published:
        fill(net)
    if a.resume:
        c = torch.load(a.resume, weights_only=False)
        net.load_state_dict(c["state"])
        log += c["log"]
    if a.epochs:
        phase(net, loader, a.epochs, a.lr, a, log, "float", held)
        settle(net, loader)
        report("float, statistics settled")
        save(base)
    start = {k: v.clone() for k, v in net.state_dict().items()}
    before = list(log)
    rng = np.random.default_rng(a.seed)
    x = train[0][np.sort(rng.choice(len(train[0]), min(1000, len(train[0])), replace=False))]
    if x.shape[1] != d.x_test.shape[1]:
        x = np.stack([_scale(p, d.x_test.shape[1]) for p in x])
    for p in a.precisions or ():
        text = " ".join("/".join(map(str, q)) for q in net.net.precision(p))
        net.load_state_dict(start)
        log[:] = before
        net.set_precision(text)
        calibrate(net, x)
        report("rounded, not trained")
        if a.quantised:
            phase(net, loader, a.quantised, a.lr_quantised, a, log, "integers", held)
            settle(net, loader)
            report("integers, statistics settled")
        kinds = sorted({q.replace("/", "a") for q in text.split()}, reverse=True)
        save(folder / ("_".join([a.task] + [a.tag] * bool(a.tag) + ["w" + "_".join(kinds)] * (len(kinds) == 1 or not a.tag)) + ".pt"))
        net.set_precision("")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--epochs", type=int, default=0, help="epochs in floating point")
    ap.add_argument("--quantised", type=int, default=0, help="epochs with rounding, for every precision")
    ap.add_argument("--precisions", nargs="+", help="weight bits / activation bits of every section; one pair holds for all")
    ap.add_argument("--published", action="store_true", help="start from the backbone of the published YOLOv8n")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lr-quantised", type=float, default=0.01)
    ap.add_argument("--decay", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--check", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="steps per epoch, for a quick test")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume")
    ap.add_argument("--tag", default="", help="part of the file names: cifar10_planes.pt, imagenette_published_w8a8.pt")
    run(ap.parse_args())
