"""A classifier on the unchanged backbone of the published YOLOv8n: only the last weighted sum is trained.

    python train/probe.py imagenette                    # -> build/train/imagenette_probe.pt, results/probe_imagenette.json

The backbone stays, bit for bit, the one that the detector uses, so every statement about its precision holds for the detector's features as well.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from model import Model, accuracy, picture
from train import ROOT, Loader, fill, split


@torch.no_grad()
def pooled(net, batches):
    net.eval()
    return torch.cat([net.features(x).mean((2, 3)) for x in batches])


def run(a):
    torch.manual_seed(1)
    torch.set_num_threads(a.threads)
    d, train, held = split(a.task)
    net = Model(a.task)
    fill(net)
    loader, x, y, t = Loader(*train, a.task, 128, 1), [], [], time.time()
    for r in range(a.views):                                        # several random crops of every picture
        for b, l in loader:
            x.append(pooled(net, [b]))
            y.append(l)
        print(f"view {r + 1}: {time.time() - t:.0f} s", flush=True)
    x, y = torch.cat(x), torch.cat(y)
    mean, dev = x.mean(0), x.std(0) + 1e-3
    z, best = (x - mean) / dev, None
    h = [pooled(net, [picture(held[0][k:k + 125]) for k in range(0, len(held[0]), 125)]), torch.from_numpy(held[1])]
    for decay in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2):
        w, b = torch.zeros(net.net.classes, x.shape[1], requires_grad=True), torch.zeros(net.net.classes, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            v = F.cross_entropy(z @ w.t() + b, y) + decay * w.square().sum()
            v.backward()
            return v

        opt.step(loss)
        with torch.no_grad():
            fw, fb = w / dev, b - (w / dev) @ mean
            acc = float(((h[0] @ fw.t() + fb).argmax(1) == h[1]).float().mean())
        print(f"decay {decay}: {100 * acc:.2f} % of the held-out pictures", flush=True)
        if best is None or acc > best[0]:
            best = acc, decay, fw.detach(), fb.detach()
    with torch.no_grad():
        net.fc.weight.copy_(best[2]), net.fc.bias.copy_(best[3])
    row = dict(phase="published backbone, classifier trained", precision="float", held_out=accuracy(net, *held), test=accuracy(net, d.x_test, d.y_test), decay=best[1])
    print(json.dumps(row))
    out = ROOT / "build" / "train" / f"{a.task}_probe.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), task=a.task, precision="", log=[row], args=vars(a)), out)
    (ROOT / "weights").mkdir(exist_ok=True)
    np.savez(ROOT / "weights" / f"{a.task}_classifier.npz", weight=net.fc.weight.detach().numpy(), bias=net.fc.bias.detach().numpy())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", nargs="?", default="imagenette")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    run(ap.parse_args())
