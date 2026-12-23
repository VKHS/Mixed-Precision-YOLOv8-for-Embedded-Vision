"""Checkpoint of the training -> integer network in weights/, with its accuracy on the test pictures.

    python train/export.py build/train/cifar10_w4a4.pt [weights/cifar10_w4a4.npz]

Normalisation, steps and zero points become three integers per channel, SiLU becomes a table (y8mix/integers.py). The course of the training goes to
results/training_<name>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from model import Model, weight_scale
from y8mix.integers import STEEPEST, WEIGHTS, Constants, Network, fold, table


@torch.no_grad()
def integers(net):
    f = lambda t: t.detach().double().numpy()
    maps, tables, place = {"picture": (1 / 255, 0, 8)}, {}, {}
    for n, m in net.maps.items():
        maps[n.replace("_", ".")] = m.step, m.zero, m.bits
    layers = dict(net.named_modules())
    ops = [o for o in net.net.ops(net.text) if o.kind != "max"]
    steep = {}                                                     # real units per unit of the sum, the largest of all channels that share a table
    for o in ops:
        l = layers["model." + o.name]
        g = f(weight_scale(l.conv.weight, o.wbits)) * maps[o.src.scale][0] * f(l.bn.weight) / np.sqrt(f(l.bn.running_var) + l.bn.eps)
        steep[o.dst.scale] = max(steep.get(o.dst.scale, 0), g.max())
    for n in steep:
        width = table(*maps[n])[2]
        tables[n], *place[n] = table(*maps[n], max(1.0, steep[n] / width / STEEPEST))
    conv = {}
    for o in ops:
        l = layers["model." + o.name]
        w, bn = l.conv.weight, l.bn
        top = 2 ** (o.wbits - 1) - 1
        sw = weight_scale(w, o.wbits)
        q = np.clip(np.rint((w / sw.view(-1, 1, 1, 1)).numpy()), -top, top)
        sx, zx, _ = maps[o.src.scale]
        gain = f(bn.weight) / np.sqrt(f(bn.running_var) + bn.eps)
        first, width = place[o.dst.scale]
        scale = f(sw) * sx * gain / width                          # position = scale (a - zx sum(w)) + (beta - gain mean - first) / width
        offset = -zx * q.sum((1, 2, 3)) + (f(bn.bias) - gain * f(bn.running_mean) - first) / width / scale
        if o.k == 2:                                               # the first layer reads squares of 2 x 2 pixels: 3 x 3 weights of c colours become 2 x 2 of 4c
            c, r = q.shape[1], np.zeros((len(q), o.c1, 2, 2))
            for y in range(3):
                for x in range(3):                                 # row y - 1 of the window is row (y + 1) % 2 of the square (y + 1) // 2 - 1
                    r[:, c * (2 * ((y + 1) % 2) + (x + 1) % 2):c * (2 * ((y + 1) % 2) + (x + 1) % 2) + c, (y + 1) // 2, (x + 1) // 2] = q[:, :, y, x]
            q = r
        conv[o.name] = Constants(q.astype(np.int8), *fold(scale, offset))
    last = net.net.ops(net.text)[-1].dst.scale
    sf, pixels = float(net.fc.weight.abs().max() / 127), net.net.out_size ** 2
    fc = np.rint(net.fc.weight.numpy() / sf).astype(np.int8)
    logit = sf * maps[last][0] / pixels
    bias = np.rint(f(net.fc.bias) / logit - maps[last][1] * pixels * fc.astype(np.int64).sum(1)).astype(np.int32)
    return Network(net.net.task, net.text, conv, maps, tables, fc, bias, logit)


def load_checkpoint(path):
    c = torch.load(path, weights_only=False)
    net = Model(c["task"])
    net.load_state_dict(c["state"])
    net.set_precision(c["precision"])
    net.eval()
    return net, c


def export(path, out):
    """Writes the integer network of a checkpoint and returns it together with the checkpoint."""
    net, c = load_checkpoint(path)
    assert net.text, "this checkpoint has no precision yet"
    n = integers(net)
    print(f"largest sum {n.check():,} of {1 << 24:,}")
    n.accuracy = {"training": {k: v for k, v in c["log"][-1].items() if k != "phase"}}
    n.save(out)
    print(out, f"{out.stat().st_size / 1e3:.0f} KB")
    return n, c


if __name__ == "__main__":
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else WEIGHTS / f"{Path(sys.argv[1]).stem}.npz"
    _, c = export(sys.argv[1], out)
    args = {k: v for k, v in c["args"].items() if k not in ("resume", "threads", "check", "limit")}
    (WEIGHTS.parent / "results" / f"training_{out.stem}.json").write_text(json.dumps(dict(settings=args, log=c["log"]), indent=1) + "\n")
