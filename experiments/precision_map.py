"""How many bits does every section of the backbone need? Nothing is trained here: a finished network is rounded, section by section, and asked again.

    python experiments/precision_map.py cifar10 build/train/cifar10.pt          # -> results/precision_map_cifar10.json

    sections    one section at a time: weights with 2 to 8 bits, or activations with 2 to 8 bits; everything else in floating point
    grid        weights and activations of all sections, every pair of 2 to 8 bits
    mixed       every assignment of 8, 4 or 2 bits for weights and 8 or 4 for activations that is worth it for one of the arrays

After every rounding the statistics of the normalisations are measured again on training pictures, shifted and mirrored as in training; this takes seconds and
no label. The reference without rounding goes through the same step, so a difference is due to rounding alone. All accuracies here are those of the held-out
training pictures, because the results decide something. The test pictures come later.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "train")]
from model import Model, accuracy, best_step, samples
from train import Loader, _scale, split
from y8mix.clocks import frame_clocks
from y8mix.integers import Constants, Network
from y8mix.nets import Net
from y8mix.program import Program

BITS = range(2, 9)


class Rounded:
    """One network, many precisions: steps for all bits are found once, weights and statistics are restored after every question."""

    def __init__(self, checkpoint, task, threads):
        torch.set_num_threads(threads)
        c = torch.load(checkpoint, weights_only=False)
        self.net = Model(task)
        self.net.load_state_dict(c["state"])
        _, train, self.held = split(task)
        g = np.random.default_rng(1)
        x = train[0][np.sort(g.choice(len(train[0]), 2000, replace=False))]
        if x.shape[1] != self.held[0].shape[1]:
            x = np.stack([_scale(p, self.held[0].shape[1]) for p in x])
        v = samples(self.net, x[g.permutation(len(x))][:1000])
        n = 2000 if task == "imagenette" else 5000
        self.fresh = [(b * 255).round().byte() for (b, _), _ in zip(Loader(*train, task, 125, 1), range(n // 125))]      # the pictures for the statistics
        self.steps = {n: {b: best_step(v[n], b) for b in BITS} for n in v}
        self.state = {k: t.clone() for k, t in self.net.state_dict().items()}

    @torch.no_grad()
    def __call__(self, text, measure=True):
        net = self.net
        net.load_state_dict(self.state)
        net.set_precision(text)
        for n, m in net.maps.items():
            if m.bits:
                m.log_s.copy_(torch.tensor(self.steps[n][m.bits]).log())
        if measure:                                                    # normalisations on fresh pictures: a plain mean over the batches
            for m in net.convs():
                m.bn.momentum = None
                m.bn.reset_running_stats()
            net.train()
            for b in self.fresh:
                net(b.float().div_(255).contiguous(memory_format=torch.channels_last))
        return accuracy(net, *self.held)


def blank(task, text):
    """A network without content, for counting clocks."""
    net = Net(task)
    ops = net.ops(text)
    conv = {o.name: Constants(np.zeros((o.c2, o.c1, o.k, o.k), np.int8), *(np.zeros(o.c2, t) for t in (np.int32, np.int32, np.uint8))) for o in ops if o.kind != "max"}
    conv = {k: Constants(c.w, c.b, c.m, c.s + 13) for k, c in conv.items()}
    maps = {o.dst.scale: (1.0, 0, o.dst.bits) for o in ops} | {"picture": (1.0, 0, 8)}
    return Network(task, text, conv, maps, {n: np.zeros(1024, np.uint8) for n in maps}, np.zeros((net.classes, net.channels), np.int8), np.zeros(net.classes, np.int32), 1.0)


def run(a):
    start, ask = time.time(), Rounded(a.checkpoint, a.task, a.threads)
    n = Net(a.task)
    trained = accuracy(ask.net, *ask.held)
    base = ask("0/0")
    print(f"floating point {100 * base:.2f} % of {len(ask.held[0]):,} held-out pictures (statistics of the training: {100 * trained:.2f} %)", flush=True)
    out = dict(task=a.task, held_out=len(ask.held[0]), float=base, trained=trained, names=n.section_names(), sections=[], grid=[], plain=[], mixed=[])
    alone = lambda s, w, x: " ".join(f"{w}/{x}" if i == s else "0/0" for i in range(n.sections))
    for s in range(n.sections):
        row = dict(section=s, weights={b: ask(alone(s, b, 0)) for b in BITS}, activations={b: ask(alone(s, 0, b)) for b in BITS})
        out["sections"].append(row)
        print(f"section {s} ({n.section_names()[s]}): weights " + " ".join(f"{b}:{100 * (v - base):+.2f}" for b, v in row["weights"].items()) + " | activations "
              + " ".join(f"{b}:{100 * (v - base):+.2f}" for b, v in row["activations"].items()) + f"   {time.time() - start:.0f} s", flush=True)
    for w in BITS:
        out["grid"].append([ask(f"{w}/{x}") for x in BITS])
        print(f"weights {w}: " + " ".join(f"{100 * v:6.2f}" for v in out["grid"][-1]) + f"   {time.time() - start:.0f} s", flush=True)
    out["plain"] = {p: ask(p, measure=False) for p in ("8/8", "6/6", "4/8", "4/4")}
    # ---------------------------------------------------------------- mixed: estimate every assignment from the single losses, ask the best ones
    loss = lambda s, w, x: max(0.0, base - out["sections"][s]["weights"][w]) + max(0.0, base - out["sections"][s]["activations"][x])
    pairs = [(8, 8), (8, 4), (4, 8), (4, 4), (2, 8), (2, 4)]
    table = {}
    for t in itertools.product(pairs, repeat=n.sections):
        if any((w, x) in ((2, 4),) for w, x in t) and a.quick:
            continue
        table[" ".join(f"{w}/{x}" for w, x in t)] = sum(loss(s, *p) for s, p in enumerate(t))
    cheapest = sorted(table, key=table.get)[: a.candidates]
    asked = {}
    for array in ("fixed", "packed", "planes"):
        points = []
        for t in cheapest:
            if array != "planes" and "2/" in t:
                continue
            points.append((frame_clocks(Program(blank(a.task, t), array)), table[t], t))
        front, best = [], None
        for clocks, l, t in sorted(points):
            if best is None or l < best - 1e-9:
                front.append((clocks, l, t))
                best = l
        for clocks, l, t in front[-a.points:]:
            if t not in asked:
                asked[t] = ask(t)
            out["mixed"].append(dict(array=array, precision=t, clocks=clocks, estimate=base - l, held_out=asked[t]))
            print(f"{array:7s} {t}  {clocks:8,} clocks  estimated {100 * (base - l):.2f}  asked {100 * asked[t]:.2f}   {time.time() - start:.0f} s", flush=True)
    path = ROOT / "results" / f"precision_map_{a.name or a.task}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("checkpoint")
    ap.add_argument("--name", default="")
    ap.add_argument("--candidates", type=int, default=1500, help="assignments whose clocks are counted")
    ap.add_argument("--points", type=int, default=10, help="assignments per array that are asked")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    run(ap.parse_args())
