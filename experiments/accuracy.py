"""The integer networks of weights/ on the complete test sets. These are the numbers that board, simulation and processor deliver, because all of them
compute the same integers.

    python experiments/accuracy.py                       # every network whose dataset is here -> results/accuracy.json
    python experiments/accuracy.py cifar10_w4a4 --download

The C++ engine of the processor does the work; the reference in NumPy repeats the first pictures and has to find the same sums.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8mix import data
from y8mix.engine import Engine
from y8mix.integers import WEIGHTS, Network, classify, run


def available(task):
    return any((data.DATA / f"{task}{end}.npz").exists() for end in ("", "_test"))


def measure(name, threads):
    net = Network.load(name)
    d = data.load(net.task, "test")
    start = time.time()
    sums = Engine(net, threads)(d.x_test)
    seconds = time.time() - start
    n = 100 if net.task in ("mnist", "fashion") else 20
    assert (classify(net, run(net, d.x_test[:n])) == sums[:n]).all(), "engine and reference differ"
    best = sums.argmax(1)
    table = np.zeros((net.net.classes, net.net.classes), int)
    np.add.at(table, (d.y_test, best), 1)
    z = sums * net.logit
    p = np.exp(z - z.max(1, keepdims=True))
    p = (p / p.sum(1, keepdims=True)).max(1)
    order = np.argsort(-sums, 1, kind="stable")[:, :3]
    return dict(name=name, task=net.task, precision=net.precision, pictures=len(best), accuracy=float((best == d.y_test).mean()), top3=float((order == d.y_test[:, None]).any(1).mean()),
                confidence=float(p.mean()), confusion=table.tolist(), training=net.accuracy.get("training", {}).get("test"), compared_with_reference=n, seconds=round(seconds, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--download", action="store_true", help="fetch missing datasets")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    names = a.names or sorted(p.stem for p in WEIGHTS.glob("*.npz"))
    file = ROOT / "results" / "accuracy.json"
    out = {r["name"]: r for r in (json.loads(file.read_text()) if file.exists() else [])}
    for name in names:
        task = Network.load(name).task
        if not (available(task) or a.download):
            print(f"{name}: no pictures here, skipped")
            continue
        r = out[name] = measure(name, a.threads)
        was = f"{100 * r['training']:.2f}" if r["training"] else "-"
        print(f"{name:20s} {r['precision']:32s} {100 * r['accuracy']:6.2f} % of {r['pictures']:,} test pictures, training model {was}, {r['seconds']:.0f} s", flush=True)
    file.write_text(json.dumps([out[k] for k in sorted(out)], indent=1) + "\n")


if __name__ == "__main__":
    main()
