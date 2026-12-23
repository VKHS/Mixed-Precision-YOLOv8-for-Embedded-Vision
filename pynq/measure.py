"""A dataset through the classifier: accuracy, and where the time of a picture goes.

    from measure import measure, show
    rows = [measure(Classifier(board, name)) for name in ("mnist_w8a8", "mnist_w4a4")]
    show(rows)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from y8mix import data

_sets = {}


def test_set(task):
    if task not in _sets:
        _sets[task] = data.load(task, "test")
    return _sets[task]


def measure(c, images=1000, processor=None, batch=50):
    """Two runs over the same pictures: one by one, as a camera delivers them, and in transfers of `batch` pictures, which shows what the logic can do.

    processor: a second Classifier without the logic; its sums are timed on up to 100 pictures and compared.
    """
    d = test_set(c.net.task)
    n = min(images, len(d.x_test))
    x = data.resize(d.x_test[:n], c.size)
    clock, steps, hit, clocks, sums = time.perf_counter, np.zeros(3), 0, 0, []
    whole = c.logic is not None and c.processor is None
    for i in range(n):
        t0 = clock()
        p = c.prepare(d.x_test[i])
        t1 = clock()
        s = c.run(p)
        t2 = clock()
        steps[:2] += t1 - t0, t2 - t1
        clocks += c.logic.clocks if c.logic else 0
        hit += int(s.argmax()) == d.y_test[i]
        sums.append(s)
    out = dict(name=f"{c.net.task} {c.net.precision}", task=c.net.task, precision=c.net.precision, array=c.logic.array if c.logic else "processor", sections=c.sections, pictures=n,
               accuracy=hit / n, prepare_ms=1e3 * steps[0] / n, answer_ms=1e3 * steps[1] / n, logic_ms=clocks / n / c.logic.mhz / 1e3 if c.logic else None, clocks=clocks / n)
    if whole:
        m, same, t = min(n, 10 * batch), True, clock()
        for k in range(0, m, batch):
            same &= bool((c.run_batch(x[k:min(k + batch, m)]) == np.array(sums[k:min(k + batch, m)])).all())
        out.update(batch_per_second=m / (clock() - t), batch_identical=same)
    if processor:
        m, same, t = min(n, 100), True, 0.0
        for i in range(m):
            t0 = clock()
            s = processor.run(x[i])
            t += clock() - t0
            same &= bool((s == sums[i]).all())
        out.update(processor_ms=1e3 * t / m, processor_identical=same)
    return out


def show(rows, simulated=False):
    """Print the rows. In the simulation only clocks and accuracy mean anything, not the times of the processor."""
    ms = lambda v: "-" if v is None or simulated else f"{v:.2f} ms"
    table = [["task", "precision", "arithmetic", "pictures", "accuracy", "logic", "answer", "prepare", "pictures/s, batch", "processor alone", "same sums"]]
    for r in rows:
        table.append([r["task"], r["precision"], r["array"], f"{r['pictures']:,}", f"{100 * r['accuracy']:.2f} %", f"{r['logic_ms']:.3f} ms" if r["logic_ms"] else "-", ms(r["answer_ms"]),
                      ms(r["prepare_ms"]), "-" if simulated or "batch_per_second" not in r else f"{r['batch_per_second']:,.0f}", ms(r.get("processor_ms")),
                      "yes" if r.get("batch_identical", True) and r.get("processor_identical", True) else "NO"])
    width = [max(len(l[i]) for l in table) for i in range(len(table[0]))]
    print("\n".join("  ".join(c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(l, width))) for l in table))


def save(rows, name):
    path = ROOT / "results" / name
    path.write_text(json.dumps(rows, indent=1) + "\n")
    return path
