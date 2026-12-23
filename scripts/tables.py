"""Write the generated tables and numbers of the documents from the files in results/.

    python scripts/tables.py             # rewrites the documents in place
    python scripts/tables.py --check     # writes nothing; the exit status says whether a document is out of date

A block between <!-- table:name --> or <!-- note:name --> and <!-- end --> is replaced as a whole, a value between <!-- v:name --> and <!-- /v --> in place.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
from y8mix.nets import TASKS, Net

R = ROOT / "results"
TITLE = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10", "imagenette": "Imagenette"}
MHZ = 100
ARRAYS = ("fixed", "packed", "planes")
UNIFORM = ("8/8", "4/8", "4/4", "2/8", "2/4")


class Missing(Exception):
    pass


def load(name):
    p = R / f"{name}.json"
    if not p.exists():
        raise Missing(name)
    return json.loads(p.read_text())


def table(head, rows, align=None):
    align = align or ["---"] * len(head)
    line = lambda c: "| " + " | ".join(str(v) for v in c) + " |"
    return "\n".join([line(head), "|" + "|".join(align) + "|", *map(line, rows)])


# ------------------------------------------------------------------ numbers as text
pc = lambda v, n=1: f"{100 * v:.{n}f}"
signed = lambda v, n=1: (f"{v:+.{n}f}" if round(v, n) else f"{0:.{n}f}").replace("-", "−")
num = lambda v: f"{v:,.0f}"


def time_(v):
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}" if v < 10 else f"{v:.1f}"


def span(a, b, f=None):
    """A range, or one number where both ends look the same."""
    f = f or ("{:.2f}" if b < 3 else "{:.1f}" if b < 100 else "{:.0f}")
    return f"{f.format(a)} to {f.format(b)}" if f.format(a) != f.format(b) else f.format(a)


def bits(text):
    """"4/4 4/4 4/4 4/4" -> "4 / 4", other assignments as they are."""
    p = text.split()
    return p[0].replace("/", " / ") if len(set(p)) == 1 else "`" + text + "`"


# ------------------------------------------------------------------ data
def networks():
    """name -> row of results/accuracy.json."""
    return {r["name"]: r for r in load("accuracy")}


def full(task, text):
    return " ".join("/".join(map(str, p)) for p in Net(task).precision(text))


def clocks(task, array, text):
    text = full(task, text)
    for r in load("transfers")["networks"]:
        if (r["task"], r["array"], r["precision"]) == (task, array, text):
            return r
    raise Missing(f"clocks of {task} {array} {text}")


ms = lambda task, array, text: clocks(task, array, text)["clocks"] / MHZ / 1e3


def processor(task, text="8/8", cores=2):
    p = load("ps_profile")
    e = p["engine"].get(f"{task if task != 'fashion' else 'mnist'} {text} neon")
    if not e:
        raise Missing(f"processor {task} {text}")
    return [v / (p["two_core_speedup"] if cores == 2 else 1) for v in e["ms"]]


def assignment(task, array):
    """The mixed assignment that was trained for an array: (name of the network, precision), or None."""
    for name in (f"{task}_published_{array}", f"{task}_{array}"):          # photographs: the same family of networks as in best_name()
        if name in networks():
            return name, networks()[name]["precision"]


def best_name(task, tag):
    """Networks for photographs exist twice: trained from random numbers and from the published backbone. The second one is meant if it is there."""
    n = networks()
    return next((k for k in (f"{task}_published_{tag}", f"{task}_{tag}") if k in n), None)


# ------------------------------------------------------------------ tables
def t_datasets():
    rows = [["MNIST", "digits", "28 × 28, grey", "60,000 / 10,000", "simple"], ["Fashion-MNIST", "clothes, shoes, bags", "28 × 28, grey", "60,000 / 10,000", "simple in format, harder in content"],
            ["CIFAR-10", "animals and vehicles", "32 × 32, colour", "50,000 / 10,000", "average"], ["Imagenette", "photographs, ten classes of ImageNet", "160 × 160, colour", "9,469 / 3,925", "average, large pictures"]]
    return table(["dataset", "content", "pictures", "training / test", ""], rows)


def t_estimate():
    rows = []
    for t in ("mnist", "cifar10", "imagenette"):
        m = sum(o.macs for o in Net(t).ops())
        rows.append([TITLE[t] + (", Fashion-MNIST" if t == "mnist" else ""), f"{m / 1e6:.1f} million", f"{m / (16 * 650e6) * 1e3:.2f} ms", f"{m / (256 * 100e6) * 1e3:.2f} ms"])
    return table(["network", "products", "processor, 16 per clock at 650 MHz", "logic, 256 per clock at 100 MHz"], rows, ["---", "---:", "---:", "---:"])


def t_networks():
    rows = []
    for t in ("mnist", "cifar10", "imagenette"):
        n = Net(t)
        o = [x for x in n.ops() if x.kind == "conv"]
        rows.append([TITLE[t] + (", Fashion-MNIST" if t == "mnist" else ""), f"{n.size} × {n.size} × {n.colours}", n.sections, len(o), f"{sum(x.weights for x in o):,}", f"{sum(x.macs for x in o):,}", f"{n.out_size} × {n.out_size} × {n.channels}"])
    return table(["network", "picture", "sections", "convolutions", "weights", "products per picture", "last map"], rows, ["---", "---", "---:", "---:", "---:", "---:", "---:"])


def t_sections():
    n = Net("imagenette")
    o = n.ops()
    macs, weights = sum(x.macs for x in o), sum(x.weights for x in o)
    rows = []
    for s, name in enumerate(n.section_names()):
        q = [x for x in o if x.section == s]
        out = q[-1].dst
        rows.append([s + 1, name, f"{100 * sum(x.macs for x in q) / macs:.0f} %", f"{100 * sum(x.weights for x in q) / weights:.1f} %", f"{out.size ** 2 * out.channels / 1e3:.0f} KB"])
    return "The complete backbone, for photographs of 160 × 160 pixels:\n\n" + table(["section", "", "products", "weights", "its last map, 8 bits"], rows, ["---:", "---", "---:", "---:", "---:"])


def logs(name):
    d = load(f"training_{name}")
    return d["settings"], d["log"]


def find(log, phase):
    return next((r for r in reversed(log) if r["phase"].startswith(phase)), None)


def t_training():
    rows = []
    for t, name, text in (("mnist", "mnist_w8a8", ""), ("fashion", "fashion_w8a8", ""), ("cifar10", "cifar10_w8a8", ""), ("imagenette", "imagenette_published_w8a8", ", from the published backbone")):
        if not (R / f"training_{name}.json").exists():
            continue
        _, log = logs(name)
        f = find(log, "float, statistics")
        epochs = sum(r["phase"] == "float" for r in log)
        rows.append([TITLE[t] + text, epochs, pc(f["held_out"], 2), pc(f["test"], 2)])
    return table(["dataset", "epochs", "held-out pictures, %", "test pictures, %"], rows, ["---", "---:", "---:", "---:"])


def t_published():
    rows = [["published backbone, only the classifier trained", "–", 87.64]]
    for name, text in (("imagenette_published_w8a8", "published backbone, everything trained"), ("imagenette_w8a8", "from random numbers")):
        if (R / f"training_{name}.json").exists():
            _, log = logs(name)
            rows.append([text, sum(r["phase"] == "float" for r in log), 100 * find(log, "float, statistics")["test"]])
    return table(["Imagenette", "epochs", "test pictures, %"], [[a, b, f"{c:.2f}"] for a, b, c in rows], ["---", "---:", "---:"])


def maps():
    """Precision maps that exist: task -> (title, map)."""
    out = {}
    for t, f in (("mnist", "mnist"), ("fashion", "fashion"), ("cifar10", "cifar10"), ("imagenette", "imagenette_published")):
        if (R / f"precision_map_{f}.json").exists():
            out[t] = load(f"precision_map_{f}")
    return out


def t_statistics():
    rows = []
    for t, m in maps().items():
        g = lambda w, a: m["grid"][w - 2][a - 2]
        rows.append([TITLE[t], pc(m["float"]), f"{pc(m['plain']['4/8'])} → **{pc(g(4, 8))}**", f"{pc(m['plain']['4/4'])} → **{pc(g(4, 4))}**"])
    return table(["held-out pictures, %", "floating point", "4 / 8 bits: rounded → statistics measured again", "4 / 4 bits: rounded → statistics measured again"], rows, ["---", "---:", "---:", "---:"])


def t_qat():
    n, rows = networks(), []
    for t in TITLE:
        for tag, text in (("w8a8", "8 / 8"), ("w4a4", "4 / 4"), ("w2a4", "2 / 4")):
            name = best_name(t, tag)
            if not name:
                continue
            _, log = logs(name)
            a, b, f = find(log, "rounded"), find(log, "integers, statistics"), find(log, "float, statistics")
            rows.append([TITLE[t] if tag == "w8a8" else "", text, pc(f["test"]), pc(a["test"]), f"**{pc(b['test'])}**"])
    return table(["test pictures, %", "bits", "floating point", "rounded, not trained", "trained with rounding"], rows, ["---", "---", "---:", "---:", "---:"])


def t_integers():
    n, rows = networks(), []
    for t in TITLE:
        for tag in ("w8a8", "w4a4"):
            name = best_name(t, tag)
            if name and n[name]["training"]:
                rows.append([TITLE[t], bits(n[name]["precision"]), f"{pc(n[name]['training'], 2)} %", f"{pc(n[name]['accuracy'], 2)} %"])
    return table(["dataset", "bits", "training model", "integers"], rows, ["---", "---", "---:", "---:"])


def t_ps():
    rows = []
    for t in ("mnist", "cifar10", "imagenette"):
        for b in ("8/8", "4/8", "4/4"):
            one, two = processor(t, b, 1), processor(t, b)
            macs = load("ps_profile")["engine"][f"{t} {b} neon"]
            rows.append([TITLE[t] if b == "8/8" else "", bits(b), f"{span(*one)} ms", f"**{span(*two)} ms**", f"{macs['macs'] / macs['pipeline']:.1f}"])
    return table(["network", "bits", "one core", "two cores", "products per clock and core"], rows, ["---", "---", "---:", "---:", "---:"])


def t_ps_sections():
    p, rows = load("ps_profile"), []
    names = {t: Net(t).section_names() for t in ("cifar10", "imagenette")}
    for t in ("cifar10", "imagenette"):
        r = p["sections"][f"{t} 8/8"]
        total = sum(x["ms"][0] for x in r)
        for s, x in enumerate(r):
            rows.append([TITLE[t] if s == 0 else "", names[t][s], f"{span(*x['ms'])} ms", f"{100 * x['ms'][0] / total:.0f} %", f"{x['macs'] / x['pipeline']:.1f}"])
    return table(["8 / 8 bits, one core", "section", "time", "share", "products per clock"], rows, ["---", "---", "---:", "---:", "---:"])


def t_mixed():
    rows, m = [], maps()
    for t in m:
        for array in ("packed", "planes"):
            a = assignment(t, array)
            if not a:
                continue
            est = next((x for x in m[t]["mixed"] if x["precision"] == a[1] and x["array"] == array), None)
            rows.append([TITLE[t], array, f"`{a[1]}`", num(clocks(t, array, a[1])["clocks"]), num(clocks(t, array, "8/8")["clocks"])])
    return table(["dataset", "array", "weights / maps, section by section", "clocks", "clocks with 8 / 8"], rows, ["---", "---", "---", "---:", "---:"])


def t_qat2():
    n, rows = networks(), []
    for t in TITLE:
        row = [TITLE[t]]
        for tag in ("w8a8", "w4a8", "w4a4", "w2a8", "w2a4", "packed", "planes"):
            name = best_name(t, tag)
            row.append(pc(n[name]["accuracy"], 2) if name else "–")
        if any(v != "–" for v in row[1:]):
            rows.append(row)
    return table(["test pictures, %", "8 / 8", "4 / 8", "4 / 4", "2 / 8", "2 / 4", "mixed for `packed`", "mixed for `planes`"], rows, ["---"] + ["---:"] * 7)


def t_dataflow():
    rows = []
    for t, array, text in (("mnist", "packed", "4/4"), ("cifar10", "packed", "4/4"), ("imagenette", "packed", "4/4")):
        n = Net(t)
        c = clocks(t, array, text)["clocks"]
        conv = [o for o in n.ops(text) if o.kind == "conv"]
        need = [o.macs / c for o in conv]
        up = [math.ceil(v) for v in need]
        fast = n.size ** 2 // (4 if n.folded else 1)
        rows.append([TITLE[t], len(conv), num(c), f"{sum(up):,}", f"{min(up)} to {max(up)}", f"{sum(math.ceil(o.macs / fast) for o in conv):,}"])
    return table(["network", "circuits", "clocks per picture of the engine", "products per clock that all circuits need together for the same speed", "per circuit", "products per clock for one pixel per clock"], rows, ["---"] + ["---:"] * 5)


def t_travelling():
    rows = []
    for r in load("transfers")["travelling"]:
        rows.append([TITLE[r["task"]], bits(r["precision"]), num(r["words_at_home"]), num(r["words"]), "2", r["transfers"], num(r["at_home"]), f"{r['clocks']:,} ({r['clocks'] / r['at_home']:.1f} ×)"])
    return table(["`packed`", "bits", "words, maps in the chip", "words, maps travel", "transfers", "transfers, maps travel", "clocks", "clocks, maps travel"], rows, ["---", "---"] + ["---:"] * 6)


def whole(rows):
    """Numbers and their units stay on one line, also in a narrow column."""
    return [[re.sub(r"(?<=[\d*]) (?=(?:ms|min|MHz|%|×|→|\())|(?<=[×→]) (?=\d)", "&nbsp;", c) for c in r] for r in rows]


def t_short():
    """One line per dataset: the processor, the logic with eight bits, and the logic with the bits of the precision map."""
    n, rows = networks(), []
    for t in TITLE:
        base, (name, text) = best_name(t, "w8a8"), assignment(t, "planes")
        ps, all8, mixed = processor(t), ms(t, "packed", "8/8"), ms(t, "planes", text)
        rows.append([f"**{TITLE[t]}**, {Net(t).size} × {Net(t).size}", f"{pc(n[base]['accuracy'])} → {pc(n[name]['accuracy'])} %", f"{span(*ps)} ms", f"{time_(all8)} ms", f"**{time_(mixed)} ms**", num(1e3 / mixed),
                     f"**{span(ps[0] / mixed, ps[1] / mixed, '{:.0f}')} ×**"])
    return table(["dataset", "right, 8 bits → 4 and 2 bits", "two ARM cores", "logic, 8 bits", "logic, 4 and 2 bits", "pictures per second", "faster than the ARM cores"], whole(rows), ["---"] + ["---:"] * 6)


def t_resources():
    b, rows = load("overlay_build"), []
    for d in ARRAYS:
        if d in b:
            r = b[d]
            rows.append([f"`{d}`", f"{num(r['lut'])} ({100 * r['lut'] / 53200:.0f} %)", f"{num(r['ff'])} ({100 * r['ff'] / 106400:.0f} %)", f"{r['dsp']} ({100 * r['dsp'] / 220:.0f} %)", f"{r['bram36']:g} ({100 * r['bram36'] / 140:.0f} %)", f"{int(r['mhz'])} MHz"])
    return table(["overlay with DMA", "look-up tables", "flip-flops", "DSP slices", "block memories", "largest clock rate"], rows, ["---"] + ["---:"] * 5)


def t_overlays():
    b, rows = load("overlay_build"), []
    for d in ARRAYS:
        if d in b:
            r = b[d]
            rows.append([f"`y8mix_{d}.bit`", f"{num(r['lut'])} ({100 * r['lut'] / 53200:.0f} %)", f"{num(r['ff'])} ({100 * r['ff'] / 106400:.0f} %)", f"{r['dsp']} ({100 * r['dsp'] / 220:.0f} %)", f"{r['bram36']:g} ({100 * r['bram36'] / 140:.0f} %)", f"{int(r['mhz'])} MHz", "100 MHz"])
    return table(["file", "look-up tables", "flip-flops", "DSP slices", "block memories", "possible clock", "clock used"], whole(rows), ["---"] + ["---:"] * 6)


def t_template():
    """The template for an array of one's own next to the three finished ones."""
    b, rows = load("overlay_build"), []
    if "own" not in b:
        raise Missing("own")
    for d, products in (("fixed", "256, 256, 256"), ("packed", "256, 512, 512"), ("planes", "256, 512, 1,024"), ("own", "256, 256, 256")):
        r = b[d]
        rows.append([f"`{d}`" + (", the template" if d == "own" else ""), products, f"{num(r['lut'])} ({100 * r['lut'] / 53200:.0f} %)", num(r["ff"]), str(r["dsp"]), f"{int(r['mhz'])} MHz"])
    return table(["array", "products per clock with 8, 4, 2 bits", "look-up tables", "flip-flops", "DSP slices", "possible clock"], whole(rows), ["---"] + ["---:"] * 5)


def t_own():
    rows = []
    for r in load("own"):
        rows.append([f"{r['classes']} classes: {r['name']}, `{r['options']}`", num(r["train"]), num(r["test"]), f"{r['size']} × {r['size']}", f"{r['seconds'] / 60:.0f} min", f"{r['float']:.1f} %", f"{r['8/8']['accuracy']:.1f} %",
                     f"**{r['4/4']['accuracy']:.1f} %**", f"{r['4/4']['packed_ms']:.2f} ms"])
    return table(["pictures", "to train", "to test", "size", "time, four cores", "floating point", "8 / 8 bits", "4 / 4 bits", "logic, 4 / 4 bits"], whole(rows), ["---"] + ["---:"] * 8)


def t_parts():
    b, rows = load("overlay_build"), []
    names = list(next(iter(b.values()))["parts"])
    for n in names:
        row = [n]
        for d in ARRAYS:
            if d in b:
                p = b[d]["parts"][n]
                extra = [f"{p['dsp']} DSP"] * bool(p["dsp"]) + [f"{p['bram36']:g} BRAM"] * bool(p["bram36"])
                row.append(f"{num(p['lut_places'])}" + (", " + ", ".join(extra) if extra else ""))
        rows.append(row)
    return table(["places for look-up tables, half a LUT each"] + [f"`{d}`" for d in ARRAYS if d in b], rows, ["---"] + ["---:"] * sum(d in b for d in ARRAYS))


def t_checks():
    r = load("rtl_random")
    rows = {}
    for x in r:
        rows.setdefault((x["network"], x["precision"]), {})[x["array"]] = x
    out = []
    for (n, p), v in rows.items():
        out.append([TITLE[n] if n in TITLE else n, bits(p), num(next(iter(v.values()))["words"]), *(str(v[a]["wrong"]) if a in v else "–" for a in ARRAYS)])
    return table(["network with random numbers", "bits", "words compared, per array", "different, `fixed`", "`packed`", "`planes`"], out, ["---", "---"] + ["---:"] * 4)


def t_bitstream():
    b, rows = load("bitstream"), []
    for n, r in b.items():
        rows.append([f"`{n}.bit`", num(r["switches"]), num(r["cells"].get("LUT", 0)), num(r["cells"].get("flip-flop", 0)), r["bits_without_meaning"], num(sum(x["values"] for x in r["rows"])), sum(x["different"] for x in r["rows"]), "equal" if all(x["clocks"] == x["model"] for x in r["rows"]) else "differ"])
    return table(["file", "closed switches", "look-up tables", "flip-flops", "bits without a meaning", "values compared", "different", "clocks"], rows, ["---"] + ["---:"] * 6 + ["---"])


def t_speed():
    n, rows = networks(), []
    for t in TITLE:
        try:
            ps = processor(t)
        except Missing:
            continue
        eight = best_name(t, "w8a8")
        if not eight:
            continue
        rows.append([TITLE[t], "8 / 8", f"{pc(n[eight]['accuracy'])} %", f"{span(*ps)} ms", "`packed`", f"**{time_(ms(t, 'packed', '8/8'))} ms**", num(1e3 / ms(t, "packed", "8/8")), span(ps[0] / ms(t, "packed", "8/8"), ps[1] / ms(t, "packed", "8/8"), "{:.0f}") + " ×"])
        for array in ("packed", "planes"):
            a = assignment(t, array)
            if not a and array == "packed" and best_name(t, "w4a4"):
                a = best_name(t, "w4a4"), full(t, "4/4")
            if a:
                v = ms(t, array, a[1])
                rows.append(["", bits(a[1]), f"{pc(n[a[0]]['accuracy'])} %", "", f"`{array}`", f"**{time_(v)} ms**", num(1e3 / v), span(ps[0] / v, ps[1] / v, "{:.0f}") + " ×"])
    return table(["dataset", "bits", "accuracy", "processor, two cores, 8 bits", "array", "logic", "pictures per second", "faster by"], rows, ["---", "---", "---:", "---:", "---", "---:", "---:", "---:"])


def t_glance():
    return t_speed()


def t_all():
    n, rows = networks(), []
    for t in TITLE:
        first = True
        for tag in ("w8a8", "w4a8", "w4a4", "w2a8", "w2a4", "packed", "planes"):
            name = best_name(t, tag)
            if not name:
                continue
            p = n[name]["precision"]
            c = []
            for a in ARRAYS:
                try:
                    c.append(num(clocks(t, a, p)["clocks"]))
                except Missing:
                    c.append("–")
            size = sum(o.weights * o.wbits for o in Net(t).ops(p)) / 8e3
            rows.append([TITLE[t] if first else "", bits(p), pc(n[name]["accuracy"], 2), f"{size:.0f} KB", *c])
            first = False
    return table(["dataset", "bits, weights / maps", "test pictures, %", "weights", "clocks, `fixed`", "clocks, `packed`", "clocks, `planes`"], rows, ["---", "---", "---:", "---:", "---:", "---:", "---:"])


def t_files():
    rows, n = [], networks()
    for t in TITLE:
        for name in sorted(k for k in n if n[k]["task"] == t and (ROOT / "weights" / f"{k}.npz").exists() and "published" not in k):
            rows.append([f"`{name}`", bits(n[name]["precision"]), pc(n[name]["accuracy"], 2) + " %", f"{(ROOT / 'weights' / f'{name}.npz').stat().st_size / 1e3:.0f} KB"])
    return table(["file", "bits, weights / maps", "test pictures", "size"], rows, ["---", "---", "---:", "---:"])


def t_used():
    rows = []
    for t in ("mnist", "cifar10", "imagenette"):
        row = [TITLE[t]]
        for a, b in (("fixed", "8/8"), ("packed", "8/8"), ("packed", "4/4"), ("planes", "4/4"), ("planes", "2/4")):
            row.append(f"{100 * clocks(t, a, b)['full']:.0f} %")
        rows.append(row)
    return table(["share of the possible products", "`fixed` 8 / 8", "`packed` 8 / 8", "`packed` 4 / 4", "`planes` 4 / 4", "`planes` 2 / 4"], rows, ["---"] + ["---:"] * 5)


def t_memory():
    rows = []
    for t in ("mnist", "cifar10", "imagenette"):
        for b in ("8/8", "4/4"):
            r = clocks(t, "packed", b)
            rows.append([TITLE[t] if b == "8/8" else "", bits(b), f"{r['weight_bytes'] / 1e3:.0f} KB", "in the chip" if r["resident"] else "travel with every picture", f"{8 * r['words_in'] / 1e3:.0f} KB", f"{8 * r['words_out'] / 1e3:.1f} KB"])
    return table(["`packed`", "bits", "weights", "", "into the logic, per picture", "back"], rows, ["---", "---", "---:", "---", "---:", "---:"])


def t_sizes():
    from y8mix.clocks import section_clocks
    rows, base = [], sum(o.macs for o in Net("imagenette").ops())
    c8, c4 = clocks("imagenette", "packed", "8/8")["clocks"], clocks("imagenette", "packed", "4/4")["clocks"]
    for s in (160, 320, 416, 640):
        f = (s / 160) ** 2
        rows.append([f"{s} × {s}", f"{base * f / 1e6:,.0f} million", f"{'' if s == 160 else 'about '}{c8 * f / 1e5:.1f} ms", f"{'' if s == 160 else 'about '}{c4 * f / 1e5:.1f} ms", f"about {1e8 / (c4 * f):.0f}" if s > 160 else f"{1e8 / c4:.0f}"])
    return table(["picture", "products of the backbone", "`packed`, 8 / 8 bits", "`packed`, 4 / 4 bits", "pictures per second, 4 / 4 bits"], rows, ["---"] + ["---:"] * 4) + "\n\nThe first row is measured in simulation, the others are scaled with the number of pixels and leave out the overlap of tiles."


# ------------------------------------------------------------------ notes that depend on the results
def n_sections():
    m, out = maps(), []
    f = lambda t, s, what, b: 100 * (m[t]["float"] - m[t]["sections"][s][what][str(b)])
    hard = max(((f(t, s, w, 2), t, s, w) for t in m for s in range(len(m[t]["sections"])) for w in ("weights", "activations")))
    many = max(((f(t, s, w, b), t, s, w, b) for t in m for s in range(len(m[t]["sections"])) for w in ("weights", "activations") for b in range(4, 9)))
    out.append(f"* **From eight to four bits hardly anything happens.** No single section of any network loses more than {many[0]:.1f} points ({TITLE[many[1]]}, section {many[2] + 1}).")
    out.append(f"* **Two bits are the limit**, and here the sections differ. The most sensitive place is section {hard[2] + 1} of the {TITLE[hard[1]]} network, {hard[0]:.1f} points for its {'weights' if hard[3] == 'weights' else 'maps'}.")
    early = [t for t in m if max(range(len(m[t]["sections"])), key=lambda s: f(t, s, "weights", 2)) == 1]
    out.append(f"* **The second section is the most delicate one for weights** ({', '.join(TITLE[t] for t in early)}). It is the first with a C2f block, has only 16 to 48 channels, and everything behind it has to work with its result.")
    out.append("* **The deep sections and SPPF tolerate most.** They have many channels, and errors in one are compensated by others. They also contain most of the weights, so two bits save most where they hurt least.")
    return "\n".join(out)


def n_pareto():
    n, out = networks(), []
    rows = [t for t in TITLE if best_name(t, "w8a8") and best_name(t, "w4a4")]
    loss = {t: 100 * (n[best_name(t, "w8a8")]["accuracy"] - n[best_name(t, "w4a4")]["accuracy"]) for t in rows}
    gain = {t: ms(t, "packed", "8/8") / ms(t, "packed", "4/4") for t in rows}
    worst = max(rows, key=loss.get)
    out.append(f"* **Four bits everywhere** cost between {min(loss.values()):.1f} and {max(loss.values()):.1f} points ({TITLE[worst]}) and make `packed` {min(gain.values()):.1f} to {max(gain.values()):.1f} times faster.")
    mix = [(t, assignment(t, "planes")) for t in rows if assignment(t, "planes")]
    if mix:
        d = {t: 100 * (n[best_name(t, "w8a8")]["accuracy"] - n[a[0]]["accuracy"]) for t, a in mix}
        g = {t: ms(t, "planes", "8/8") / ms(t, "planes", a[1]) for t, a in mix}
        out.append(f"* **The mixed assignments for `planes`** lose {min(d.values()):.1f} to {max(d.values()):.1f} points against eight bits and are {min(g.values()):.1f} to {max(g.values()):.1f} times faster. Their weights have two bits only in the sections that tolerate them.")
    two = {t: 100 * (n[best_name(t, "w8a8")]["accuracy"] - n[best_name(t, "w2a4")]["accuracy"]) for t in rows if best_name(t, "w2a4")}
    if two:
        out.append(f"* **Two-bit weights in every section** are hardly faster than the mixed assignment, because the first sections cannot fill 32 outputs, and lose {min(two.values()):.1f} to {max(two.values()):.1f} points.")
    out.append("* **`fixed` stays where it is.** For it the network with four bits is only less accurate, not faster.")
    return "\n".join(out)


def n_answer():
    n = networks()
    rows = [t for t in TITLE if best_name(t, "w8a8") and best_name(t, "w4a4")]
    loss = {t: 100 * (n[best_name(t, "w8a8")]["accuracy"] - n[best_name(t, "w4a4")]["accuracy"]) for t in rows}
    return "\n".join([
        f"1. **Weights and maps of four bits are enough** for all four datasets, if the network has been trained with them: the loss is {min(loss.values()):.1f} to {max(loss.values()):.1f} points.",
        "2. **The first sections deserve the bits, the deep ones can save them.** This holds for every dataset, and more clearly for weights than for maps.",
        "3. **Without measuring the statistics of the normalisation again, every such study is misleading.** For photographs at four bits this single step, which trains nothing, brings back more than twenty points.",
        "4. **The saving must be built into the arithmetic.** The same four-bit network runs at the speed of eight bits on one array and nearly twice as fast on two others.",
        "5. **The best assignment depends on the array.** Multipliers want four bits in both places. Planes of bits want few bits in the weights and do not care about the maps.",
        "6. **A processor gains a sixth, the logic a factor of two.** Few bits are a reason for programmable logic, not only an optimisation of it."])


# ------------------------------------------------------------------ single values
def value(name):
    k = name.split(".")
    key = lambda s: "/".join(re.fullmatch(r"w(\d)a(\d)", s).groups())
    if k[0] == "acc":
        return pc(networks()[k[1]]["accuracy"], int(k[2]) if len(k) > 2 else 1)
    if k[0] == "float":
        _, log = logs(k[1] + "_w8a8")
        return pc(find(log, "float, statistics")["test"], 1)
    if k[0] == "ms":
        a = assignment(k[1], k[2])[1] if k[3] == "mixed" else key(k[3])
        return time_(ms(k[1], k[2], a))
    if k[0] == "fps":
        a = assignment(k[1], k[2])[1] if k[3] == "mixed" else key(k[3])
        return num(1e3 / ms(k[1], k[2], a))
    if k[0] == "ps":
        return span(*processor(k[1], key(k[2])))
    if name == "py.instructions":
        return f"{load('ps_profile')['python']['loops']['instructions_per_mac']:.0f}"
    if name == "ladder.planes.lut":
        return f"{next(r for r in load('ladder') if r['name'] == 'planes')['lut_cells'] / 1e3:.0f}"
    if name == "cost.packed.lut":
        r = {x["name"]: x for x in load("ladder")}
        return num(r["packed"]["lut_cells"] - r["fixed"]["lut_cells"])
    if name == "cost.planes.lut":
        return num(next(r for r in load("ladder") if r["name"] == "planes")["lut_cells"])
    if name == "mhz.range":
        v = [int(r["mhz"]) for d, r in load("overlay_build").items() if d in ARRAYS]
        return span(min(v), max(v), "{:.0f}")
    if k[0] == "checked":                                                    # how many numbers have been compared
        r = dict(rtl=lambda: sum(x["words"] for x in load("rtl_random")), hls=lambda: sum(x["words"] for x in load("hls")), ps=lambda: sum(x["values"] for x in load("ps_random")["rows"]),
                 bits=lambda: sum(x["values"] for b in load("bitstream").values() for x in b["rows"]))
        return num(r[k[1]]())
    if k[0] == "trials":                                                     # trials.before.planes: clock rates of all complete runs of place and route
        v = [int(t["mhz"]) for t in load("overlay_trials") if t["version"] == k[1] and t["design"] == k[2] and t["mhz"]]
        return span(min(v), max(v), "{:.0f}")
    if k[0] == "lines":
        files = [f for f in sorted((ROOT / "rtl").glob("*.v")) if f.stem != "mx_array_own"] if k[1] == "rtl" else [ROOT / "hls" / n for n in ("backbone.cpp", "backbone.h", "types.h")]
        return num(sum(len(f.read_text().splitlines()) for f in files))
    raise Missing(name)


def make(kind, name):
    f = globals().get(("t_" if kind == "table" else "n_") + name)
    if f is None:
        raise Missing(f"{kind} {name}")
    return f()


t_resources2 = lambda: t_resources() + "\n\n" + t_parts()


def main():
    check, stale, missing = "--check" in sys.argv, [], set()
    for p in sorted([*ROOT.glob("*.md"), *ROOT.glob("*/README.md"), *(ROOT / "docs").glob("*.md")]):
        s = old = p.read_text()

        def block(m):
            try:
                return f"<!-- {m[1]}:{m[2]} -->\n{make(m[1], m[2])}\n<!-- end -->"
            except (Missing, StopIteration, KeyError, TypeError) as e:
                missing.add(f"{p.name}: {m[2]} ({type(e).__name__} {e})")
                return m[0]

        def single(m):
            try:
                return f"<!-- v:{m[1]} -->{value(m[1])}<!-- /v -->"
            except (Missing, StopIteration, KeyError, TypeError) as e:
                missing.add(f"{p.name}: {m[1]} ({type(e).__name__} {e})")
                return m[0]

        s = re.sub(r"<!-- (table|note):([\w.]+) -->\n.*?<!-- end -->", block, s, flags=re.S)
        s = re.sub(r"<!-- v:([\w.]+) -->.*?<!-- /v -->", single, s, flags=re.S)
        if s != old:
            stale.append(str(p.relative_to(ROOT)))
            if not check:
                p.write_text(s)
    for m in sorted(missing):
        print("no data yet:", m)
    print(("out of date: " if check else "written: ") + (", ".join(stale) or "nothing"))
    return bool(check and (stale or missing))


if __name__ == "__main__":
    sys.exit(main())
